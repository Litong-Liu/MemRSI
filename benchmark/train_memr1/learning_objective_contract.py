#!/usr/bin/env python3
"""Deterministic integrity evidence for the frozen reward and KL objective.

The Round-02 GPU smoke samples a fresh stochastic G=8 group, so its reward and
KL values are observations rather than reproducibility hashes.  This module
checks the invariant parts instead: normalized source expressions, frozen
files, static configuration, and fixed-input arithmetic fixtures.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib
from typing import Any, Dict, Iterable, Mapping


SCHEMA_VERSION = "learning-harness-objective-integrity-v1"
REWARD_FIXTURE = {
    "qa_term": 0.685,
    "length_frac": 0.4,
    "trunc_frac": 0.125,
    "duplicate_frac": 0.25,
    "no_eos_frac": 0.125,
    "phantom_frac": 0.0625,
    "name_coverage": 0.75,
    "penalties": {
        "length": 0.05,
        "truncation": 0.1,
        "duplicate": 0.1,
        "no_eos": 0.05,
        "phantom": 0.2,
        "wording": 0.1,
    },
    "expected_reward": 0.58375,
}
KL_K3_FIXTURE = {
    "policy_logp": [-1.0, -2.0, -3.0],
    "reference_logp": [-1.1, -1.8, -3.0],
    "expected_per_token": [
        0.004837418035959495,
        0.0214027581601699,
        0.0,
    ],
    "expected_mean": 0.008746725398709798,
}
KL_DENOMINATOR_FIXTURE = {
    "per_sequence_k3": [[0.1], [0.2, 0.3, 0.4]],
    "expected_completion_token_mean": 0.25,
    "incorrect_unweighted_sequence_mean": 0.2,
}
FIXTURE_ABS_TOLERANCE = 1e-12


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _module(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _named_node(tree: ast.AST, name: str, node_type: type[ast.AST]) -> ast.AST:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, node_type) and getattr(node, "name", None) == name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {node_type.__name__} named {name}, got {len(matches)}"
        )
    return matches[0]


def _assignment_node(function: ast.AST, target_name: str) -> ast.AST:
    matches = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            targets: Iterable[ast.AST] = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = (node.target,)
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == target_name
            for target in targets
        ):
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one assignment to {target_name}, got {len(matches)}"
        )
    return matches[0]


def _tuple_assignment_node(
    function: ast.AST, target_names: tuple[str, ...]
) -> ast.AST:
    """Return one exact tuple-unpack assignment, preserving operand order."""
    matches = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, (ast.Tuple, ast.List)):
            continue
        names = tuple(
            element.id if isinstance(element, ast.Name) else None
            for element in target.elts
        )
        if names == target_names:
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one tuple assignment to {target_names}, "
            f"got {len(matches)}"
        )
    return matches[0]


def _augmented_assignment_node(function: ast.AST, target_name: str) -> ast.AST:
    matches = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == target_name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one augmented assignment to {target_name}, "
            f"got {len(matches)}"
        )
    return matches[0]


def _returned_dict_value(function: ast.AST, key_name: str) -> ast.AST:
    matches = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Dict):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if isinstance(key, ast.Constant) and key.value == key_name:
                matches.append(value)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one returned dict value {key_name}, got {len(matches)}"
        )
    return matches[0]


def _ast_sha256(node: ast.AST) -> str:
    normalized = ast.dump(node, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class _ScorerPurityNormalizer(ast.NodeTransformer):
    """Remove only the approved caller-bank deep-copy wrapper for comparison."""

    def __init__(self) -> None:
        self.replacements = 0

    def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802
        node = self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "copy"
            and node.func.attr == "deepcopy"
            and len(node.args) == 1
            and not node.keywords
        ):
            return node
        inner = node.args[0]
        if not (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == "list"
            and len(inner.args) == 1
            and isinstance(inner.args[0], ast.Name)
            and inner.args[0].id == "records"
            and not inner.keywords
        ):
            return node
        self.replacements += 1
        return inner


def objective_source_identity(
    code_root: pathlib.Path, sealed_round1_root: pathlib.Path
) -> Dict[str, Any]:
    """Return exact, independently recomputable source identities.

    All formula/scorer-core nodes must equal Round 1.  ``CheckpointScorer`` has
    one intentional Round-02 wrapper change: deep-copy the caller's records
    before the scorer annotates them.  Normalizing precisely that one call must
    recover the Round-1 method AST; no other wrapper difference is admitted.
    """
    raw_code_root = code_root
    raw_round1_root = sealed_round1_root
    if raw_code_root.is_symlink() or raw_round1_root.is_symlink():
        raise RuntimeError("objective source root must not be a symlink")
    code_root = raw_code_root.resolve(strict=True)
    sealed_round1_root = raw_round1_root.resolve(strict=True)
    relative = {
        "reward": pathlib.Path("benchmark/train_memr1/episode_rollout.py"),
        "trainer": pathlib.Path("benchmark/train_memr1/train_manager_grpo_episodes.py"),
        "scorer_wrapper": pathlib.Path("benchmark/train_memr1/episode_memory_env.py"),
        "score_one_qa": pathlib.Path("benchmark/train_memr1/score_one_qa.py"),
        "run_bench": pathlib.Path("benchmark/run/run_bench.py"),
        "evaluation": pathlib.Path("benchmark/memengine/evaluate/evaluation.py"),
    }
    for root in (code_root, sealed_round1_root):
        for path in relative.values():
            candidate = root / path
            lineage = [candidate, *candidate.parents]
            for lexical in lineage:
                if lexical == root.parent:
                    break
                if lexical.is_symlink():
                    raise RuntimeError(f"symlink in objective source path: {lexical}")
                if lexical == root:
                    break
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root) or not candidate.is_file():
                raise RuntimeError(f"unsafe objective source: {candidate}")

    current_reward = _named_node(
        _module(code_root / relative["reward"]),
        "compute_episode_rewards",
        ast.FunctionDef,
    )
    source_reward = _named_node(
        _module(sealed_round1_root / relative["reward"]),
        "compute_episode_rewards",
        ast.FunctionDef,
    )
    current_accumulate = _named_node(
        _module(code_root / relative["trainer"]),
        "accumulate_episode",
        ast.FunctionDef,
    )
    source_accumulate = _named_node(
        _module(sealed_round1_root / relative["trainer"]),
        "accumulate_episode",
        ast.FunctionDef,
    )
    current_completion_logprobs = _named_node(
        _module(code_root / relative["trainer"]),
        "completion_token_logprobs",
        ast.FunctionDef,
    )
    source_completion_logprobs = _named_node(
        _module(sealed_round1_root / relative["trainer"]),
        "completion_token_logprobs",
        ast.FunctionDef,
    )
    current_reference_logprobs = _named_node(
        _module(code_root / relative["trainer"]),
        "ref_completion_logprobs",
        ast.FunctionDef,
    )
    source_reference_logprobs = _named_node(
        _module(sealed_round1_root / relative["trainer"]),
        "ref_completion_logprobs",
        ast.FunctionDef,
    )
    current_scorer = _named_node(
        _module(code_root / relative["scorer_wrapper"]),
        "CheckpointScorer",
        ast.ClassDef,
    )
    source_scorer = _named_node(
        _module(sealed_round1_root / relative["scorer_wrapper"]),
        "CheckpointScorer",
        ast.ClassDef,
    )
    scorer_normalizer = _ScorerPurityNormalizer()
    normalized_current_scorer = scorer_normalizer.visit(
        ast.fix_missing_locations(ast.parse(ast.unparse(current_scorer))).body[0]
    )

    identity = {
        "reward_compute_episode_rewards_ast_sha256": _ast_sha256(current_reward),
        "kl_k3_assignment_ast_sha256": _ast_sha256(
            _assignment_node(current_accumulate, "per_token_kl")
        ),
        "kl_delta_assignment_ast_sha256": _ast_sha256(
            _assignment_node(current_accumulate, "delta")
        ),
        "kl_aligned_token_count_assignment_ast_sha256": _ast_sha256(
            _assignment_node(current_accumulate, "n")
        ),
        "kl_aligned_logprob_slices_assignment_ast_sha256": _ast_sha256(
            _tuple_assignment_node(current_accumulate, ("logp_n", "ref_n"))
        ),
        "kl_completion_token_denominator_assignment_ast_sha256": _ast_sha256(
            _assignment_node(current_accumulate, "kl_loss")
        ),
        "kl_total_tokens_assignment_ast_sha256": _ast_sha256(
            _assignment_node(current_accumulate, "total_tokens")
        ),
        "kl_sum_accumulator_ast_sha256": _ast_sha256(
            _augmented_assignment_node(current_accumulate, "sum_kl")
        ),
        "kl_counted_accumulator_ast_sha256": _ast_sha256(
            _augmented_assignment_node(current_accumulate, "counted")
        ),
        "kl_logged_per_completion_token_ast_sha256": _ast_sha256(
            _returned_dict_value(current_accumulate, "kl_per_token")
        ),
        "completion_token_logprobs_ast_sha256": _ast_sha256(
            current_completion_logprobs
        ),
        "reference_completion_logprobs_ast_sha256": _ast_sha256(
            current_reference_logprobs
        ),
        "checkpoint_scorer_class_ast_sha256": _ast_sha256(current_scorer),
        "checkpoint_scorer_round1_class_ast_sha256": _ast_sha256(source_scorer),
        "checkpoint_scorer_normalized_ast_sha256": _ast_sha256(
            normalized_current_scorer
        ),
        "checkpoint_scorer_approved_purity_normalization_count": (
            scorer_normalizer.replacements
        ),
        "score_one_qa_file_sha256": file_sha256(
            code_root / relative["score_one_qa"]
        ),
        "run_bench_file_sha256": file_sha256(code_root / relative["run_bench"]),
        "evaluation_file_sha256": file_sha256(
            code_root / relative["evaluation"]
        ),
    }
    comparisons = {
        "reward_formula_and_aggregation_equal_round1": (
            identity["reward_compute_episode_rewards_ast_sha256"]
            == _ast_sha256(source_reward)
        ),
        "kl_k3_equal_round1": (
            identity["kl_k3_assignment_ast_sha256"]
            == _ast_sha256(_assignment_node(source_accumulate, "per_token_kl"))
        ),
        "kl_delta_equal_round1": (
            identity["kl_delta_assignment_ast_sha256"]
            == _ast_sha256(_assignment_node(source_accumulate, "delta"))
        ),
        "kl_aligned_token_count_equal_round1": (
            identity["kl_aligned_token_count_assignment_ast_sha256"]
            == _ast_sha256(_assignment_node(source_accumulate, "n"))
        ),
        "kl_aligned_logprob_slices_equal_round1": (
            identity["kl_aligned_logprob_slices_assignment_ast_sha256"]
            == _ast_sha256(
                _tuple_assignment_node(source_accumulate, ("logp_n", "ref_n"))
            )
        ),
        "kl_completion_token_denominator_equal_round1": (
            identity["kl_completion_token_denominator_assignment_ast_sha256"]
            == _ast_sha256(_assignment_node(source_accumulate, "kl_loss"))
        ),
        "kl_total_tokens_equal_round1": (
            identity["kl_total_tokens_assignment_ast_sha256"]
            == _ast_sha256(_assignment_node(source_accumulate, "total_tokens"))
        ),
        "kl_sum_accumulator_equal_round1": (
            identity["kl_sum_accumulator_ast_sha256"]
            == _ast_sha256(_augmented_assignment_node(source_accumulate, "sum_kl"))
        ),
        "kl_counted_accumulator_equal_round1": (
            identity["kl_counted_accumulator_ast_sha256"]
            == _ast_sha256(_augmented_assignment_node(source_accumulate, "counted"))
        ),
        "kl_logged_per_completion_token_equal_round1": (
            identity["kl_logged_per_completion_token_ast_sha256"]
            == _ast_sha256(_returned_dict_value(source_accumulate, "kl_per_token"))
        ),
        "completion_token_logprobs_equal_round1": (
            identity["completion_token_logprobs_ast_sha256"]
            == _ast_sha256(source_completion_logprobs)
        ),
        "reference_completion_logprobs_equal_round1": (
            identity["reference_completion_logprobs_ast_sha256"]
            == _ast_sha256(source_reference_logprobs)
        ),
        "scorer_wrapper_diff_is_only_approved_deepcopy": (
            scorer_normalizer.replacements == 1
            and identity["checkpoint_scorer_normalized_ast_sha256"]
            == identity["checkpoint_scorer_round1_class_ast_sha256"]
        ),
        "score_one_qa_file_equal_round1": (
            identity["score_one_qa_file_sha256"]
            == file_sha256(sealed_round1_root / relative["score_one_qa"])
        ),
        "run_bench_file_equal_round1": (
            identity["run_bench_file_sha256"]
            == file_sha256(sealed_round1_root / relative["run_bench"])
        ),
        "evaluation_file_equal_round1": (
            identity["evaluation_file_sha256"]
            == file_sha256(sealed_round1_root / relative["evaluation"])
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "identity": identity,
        "round1_comparisons": comparisons,
        "round1_comparisons_passed": all(comparisons.values()),
    }


def deterministic_kl_fixtures() -> Dict[str, Any]:
    policy = KL_K3_FIXTURE["policy_logp"]
    reference = KL_K3_FIXTURE["reference_logp"]
    observed = []
    for policy_logp, reference_logp in zip(policy, reference):
        delta = reference_logp - policy_logp
        observed.append(math.exp(delta) - delta - 1.0)
    observed_mean = sum(observed) / len(observed)
    sequences = KL_DENOMINATOR_FIXTURE["per_sequence_k3"]
    token_mean = sum(sum(row) for row in sequences) / sum(map(len, sequences))
    checks = {
        "k3_per_token": all(
            math.isclose(actual, expected, rel_tol=0.0, abs_tol=FIXTURE_ABS_TOLERANCE)
            for actual, expected in zip(observed, KL_K3_FIXTURE["expected_per_token"])
        ),
        "k3_mean": math.isclose(
            observed_mean,
            KL_K3_FIXTURE["expected_mean"],
            rel_tol=0.0,
            abs_tol=FIXTURE_ABS_TOLERANCE,
        ),
        "completion_token_denominator": math.isclose(
            token_mean,
            KL_DENOMINATOR_FIXTURE["expected_completion_token_mean"],
            rel_tol=0.0,
            abs_tol=FIXTURE_ABS_TOLERANCE,
        ),
        "rejects_unweighted_sequence_mean": not math.isclose(
            token_mean,
            KL_DENOMINATOR_FIXTURE["incorrect_unweighted_sequence_mean"],
            rel_tol=0.0,
            abs_tol=FIXTURE_ABS_TOLERANCE,
        ),
    }
    return {
        "k3": {
            **KL_K3_FIXTURE,
            "observed_per_token": observed,
            "observed_mean": observed_mean,
        },
        "completion_token_denominator": {
            **KL_DENOMINATOR_FIXTURE,
            "observed_completion_token_mean": token_mean,
        },
        "absolute_tolerance": FIXTURE_ABS_TOLERANCE,
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_contract_document(
    observed: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    if dict(observed) != dict(expected):
        raise RuntimeError(
            "learning-objective identity differs from the sealed smoke contract"
        )
