"""Strict loaders for the three fixed README test splits.

The three converted benchmarks share the Mem-Gallery JSON schema.  The loader
below intentionally mirrors ``run_bench.process_conversation`` for raw
observations, while adding fail-fast audits that the legacy runner did not
perform.  ``image_root`` is independent from ``data_root`` and must directly
contain the per-conversation directories (``<image_root>/<data_name>/...``).
"""

from __future__ import annotations

import copy
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ._canonical_memory_manager import memory_manager as mm


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEAD_IMAGE_MANIFEST = Path(__file__).with_name("locomo_dead_images_test.json")


class DatasetAuditError(ValueError):
    """The dataset differs from the declared, reproducible test split."""


@dataclass(frozen=True)
class ExpectedCounts:
    sessions: int
    observations: int
    qas: int
    image_refs: int
    question_image_refs: int = 0
    dead_image_refs: int = 0


@dataclass(frozen=True)
class DatasetSpec:
    """One immutable benchmark split declaration."""

    name: str
    aliases: Tuple[str, ...]
    default_data_root: Path
    test_names: Tuple[str, ...]
    expected: ExpectedCounts
    per_conversation: Mapping[str, ExpectedCounts]
    allow_dead_image_manifest: bool = False
    default_dead_image_manifest: Optional[Path] = None
    retrieval_mode: str = "cosine_top10"
    manifest_driven: bool = False


@dataclass(frozen=True)
class QARecord:
    data_name: str
    qa_index: int
    qa_key: str
    question: str
    answer: str
    category: str
    session_ids: Tuple[str, ...]
    clue: Tuple[str, ...]
    question_image: Optional[Mapping[str, Any]]
    raw: Mapping[str, Any] = field(repr=False)


@dataclass(frozen=True)
class Conversation:
    data_name: str
    character_profile: Mapping[str, Any]
    speaker_a: str
    speaker_b: str
    sessions: Mapping[str, Tuple[Mapping[str, Any], ...]]
    observations: Tuple[Mapping[str, Any], ...]
    qas: Tuple[QARecord, ...]


@dataclass(frozen=True)
class LoadedDataset:
    spec: DatasetSpec
    data_root: Path
    image_root: Path
    conversations: Tuple[Conversation, ...]
    audit: Mapping[str, Any]

    @property
    def qas(self) -> Tuple[QARecord, ...]:
        return tuple(qa for conversation in self.conversations for qa in conversation.qas)


def _counts(
    sessions: int,
    observations: int,
    qas: int,
    image_refs: int,
    question_image_refs: int = 0,
    dead_image_refs: int = 0,
) -> ExpectedCounts:
    return ExpectedCounts(
        sessions=sessions,
        observations=observations,
        qas=qas,
        image_refs=image_refs,
        question_image_refs=question_image_refs,
        dead_image_refs=dead_image_refs,
    )


_MEMGALLERY_NAMES = (
    "Parenting_Commuting_Hobbies_Travel_Gear",
    "Python_Botany_AI_Student_Life",
    "Real_Estate_Home_Decor_DIY_Lifestyle",
    "Technology_Ethics_Future_Society",
)
_LOCOMO_NAMES = (
    "locomo_conv26",
    "locomo_conv30",
    "locomo_conv41",
    "locomo_conv43",
    "locomo_conv48",
    "locomo_conv49",
)
_MEMEYE_NAMES = (
    "memeye_Brand_Memory_Test",
    "memeye_Cartoon_Entertainment_Companion",
    "memeye_Multi-Scene_Visual_Case_Archive_Assistant",
    "memeye_Personal_Health_Dashboard_Assistant",
)

# MemLens' public agent subset contains 195 independent one-question
# conversations.  Keep the registry declaration compact by deriving the
# immutable names/counts from the checked-in conversion report.
_MEMLENS_REPORT = json.loads(
    Path(__file__).with_name("memlens_conversion_report.json").read_text()
)
_MEMLENS_NAMES = tuple(sorted(_MEMLENS_REPORT["dialogues"]))
_MEMLENS_PER_CONVERSATION = MappingProxyType({
    name: _counts(
        values["sessions"], values["rounds"], values["qas"], values["images"]
    )
    for name, values in _MEMLENS_REPORT["dialogues"].items()
})


DATASET_REGISTRY: Mapping[str, DatasetSpec] = MappingProxyType({
    "memgallery": DatasetSpec(
        name="memgallery",
        aliases=("memgallery", "mem-gallery", "mem_gallery"),
        default_data_root=REPO_ROOT / "data",
        test_names=_MEMGALLERY_NAMES,
        expected=_counts(50, 868, 426, 260, 159),
        per_conversation=MappingProxyType({
            "Parenting_Commuting_Hobbies_Travel_Gear": _counts(16, 221, 82, 48, 14),
            "Python_Botany_AI_Student_Life": _counts(12, 252, 205, 117, 110),
            "Real_Estate_Home_Decor_DIY_Lifestyle": _counts(11, 196, 75, 53, 11),
            "Technology_Ethics_Future_Society": _counts(11, 199, 64, 42, 24),
        }),
    ),
    "locomo": DatasetSpec(
        name="locomo",
        aliases=("locomo",),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "locomo",
        test_names=_LOCOMO_NAMES,
        expected=_counts(154, 3321, 1174, 460, 0, 41),
        per_conversation=MappingProxyType({
            "locomo_conv26": _counts(19, 419, 199, 73, 0, 4),
            "locomo_conv30": _counts(19, 369, 105, 28, 0, 2),
            "locomo_conv41": _counts(32, 663, 193, 71, 0, 6),
            "locomo_conv43": _counts(29, 680, 242, 115, 0, 8),
            "locomo_conv48": _counts(30, 681, 239, 97, 0, 11),
            "locomo_conv49": _counts(25, 509, 196, 76, 0, 10),
        }),
        allow_dead_image_manifest=True,
        default_dead_image_manifest=DEFAULT_DEAD_IMAGE_MANIFEST,
    ),
    "memeye": DatasetSpec(
        name="memeye",
        aliases=("memeye", "memeyes", "mem-eye", "mem_eyes"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "memeye",
        test_names=_MEMEYE_NAMES,
        expected=_counts(155, 585, 1030, 236),
        per_conversation=MappingProxyType({
            "memeye_Brand_Memory_Test": _counts(42, 72, 145, 30),
            "memeye_Cartoon_Entertainment_Companion": _counts(86, 299, 380, 87),
            "memeye_Multi-Scene_Visual_Case_Archive_Assistant": _counts(15, 117, 250, 57),
            "memeye_Personal_Health_Dashboard_Assistant": _counts(12, 97, 255, 62),
        }),
        retrieval_mode="rounding_candidate30_top10_image_join",
    ),
    "memlens": DatasetSpec(
        name="memlens",
        aliases=("memlens", "mem-lens", "mem_lens"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "memlens",
        test_names=_MEMLENS_NAMES,
        expected=_counts(2613, 12862, 195, 2494),
        per_conversation=_MEMLENS_PER_CONVERSATION,
    ),
    "longmemeval": DatasetSpec(
        name="longmemeval",
        aliases=("longmemeval", "long-mem-eval", "long_mem_eval"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "longmemeval",
        test_names=(),
        expected=_counts(0, 0, 0, 0),
        per_conversation=MappingProxyType({}),
        manifest_driven=True,
    ),
    "longmemevalv2_web": DatasetSpec(
        name="longmemevalv2_web",
        aliases=("longmemevalv2_web", "longmemeval-v2-web", "lmev2-web"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "longmemevalv2_web",
        test_names=(),
        expected=_counts(0, 0, 0, 0),
        per_conversation=MappingProxyType({}),
        manifest_driven=True,
    ),
    "longmemevalv2_enterprise": DatasetSpec(
        name="longmemevalv2_enterprise",
        aliases=("longmemevalv2_enterprise", "longmemeval-v2-enterprise", "lmev2-enterprise"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "longmemevalv2_enterprise",
        test_names=(),
        expected=_counts(0, 0, 0, 0),
        per_conversation=MappingProxyType({}),
        manifest_driven=True,
    ),
    "personamem": DatasetSpec(
        name="personamem",
        aliases=("personamem", "persona-mem", "persona_mem", "personamem-v1"),
        default_data_root=REPO_ROOT / "benchmark" / "data_ext" / "personamem",
        test_names=(),
        expected=_counts(0, 0, 0, 0),
        per_conversation=MappingProxyType({}),
        manifest_driven=True,
    ),
})


def _normalise_name(name: str, registry: Mapping[str, DatasetSpec]) -> str:
    wanted = str(name).strip().lower()
    for canonical, spec in registry.items():
        if wanted == canonical or wanted in {alias.lower() for alias in spec.aliases}:
            return canonical
    choices = sorted({alias for spec in registry.values() for alias in spec.aliases})
    raise DatasetAuditError(f"unknown dataset {name!r}; choose one of {choices}")


def _dialog_dir(data_root: Path) -> Path:
    candidate = data_root / "dialog"
    if candidate.is_dir():
        return candidate
    if data_root.name == "dialog" and data_root.is_dir():
        return data_root
    raise DatasetAuditError(
        f"data_root must contain dialog/: {data_root} (looked for {candidate})"
    )


def _manifest_spec(spec: DatasetSpec, data_root: Path) -> DatasetSpec:
    """Resolve a large converted split from its pinned count manifest."""

    if not spec.manifest_driven:
        return spec
    path = data_root / "CONVERSION_REPORT.json"
    if not path.is_file():
        raise DatasetAuditError(f"manifest-driven dataset lacks {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetAuditError(f"cannot read {path}: {exc}") from exc
    dialogues = report.get("dialogues") if isinstance(report, dict) else None
    totals = report.get("totals") if isinstance(report, dict) else None
    if not isinstance(dialogues, dict) or not dialogues:
        raise DatasetAuditError(f"{path}: dialogues must be a non-empty object")
    if not isinstance(totals, dict):
        raise DatasetAuditError(f"{path}: totals must be an object")

    per_conversation: Dict[str, ExpectedCounts] = {}
    for data_name, values in dialogues.items():
        if not isinstance(data_name, str) or not data_name or not isinstance(values, dict):
            raise DatasetAuditError(f"{path}: invalid dialogue count entry")
        try:
            per_conversation[data_name] = _counts(
                int(values["sessions"]),
                int(values["rounds"]),
                int(values["qas"]),
                int(values["images"]),
                int(values.get("question_images", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetAuditError(f"{path}: invalid counts for {data_name}: {exc}") from exc
    recomputed = {
        key: sum(getattr(value, attribute) for value in per_conversation.values())
        for key, attribute in (
            ("sessions", "sessions"),
            ("rounds", "observations"),
            ("qas", "qas"),
            ("images", "image_refs"),
            ("question_images", "question_image_refs"),
        )
    }
    for key, value in recomputed.items():
        if totals.get(key, 0) != value:
            raise DatasetAuditError(
                f"{path}: totals[{key!r}]={totals.get(key)!r}, recomputed {value}"
            )
    return DatasetSpec(
        name=spec.name,
        aliases=spec.aliases,
        default_data_root=spec.default_data_root,
        test_names=tuple(sorted(per_conversation)),
        expected=_counts(
            recomputed["sessions"], recomputed["rounds"],
            recomputed["qas"], recomputed["images"],
            recomputed["question_images"],
        ),
        per_conversation=MappingProxyType(per_conversation),
        allow_dead_image_manifest=spec.allow_dead_image_manifest,
        default_dead_image_manifest=spec.default_dead_image_manifest,
        retrieval_mode=spec.retrieval_mode,
        manifest_driven=True,
    )


def _conversation_subset_spec(
    spec: DatasetSpec, conversation_names: Optional[Sequence[str]]
) -> DatasetSpec:
    """Return a strictly audited subset for conversation-parallel workers.

    Final evaluations should omit ``conversation_names`` and audit the entire
    declared split.  The subset option exists so one-GPU construction/ranking
    workers do not repeatedly parse hundreds of unrelated conversations.
    """

    if conversation_names is None:
        return spec
    selected = tuple(dict.fromkeys(str(name) for name in conversation_names))
    if not selected:
        raise DatasetAuditError("conversation_names must not be empty")
    unknown = sorted(set(selected) - set(spec.test_names))
    if unknown:
        raise DatasetAuditError(
            f"{spec.name}: unknown conversation_names {unknown[:10]}"
        )
    per_conversation = MappingProxyType({
        name: spec.per_conversation[name] for name in selected
    })
    return replace(
        spec,
        test_names=selected,
        expected=_counts(
            sum(value.sessions for value in per_conversation.values()),
            sum(value.observations for value in per_conversation.values()),
            sum(value.qas for value in per_conversation.values()),
            sum(value.image_refs for value in per_conversation.values()),
            sum(value.question_image_refs for value in per_conversation.values()),
            sum(value.dead_image_refs for value in per_conversation.values()),
        ),
        per_conversation=per_conversation,
    )


def _as_string_list(value: Any, label: str, location: str) -> List[str]:
    if value in (None, ""):
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise DatasetAuditError(f"{location}: {label} must be a list of strings")
    return list(value)


def _resolve_image_path(raw_path: str, data_root: Path, image_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("../image/"):
        relative = normalized[len("../image/"):]
        return (image_root / relative).resolve()
    if normalized.startswith("image/"):
        return (image_root / normalized[len("image/"):]).resolve()
    # This is the legacy run_bench behavior for non-standard relative paths.
    return (data_root / normalized).resolve()


def _read_dead_manifest(path: Optional[Path]) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    if path is None:
        return {}
    if not path.is_file():
        raise DatasetAuditError(f"dead-image manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetAuditError(f"cannot read dead-image manifest {path}: {exc}") from exc
    rows = payload.get("dead_images") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise DatasetAuditError(f"{path}: dead_images must be a list")
    out: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise DatasetAuditError(f"{path}: dead_images[{index}] must be an object")
        key = (str(row.get("data_name", "")), str(row.get("dialogue_id", "")))
        if not all(key):
            raise DatasetAuditError(f"{path}: dead_images[{index}] lacks data_name/dialogue_id")
        if key in out:
            raise DatasetAuditError(f"{path}: duplicate dead-image key {key}")
        out[key] = row
    return out


def _read_image_availability_manifest(
    path: Optional[Path],
) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    """Read an audited live-URL recovery manifest.

    LoCoMo explicitly does not distribute its source pixels.  The recovery
    manifest records every converted live image reference and whether its
    third-party URL could still be fetched.  A failed row permits a
    caption-only fallback; it never permits a fabricated or blank image.
    """

    if path is None:
        return {}
    if not path.is_file():
        raise DatasetAuditError(f"image-availability manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetAuditError(
            f"cannot read image-availability manifest {path}: {exc}"
        ) from exc
    rows = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise DatasetAuditError(f"{path}: files must be a list")
    declared = payload.get("requested")
    if type(declared) is not int or declared != len(rows):
        raise DatasetAuditError(
            f"{path}: requested must exactly equal the files length"
        )
    out: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise DatasetAuditError(f"{path}: files[{index}] must be an object")
        key = (str(row.get("data_name", "")), str(row.get("round", "")))
        if not all(key):
            raise DatasetAuditError(
                f"{path}: files[{index}] lacks data_name/round"
            )
        if key in out:
            raise DatasetAuditError(f"{path}: duplicate image key {key}")
        if row.get("status") not in {"ok", "failed"}:
            raise DatasetAuditError(
                f"{path}: files[{index}].status must be 'ok' or 'failed'"
            )
        target = row.get("target")
        if not isinstance(target, str) or not target:
            raise DatasetAuditError(f"{path}: files[{index}] lacks target")
        out[key] = row
    return out


def _assert_count(actual: int, expected: int, label: str, location: str) -> None:
    if actual != expected:
        raise DatasetAuditError(
            f"{location}: expected {expected} {label}, found {actual}"
        )


def _process_conversation(
    *,
    data_name: str,
    conversation_data: Sequence[Mapping[str, Any]],
    character_profile: Mapping[str, Any],
    data_root: Path,
    image_root: Path,
    dead_manifest: Mapping[Tuple[str, str], Mapping[str, Any]],
    image_availability: Mapping[Tuple[str, str], Mapping[str, Any]],
    allow_dead_images: bool,
) -> Tuple[
    "OrderedDict[str, Tuple[Mapping[str, Any], ...]]",
    Tuple[Mapping[str, Any], ...],
    int,
    set[Tuple[str, str]],
    set[Tuple[str, str]],
    set[Tuple[str, str]],
]:
    """Mirror run_bench.process_conversation and group records by session."""

    speaker_a = (
        f"user ({character_profile.get('name')})"
        if character_profile.get("name")
        else "user"
    )
    speaker_b = str(character_profile.get("speaker_b_label") or "assistant")
    processed: List[Mapping[str, Any]] = []
    grouped: "OrderedDict[str, Tuple[Mapping[str, Any], ...]]" = OrderedDict()
    seen_sessions: set[str] = set()
    seen_rounds: set[str] = set()
    used_dead: set[Tuple[str, str]] = set()
    used_availability: set[Tuple[str, str]] = set()
    unavailable_images: set[Tuple[str, str]] = set()
    image_refs = 0

    for session_index, session_data in enumerate(conversation_data):
        if not isinstance(session_data, dict):
            raise DatasetAuditError(f"{data_name}: session[{session_index}] must be an object")
        session_id = str(session_data.get("session_id", ""))
        if not session_id:
            raise DatasetAuditError(f"{data_name}: session[{session_index}] has no session_id")
        if session_id in seen_sessions:
            raise DatasetAuditError(f"{data_name}: duplicate session_id {session_id!r}")
        seen_sessions.add(session_id)
        session_date = str(session_data.get("date", ""))
        dialogues = session_data.get("dialogues", [])
        if not isinstance(dialogues, list):
            raise DatasetAuditError(f"{data_name}/{session_id}: dialogues must be a list")
        session_records: List[Mapping[str, Any]] = []

        for local_turn, dialog in enumerate(dialogues):
            if not isinstance(dialog, dict):
                raise DatasetAuditError(
                    f"{data_name}/{session_id}: dialogue[{local_turn}] must be an object"
                )
            user_text = dialog.get("user", "")
            assistant_text = dialog.get("assistant", "")
            if not isinstance(user_text, str) or not isinstance(assistant_text, str):
                raise DatasetAuditError(
                    f"{data_name}/{session_id}: user and assistant must be strings"
                )
            if not user_text and not assistant_text:
                continue

            text_parts = []
            if user_text:
                text_parts.append(f"{speaker_a}: {user_text}")
            if assistant_text:
                text_parts.append(f"{speaker_b}: {assistant_text}")
            combined_text = "\n".join(text_parts)
            dialogue_id = str(dialog.get("round", ""))
            if not dialogue_id:
                raise DatasetAuditError(
                    f"{data_name}/{session_id}: dialogue[{local_turn}] has no round"
                )
            if dialogue_id in seen_rounds:
                raise DatasetAuditError(f"{data_name}: duplicate round {dialogue_id!r}")
            seen_rounds.add(dialogue_id)

            turn_index = local_turn
            if ":" in dialogue_id:
                suffix = dialogue_id.rsplit(":", 1)[-1]
                if suffix.lstrip("-").isdigit():
                    turn_index = int(suffix)
            observation_index = len(processed)

            image_paths = _as_string_list(
                dialog.get("input_image", []), "input_image", f"{data_name}/{dialogue_id}"
            )
            image_ids = _as_string_list(
                dialog.get("image_id", []), "image_id", f"{data_name}/{dialogue_id}"
            )
            captions = _as_string_list(
                dialog.get("image_caption", []), "image_caption", f"{data_name}/{dialogue_id}"
            )
            if len(image_paths) > 1:
                raise DatasetAuditError(
                    f"{data_name}/{dialogue_id}: process_conversation supports one image, "
                    f"found {len(image_paths)}"
                )
            image_refs += len(image_paths)
            dead_key = (data_name, dialogue_id)
            marked_dead = bool(dialog.get("image_missing"))
            if marked_dead:
                if not allow_dead_images or dead_key not in dead_manifest:
                    raise DatasetAuditError(
                        f"{data_name}/{dialogue_id}: unmanifested dead image reference"
                    )
                manifest_url = str(dead_manifest[dead_key].get("image_url", ""))
                source_url = str(dialog.get("image_url", ""))
                if manifest_url and source_url != manifest_url:
                    raise DatasetAuditError(
                        f"{data_name}/{dialogue_id}: dead-image URL differs from manifest"
                    )
                used_dead.add(dead_key)

            legacy_image: Optional[Dict[str, Any]] = None
            if image_paths:
                resolved = _resolve_image_path(image_paths[0], data_root, image_root)
                availability = image_availability.get(dead_key)
                if image_availability and availability is None:
                    raise DatasetAuditError(
                        f"{data_name}/{dialogue_id}: image is absent from the "
                        "image-availability manifest"
                    )
                if availability is not None:
                    used_availability.add(dead_key)
                    declared_target = Path(str(availability["target"]))
                    if not declared_target.is_absolute():
                        # Recovery manifests use repository-relative targets,
                        # but a sealed audit may be executed from another
                        # checkout.  Bind the row to the identity-supplied
                        # image_root and its exact converted suffix instead of
                        # the auditor module's checkout root.
                        expected_relative = resolved.relative_to(image_root)
                        target_parts = declared_target.parts
                        suffix_parts = expected_relative.parts
                        if (
                            len(target_parts) < len(suffix_parts)
                            or target_parts[-len(suffix_parts):] != suffix_parts
                        ):
                            raise DatasetAuditError(
                                f"{data_name}/{dialogue_id}: availability target "
                                "does not end in the converted image-root suffix"
                            )
                        declared_target = (image_root / expected_relative).resolve()
                    else:
                        declared_target = declared_target.resolve()
                    if declared_target != resolved:
                        raise DatasetAuditError(
                            f"{data_name}/{dialogue_id}: availability target differs "
                            f"from converted path ({declared_target} != {resolved})"
                        )
                if not resolved.is_file():
                    if availability is not None and availability.get("status") == "failed":
                        unavailable_images.add(dead_key)
                        caption = captions[0].strip() if captions else ""
                        if caption:
                            combined_text += f"\n[shared an unavailable image: {caption}]"
                    elif not (marked_dead and dead_key in dead_manifest):
                        raise DatasetAuditError(
                            f"{data_name}/{dialogue_id}: image does not exist: {resolved} "
                            f"(source {image_paths[0]!r})"
                        )
                else:
                    if availability is not None and availability.get("status") != "ok":
                        raise DatasetAuditError(
                            f"{data_name}/{dialogue_id}: availability says failed but "
                            "a pixel file is present"
                        )
                    legacy_image = {
                        "path": str(resolved),
                        "caption": captions[0] if captions else "",
                        "img_id": image_ids[0] if image_ids else "",
                    }
            elif marked_dead:
                # Converted LoCoMo dead URLs are intentionally caption-only.
                used_dead.add(dead_key)

            if legacy_image is not None:
                caption = str(legacy_image.get("caption", "") or "")
                description, description_source = mm.infer_image_description(
                    caption, combined_text
                )
                images = [{
                    "img_id": legacy_image.get("img_id", ""),
                    "path": legacy_image.get("path", ""),
                    "caption": caption,
                    "description": description,
                    "description_source": description_source,
                    "source_dialogue_id": dialogue_id,
                    "source_turn_index": turn_index,
                    "source_observation_index": observation_index,
                    "timestamp": session_date,
                    "image_index_in_observation": 0,
                    "role": "primary",
                }]
            else:
                images = []

            metadata = {
                "session_id": session_id,
                "observation_index": observation_index,
                "dialogue_id": dialogue_id,
                "turn_index": turn_index,
                "timestamp": session_date,
                "source": "multi_session_dialogues",
            }
            record = {
                "text": combined_text,
                "metadata": metadata,
                "images": images,
                "image": mm.primary_image_for_legacy({"images": images}),
                "timestamp": session_date,
                "dialogue_id": dialogue_id,
                "turn_index": turn_index,
                "observation_index": observation_index,
            }
            frozen_record = copy.deepcopy(record)
            processed.append(frozen_record)
            session_records.append(frozen_record)

        grouped[session_id] = tuple(session_records)

    return (
        grouped,
        tuple(processed),
        image_refs,
        used_dead,
        used_availability,
        unavailable_images,
    )


def _load_qas(
    *,
    data_name: str,
    raw_qas: Any,
    data_root: Path,
    image_root: Path,
    seen_qa_keys: set[str],
) -> Tuple[Tuple[QARecord, ...], int]:
    if not isinstance(raw_qas, list):
        raise DatasetAuditError(f"{data_name}: human-annotated QAs must be a list")
    records: List[QARecord] = []
    question_image_refs = 0
    for qa_index, qa in enumerate(raw_qas):
        if not isinstance(qa, dict):
            raise DatasetAuditError(f"{data_name}: QA[{qa_index}] must be an object")
        question = qa.get("question", "")
        answer = qa.get("answer", "")
        if not isinstance(question, str) or not question.strip():
            raise DatasetAuditError(f"{data_name}: QA[{qa_index}] has no question")
        if not isinstance(answer, str):
            raise DatasetAuditError(f"{data_name}: QA[{qa_index}].answer must be a string")

        explicit_key = qa.get("qa_id", qa.get("id"))
        qa_key = str(explicit_key) if explicit_key not in (None, "") else f"{data_name}::qa_{qa_index:04d}"
        if qa_key in seen_qa_keys:
            raise DatasetAuditError(f"duplicate QA key {qa_key!r}")
        seen_qa_keys.add(qa_key)

        session_ids_value = qa.get("session_id", [])
        if isinstance(session_ids_value, str):
            session_ids = (session_ids_value,)
        else:
            session_ids = tuple(
                _as_string_list(session_ids_value, "session_id", f"{data_name}/QA[{qa_index}]")
            )
        clue = tuple(_as_string_list(qa.get("clue", []), "clue", f"{data_name}/QA[{qa_index}]"))

        question_image = None
        raw_question_image = qa.get("question_image")
        if raw_question_image:
            if not isinstance(raw_question_image, str):
                raise DatasetAuditError(
                    f"{data_name}: QA[{qa_index}].question_image must be a string"
                )
            resolved = _resolve_image_path(raw_question_image, data_root, image_root)
            if not resolved.is_file():
                raise DatasetAuditError(
                    f"{data_name}: QA[{qa_index}] image does not exist: {resolved}"
                )
            question_image_refs += 1
            question_image = {
                "path": str(resolved),
                "caption": str(qa.get("image_caption", "") or ""),
            }

        records.append(QARecord(
            data_name=data_name,
            qa_index=qa_index,
            qa_key=qa_key,
            question=question,
            answer=answer,
            category=str(qa.get("point", "")),
            session_ids=session_ids,
            clue=clue,
            question_image=question_image,
            raw=copy.deepcopy(qa),
        ))
    return tuple(records), question_image_refs


def _compare_counts(actual: ExpectedCounts, expected: ExpectedCounts, location: str) -> None:
    for label in (
        "sessions", "observations", "qas", "image_refs",
        "question_image_refs", "dead_image_refs",
    ):
        _assert_count(getattr(actual, label), getattr(expected, label), label, location)


def _audit_qa_manifest(
    path: Path,
    *,
    conversations: Sequence[Conversation],
    test_names: Sequence[str],
) -> Mapping[str, Any]:
    """Cross-check converted ``all_qa.jsonl`` when the data tree has one."""

    expected = {
        (qa.data_name, qa.qa_index): qa
        for conversation in conversations
        for qa in conversation.qas
    }
    selected_names = set(test_names)
    observed: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    observed_ids: set[str] = set()
    total_rows = 0
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:  # pragma: no cover - existence checked by caller
        raise DatasetAuditError(f"cannot read QA manifest {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise DatasetAuditError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise DatasetAuditError(f"{path}:{line_number}: row must be an object")
            data_name = str(row.get("data_name", ""))
            qa_index = row.get("qa_index")
            if not data_name or not isinstance(qa_index, int) or isinstance(qa_index, bool):
                raise DatasetAuditError(
                    f"{path}:{line_number}: data_name and integer qa_index are required"
                )
            qa_id = row.get("qa_id", row.get("id"))
            if qa_id not in (None, ""):
                qa_id = str(qa_id)
                if qa_id in observed_ids:
                    raise DatasetAuditError(
                        f"{path}:{line_number}: duplicate QA id {qa_id!r}"
                    )
                observed_ids.add(qa_id)
            if data_name not in selected_names:
                continue
            key = (data_name, qa_index)
            if key in observed:
                raise DatasetAuditError(f"{path}:{line_number}: duplicate QA key {key}")
            observed[key] = row

    missing = sorted(set(expected) - set(observed))
    extra = sorted(set(observed) - set(expected))
    if missing or extra:
        raise DatasetAuditError(
            f"{path}: QA manifest/test-dialogue key mismatch; "
            f"missing={missing[:1]}, extra={extra[:1]}"
        )
    for key, qa in expected.items():
        row = observed[key]
        comparisons = {
            "question": qa.question,
            "answer": qa.answer,
            "category": qa.category,
        }
        for field_name, value in comparisons.items():
            manifest_value = row.get(field_name)
            if str(manifest_value if manifest_value is not None else "") != value:
                raise DatasetAuditError(
                    f"{path}: {key} field {field_name!r} differs from dialogue JSON"
                )
    return {
        "path": str(path),
        "total_rows": total_rows,
        "selected_rows": len(observed),
        "keys_unique": True,
        "ids_unique": True,
    }


def load_dataset(
    name: str,
    *,
    data_root: Optional[os.PathLike[str] | str] = None,
    image_root: Optional[os.PathLike[str] | str] = None,
    dead_image_manifest: Optional[os.PathLike[str] | str] = None,
    image_availability_manifest: Optional[os.PathLike[str] | str] = None,
    conversation_names: Optional[Sequence[str]] = None,
    registry: Mapping[str, DatasetSpec] = DATASET_REGISTRY,
) -> LoadedDataset:
    """Load and completely audit one fixed benchmark test split.

    ``data_root`` contains ``dialog/``.  ``image_root`` directly contains the
    ``<data_name>/`` image directories and can live on a different filesystem.
    Missing live files always fail unless LoCoMo's explicit URL-recovery
    manifest marks that exact converted image as failed.  Such rows remain
    caption-only.  No placeholder pixels are synthesized.
    """

    canonical = _normalise_name(name, registry)
    spec = registry[canonical]
    resolved_data_root = Path(data_root or spec.default_data_root).expanduser().resolve()
    spec = _manifest_spec(spec, resolved_data_root)
    spec = _conversation_subset_spec(spec, conversation_names)
    resolved_image_root = Path(
        image_root if image_root is not None else resolved_data_root / "image"
    ).expanduser().resolve()
    dialogs = _dialog_dir(resolved_data_root)
    if not resolved_image_root.is_dir():
        raise DatasetAuditError(f"image_root does not exist: {resolved_image_root}")

    if dead_image_manifest is not None and not spec.allow_dead_image_manifest:
        raise DatasetAuditError(f"{spec.name} does not permit dead-image exceptions")
    manifest_path = (
        Path(dead_image_manifest).expanduser().resolve()
        if dead_image_manifest is not None
        else spec.default_dead_image_manifest
    )
    dead_manifest = _read_dead_manifest(manifest_path) if spec.allow_dead_image_manifest else {}
    selected_dead_manifest = {
        key: value for key, value in dead_manifest.items() if key[0] in spec.test_names
    }
    if image_availability_manifest is not None and not spec.allow_dead_image_manifest:
        raise DatasetAuditError(
            f"{spec.name} does not permit an image-availability manifest"
        )
    availability_path = (
        Path(image_availability_manifest).expanduser().resolve()
        if image_availability_manifest is not None
        else None
    )
    image_availability = _read_image_availability_manifest(availability_path)
    selected_availability = {
        key: value
        for key, value in image_availability.items()
        if key[0] in spec.test_names
    }

    conversations: List[Conversation] = []
    seen_qa_keys: set[str] = set()
    all_used_dead: set[Tuple[str, str]] = set()
    all_used_availability: set[Tuple[str, str]] = set()
    all_unavailable_images: set[Tuple[str, str]] = set()
    totals = ExpectedCounts(0, 0, 0, 0, 0, 0)
    per_conversation_audit: Dict[str, Any] = {}

    for data_name in spec.test_names:
        path = dialogs / f"{data_name}.json"
        if not path.is_file():
            raise DatasetAuditError(f"missing declared test conversation: {path}")
        try:
            dataset = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetAuditError(f"cannot read {path}: {exc}") from exc
        if not isinstance(dataset, dict):
            raise DatasetAuditError(f"{path}: top level must be an object")
        profile = dataset.get("character_profile", {})
        if not isinstance(profile, dict):
            raise DatasetAuditError(f"{path}: character_profile must be an object")
        raw_sessions = dataset.get("multi_session_dialogues")
        if not isinstance(raw_sessions, list):
            raise DatasetAuditError(f"{path}: multi_session_dialogues must be a list")

        (
            sessions,
            observations,
            image_refs,
            used_dead,
            used_availability,
            unavailable_images,
        ) = _process_conversation(
            data_name=data_name,
            conversation_data=raw_sessions,
            character_profile=profile,
            data_root=resolved_data_root,
            image_root=resolved_image_root,
            dead_manifest=selected_dead_manifest,
            image_availability=selected_availability,
            allow_dead_images=spec.allow_dead_image_manifest,
        )
        qas, question_image_refs = _load_qas(
            data_name=data_name,
            raw_qas=dataset.get("human-annotated QAs"),
            data_root=resolved_data_root,
            image_root=resolved_image_root,
            seen_qa_keys=seen_qa_keys,
        )
        actual = ExpectedCounts(
            sessions=len(sessions),
            observations=len(observations),
            qas=len(qas),
            image_refs=image_refs,
            question_image_refs=question_image_refs,
            dead_image_refs=len(used_dead),
        )
        expected = spec.per_conversation.get(data_name)
        if expected is None:
            raise DatasetAuditError(f"{spec.name}: no expected counts for {data_name}")
        _compare_counts(actual, expected, data_name)
        all_used_dead.update(used_dead)
        all_used_availability.update(used_availability)
        all_unavailable_images.update(unavailable_images)

        speaker_a = f"user ({profile.get('name')})" if profile.get("name") else "user"
        speaker_b = str(profile.get("speaker_b_label") or "assistant")
        conversations.append(Conversation(
            data_name=data_name,
            character_profile=copy.deepcopy(profile),
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            sessions=MappingProxyType(OrderedDict(sessions)),
            observations=observations,
            qas=qas,
        ))
        per_conversation_audit[data_name] = actual.__dict__.copy()
        totals = ExpectedCounts(
            sessions=totals.sessions + actual.sessions,
            observations=totals.observations + actual.observations,
            qas=totals.qas + actual.qas,
            image_refs=totals.image_refs + actual.image_refs,
            question_image_refs=totals.question_image_refs + actual.question_image_refs,
            dead_image_refs=totals.dead_image_refs + actual.dead_image_refs,
        )

    _compare_counts(totals, spec.expected, spec.name)
    unused_dead = sorted(set(selected_dead_manifest) - all_used_dead)
    if unused_dead:
        raise DatasetAuditError(
            f"{spec.name}: dead-image manifest contains {len(unused_dead)} unused test entries; "
            f"first={unused_dead[0]}"
        )
    unused_availability = sorted(
        set(selected_availability) - all_used_availability
    )
    if unused_availability:
        raise DatasetAuditError(
            f"{spec.name}: image-availability manifest contains "
            f"{len(unused_availability)} unused test entries; "
            f"first={unused_availability[0]}"
        )

    manifest_root = resolved_data_root if resolved_data_root.name != "dialog" else dialogs.parent
    qa_manifest_path = manifest_root / "all_qa.jsonl"
    qa_manifest_audit = (
        _audit_qa_manifest(
            qa_manifest_path,
            conversations=conversations,
            test_names=spec.test_names,
        )
        if qa_manifest_path.is_file()
        else None
    )

    audit = {
        "dataset": spec.name,
        "test_names": list(spec.test_names),
        "data_root": str(resolved_data_root),
        "image_root": str(resolved_image_root),
        "retrieval_mode": spec.retrieval_mode,
        "counts": totals.__dict__.copy(),
        "per_conversation": per_conversation_audit,
        "qa_keys_unique": True,
        "qa_manifest": qa_manifest_audit,
        "dead_image_manifest": str(manifest_path) if manifest_path else None,
        "dead_image_manifest_entries_used": len(all_used_dead),
        "image_availability_manifest": (
            str(availability_path) if availability_path else None
        ),
        "image_availability_manifest_entries_used": len(all_used_availability),
        "unavailable_live_image_refs": len(all_unavailable_images),
    }
    return LoadedDataset(
        spec=spec,
        data_root=resolved_data_root,
        image_root=resolved_image_root,
        conversations=tuple(conversations),
        audit=MappingProxyType(audit),
    )
