"""Fail-closed 32×TP1 vLLM rollout pool for Manager H→P recovery.

Each DDP rank owns four persistent servers and submits exactly two requests to
each server per G=8 rollout group.  Historical session training has one group
per optimizer step; bounded-session training may issue several sequential
groups before the same single update.  Adapter activation is a two-phase operation:
all 32 servers load and probe the new content-addressed adapter, the DDP ranks
collectively verify 32/32 acknowledgements, and only then is the previous
adapter unloaded.  There is no Transformers generation fallback or retry.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from cluster_hosts import is_service_host
from episode_rollout import _actions_phantom_tail
from memory_ops import parse_manager_batch
from memory_ops import has_complete_actions_json


POOL_SCHEMA = "manager-hp-vllm-rollout-pool-v1"


def file_sha256(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bounded_body(error: urllib.error.HTTPError) -> str:
    body = error.read(16385)
    suffix = "...[truncated]" if len(body) > 16384 else ""
    return body[:16384].decode("utf-8", errors="replace") + suffix


class HTTPJSON:
    """One-attempt, proxy-free HTTP transport."""

    def __init__(self, timeout: float = 7200.0) -> None:
        self.timeout = float(timeout)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(
        self,
        url: str,
        *,
        method: str = "GET",
        document: Optional[Mapping[str, Any]] = None,
        expect_json: bool = True,
    ) -> Any:
        payload = None
        headers = {}
        if document is not None:
            payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=payload, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"vLLM request failed closed: {method} {url} HTTP {error.code}: "
                f"{_bounded_body(error)}"
            ) from error
        except (OSError, urllib.error.URLError) as error:
            raise RuntimeError(
                f"vLLM request failed closed: {method} {url}: {error}"
            ) from error
        if not expect_json:
            return body.decode("utf-8", errors="replace")
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"vLLM returned non-JSON at {url}") from error


@dataclass(frozen=True)
class RolloutServer:
    index: int
    base_url: str
    host: str
    port: int
    receipt: str


def load_pool_manifest(path: os.PathLike[str] | str) -> List[RolloutServer]:
    manifest_path = pathlib.Path(path)
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise RuntimeError(f"rollout pool manifest is not a regular file: {manifest_path}")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if document.get("schema_version") != POOL_SCHEMA or document.get("status") != "READY":
        raise RuntimeError("rollout pool manifest is not READY")
    exact = {
        "server_count": 32,
        "tensor_parallel_size": 1,
        "requests_per_server_per_step": 2,
        "dynamic_continuous_batching": True,
        "runtime_lora_updates": True,
    }
    for key, value in exact.items():
        if document.get(key) != value:
            raise RuntimeError(f"rollout pool {key} contract mismatch")
    rows = document.get("servers")
    if not isinstance(rows, list) or len(rows) != 32:
        raise RuntimeError("rollout pool must contain exactly 32 servers")
    result: List[RolloutServer] = []
    urls = set()
    for expected_index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("index") != expected_index:
            raise RuntimeError("rollout pool server order/index mismatch")
        url = str(row.get("base_url", "")).rstrip("/")
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme != "http"
            or not is_service_host(str(parsed.hostname or ""))
            or parsed.port is None
            or url in urls
        ):
            raise RuntimeError(f"invalid/duplicate rollout server URL: {url!r}")
        receipt_path = pathlib.Path(str(row.get("receipt", "")))
        if not receipt_path.is_file() or receipt_path.is_symlink():
            raise RuntimeError(f"missing rollout server receipt: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("status") != "READY"
            or receipt.get("base_url") != url
            or receipt.get("tensor_parallel_size") != 1
            or receipt.get("runtime_lora_updates") is not True
        ):
            raise RuntimeError(f"rollout server receipt mismatch: {receipt_path}")
        urls.add(url)
        result.append(
            RolloutServer(
                index=expected_index,
                base_url=url,
                host=str(parsed.hostname),
                port=int(parsed.port),
                receipt=str(receipt_path.resolve()),
            )
        )
    return result


class ManagerVLLMRolloutClient:
    def __init__(
        self,
        *,
        manifest_path: str,
        rank: int,
        tokenizer: Any,
        seed: int,
        receipt_dir: str,
    ) -> None:
        if rank not in range(8):
            raise RuntimeError(f"rollout client rank must be 0..7, got {rank}")
        self.all_servers = load_pool_manifest(manifest_path)
        self.rank = int(rank)
        self.servers = self.all_servers[rank * 4 : (rank + 1) * 4]
        if len(self.servers) != 4:
            raise RuntimeError("each rank must own exactly four rollout servers")
        self.tokenizer = tokenizer
        self.seed = int(seed)
        self.http = HTTPJSON()
        self.receipt_dir = pathlib.Path(receipt_dir)
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        self.active_model: Optional[str] = None
        self.active_adapter_sha256: Optional[str] = None
        self._write_lock = threading.Lock()

    @staticmethod
    def adapter_sha256(adapter_path: os.PathLike[str] | str) -> str:
        path = pathlib.Path(adapter_path) / "adapter_model.safetensors"
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"adapter weights missing: {path}")
        return file_sha256(path)

    def _models(self, server: RolloutServer) -> set[str]:
        payload = self.http.request(f"{server.base_url}/v1/models")
        return {
            str(row.get("id"))
            for row in payload.get("data", [])
            if isinstance(row, dict)
        }

    def _sync_one(
        self,
        server: RolloutServer,
        *,
        model_name: str,
        adapter_path: str,
        adapter_sha256: str,
        optimizer_step: int,
    ) -> Dict[str, Any]:
        self.http.request(
            f"{server.base_url}/v1/load_lora_adapter",
            method="POST",
            document={"lora_name": model_name, "lora_path": adapter_path},
            expect_json=False,
        )
        models = self._models(server)
        if model_name not in models:
            raise RuntimeError(
                f"server {server.index} did not expose loaded adapter {model_name}"
            )
        probe_ids = self.tokenizer(
            "manager policy synchronization probe", add_special_tokens=True
        ).input_ids
        probe = self.http.request(
            f"{server.base_url}/v1/completions",
            method="POST",
            document={
                "model": model_name,
                "prompt": probe_ids,
                "add_special_tokens": False,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "seed": self.seed,
                "return_token_ids": True,
            },
        )
        choices = probe.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"server {server.index} adapter probe failed")
        return {
            "schema_version": "manager-hp-rollout-adapter-ack-v1",
            "status": "ACK",
            "server_index": server.index,
            "base_url": server.base_url,
            "optimizer_step": int(optimizer_step),
            "model_name": model_name,
            "adapter_path": str(pathlib.Path(adapter_path).resolve()),
            "adapter_sha256": adapter_sha256,
            "probe_request_id": probe.get("id"),
            "probe_finish_reason": choices[0].get("finish_reason"),
            "ack_unix_time": time.time(),
        }

    def synchronize_adapter(
        self,
        *,
        adapter_path: str,
        adapter_sha256: str,
        optimizer_step: int,
    ) -> List[Dict[str, Any]]:
        actual = self.adapter_sha256(adapter_path)
        if actual != adapter_sha256:
            raise RuntimeError(f"adapter SHA changed before sync: {actual} != {adapter_sha256}")
        model_name = f"manager-policy-step-{optimizer_step:04d}-{adapter_sha256[:16]}"
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    self._sync_one,
                    server,
                    model_name=model_name,
                    adapter_path=str(pathlib.Path(adapter_path).resolve()),
                    adapter_sha256=adapter_sha256,
                    optimizer_step=optimizer_step,
                )
                for server in self.servers
            ]
            acks = [future.result() for future in futures]
        if {row["server_index"] for row in acks} != {row.index for row in self.servers}:
            raise RuntimeError("rank-local rollout adapter acknowledgements are incomplete")
        self.active_model = model_name
        self.active_adapter_sha256 = adapter_sha256
        return sorted(acks, key=lambda row: row["server_index"])

    def unload_adapter(self, model_name: Optional[str]) -> None:
        if not model_name:
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    self.http.request,
                    f"{server.base_url}/v1/unload_lora_adapter",
                    method="POST",
                    document={"lora_name": model_name},
                    expect_json=False,
                )
                for server in self.servers
            ]
            for future in futures:
                future.result()

    def _seed_for(
        self,
        optimizer_step: int,
        rollout_index: int,
        rollout_group_index: Optional[int] = None,
    ) -> int:
        # The historical backend seeded each DDP rank with seed+rank*100003.
        # Independent vLLM requests additionally need a deterministic substream
        # or identical prompts would collapse the G=8 group to one trajectory.
        return (
            self.seed
            + self.rank * 100003
            + int(optimizer_step) * 1009
            + int(rollout_group_index or 0) * 1000003
            + int(rollout_index)
        )

    def _apply_loop_guard(
        self,
        token_ids: List[int],
        *,
        allowed_images: set,
        dup_stop: int,
        op_cap: int,
        phantom_run: int = 3,
    ) -> Optional[int]:
        # ManagerTrainLoopGuard checks every 16 generated tokens.  Post-hoc
        # scanning is output-equivalent: tokens sampled after the first firing
        # point are discarded and cannot influence the already sampled prefix.
        for length in range(16, len(token_ids) + 1, 16):
            completion = self.tokenizer.decode(
                token_ids[:length], skip_special_tokens=True
            )
            batch = parse_manager_batch(completion)
            duplicates = int(getattr(batch, "duplicates_dropped", 0) or 0)
            if (
                duplicates >= dup_stop
                or len(batch.actions) >= op_cap
                or _actions_phantom_tail(batch.actions, allowed_images, phantom_run)
            ):
                return length
        return None

    def _wrapped_json_limit(self, token_ids: List[int]) -> Optional[int]:
        """Mirror ManagerJsonBatchStop's wrapped-JSON check every 8 tokens."""
        for length in range(8, len(token_ids) + 1, 8):
            completion = self.tokenizer.decode(
                token_ids[:length], skip_special_tokens=True
            )
            if has_complete_actions_json(completion):
                return length
        return None

    def _generate_one(
        self,
        *,
        server: RolloutServer,
        prompt: str,
        allowed_images: set,
        optimizer_step: int,
        rollout_index: int,
        rollout_group_index: Optional[int],
        max_prompt_length: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        loop_guard: bool,
        loop_guard_dup_stop: int,
        loop_guard_op_cap: int,
        request_id_override: Optional[str] = None,
        seed_override: Optional[int] = None,
        stop_after_wrapped_json: bool = False,
    ) -> Dict[str, Any]:
        if not self.active_model:
            raise RuntimeError("rollout requested before adapter synchronization")
        prompt_ids = self.tokenizer(prompt, add_special_tokens=True).input_ids
        if len(prompt_ids) > max_prompt_length:
            raise ValueError(
                f"manager prompt length {len(prompt_ids)} exceeds "
                f"max_prompt_length={max_prompt_length}; refusing truncation"
            )
        group_suffix = (
            "" if rollout_group_index is None
            else f"-group{int(rollout_group_index):04d}"
        )
        request_id = request_id_override or (
            f"manager-step{optimizer_step:04d}-rank{self.rank}-"
            f"rollout{rollout_index}-server{server.index}{group_suffix}"
        )
        if not request_id or len(request_id) > 240 or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
            for character in request_id
        ):
            raise RuntimeError(f"invalid rollout request id: {request_id!r}")
        payload = {
            "model": self.active_model,
            "prompt": prompt_ids,
            "add_special_tokens": False,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": 0,
            "seed": (
                int(seed_override)
                if seed_override is not None
                else self._seed_for(
                    optimizer_step, rollout_index, rollout_group_index
                )
            ),
            "n": 1,
            "ignore_eos": False,
            "skip_special_tokens": True,
            "return_token_ids": True,
            "request_id": request_id,
        }
        response = self.http.request(
            f"{server.base_url}/v1/completions", method="POST", document=payload
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"rollout {request_id} returned !=1 choices")
        choice = choices[0]
        returned_prompt_ids = choice.get("prompt_token_ids")
        if returned_prompt_ids is not None and list(returned_prompt_ids) != prompt_ids:
            raise RuntimeError(f"rollout {request_id} prompt token IDs changed")
        raw_ids = choice.get("token_ids")
        if not isinstance(raw_ids, list) or any(not isinstance(value, int) for value in raw_ids):
            raise RuntimeError(f"rollout {request_id} lacks generated token IDs")
        token_ids = list(raw_ids)
        eos_id = self.tokenizer.eos_token_id
        stop_reason = choice.get("stop_reason")
        if eos_id is not None and stop_reason in (eos_id, str(eos_id)):
            if not token_ids or token_ids[-1] != eos_id:
                token_ids.append(int(eos_id))
        eos_position: Optional[int] = None
        if eos_id is not None and eos_id in token_ids:
            eos_position = token_ids.index(eos_id) + 1
        guard_limit = (
            self._apply_loop_guard(
                token_ids,
                allowed_images=allowed_images,
                dup_stop=loop_guard_dup_stop,
                op_cap=loop_guard_op_cap,
            )
            if loop_guard
            else None
        )
        json_limit = (
            self._wrapped_json_limit(token_ids)
            if stop_after_wrapped_json else None
        )
        non_eos_limits = [
            value for value in (guard_limit, json_limit) if value is not None
        ]
        earliest_non_eos = min(non_eos_limits) if non_eos_limits else None
        emitted_eos = eos_position is not None and (
            earliest_non_eos is None or eos_position <= earliest_non_eos
        )
        if emitted_eos:
            limit = int(eos_position)
            stopped_by_guard = False
        elif earliest_non_eos is not None:
            limit = int(earliest_non_eos)
            stopped_by_guard = (
                guard_limit is not None
                and guard_limit <= int(json_limit or guard_limit)
            )
        else:
            limit = len(token_ids)
            stopped_by_guard = False
        used_ids = token_ids[:limit]
        completion = self.tokenizer.decode(used_ids, skip_special_tokens=True)
        return {
            "completion": completion,
            "num_tokens": len(used_ids),
            # The historical batched Transformers path records these four
            # shape fields on every TurnRecord.  A vLLM request is one row, so
            # its padded prompt width is exactly its prompt length and its
            # generated tensor width is the retained (EOS/guard-trimmed) row.
            "prompt_num_tokens": len(prompt_ids),
            "padded_prompt_num_tokens": len(prompt_ids),
            "batch_generated_num_tokens": len(used_ids),
            "batch_full_sequence_num_tokens": len(prompt_ids) + len(used_ids),
            "emitted_eos": emitted_eos,
            "stopped_by_guard": stopped_by_guard,
            "stopped_after_wrapped_json": bool(
                not emitted_eos
                and json_limit is not None
                and json_limit <= int(guard_limit or json_limit)
            ),
            "prompt": prompt,
            "image_paths": [],
            "rollout_backend": "vllm-0.23-openai-tp1-continuous",
            "rollout_server_index": server.index,
            "rollout_request_id": request_id,
            "rollout_seed": payload["seed"],
            "adapter_sha256": self.active_adapter_sha256,
        }

    def generate_prefix(
        self,
        *,
        prompt: str,
        allowed_images: set,
        optimizer_step: int,
        request_index: int,
        data_name: str,
        start_turn: int,
        max_prompt_length: int,
        max_new_tokens: int,
        loop_guard_dup_stop: int,
        loop_guard_op_cap: int,
    ) -> Dict[str, Any]:
        """Generate one deterministic greedy prefix transition via vLLM.

        Dialogue state remains sequential, while the eight DDP ranks advance
        independent dialogues concurrently. Rank-local requests rotate over
        four TP1 servers and are individually receipt-bound for auditability.
        """
        refresh_step = int(optimizer_step)
        if refresh_step < 0:
            raise RuntimeError("prefix optimizer step must be nonnegative")
        index = int(request_index)
        if index < 0:
            raise RuntimeError("prefix request index must be nonnegative")
        server = self.servers[index % len(self.servers)]
        identity = json.dumps(
            {
                "optimizer_step": refresh_step,
                "rank": self.rank,
                "request_index": index,
                "data_name": str(data_name),
                "start_turn": int(start_turn),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        identity_sha = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        request_id = (
            f"manager-prefix-step{refresh_step:04d}-rank{self.rank}-"
            f"request{index:04d}-"
            f"server{server.index}-{identity_sha[:16]}"
        )
        started = time.time()
        result = self._generate_one(
            server=server,
            prompt=str(prompt),
            allowed_images=set(allowed_images),
            optimizer_step=0,
            rollout_index=index,
            rollout_group_index=None,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            loop_guard=True,
            loop_guard_dup_stop=loop_guard_dup_stop,
            loop_guard_op_cap=loop_guard_op_cap,
            request_id_override=request_id,
            # Greedy decoding is seed-independent, but pin the recorded seed
            # so cache construction is stable across rank assignment changes.
            seed_override=self.seed,
            stop_after_wrapped_json=True,
        )
        receipt = {
            "schema_version": "manager-hp-vllm-prefix-request-v1",
            "status": "COMPLETE",
            "optimizer_step": refresh_step,
            "rank": self.rank,
            "request_index": index,
            "data_name": str(data_name),
            "start_turn": int(start_turn),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "server_index": server.index,
            "request_id": result["rollout_request_id"],
            "seed": result["rollout_seed"],
            "adapter_sha256": self.active_adapter_sha256,
            "num_tokens": result["num_tokens"],
            "emitted_eos": result["emitted_eos"],
            "stopped_by_guard": result["stopped_by_guard"],
            "stopped_after_wrapped_json": result["stopped_after_wrapped_json"],
            "seconds": time.time() - started,
        }
        receipt_path = self.receipt_dir / (
            f"prefix-request.step{refresh_step:04d}.rank{self.rank}."
            f"{index:04d}.{identity_sha[:16]}.json"
        )
        with self._write_lock:
            if receipt_path.exists():
                raise RuntimeError(f"refusing to overwrite prefix receipt: {receipt_path}")
            temporary = receipt_path.with_name(
                f".{receipt_path.name}.tmp.{os.getpid()}"
            )
            temporary.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, receipt_path)
        return result

    def generate(
        self,
        *,
        prompts: Sequence[str],
        allowed_images: Sequence[set],
        optimizer_step: int,
        max_prompt_length: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        loop_guard: bool,
        loop_guard_dup_stop: int,
        loop_guard_op_cap: int,
        rollout_group_index: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if len(prompts) != 8 or len(allowed_images) != 8:
            raise RuntimeError("each rank must submit one exact G=8 rollout group")
        assignments = [self.servers[index // 2] for index in range(8)]
        if {server.index: assignments.count(server) for server in self.servers} != {
            server.index: 2 for server in self.servers
        }:
            raise RuntimeError("rollout assignment is not exactly two requests/server")
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(
                    self._generate_one,
                    server=assignments[index],
                    prompt=str(prompts[index]),
                    allowed_images=set(allowed_images[index]),
                    optimizer_step=optimizer_step,
                    rollout_index=index,
                    rollout_group_index=rollout_group_index,
                    max_prompt_length=max_prompt_length,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    loop_guard=loop_guard,
                    loop_guard_dup_stop=loop_guard_dup_stop,
                    loop_guard_op_cap=loop_guard_op_cap,
                )
                for index in range(8)
            ]
            results = [future.result() for future in futures]
        receipt = {
            "schema_version": "manager-hp-vllm-rollout-group-v1",
            "rank": self.rank,
            "optimizer_step": int(optimizer_step),
            "rollout_group_index": rollout_group_index,
            "trajectory_count": 8,
            "server_request_counts": {
                str(server.index): sum(
                    row["rollout_server_index"] == server.index for row in results
                )
                for server in self.servers
            },
            "adapter_sha256": self.active_adapter_sha256,
            "request_ids": [row["rollout_request_id"] for row in results],
            "seeds": [row["rollout_seed"] for row in results],
            "seconds": time.time() - started,
        }
        group_suffix = (
            "" if rollout_group_index is None
            else f".group{int(rollout_group_index):04d}"
        )
        receipt_path = self.receipt_dir / (
            f"rollout-group.step{optimizer_step:04d}.rank{self.rank}"
            f"{group_suffix}.json"
        )
        if receipt_path.exists():
            raise RuntimeError(f"refusing to overwrite rollout receipt: {receipt_path}")
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return results
