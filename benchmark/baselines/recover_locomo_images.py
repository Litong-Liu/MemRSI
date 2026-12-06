#!/usr/bin/env python3
"""Recover LoCoMo images into the paths fixed by the converted benchmark.

The converted dialogue JSON is authoritative for *which* rounds had a real
image in the reference conversion and for the destination filename.  The
official LoCoMo JSON is used only to recover the corresponding source URL.
This avoids shifting Dk_IMG_NNN names when today's set of live URLs differs
from the original crawl.

No proxy circumvention is implemented here.  Run this on an approved direct
network compute node with inherited proxy variables unset.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TEST_DIALOGUES = {
    "locomo_conv26",
    "locomo_conv30",
    "locomo_conv41",
    "locomo_conv43",
    "locomo_conv48",
    "locomo_conv49",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        temp = Path(handle.name)
    os.replace(temp, path)


def _decoded_image(data: bytes) -> tuple[str, tuple[int, int]]:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return str(image.format or "unknown"), (int(image.width), int(image.height))


def _normalise_like_converter(data: bytes, max_side: int) -> tuple[bytes, str, tuple[int, int]]:
    image_format, size = _decoded_image(data)
    if max_side <= 0 or max(size) <= max_side:
        return data, image_format, size
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        scale = float(max_side) / max(image.width, image.height)
        resized = image.convert("RGB").resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
        output = io.BytesIO()
        resized.save(output, format="JPEG", quality=90)
        return output.getvalue(), "JPEG", (resized.width, resized.height)


def _response_bytes(response: requests.Response) -> bytes:
    response.raise_for_status()
    data = response.content
    if not data:
        raise ValueError("empty response")
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" in content_type or data.lstrip().lower().startswith(b"<!doctype html"):
        raise ValueError(f"HTML response ({content_type or 'unknown content-type'})")
    _decoded_image(data)
    return data


def _get(url: str, timeout: float, referer: str | None = None) -> bytes:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    return _response_bytes(response)


def _data_uri(url: str) -> bytes:
    match = re.fullmatch(r"data:image/[^;,]+(?:;[^,]+)*;base64,(.+)", url, flags=re.I | re.S)
    if not match:
        raise ValueError("unsupported data URI")
    data = base64.b64decode(match.group(1), validate=False)
    _decoded_image(data)
    return data


def _og_image(page_url: str, timeout: float) -> tuple[bytes, str]:
    response = requests.get(
        page_url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"},
        timeout=timeout,
        allow_redirects=True,
    )
    response.raise_for_status()
    text = response.text[:2_000_000]
    patterns = (
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            resolved = urljoin(response.url, match.group(1).replace("&amp;", "&"))
            return _get(resolved, timeout, referer=response.url), resolved
    raise ValueError("page has no og:image")


def _wayback(url: str, timeout: float) -> tuple[bytes, str]:
    response = requests.get(
        "https://web.archive.org/cdx/search/cdx",
        params=[
            ("url", url),
            ("output", "json"),
            ("fl", "timestamp,original,statuscode,mimetype"),
            ("filter", "statuscode:200"),
            ("filter", "mimetype:image/.*"),
            ("collapse", "digest"),
            ("limit", "5"),
        ],
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("no Wayback snapshot")
    header = rows[0]
    timestamp_index = header.index("timestamp")
    original_index = header.index("original")
    last_error: Exception | None = None
    for row in reversed(rows[1:]):
        archive_url = (
            f"https://web.archive.org/web/{row[timestamp_index]}id_/"
            f"{row[original_index]}"
        )
        try:
            return _get(archive_url, timeout), archive_url
        except Exception as exc:  # try the next archived capture
            last_error = exc
    raise ValueError(f"Wayback snapshots unusable: {last_error}")


def _fetch(url: str, timeout: float, retries: int, use_wayback: bool) -> tuple[bytes, str, str]:
    if url.startswith("data:image/"):
        return _data_uri(url), "data_uri", url[:64]

    parsed = urlparse(url)
    referer = f"{parsed.scheme}://{parsed.netloc}/" if parsed.scheme and parsed.netloc else None
    attempts: list[tuple[str, Any]] = [("direct", lambda: (_get(url, timeout), url))]
    if referer:
        attempts.append(("referer", lambda: (_get(url, timeout, referer=referer), url)))
    # Many historical *.files.wordpress.com links now redirect to custom
    # domains that reject automated requests.  WordPress's own Jetpack image
    # CDN still serves the original immutable upload bytes.
    if (
        parsed.netloc.endswith(".files.wordpress.com")
        or "/wp-content/uploads/" in parsed.path
    ):
        wordpress_url = f"https://i0.wp.com/{parsed.netloc}{parsed.path}?ssl=1"
        attempts.append(
            ("wordpress_cdn", lambda: (_get(wordpress_url, timeout), wordpress_url))
        )
    if url.startswith("http://"):
        https_url = "https://" + url[len("http://") :]
        attempts.append(("https_upgrade", lambda: (_get(https_url, timeout, referer=referer), https_url)))
    attempts.append(("og_image", lambda: _og_image(url, timeout)))
    if use_wayback:
        attempts.append(("wayback", lambda: _wayback(url, timeout)))

    errors: list[str] = []
    for strategy, operation in attempts:
        for attempt in range(max(1, retries)):
            try:
                data, resolved_url = operation()
                return data, strategy, resolved_url
            except Exception as exc:
                errors.append(f"{strategy}[{attempt + 1}]: {type(exc).__name__}: {exc}")
                if attempt + 1 < retries:
                    time.sleep(min(2.0 ** attempt, 4.0))
    raise RuntimeError(" | ".join(errors)[-4000:])


def _source_urls(source_json: Path) -> dict[tuple[str, str], list[str]]:
    data = json.loads(source_json.read_text(encoding="utf-8"))
    result: dict[tuple[str, str], list[str]] = {}
    for sample in data:
        sample_id = str(sample["sample_id"])
        conversation = sample["conversation"]
        for key, turns in conversation.items():
            if not re.fullmatch(r"session_\d+", key):
                continue
            for turn in turns:
                urls = turn.get("img_url") or []
                if isinstance(urls, str):
                    urls = [urls]
                if urls:
                    result[(sample_id, str(turn["dia_id"]))] = [str(item) for item in urls]
    return result


def _targets(
    converted_root: Path,
    output_image_root: Path,
    source_map: dict[tuple[str, str], list[str]],
    dialogues: set[str] | None,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for path in sorted((converted_root / "dialog").glob("*.json")):
        data_name = path.stem
        if dialogues is not None and data_name not in dialogues:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        sample_id = str(payload.get("character_profile", {}).get("source_sample_id", ""))
        if not sample_id:
            raise ValueError(f"{path}: missing character_profile.source_sample_id")
        for session in payload.get("multi_session_dialogues", []):
            for turn in session.get("dialogues", []):
                paths = turn.get("input_image") or []
                if not paths:
                    continue
                if len(paths) != 1:
                    raise ValueError(f"{data_name}/{turn.get('round')}: expected one image")
                relative = str(paths[0])
                if not relative.startswith("../image/"):
                    raise ValueError(f"unsafe/unexpected converted image path: {relative}")
                relative_path = Path(relative[len("../image/") :])
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise ValueError(f"unsafe converted image path: {relative}")
                key = (sample_id, str(turn.get("round", "")))
                urls = source_map.get(key)
                if not urls:
                    raise ValueError(f"no source URL for {key}")
                jobs.append(
                    {
                        "data_name": data_name,
                        "sample_id": sample_id,
                        "round": key[1],
                        "url": urls[0],
                        "target": output_image_root / relative_path,
                    }
                )
    destinations = [str(job["target"]) for job in jobs]
    if len(destinations) != len(set(destinations)):
        raise ValueError("duplicate destination path in converted dialogues")
    return jobs


def _recover_one(job: dict[str, Any], timeout: float, retries: int, use_wayback: bool, max_side: int) -> dict[str, Any]:
    target: Path = job["target"]
    base = {key: value for key, value in job.items() if key != "target" and key != "url"}
    base["target"] = str(target)
    base["source_url"] = job["url"]
    if target.is_file():
        try:
            data = target.read_bytes()
            image_format, size = _decoded_image(data)
            return {**base, "status": "ok", "strategy": "existing", "resolved_url": None,
                    "bytes": len(data), "sha256": _sha256(data), "format": image_format,
                    "width": size[0], "height": size[1]}
        except Exception:
            pass
    try:
        data, strategy, resolved_url = _fetch(job["url"], timeout, retries, use_wayback)
        data, image_format, size = _normalise_like_converter(data, max_side)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as handle:
            handle.write(data)
            temp = Path(handle.name)
        os.replace(temp, target)
        return {**base, "status": "ok", "strategy": strategy, "resolved_url": resolved_url,
                "bytes": len(data), "sha256": _sha256(data), "format": image_format,
                "width": size[0], "height": size[1]}
    except Exception as exc:
        return {**base, "status": "failed", "strategy": None, "resolved_url": None,
                "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--output-image-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--dialogues", nargs="*", default=None)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--no-wayback", action="store_true")
    args = parser.parse_args()

    selected = set(args.dialogues) if args.dialogues else (TEST_DIALOGUES if args.test_only else None)
    source_map = _source_urls(args.source_json)
    jobs = _targets(args.converted_root, args.output_image_root, source_map, selected)
    print(f"LoCoMo image targets: {len(jobs)}", flush=True)

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_to_job = {
            executor.submit(
                _recover_one,
                job,
                args.timeout,
                args.retries,
                not args.no_wayback,
                args.max_side,
            ): job
            for job in jobs
        }
        for index, future in enumerate(concurrent.futures.as_completed(future_to_job), 1):
            result = future.result()
            results.append(result)
            if result["status"] != "ok" or index % 25 == 0 or index == len(jobs):
                ok = sum(row["status"] == "ok" for row in results)
                print(f"[{index}/{len(jobs)}] ok={ok} failed={index - ok} "
                      f"latest={result['data_name']}/{result['round']} {result['status']}", flush=True)

    results.sort(key=lambda row: (row["data_name"], row["round"], row["target"]))
    strategy_counts = Counter(
        row.get("strategy") or "failed" for row in results
    )
    payload = {
        "schema_version": 1,
        "source_json": str(args.source_json.resolve()),
        "source_commit": args.source_commit or None,
        "converted_root": str(args.converted_root.resolve()),
        "output_image_root": str(args.output_image_root.resolve()),
        "dialogues": sorted(selected) if selected is not None else "all",
        "requested": len(results),
        "recovered": sum(row["status"] == "ok" for row in results),
        "failed": sum(row["status"] != "ok" for row in results),
        "strategy_counts": dict(sorted(strategy_counts.items())),
        "files": results,
    }
    _atomic_json(args.manifest, payload)
    print(json.dumps({key: payload[key] for key in ("requested", "recovered", "failed", "strategy_counts")}, indent=2))
    return 0 if payload["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
