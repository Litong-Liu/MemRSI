#!/usr/bin/env python3
"""Materialize and audit one converted multimodal benchmark image tree.

Converted datasets may use relative symlinks into a downloaded source tree.
On a multi-node Lustre job, a target subtree can be visible to the controller
yet transiently absent on a second compute node.  This command copies the
same bytes into the compact converted tree, keeps the original symlink tree as
a recoverable sibling backup, and verifies every dialogue reference and image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def verify_image(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"expected a materialized image file: {path}")
    with Image.open(path) as image:
        image.verify()


def dialogue_references(data_root: Path, conversation: str) -> list[str]:
    path = data_root / "dialog" / f"{conversation}.json"
    payload = json.loads(path.read_text())
    references: list[str] = []
    for session in payload["multi_session_dialogues"]:
        for turn in session["dialogues"]:
            references.extend(turn.get("input_image") or [])
    if not references:
        raise RuntimeError(f"no image references in {path}")
    prefix = f"../image/{conversation}/"
    if any(not value.startswith(prefix) for value in references):
        raise RuntimeError("unexpected converted image-reference layout")
    return references


def audit_tree(data_root: Path, conversation: str) -> dict[str, object]:
    official = data_root / "image" / conversation
    references = dialogue_references(data_root, conversation)
    files = sorted(official.iterdir())
    if not files or any(path.is_dir() for path in files):
        raise RuntimeError(f"invalid flat image directory: {official}")
    digest = hashlib.sha256()
    for path in files:
        verify_image(path)
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    for reference in references:
        verify_image(data_root / "image" / reference.removeprefix("../image/"))
    return {
        "status": "PASS",
        "conversation": conversation,
        "materialized_image_files": len(files),
        "dialogue_image_references": len(references),
        "unique_dialogue_image_references": len(set(references)),
        "remaining_symlinks": sum(path.is_symlink() for path in files),
        "content_sha256": digest.hexdigest(),
    }


def materialize(data_root: Path, conversation: str) -> Path | None:
    parent = data_root / "image"
    official = parent / conversation
    if not official.is_dir():
        raise FileNotFoundError(official)
    entries = sorted(official.iterdir())
    if not any(path.is_symlink() for path in entries):
        return None
    if any(path.is_dir() for path in entries):
        raise RuntimeError(f"nested image directory is unsupported: {official}")

    temporary = Path(tempfile.mkdtemp(prefix=f".{conversation}.materialized-", dir=parent))
    backup = parent / (
        f"{conversation}.symlinks-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    if backup.exists():
        raise FileExistsError(backup)
    try:
        for source in entries:
            resolved = source.resolve(strict=True)
            if not resolved.is_file():
                raise RuntimeError(f"symlink target is not a file: {source} -> {resolved}")
            shutil.copy2(resolved, temporary / source.name)
        if len(list(temporary.iterdir())) != len(entries):
            raise RuntimeError("materialized file-count mismatch")
        for path in temporary.iterdir():
            verify_image(path)
        os.replace(official, backup)
        try:
            os.replace(temporary, official)
        except Exception:
            os.replace(backup, official)
            raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--conversation", required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if SAFE_NAME.fullmatch(args.conversation) is None:
        raise SystemExit("--conversation contains unsafe characters")
    data_root = args.data_root.resolve(strict=True)
    backup = materialize(data_root, args.conversation)
    report = audit_tree(data_root, args.conversation)
    report["data_root"] = str(data_root)
    report["backup"] = str(backup) if backup is not None else None
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
