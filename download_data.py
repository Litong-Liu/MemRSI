#!/usr/bin/env python3
"""Download the Mem-Gallery benchmark (data/dialog and data/image) into this repository."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
REPO_ID = "Ethan-Bei/Mem-Gallery"
# The dialogues at this revision are byte-identical to the ones used in the paper.
REVISION = "af912daba984e896e253016b7c7e334ef92c2a6f"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=args.revision,
                      local_dir=ROOT, allow_patterns=["data/*"])
    print(f"Mem-Gallery@{args.revision[:12]} downloaded to {ROOT / 'data'}")
