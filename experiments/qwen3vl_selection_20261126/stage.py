#!/usr/bin/env python3
"""Package inference-only inputs, with NO ground-truth labels or source videos."""
import argparse
import json
import tarfile
from pathlib import Path
from check import validate
from common import read_jsonl


def stage(package, archive):
    root, archive = Path(package), Path(archive)
    audit = validate(root)
    manifest = read_jsonl(root / "eval_manifest.jsonl")
    paths = {"eval_manifest.jsonl", "vocabulary.json", "selection_policy.json"}
    paths.update(frame["file"] for example in manifest for frame in example["frames"])
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tf:
        for relative in sorted(paths):
            file = (root / relative).resolve()
            if not file.is_relative_to(root.resolve()) or not file.is_file():
                raise ValueError(f"Bad inference input path {relative}")
            tf.add(file, arcname=relative)
    print(json.dumps({"archive": str(archive), "files": len(paths),
                      "cases": audit["examples"], "size_bytes": archive.stat().st_size,
                      "contains_labels": False}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    ap.add_argument("--archive", required=True)
    a = ap.parse_args()
    stage(a.package, a.archive)