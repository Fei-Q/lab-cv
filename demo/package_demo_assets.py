#!/usr/bin/env python3
"""Owner-only: complete an authorized v5 replay ZIP with the two missing previews.

No downloads, model execution, or publishing. All prediction/reference bytes remain unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from labcv_demo.media import make_preview, source_path

CASES = {"P4_VALID_0003_01", "P4_VALID_0007_03",
         "P4_VALID_0024_01", "P4_VALID_0010_02"}

def package(archive, media_root, output):
    archive, media_root, output = (Path(p).expanduser().resolve()
                                   for p in (archive, media_root, output))
    if output == archive or output.exists():
        raise FileExistsError("Choose a new output ZIP; preserve the original archive.")
    if not output.parent.is_dir():
        raise FileNotFoundError("Create the output directory first.")
    with zipfile.ZipFile(archive) as src:
        names = src.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        data = {n: src.read(n) for n in names if not n.endswith("/")}
    manifest = json.loads(data.pop("integrity.json"))
    if set(data) != set(manifest) or any(
        hashlib.sha256(data[n]).hexdigest() != h for n, h in manifest.items()
    ):
        raise ValueError("Original ZIP integrity mismatch")
    inventory = json.loads(data["asset_manifest.json"])
    if {c["case_id"] for c in inventory["cases"]} != CASES:
        raise ValueError("Expected original four-example v5 archive")
    missing = []
    for c in inventory["cases"]:
        prefix = "examples/" + c["case_id"] + "/"
        if prefix + "clip_preview.mp4" not in data:
            m = json.loads(data[prefix + "metadata.json"])
            path = source_path(media_root, m["recording"])
            if path is None:
                missing.append(m["recording"] + ".mp4")
    if missing:
        raise FileNotFoundError("Missing authorized source recordings: " + ", ".join(missing))
    with tempfile.TemporaryDirectory(prefix="labcv-preview-") as d:
        for c in inventory["cases"]:
            prefix = "examples/" + c["case_id"] + "/"
            key = prefix + "clip_preview.mp4"
            if key in data:
                continue
            m = json.loads(data[prefix + "metadata.json"])
            clip = Path(d) / (c["case_id"] + ".mp4")
            make_preview(source_path(media_root, m["recording"]), clip, m)
            data[key] = clip.read_bytes()
            m["preview_in_bundle"] = True
            c["preview_in_bundle"] = True
            data[prefix + "metadata.json"] = (json.dumps(m, indent=2) + "\n").encode()
        inventory["status"] = "Four authorized video previews; original archived predictions and evaluation records preserved."
        data["asset_manifest.json"] = (json.dumps(inventory, indent=2) + "\n").encode()
        data["integrity.json"] = (json.dumps({n: hashlib.sha256(b).hexdigest()
                                              for n, b in sorted(data.items())}, indent=2) + "\n").encode()
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for n, b in sorted(data.items()):
                z.writestr(n, b)
    print("Four-example replay ZIP:", output)
    print("SHA-256:", hashlib.sha256(output.read_bytes()).hexdigest())
    print("Share only with recipients authorized under the dataset terms.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--media-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    package(a.archive, a.media_root, a.output)
