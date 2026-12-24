"""Audit public Stage 3 files and optionally verify authorized private ZIPs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--private-package", type=Path)
    parser.add_argument("--private-results", type=Path)
    args = parser.parse_args()
    p = HERE / "provenance"
    v = read(p / "verification.json")
    for name, digest in v["inference_fingerprint"].items():
        if not name.startswith("run/"):
            assert sha(HERE / "scripts" / name) == digest, name
    plan = read(p / "plan_manifest.json")
    for name, digest in plan["files"].items():
        assert v["inference_fingerprint"]["run/plan/" + name] == digest, name
    expected = {"labcv_m0": 346, "labcv_e5": 346}
    for phase, n in [("full", 346), ("preflight", 8)]:
        assert {r["model"]: r["n"] for r in v["database_counts"][phase] if r["status"] == "ok"} == {m: n for m in expected}
        assert all(r["status"] == "ok" for r in v["database_counts"][phase])
    summary = read(HERE / "results/gpu/summary.json")
    assert summary["recorded"] == 692 and summary["expected_per_model"] == 346
    groups = Counter()
    for r in summary["metrics"]:
        assert r["n"] == r["expected"]
        groups[r["model"]] += r["n"]
    assert dict(groups) == expected
    for row in csv.DictReader((HERE / "results/gpu/gain_summary.csv").open()):
        c = {k: int(row[k+"_count"]) for k in ("baseline_correct","fusion_correct","preserved","recovered","damaged","both_wrong")}
        assert c["preserved"] + c["recovered"] + c["damaged"] + c["both_wrong"] == int(row["n"])
        assert c["preserved"] + c["damaged"] == c["baseline_correct"]
        assert c["preserved"] + c["recovered"] == c["fusion_correct"]
    export = read(p / "export_manifest.json")
    mapping = {"cpu/summary.csv":"cpu/summary.csv","cpu/summary.json":"cpu/summary.json","cpu/paired_summary.csv":"cpu/paired_summary.csv"}
    mapping.update({"report/"+n:"gpu/"+n for n in ("summary.csv","summary.json","gain_summary.csv","crossed_summary.csv")})
    for old, new in mapping.items():
        assert sha(HERE / "results" / new) == export["files"][old], new
    for key, path in [("LabCV_Stage3_Specialist_Fusion_VM.zip", args.private_package), ("LabCV_Stage3_Results_20261224-185519.zip", args.private_results)]:
        if path:
            receipt = v["private_archives"][key]
            assert path.stat().st_size == receipt["bytes"] and sha(path) == receipt["sha256"], key
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None
            print("Verified private archive:", path.name)
    print("Stage 3: public source and aggregate results verified; recorded 692 full jobs + 16 preflight. Private DB/report replay verified during archival, not rerun by this public verifier.")

if __name__ == "__main__":
    main()
