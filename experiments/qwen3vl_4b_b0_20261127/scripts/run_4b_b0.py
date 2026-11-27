#!/usr/bin/env python3
"""Explicit, opt-in Qwen3-VL-4B-Instruct B0 plan / 1-case smoke / 10-case run.

Reuses unchanged, frozen 8B B0 prompt and video inference implementation.
No private reference annotations are read or staged on the GPU machine.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "qwen3vl_pilot_v2_20261126"
sys.path.insert(0, str(BASE / "scripts"))
from pilot_common import build_prompt, text_sha256  # noqa: E402

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT_SHA = "5709d117012d76ece38c14e1743ca333b2a023bb6f6e284099a71f18a36fc9e1"
PROMPT_FILE = "B0_description_first.txt"
SELECTION = ROOT.parent / "qwen3vl_4b_a0_20261127" / "config" / "selected_cases_v1.json"
SOURCE_MANIFEST = BASE / "manifests" / "selected_45_label_free.jsonl"
CONTRACT = BASE / "prompt_versions" / "test_v2"
INFER = BASE / "scripts" / "infer_ab_v2.py"
EVALUATE = ROOT / "scripts" / "evaluate_4b_b0.py"


def read_selection():
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    ids = selection["case_ids"]
    known = {json.loads(line)["case_id"] for line in SOURCE_MANIFEST.read_text().splitlines() if line.strip()}
    if len(ids) != 10 or len(set(ids)) != 10 or set(ids) - known:
        raise ValueError("Selection must contain exactly ten unique original 45-case validation IDs")
    return ids


def unchanged_snapshot(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    if destination.exists() and destination.read_bytes() != data:
        raise RuntimeError(f"Refusing to overwrite changed snapshot: {destination}")
    if not destination.exists():
        destination.write_bytes(data)


def run_with_log(cmd, logfile):
    with logfile.open("a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            assert p.stdout is not None
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
                f.flush()
        except KeyboardInterrupt:
            p.terminate()
            raise
        rc = p.wait()
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--action", choices=("plan", "smoke", "run"), default="plan",
                    help="plan is CPU-only and never downloads model weights")
    ap.add_argument("--package", type=Path, default=Path("/workspace/pilot_v2/frames"),
                    help="Existing staged label-free 45-case frame package")
    ap.add_argument("--output-root", type=Path, default=Path("/workspace/pilot_v2/qwen3vl_4b_b0_20261127"))
    ap.add_argument("--revision", default="main", help="HF revision; resolved to a 40-character commit before model load")
    ap.add_argument("--max-new-tokens", type=int, default=4096,
                    help="4096 matches 8B B0; changing it creates a different configuration")
    ap.add_argument("--quantization", choices=("nf4_4bit", "bf16"), default="nf4_4bit")
    args = ap.parse_args(argv)
    if args.max_new_tokens < 256:
        ap.error("max-new-tokens must be >= 256")

    ids = read_selection()
    selected = ids[:1] if args.action == "smoke" else ids
    if text_sha256(build_prompt(CONTRACT, "B0")) != PROMPT_SHA:
        raise RuntimeError("Frozen B0 prompt changed. Refusing to run.")
    if not (args.package / "eval_manifest.jsonl").is_file():
        raise FileNotFoundError(f"Staged label-free frames not found: {args.package}")

    source_rows = {
        x["case_id"]: x
        for x in (json.loads(line) for line in SOURCE_MANIFEST.read_text().splitlines() if line.strip())
    }
    staged = {
        x["case_id"]: x
        for x in (json.loads(line) for line in
                  (args.package / "eval_manifest.jsonl").read_text().splitlines() if line.strip())
    }
    for cid in selected:
        if cid not in staged:
            raise ValueError(f"Selected case absent from staged frame package: {cid}")
        x, y = source_rows[cid], staged[cid]
        for field in ("video_id", "participant", "protocol"):
            if x[field] != y[field]:
                raise ValueError(f"{cid}: source and staged {field} disagree")
        for field in ("start_s", "end_s"):
            if abs(float(x[field]) - float(y[field])) > 1e-4:
                raise ValueError(f"{cid}: source and staged {field} disagree")
        if len(y["frames"]) != 24 or y["fps"] != 8:
            raise ValueError(f"{cid}: expected exact staged 24-frame 8-FPS input")

    cmd = [
        sys.executable, str(INFER),
        "--package", str(args.package), "--contract-root", str(CONTRACT),
        "--output", str(args.output_root / ".unused_plan"),
        "--condition", "B0", "--case-ids", ",".join(selected), "--preflight",
        "--model-id", MODEL, "--revision", args.revision,
        "--max-new-tokens", str(args.max_new_tokens),
        "--quantization", args.quantization,
    ]
    print(f"Frozen prompt SHA256: {PROMPT_SHA}", flush=True)
    print(f"Selected {len(selected)} cases: {','.join(selected)}", flush=True)
    subprocess.run(cmd + ["--dry-run"], check=True)

    if args.action == "plan":
        print("PLAN ONLY: no HF model resolution/download, no GPU inference, no output writes.")
        print(f"Next: python {Path(__file__)} --action smoke")
        print(f"Then: python {Path(__file__)} --action run")
        return

    from huggingface_hub import model_info
    revision = model_info(MODEL, revision=args.revision).sha
    if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise RuntimeError(f"Invalid model SHA: {revision}")

    selection_sha = hashlib.sha256(SELECTION.read_bytes()).hexdigest()[:12]
    run_id = f"{args.action}_B0_4B_{revision[:12]}_{selection_sha}_{args.max_new_tokens}tok_{args.quantization}"
    output = args.output_root / run_id
    unchanged_snapshot(SELECTION, output / "selected_cases_v1.json")
    unchanged_snapshot(CONTRACT / "prompts" / "common_contract.txt", output / "prompts_snapshot" / "common_contract.txt")
    unchanged_snapshot(CONTRACT / "prompts" / PROMPT_FILE, output / "prompts_snapshot" / PROMPT_FILE)

    cmd = [arg for arg in cmd]  # preserve common source contract
    cmd[cmd.index("--output") + 1] = str(output)
    cmd[cmd.index("--revision") + 1] = revision
    cmd.append("--abort-on-error")

    print(f"Running {MODEL} @ {revision}; output: {output}", flush=True)
    run_with_log(cmd, output / "infer.log")
    # CPU-only operational metrics and reviewer templates. No private annotations.
    subprocess.run([
        sys.executable, str(EVALUATE),
        "--predictions", str(output / "predictions_raw.jsonl"),
        "--selection", str(SELECTION),
        "--output-dir", str(output / "evaluation_cpu"),
    ], check=True)
    print(f"Saved raw predictions: {output / 'predictions_raw.jsonl'}")
    print(f"Saved evaluation: {output / 'evaluation_cpu'}")


if __name__ == "__main__":
    main()
