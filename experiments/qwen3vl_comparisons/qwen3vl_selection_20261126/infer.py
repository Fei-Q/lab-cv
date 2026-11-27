#!/usr/bin/env python3
"""One-GPU Qwen3-VL-8B Instruct/Thinking screening. NO access to eval_labels.jsonl.

Run one checkpoint at a time, independently, and resume by unique case ID.
"""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from common import read_jsonl, atomic_json, sha256_obj, sha256_file, normalize_prediction
from check import validate

MODELS = {"instruct": "Qwen/Qwen3-VL-8B-Instruct",
          "thinking": "Qwen/Qwen3-VL-8B-Thinking"}
# Qwen3-VL official multimodal generation recommendations, not shared decoding controls.
GEN = {"instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "do_sample": True},
       "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "do_sample": True}}
DEFAULT_MAX_TOKENS = {"instruct": 768, "thinking": 4096}


def prompt(row, vocab):
    introduction = ("Describe only actions supported by the supplied lab video frames. "
                    "Do not infer unseen activities from the typical laboratory procedure. "
                    "If uncertain, say so rather than invent details. Output only a final JSON object. ")
    if row["task"] == "atomic":
        return (introduction + "Enumerate all observable atomic hand operations within this video. "
                "Both hands can act simultaneously. Each operation has verb, hand, manipulated, affected. "
                "Use null for unidentifiable hand/object roles, but never guess a verb. "
                "No event timestamps are requested. Allowed verbs: " + json.dumps(vocab["verbs"]) +
                ". Allowed objects: " + json.dumps(vocab["objects"]) +
                '. Example JSON: {"operations": [{"verb": "take", "hand": "right", '
                '"manipulated": "micro_tube", "affected": null}]}. '
                '"hand" must be "left", "right", or JSON null, not the string "null". '
                'If no atomic operations are visible, return {"operations": []}.')
    if row["task"] == "grounding":
        return (introduction + "Find whether this SPECIFIED operation occurs and locate it. "
                "The target description is a query, not evidence that it occurred: " + json.dumps(row["query"]) +
                f'. Clip duration is {row["end_s"]-row["start_s"]:.3f} seconds. '
                'Return {"status":"present", "intervals":[{"start":1.0,"end":1.5}]}, '
                'or {"status":"absent", "intervals":[]}, '
                'or {"status":"uncertain", "intervals":[]}. '
                "Times are numeric seconds relative to the BEGINNING of this clip.")
    if row["task"] == "procedure":
        return (introduction + "Identify the procedural steps actually visible, in chronological order. "
                "Do not invent steps outside this short excerpt. Allowed step labels: " +
                json.dumps(vocab["steps"]) + '. Return {"steps":["label1", "label2"]} '
                'or {"steps":[]} if no step can be determined.')
    raise ValueError(row["task"])


def video_message(frame_uris, sample_fps, text_prompt):
    """Build the exact Qwen3-VL video-list contract (no implicit re-sampling).

    For a list of pre-extracted images, qwen-vl-utils uses `sample_fps` to
    construct video timestamps; `fps` applies to decoding source video files.
    """
    if not frame_uris or sample_fps <= 0:
        raise ValueError("Missing video frames or invalid sample FPS")
    return [{"role": "user", "content": [
        {"type": "video", "video": list(frame_uris), "sample_fps": float(sample_fps)},
        {"type": "text", "text": text_prompt}]}]


def append_result(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    from huggingface_hub import model_info
    if not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA; CPU preparation/scoring is handled by other scripts")
    input_root, output_root = Path(args.package), Path(args.output)
    details = validate(input_root, require_labels=False)
    manifest = read_jsonl(input_root / "eval_manifest.jsonl")
    vocab = json.loads((input_root / "vocabulary.json").read_text())
    allowed = {s.strip() for s in args.case_ids.split(",") if s.strip()} if args.case_ids else None
    if allowed and allowed - {r["case_id"] for r in manifest}:
        raise ValueError("Unknown --case-ids")
    if args.max_cases is not None:
        if args.max_cases <= 0:
            raise ValueError("--max-cases must be positive")
        manifest = manifest[:args.max_cases]
    if allowed:
        manifest = [r for r in manifest if r["case_id"] in allowed]
    model_id = MODELS[args.variant]
    snapshot_sha = model_info(model_id).sha
    seed = args.seed
    if args.condition == "B":
        chosen = [x.strip() for x in args.case_ids.split(",") if x.strip()] if args.case_ids else []
        if len(chosen) != 8 or len(set(chosen)) != 8:
            raise ValueError("Condition B is opt-in and requires exactly 8 UNIQUE predeclared --case-ids")
        selected_tasks = {"atomic": 0, "grounding": 0, "procedure": 0}
        for row in manifest:
            if row["case_id"] in chosen:
                selected_tasks[row["task"]] += 1
        if selected_tasks != {"atomic": 4, "grounding": 2, "procedure": 2}:
            raise ValueError("Condition B needs 4 atomic, 2 grounding, 2 procedure cases")
        if args.max_new_tokens not in (0, 512):
            raise ValueError("Condition B must use the fixed 512-token generation budget")
    max_new = 512 if args.condition == "B" else (args.max_new_tokens or DEFAULT_MAX_TOKENS[args.variant])
    gen = {**GEN[args.variant], "max_new_tokens": max_new, "use_cache": True}
    manifest_hash = sha256_file(input_root / "eval_manifest.jsonl")
    config = {"model": model_id, "revision": snapshot_sha, "variant": args.variant,
              "run_condition": args.condition, "quantization": "nf4_4bit" if args.four_bit else "bf16",
              "attention": "sdpa", "seed": seed, "generation": gen,
              "manifest_sha256": manifest_hash, "data": details,
              "python": platform.python_version(), "torch": torch.__version__,
              "transformers": __import__("transformers").__version__}
    out = output_root / args.condition / args.variant
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "run_config.json"
    if cp.exists():
        prior = json.loads(cp.read_text())
        if sha256_obj(prior) != sha256_obj(config):
            raise RuntimeError("Existing output directory uses different config. Use a new output directory.")
    else:
        atomic_json(cp, config)
    rp = out / "predictions_raw.jsonl"
    old = {x["case_id"]: x for x in read_jsonl(rp)} if rp.exists() else {}
    pending = [x for x in manifest if x["case_id"] not in old or
               (args.retry_errors and old[x["case_id"]].get("status") == "runtime_error")]
    if not pending:
        print("All selected examples are already present")
        return
    kwargs = {"device_map": "auto", "dtype": torch.bfloat16, "attn_implementation": "sdpa",
              "revision": snapshot_sha}
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    load_start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id, revision=snapshot_sha)
    model.eval()
    load_seconds = round(time.perf_counter() - load_start, 3)
    atomic_json(out / "model_load_metrics.json", {
        "model": model_id, "revision": snapshot_sha,
        "load_seconds": load_seconds,
        "peak_allocated_gpu_gib_after_load": round(torch.cuda.memory_allocated() / 2**30, 3),
        "note": "One-time checkpoint startup cost; per-case wall_seconds excludes this cost."})
    print(f"Loaded {args.variant} in {load_seconds:.1f}s. Pending: {len(pending)}")
    for row in pending:
        cid = row["case_id"]
        frame_uris = [(input_root / f["file"]).resolve().as_uri() for f in row["frames"]]
        for f in row["frames"]:
            if sha256_file(input_root / f["file"]) != f["sha256"]:
                raise ValueError(f"Input changed after freezing {cid}")
        query = prompt(row, vocab)
        random.seed(seed)
        torch.manual_seed(seed)
        start = time.perf_counter()
        record = {"case_id": cid, "task": row["task"], "status": "runtime_error",
                  "model": model_id, "revision": snapshot_sha, "prompt_sha256": sha256_obj(query),
                  "frame_count": len(frame_uris), "input_fps": row["fps"]}
        try:
            messages = video_message(frame_uris, row["fps"], query)
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            imgs, videos, video_kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
            if videos is None or len(videos) != 1:
                raise RuntimeError("Video extraction failed; refusing text-only fallback")
            videos, meta = zip(*videos)
            batch = processor(text=[text], images=imgs, videos=list(videos),
                              video_metadata=list(meta), return_tensors="pt", do_resize=False,
                              **video_kwargs)
            if not any(k in batch for k in ("pixel_values_videos", "video_grid_thw")):
                raise RuntimeError("No video tensors; refusing text-only fallback")
            input_tokens = int(batch["input_ids"].shape[1])
            batch = batch.to(model.device)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            infer_start = time.perf_counter()
            with torch.inference_mode():
                result = model.generate(**batch, **gen)
            torch.cuda.synchronize()
            infer_seconds = time.perf_counter() - infer_start
            new = result[0][input_tokens:]
            # Preserve <think>/</think> delimiters for reliable final-answer
            # extraction; stripping special tokens can erase this boundary.
            raw = processor.decode(new, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            try:
                parsed = normalize_prediction(raw, row["task"], row["end_s"] - row["start_s"], vocab)
                status, parse_error = "ok", None
            except Exception as exc:
                status, parsed, parse_error = "invalid_output", None, str(exc)
            if len(new) >= max_new:
                status = "truncated"
            record.update({"status": status, "raw_output": raw, "parsed": parsed,
                           "parse_error": parse_error, "generated_tokens": int(len(new)),
                           "input_tokens": input_tokens, "inference_seconds": round(infer_seconds, 3),
                           "peak_gpu_gib": round(torch.cuda.max_memory_allocated()/2**30, 3),
                           "video_grid_shape": list(batch["video_grid_thw"].shape)
                           if "video_grid_thw" in batch else None})
        except Exception as e:
            record.update({"error_type": type(e).__name__, "error": str(e)[-1000:]})
        record["wall_seconds"] = round(time.perf_counter() - start, 3)
        append_result(rp, record)
        print(f"{cid}: {record['status']} | {record['wall_seconds']}s | "
              f"{record.get('generated_tokens', 0)} tokens")
        if record["status"] == "runtime_error" and args.abort_on_error:
            raise RuntimeError(f"{cid}: {record['error']}")


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", choices=sorted(MODELS), required=True)
    ap.add_argument("--condition", choices=["A", "B"], default="A")
    ap.add_argument("--four-bit", action="store_true", default=False)
    ap.add_argument("--max-cases", type=int)
    ap.add_argument("--case-ids", help="Comma-separated selection; preflight only unless B is triggered")
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--abort-on-error", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="Append audited new attempts for failed cases")
    run(ap.parse_args())


if __name__ == "__main__":
    cli()