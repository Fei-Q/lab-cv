#!/usr/bin/env python3

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN = Path("/mnt/disks/labcv/phase4-atomic/ready-v2/d1/runs/d1")
STATUS = RUN / "status.json"
CANCEL = RUN / "cancel_auto_stop"
REPORT = RUN / "auto_stop_report.json"

WORKER = 2204
LAUNCHER = 2045

INTERVAL = 15
GRACE = 5
ARMED = "--arm" in sys.argv

STALL_LIMITS = {
    "initializing": 600,
    "training": 300,
    "validation": 1800,
    "checkpoint": 600,
}

def log(message):
    now = datetime.now(timezone.utc).isoformat()
    print(f"[{now}] {message}", flush=True)

def read(path):
    return json.loads(path.read_text())

def alive(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False

def verify():
    state = read(STATUS)
    summary = read(RUN / "summary.json")

    assert state["status"] == "completed"
    assert state["completed"] == state["total"]
    assert state["epoch"] == state["epochs"]
    assert summary["status"] == "completed"
    assert summary["optimizer_updates"] == state["total"]

    required = [
        RUN / "last.pt",
        RUN / "last.pt.json",
        RUN / "best.pt",
        RUN / "best.pt.json",
        RUN / "run_receipt.json",
        RUN / "worker.log",
        RUN / "train.jsonl",
    ]

    for epoch in range(5, state["epochs"] + 1, 5):
        folder = RUN / "validation" / f"epoch_{epoch:03d}"
        required.extend([
            folder / "raw_window_predictions.json",
            folder / "predictions.json",
            folder / "common_metrics.json",
        ])

    for path in required:
        assert path.is_file() and path.stat().st_size > 0, \
            f"Missing or empty: {path}"

    for path in required:
        if path.suffix == ".json":
            read(path)

    return len(required)

def other_jobs():
    output = subprocess.check_output(
        ["ps", "-eo", "pid=,args="], text=True
    )

    patterns = (
        "runner.py", "launch.py", "train.py",
        "evaluate.py", "run.py evaluate",
        "rclone copy", "rclone sync",
        "ffmpeg", "rsync", "scp",
        "torchrun", "accelerate launch"
    )

    jobs = []
    for line in output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid, command = parts
        if int(pid) in (os.getpid(), WORKER, LAUNCHER):
            continue
        if any(pattern in command for pattern in patterns):
            jobs.append(line.strip())

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"],
        text=True
    )
    for line in gpu.splitlines():
        if line.strip().isdigit():
            jobs.append(f"Active GPU process: {line.strip()}")

    return jobs

def finish(result, reason):
    report = {
        "result": result,
        "reason": reason,
        "armed": ARMED,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
    REPORT.write_text(json.dumps(report, indent=2))
    log(f"{result}: {reason}")

    if not ARMED:
        log("DRY RUN: no shutdown will occur.")
        return

    log(f"Terminal outcome: {result}")

    log(f"Shutdown scheduled in {GRACE} seconds.")

    for _ in range(GRACE):
        if CANCEL.exists():
            log("Shutdown cancelled.")
            return
        time.sleep(1)

    try:
        if result == "completed":
            try:
                verify()
            except Exception as exc:
                log(f"Output verification warning: {exc}")
        assert not alive(WORKER)
        assert not alive(LAUNCHER)
        jobs = other_jobs()
        assert not jobs, f"Other active jobs: {jobs}"
    except Exception as exc:
        log(f"Shutdown blocked: {exc}")
        return

    log("All checks passed. Stopping VM.")
    subprocess.run(["sync"], check=True)
    subprocess.run(
        ["sudo", "-n", "shutdown", "-h", "now"],
        check=True
    )

log(f"Monitor started. Armed={ARMED}")

while True:
    if CANCEL.exists():
        log("Automatic shutdown cancelled.")
        break

    try:
        state = read(STATUS)
    except (OSError, ValueError) as exc:
        log(f"Cannot read worker status: {exc}")
        time.sleep(INTERVAL)
        continue

    status = state.get("status")
    phase = state.get("phase")
    age = time.time() - state["last_progress_epoch"]

    log(
        f"status={status} phase={phase} "
        f"epoch={state['epoch']}/{state['epochs']} "
        f"updates={state['completed']}/{state['total']} "
        f"progress_age={age:.1f}s "
        f"worker_alive={alive(WORKER)} "
        f"launcher_alive={alive(LAUNCHER)}"
    )

    if status == "completed":
        if alive(WORKER) or alive(LAUNCHER):
            time.sleep(INTERVAL)
            continue

        try:
            count = verify()
            jobs = other_jobs()
            assert not jobs, f"Other active jobs: {jobs}"
        except Exception as exc:
            finish("verification_blocked", str(exc))
            break

        finish("completed", f"Verified {count} output files")
        break

    if status == "failed":
        if alive(WORKER) or alive(LAUNCHER):
            time.sleep(INTERVAL)
            continue
        finish("failed", state.get("error", "Worker failed"))
        break

    if not alive(WORKER):
        finish("failed", "Worker exited without completion")
        break

    limit = STALL_LIMITS.get(phase, 1800)
    if age > limit:
        log(f"WARNING: possible stall; threshold={limit}s")
        log("Stalled worker remains alive; checking again.")

    time.sleep(INTERVAL)
