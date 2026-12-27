# LabCV Stage 6B: matched continuation and focused visual inspection
2026-12-26. Separate code directory and run. No edits to stage6a_package, historical checkpoints, or Github.

## Research question

Does substituting focused inspection supervision for half of integrated event supervision improve targeted visual inspection and preserve or improve independent integrated event reconstruction? Both branches start from the final Stage 6A adapter (step 200), use a fresh optimizer, and have identical video presentation order, source clip IDs and compute budget in optimizer updates. No new video selection, specialist predictions, SOP, execution history, synthetic counterfactuals, or test data.

| Configuration | A | C |
|---|---:|---:|
| Integrated presentations | 800 | 400 |
| Focused presentations | 0 | 400 |
| Each of object/action/interaction/temporal focus | 0 | 100 |
| TPV / FPV | 600/200 | 600/200 |
| Updates | 100 | 100 |
| Epochs | 1 | 1 |
| Effective batch | 8 | 8 |
| Peak decoder LR | 2e-5 | 2e-5 |
| Peak vision LR | 1e-5 | 1e-5 |

Use Stage 6A native video, 4 FPS, 640px long edge, BF16 base, same LoRA rank/alpha/dropout and target projections, selective assistant-only token loss, same gradient clipping and 5% warmup/linear decay. Continuation LR preserves the prior 2:1 decoder/vision ratio; seed 43 for both branches. Save every 25 and at completion. Branch C's shorter targets receive fewer supervised tokens under the original token-weighted loss, so 50% examples does not imply 50% loss weight or identical supervised-token budget. Report these counts, per-task token loss, time and GPU memory. This tests the task-mixture policy as a whole, not individual task causal effects or optimal training schedules.

## Focused query construction

From the finalized 6A records, not raw annotation gaps:
- Object: What object is being manipulated at 3.20 seconds? -> "pipette"
- Action: Describe the visible action around 3.20 seconds. Include the manipulated object. -> "Pick up pipette"
- Interaction: At 3.20 seconds, describe interaction between relevant objects and roles. -> "Insert pipette tip into tube"
- Temporal: When does this event occur: Pick up pipette? -> [0.8,1.6]

Text answers are JSON strings, localization is a two-element JSON array. No integrated-schema change. All timestamps clip-relative; focused prompt uses full original clip (no new crop or FPS confound). The target only enters assistant training text, never inference prompt (except the queried event description in temporal localization, deliberately provided as the query). Choose one query per selected case. Require event duration >= 0.5 seconds, reject plunger/hidden transfer/hand-role/spin-column/ejection questions; avoid ambiguous annotated overlapping midpoint for timestamped identification/interaction, and repeated identical event descriptions for temporal queries. Object questions use single manipulated-object phrases. Relation questions require explicit relational verbs. These are conservative heuristics, not evidence of view-specific visibility; unannotated actions can still overlap. Use deterministic quotas (25 for each of 4 tasks x 4 views in training); favor varied protocol/duration groups. Train/validation splits are unchanged. 60 unique focus validation cases, 15 per task and 15 per view; prioritize coarse-reviewed references. Actual supplied manifest simulation yielded 9 coarse-reviewed and 51 weak validation cases, 6 coarse-reviewed and 394 weak focused training cases. Actual VM checks exact IDs and quota before training.

## Overnight queue

Upload ZIP to VM home, unzip into NEW directory. Do not change the active 6A package. Run:

    cd ~
    unzip -o LabCV_Stage6B_VM.zip
    cd ~/stage6b_package
    ./stage6b.sh test
    R=/mnt/disks/labcv/lsv-stage6a-v1
    PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
    nohup ./stage6b.sh queue --parent-plan "$PLAN" --train-pid 5871 --gpu 0 > ~/stage6b_queue.log 2>&1 &
    echo $!

Use the actual 6A Python worker PID if not 5871. If 6A has already completed, omit --train-pid or retain it; queue checks successful completion first. It checks the parent's plan hash, code hash via its own unmodified package, data hashes, progress completion, parent adapter hashes and receipt; waits until parent training status complete and parent GPU lock free. On failed/terminated parent, stops without running further GPU work. No other GPU jobs should be launched concurrently.

Default queue:
1. Wait for 6A completion.
2. Full 120-case integrated validation on M0, E5, 6A final. If 6A final has zero parseable outputs, stop for inspection; no arbitrary semantic-performance cutoff. Add --epoch1 on the initial queue command to also evaluate step 100, adding 120 cases.
3. Generate immutable 6B-A/C branch datasets and plans. Evaluate parent final on 60 focused validation cases.
4. A preflight, A training (100 updates), integrated and focused eval.
5. C preflight, C training (100 updates), integrated and focused eval.
6. Compare results and export compact ZIP. Default 780 total evaluation cases (600 integrated, 180 focused), excluding completed cases already present. M0/E5 focused eval and epoch1 integrated eval deferred by default to limit GPU time. 6B branches are both initialized from 6A final, never from the other branch.

Each branch uses its own run directory, parent checkpoints cannot be overwritten, and plan binds parent adapter hashes, code, data. Each preflight loads the initial adapter and performs actual backward/optimizer checks on integrated cases and all focused tasks present, then discards the modified model. Nonzero process exits, incomplete eval, missing checkpoint or changed plan stop the queue. No automatic lowering FPS, OOM recovery, or result substitution. Parent eval uses 6A's original runner and fingerprints; 6B eval is resumable by case ID/fingerprint. Resume by running same queue command after fixing the issue, with same flags. It revalidates parent and reruns stage checks; branch train resumes from latest fully committed checkpoint (may replay last unsaved updates). Do not run two queues simultaneously. Existing completed branches skip verified training. If an interrupted JSONL append is corrupt, queue stops and requires inspection rather than deleting predictions. Logs from each step in /mnt/disks/labcv/lsv-stage6b-v1/logs/NN.log. No direct remote execution from this preparation environment.

## Live monitoring / result export

    cd ~/stage6b_package
    watch -n 5 ./stage6b.sh monitor

Shows total jobs, each stage's case/update count, percent, active progress bar, and approximate total time-weighted progress/ETA. Before measured inference rates exist, uses 15 seconds per case and 74 seconds per training update; preflight/build/export approximate 90 sec each. These are planning estimates not guarantees. GPU preflight/model startup not separately estimated; actual generation variability can make overnight work longer. After completion:

    ls -lh /mnt/disks/labcv/lsv-stage6b-v1/LabCV_Stage6B_Results.zip
    cat /mnt/disks/labcv/lsv-stage6b-v1/report/summary.md

Archive includes raw predictions and manifests, report, training/queue logs and package (not videos, model weights or optimizer states). Preserve checkpoint directories A/checkpoints and C/checkpoints separately.

## Interpretation and evaluation

Primary comparisons: 6B-C vs A for integrated reconstruction (same 120 cases), C vs A for focused capability (same 60 cases), both vs 6A final to measure absolute change. M0/E5 integrated baselines establish context. Report schema validity, exact description temporal F1 at tIoU .3/.5/.7, untimed F1, event count error, order and boundary metrics; focus exact normalized text match and interval IoU (invalid outputs incorrect), latency, token counts, peak GPU usage. Separate by camera, protocol, duration, weak/coarse reference; focused task and camera cross strata. Focus exact match is a conservative diagnostic, synonym errors can be scored through the blinded review file. The raw response is preserved even when schema fails. No generic semantic score inferred from exact matching. Review predicted meaning and evidence independently (including potential omissions, unsupported claims, and reference incompleteness), especially reviewed subset; 9 coarse reviewed references are not a statistically representative gold panel. Validation is development data, no independent test inference. No claim of real-world error detection, causal effects of individual tasks, or systematic superiority across unseen protocols from this pilot.

Runtime at 74s/update: two branches ~4.1 h; adding remaining parent training and 780 eval x 15s ~3.25 h means total around 10h if parent has ~2.8h left, plus overhead. Actual time can be longer. Check available disk: new optimizer/adapter checkpoints saved at 25,50,75,100 for each branch. No full video transcode. Do not delete prior models or datasets.

CPU tests and actual manifest dry-run executed locally. GPU path is adapted from operational 6A runner but 6B forward/backward and eval have not been executed here; rely on VM preflight. No change to 6A running process.
