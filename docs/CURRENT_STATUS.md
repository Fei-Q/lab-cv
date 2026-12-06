# Current project status

**As of 2026-12-06 ET.** This is the authoritative navigation and implementation-status summary. For precise experimental settings, evidence and limitations, use the linked dated records. This document does not authorize execution or costs.

## Current objective and next direction

Build an offline laboratory-video-to-execution-log system that reconstructs actual operations from visual evidence and imperfect specialist predictions, distinguishing observation, inference and expected SOP. The immediate continuation is **correction-supervised native-video training**, still within Phase IV; no Phase V designation has been agreed. See [architecture](ARCHITECTURE.md) and the [approved correction design and preparation record](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md).

## What is completed

| Stage | Actual outcome | Record |
| --- | --- | --- |
| Frozen model and specialist screening | Qwen pilots, pretrained temporal specialist predictions, spatial diagnostics; no general model ranking established | [Initial findings](../experiments/qwen3vl_comparisons/findings/SUMMARY_AND_DECISION.md), [specialist handoff](decisions/2026-12-01_ACTIVE_LabCV_v2.10_Setup_Handoff.md) |
| Phase I | M1 multitask run, 3 epochs / 162 updates; E1 selected by composite | [Results](decisions/2026-12-03_ACTIVE_LabCV_v2.10_Training_Attempt_1_Results.md) |
| Phase II | Three visual-only pilots: action, object and temporal | [Results](decisions/2026-12-05_LabCV_Phase_II_Results_and_Findings.md) |
| Phase III | Execution reconstruction, 150 training / 15 validation windows, 57 updates; E3 selected | [Results](decisions/2026-12-05_LabCV_Phase_III_Results_and_Findings.md) |
| Phase IV dataset | 400 underlying train windows / 1,177 records, 45 validation windows / 136 records, 143/23 recordings | [Dataset](decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md) |
| Phase IV training | p4-v1, 100 updates, 800 presentations, 621 distinct records; E2 preferred continuation, both checkpoints preserved | [Results](decisions/2026-12-06_LabCV_Phase_IV_Training_Results.md) |
| Visual experiments | Native-video V1/V2/V3 (149 new generations), A3 (78 passes, 52 cases); no further training | [Results](decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md) |
| Correction dataset | Reported prepared: all historical records with 1,600 train correction proposals and evidence; 570 flagged; 1,075 detailed clip specifications | [Preparation](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md) |
| Independent visual audit | CPU Colab extraction notebook and priority manifest prepared; extraction, review and patches not yet confirmed | [Audit design](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md) |

The last two rows are preparation reports; their generated packages were not available to recheck during the documentation pass. Do not confuse prepared manifests with decoded media or executed training.

## Empirical position

Full Phase IV validation (136 records): B0/E3/P4 E1/P4 E2 step F1@0.5 = 61.95/56.31/59.68/60.04%. E2 object F1 56.14% vs B0 50.11% and E3 39.58%; rejection 35/180, recovery 7/191, damage 28/302. E2 improves several metrics relative to E3 but does not exceed B0 on primary step F1. E1 has higher rejection and aggregate correction rate than E2. In the original 50-case visual screen, V2 (6 FPS native video) has step F1 62.78%, A3 59.83%; A3 recovers 1/71 vs V2 6/71. No held-out test results or demonstrated autonomous visual error detection.

See the [cross-phase results](evaluation/results_summary.md) for scope-specific tables and interpretations.

## Current artifacts and implementation boundary

- Preferred starting adapter: `/mnt/disks/labcv/phase4/runs/p4-v1/checkpoints/step-00100/adapter`. Preserve Phase III E3, P4 E1 and P4 E2. Remote verification is recorded in run receipts, not independently rechecked here.
- Current dataset lineage: original Phase IV snapshot, plus reported correction-target and native-video plan package. No training data changes are authorized by documentation alone.
- Current repository source under `scripts/labcv_pipeline/` primarily represents earlier v2.10 implementation. Later executed sources are in external run exports/packages; their documentation is now in this repository, but that is not a claim that the latest runner is present in the Git tree.
- Proposed next training: one complete pass over all 1,177 eligible records; native 4 FPS overview + optional 12–16 FPS detail at 768×576; one shared QLoRA adapter; corrections then steps. Hyperparameters, exact token limits and loss handling still require confirmation/implementation.

## Next work (in order of dependency)

1. Run the CPU Colab priority extraction, independently describe visible actions, adjudicate 108 consequential flagged correction proposals across 86 distinct intervals, version patches separately, retain uncertain cases. Do not edit validation or test references for training refinement.
2. Decide treatment of ambiguous supervision, regenerate affected targets and sampling manifests, audit coverage and provenance. Preserve full execution-log supervision where justified.
3. Implement efficient native-video media loading, exact processor/token checks, correction-aware SFT/evaluator, resume and monitoring. Avoid ~90.5 GiB raw training cache; validate output generation cap and worst-case training memory. No new architecture exploration.
4. Agree final training/resource configuration before GPU work. One normal launch should automatically preflight and continue on success; retain optional diagnostic-only mode. Record actual progress and verified backups.
5. Evaluate matched overview cases and separately labeled evaluator-guided inspection cases, select checkpoint, assess full validation. Reserve official test for final frozen evaluation.

Longer-term scene/action understanding, adaptive scrutiny, full-recording reconstruction, procedural verification and generalization remain in scope, not prerequisites to the immediate trial.

## Navigation

[Project scope](PROJECT_SCOPE.md) · [Architecture](ARCHITECTURE.md) · [Evaluation](evaluation/metrics.md) · [Operations](operations/infrastructure.md) · [Decision history](decisions/README.md)
