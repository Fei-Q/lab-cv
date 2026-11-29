# Lab-CV v2.10 offline pipeline: implementation snapshot, 2026-11-29

**Current implementation update:** Dataset-readiness pass (2026-11-29): split-aware materializer, explicit review/release receipts and paired cluster comparison implemented; 63/74 validation reference drafts and 27/27 training diagnostic slots materialized, 500-slot training plan generated. All 23 CPU regressions passed. None of these drafts is released; dense inputs, remaining candidate caches, actual processor/P0, full M1 materialization, verified corrections and recording-level aggregation remain pending. See the [readiness guide](qwen/READINESS.md) and [generated artifact backup](https://drive.google.com/file/d/1uhARkLI8Vc_iC7FL0PczakzB1riQX9x8/view?usp=drivesdk).


**Status:** Approved research design; source and preliminary CPU implementation available. Not an SFT dataset release, not an end-to-end validated training pipeline. No execution is implied by committing these files. Start with the [active v2.10 research plan](../../docs/decisions/2026-11-29_ACTIVE_LabCV_Evaluation_and_Implementation_Plan_v2.10.md), which defines objectives, supervision, comparisons, and deferred work. The project and current implementation both use **v2.10**. The earlier proposed v3.0 designation was superseded by v2.10, not retained as a separate active implementation version. Historical archive filenames, schema identifiers, cache paths and hashes are preserved for reproducibility. The [superseded draft](docs/design_v3_snapshot.md) is retained only as provenance.

## Source layout

| Directory | Purpose | Entry point / status |
|---|---|---|
| [`cv/sparse_v1_1/`](cv/sparse_v1_1/README.md) | Frozen specialist environment, sparse DETR and temporal inference, staging and coverage | `setup_env.sh`, `stage_assets.sh`, `run.sh`, `coverage.py`; original training runner with known fixes |
| [`cv/dense_v1/`](cv/dense_v1/README.md) | Dense DETR at native 1067×800 / 8 FPS, BoT-SORT, cache verification, optional held-out prediction-only job | `run_dense.sh`, `verify.py`; preserve the running VM version |
| [`cv/spatial_pilot_v1/`](cv/spatial_pilot_v1/README.md) | Historical seven-clip detector-resolution and tracking pilot | `stage.sh`, `run.sh`; archived comparison configuration; Drive source path fix recorded below |
| [`qwen/`](qwen/README.md) | Canonical records, prompts, examples, exact frame decoding, multimodal collation, QLoRA, frozen inference and scoring | `build.py`, `render_examples.py`, `probe_processor.py`, `train.py`, `infer.py`, `evaluate.py` |
| [`qwen/schemas/`](qwen/schemas/) | Evidence, example and structured output JSON contracts | Versioned alongside builder and scorer |
| [`reference/`](reference/) | FineBio vocabulary, expected protocol and source-checked step crosswalk | Lightweight configuration and source provenance, not actual execution labels |
| [`qwen/validation_plan_74.json`](qwen/validation_plan_74.json) | Fixed validation sampling plan (24 windows + 50 focused slots) | Not materialized or released |
| [`qwen/reports/`](qwen/reports/) | Prior CPU regression logs | Not held-out performance results |

The original module-level documentation is retained; read the [dataset builder contract](qwen/pilot_README.md), [multimodal/evaluation contract](qwen/previous_README.md), then [current training/inference guide](qwen/README.md). Older README statements about pending runner implementation are historical and superseded by the latest guide. No raw footage, JPEGs, source annotations, features, checkpoints, native prediction arrays, generated datasets, optimizer states, or review previews are tracked in this directory. Lightweight label-free run manifests are included. The pre-existing `scripts/gcp_specialist_inference/` remains historical (v1.1 patch and monitoring utility).

## Generated data backup

[Generated artifacts backup (Columbia Drive)](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm) contains the unreleased 49-example inspection dataset (56 evidence records, target/prompt files and real visual previews), original evaluation diagnostics, and earlier one-clip spatial smoke-test outputs. See [data staging and archive inventory](docs/DATA_AND_EXECUTION.md). These are not training releases.

## Operational order

1. Keep specialist environments independent. Follow the sparse and dense module guides to stage only the required original sources. The dense runner reuses the sparse environment and pretrained checkpoint; it does not train a new model. Complete and verify the already-running dense cache before rebuilding evidence records. Test inference is prediction-only; do not access held-out targets, review test content, or select configurations on test results. The current training/validation workflow does not require executing test jobs.
2. Rebuild the **inspection** dataset using the actual dense receipts. Read [data layout](docs/DATA_AND_EXECUTION.md) for expected source filenames, paths and checks. Keep both original annotations and all existing outputs read-only; use a new output directory for every rebuild.
3. Inspect the examples and targets; independently review candidate correctness/visibility. Build the scalable training allocation and materialize the validation sampling plan. Both remain pending; do not set `sft_ready` on incomplete examples to bypass guards.
4. Create a separate Qwen environment and run `probe_processor.py` on real examples. Explicitly pin a verified immutable Qwen3-VL-4B-Instruct revision. Verify visual grid, timestamps, response mask, sequence lengths and source hashes. The requirements files provide candidate version pins, not a verified lockfile.
5. With separate GPU execution approval, run disposable P0 (6–12 representative examples); check full forward/backward, adapter-only gradients, optimizer update, quantization, checkpoint reload, memory/throughput. Use larger-memory hardware if necessary rather than silently reduce detail.
6. Run T0 (32–64 released train examples; intentional overfitting), then fresh-adapter M1 (500 released train examples, three epochs, one shared QLoRA, token-normalized response-only loss). Establish frozen B1/B2 baselines under matched processor/model revision and decode policy, evaluate B0 on shared specialist capabilities, compare M1 and select using validation reconstruction and reliability. Only after the system and evaluation policy are frozen, perform final held-out assessment.

## Evidence and supervision invariants

All model-facing inputs use actual video, specialist hypotheses and independent expected protocol. Reference annotations are separate supervision. Native scores are uncalibrated; tracker IDs are predicted associations, scoped to recording and class. Preserve original image coordinates and exact PTS; normalize boxes only in model-facing representation. Do not align annotated JPEGs approximately to video frames for spatial supervision. An unannotated event is not necessarily absent; an annotated event is not necessarily visible to Qwen. Distinguish unknown, absent, and unavailable supervision. Verification negatives require defensible review. The current pilot contains only 49 inspection examples; the 74-slot validation plan is not a released dataset.

## Reproducibility and current limitations

Record source SHA-256, split, checkpoint revision, configuration, timestamps, code commit, environment, seeds, raw predictions, actual results and deviations. Use normal Python, not `python -O`, because several validation checks use assertions. The source snapshots here were previously CPU-tested; the package import does not certify installed Qwen processor behavior, real GPU training, end-to-end dense ingestion, or held-out accuracy. The existing window scorer does not yet implement all reviewed-claim, specialist correction/recovery, recording-level merge or participant-bootstrap metrics. See the latest Qwen guide for exact readiness gates. No new inference or training is launched by this publication.

### Source import provenance

The module sources come from the earlier `labcv_gcp_inference_v1_1.zip`, `labcv_full_cv_v1.zip`, `labcv_spatial_tracking_pilot_v1.zip`, and `labcv_qwen_v3_runner_rev1.zip` packages; the Qwen preview helper, original builder tests, and builder README are retained from `labcv_dataset_v3_pilot_rev1.zip`. The only execution-script adjustment in this import is the historical spatial pilot's remote staging path (`videos_fpv/videos_fpv_train/`, matching the verified Drive folder); local destination is unchanged. The root source inventory records the SHA-256 and Git blob hashes for the actual published files, separate from the original runner hash manifest. Existing historical code/configurations remain intact.
