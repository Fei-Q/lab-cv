# LabCV Stage 5 V2: efficient execution reconstruction

## Research question
Can E5 produce shorter, deterministically parseable execution records with comparable reconstruction quality? Does bounded predicted history improve current-window reconstruction? This experiment is an incremental optimization of the working E5 task, not a new action ontology, an independent vision-only experiment, or a new adapter training run.

### Matched arms
All arms receive the same recording-relative 24-second window, video, native SOP, global/local specialist candidates and spatial-unavailable marker. The current interval must be reconstructed independently of protocol expectations. All arms use the original trained labels for this comparison.

| Arm | Output | Isolates |
|---|---|---|
| R0 | Native E5 JSON: steps + corrections | Original prompt/serialization control |
| R0_short | Same schema, concise factual descriptions | Description verbosity |
| R1 | Native named step records; no explicit corrections array | Cost of generating corrections |
| R2 | Six-position step arrays; no explicit corrections array | Serialization overhead |
| R1 history | R1 plus recent predicted execution | Context benefit/cost |
| R2 history | R2 plus recent predicted execution | Context benefit/cost |

R0 prompt is identical to the archived native correction prompt. R0_short adds a concise-description instruction. R1/R2 retain the common native semantics, with the explicit correction-generation instruction removed. R1 and R2 have the same information content; R2 replaces named fields with positional fields.

Illustrative R1 and equivalent R2 (labels and objects must follow the archived vocabulary):
```json
{"steps":[{"step":"add_pbs","time":[24.0,30.5],"objects":["blue_pipette","cell_culture_plate"],"desc":"Dispense PBS into plate.","flag":null}]}
{"steps":[["add_pbs",24.0,30.5,["blue_pipette","cell_culture_plate"],"Dispense PBS into plate.",null]]}
```
R2 fields in order: native step label, recording-relative start (s), end (s), object list or null, concise factual description or null, supported qualification or null. Both times are null for a qualified untimed occurrence. No model-generated object IDs, protocol IDs, history IDs, or repeated output of prior events. The runtime stores metadata and predictions. Missing correction arrays in R1/R2 are intentional; B0-to-prediction comparisons are computed in code. The historical correction-array metric applies only to R0/R0_short.

For history conditions, the first window uses the corresponding independent prediction. Subsequent windows receive only earlier usable predictions from the same representation/recording, at most 12 timed records and 4,000 serialized characters, with explicit gaps for unusable earlier windows. No ground truth in history. The model emits all supported current-window observations, including ongoing occurrences clipped to the window. No automatic cross-window merging or final protocol validation is implemented here. Code owns persistent history; output deltas and entity identity resolution remain separate future decisions.

## Inputs, reproducibility and compute
- Reuses the frozen V1 validation panel (8 recordings, three contiguous 24-second windows each); no test recordings. Requires the existing V1 plan and source manifest. No selection from model outcomes.
- Source videos and annotation files must match Stage 2 receipts. Original annotations are used only in reference construction, never in prompts. The actual cached AF/MS predictions from Stage 3 validation are bundled, normalized with native conventions and source checkpoint receipts. No new specialist inference.
- Native archived SOP, vocabulary, evidence construction, target derivation, prompt, and evaluation code are bundled and hash-checked. Reference labels are annotation-derived and neither complete nor independently visually adjudicated. No spatial inputs.
- Native CFR frame selection at 4 FPS, 96 frames/window, 768 x 576, 20,736 visual tokens/window. Cache RGB locally; expect approximately 3.1 GB and keep at least 10 GiB free. Exact timestamps and token counts are checked; no silent video rescaling or frame substitutions.
- Existing Stage 1 Qwen3 environment, M0/E5 checkpoints, BF16, SDPA, deterministic greedy generation, shared 1,408 new-token ceiling. Historical E5 training/evaluation used NF4; this is a matched BF16 experiment, not a bit-identical rerun of the historical benchmark. Use the embedded control rather than old scores to infer relative changes.
- Preflight: first 3 recordings, first 2 windows, 30 jobs/model (24 independent + 6 history), 60 total by default. Full: 128 jobs/model (96 independent + 32 history). Defaults to E5 only, reusing 30 pilot results (98 additional E5 jobs). M0 full optional. Neither pilot nor full samples are final held-out evidence.
- Stage 5 V1 and all earlier results are untouched. New root: /mnt/disks/labcv/lsv-stage5-v2. Do not modify an active plan or source files.

## VM workflow
Upload the zip to your VM home directory, then:
```bash
cd ~
unzip LabCV_Stage5_V2_VM.zip
cd stage5_v2_package
chmod +x stage5.sh
./stage5.sh prepare
R=/mnt/disks/labcv/lsv-stage5-v2
PLAN=$(sha256sum "$R/plan.json" | cut -d' ' -f1)
./stage5.sh preflight --gpu 0 --approve-plan "$PLAN"
./stage5.sh report --phase preflight
```
Preparation is CPU-only; review its plan and receipts before GPU use. If annotations are not at the default location, run `./stage5.sh prepare --annotations /path/to/original/annotations`. Preparation requires matching original files, so do not regenerate or substitute them. If the default Python is unavailable, set PYTHON to an existing compatible interpreter with NumPy/SciPy. GPU execution specifically uses the archived Stage 1 environment. No installation or checkpoint download is initiated.

Inspect raw responses, termination, valid rates, completeness and metrics in `$R/report-preflight/`. In another terminal use `./stage5.sh monitor` to check progress. A model/arm with no valid completed pilot responses blocks full execution unless explicitly overridden. Valid but empty responses still require semantic review. Do not proceed simply because parsing succeeds.

After accepting the pilot, run:
```bash
./stage5.sh evaluate --gpu 0 --approve-plan "$PLAN"
./stage5.sh report --phase full
./stage5.sh export
```
Optional `--models labcv_m0 labcv_e5` for the full two-model comparison. Resume with the identical command and plan. Completed generated outputs, including invalid and capped ones, are preserved; runtime exceptions can be retried. Do not run concurrent GPU workloads. The launcher also checks known evaluation locks. Export contains raw outputs, code, inputs and reports (no RGB caches or source videos). Export after evaluation is idle.

## Evaluation
- Strict JSON, expected shape, vocabulary, time validity, complete response and termination; recovered rows tracked separately for diagnosis, never counted as fully compliant outputs.
- Native annotation-based step precision/recall/F1 at temporal IoU 0.3/0.5/0.7, object/description agreement, retention/recovery/damage, and deterministic B0 same-window baseline. Exact correction-array metrics are computed only for the arms requesting corrections.
- Paired comparisons within the same window/model, also separated by recording. Latency, output token count, generation-limit hits, prompt tokens and visual tokens recorded. History comparisons use the same later windows in both conditions. Full results distinguish partial model coverage.
- Lexical description scores can penalize legitimate concise paraphrases. For video-grounded factual sufficiency use blind_review.csv: watch the specified video interval, inventory supported meaningful operations (including abandoned or unsuccessful operations), score supported/unsupported/indeterminate claims and missed meaningful facts, and judge whether retained detail suffices for reconstruction. Establish the reference fact inventory independently before reviewing candidate outputs. Keep review_key_PRIVATE.csv separate until ratings are complete. Manual scoring is not automatically adjudicated; annotation agreement alone cannot establish semantic equivalence.
- This test intentionally retains the previous vocabulary and specialist/protocol inputs. Open/hybrid vocabulary, direct visual-only inference, counterfactual video edits, real-time throughput under continuous streaming, and TPV integration are deferred. Do not infer noninferiority or claim production readiness from eight recordings. Selection of an arm requires reviewing quality alongside speed; no post hoc acceptance threshold is imposed.

## Local checks
`./stage5.sh test` (or `python3 -m unittest discover -s tests -v` with the relevant dependencies). See LOCAL_TESTS.txt for the nine passing local CPU tests. The actual VM assets, GPU loader, model responses, and latency remain untested in this workspace.
