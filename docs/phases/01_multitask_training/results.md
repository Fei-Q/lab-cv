# [ACTIVE v2.10 empirical record] Lab-CV training attempt 1: status, results and failure analysis

> **Navigation note (2026-12-06):** Historical empirical or preparation record; original evaluation scope retained. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-03_ACTIVE_LabCV_v2.10_Training_Attempt_1_Results.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-03_ACTIVE_LabCV_v2.10_Training_Attempt_1_Results.md). Original status labels below are retained as historical context.

**Date:** 2026-12-03 (ET; recovery and audit artifacts dated December 4 UTC).  
**Status:** Three completed M1 epochs and matched exploratory validation, including recovered epoch-3 generation. This is a dated empirical record, not an architecture decision or authorization to train again. Research version remains v2.10.  
**Parent:** [Consolidated v2.10 plan](design.md), [living roadmap](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md), [December 1 setup handoff](setup_and_specialist_baselines.md).

## 1. Current status and deviations from the original plan

The project has progressed beyond the December 1 pending-GPU baseline. The actual run used an explicitly operator-selected exploratory exception, **not** the originally proposed reviewed/released 500-example M1. Do not retrospectively describe it as the primary study or a formal dataset release.

| Item | Actual status |
|---|---|
| Data integration | Run status reports integrated data staged; train report shows all 500 inspection slots materialized with spatial evidence available, no blocked slots, 75 review-required and zero sft_ready. |
| Training selection | 425 annotation-grounded A/B/C/E/F examples; all 75 D slots TD0001–TD0075 excluded. No review approvals manufactured. |
| Validation | 74 examples (10/10/10/10/24/10 A–F), 24 recordings, unreviewed references and proposed A image substitutions; D lacks adjudicated assessment targets. No release SHA. |
| Feasibility | BF16/NF4/nonpaged AdamW smoke passed per workflow status; actual training and generation demonstrate feasibility of this executed configuration. Full planned P0 coverage not established by this record. |
| T0 | Workflow reports T0, T0 generation and T0 scoring completed; exploratory policy specifies 40 examples. T0 numerical results not included in this audit. |
| M1 | Three epochs completed, 54/108/162 updates; 1,275 microbatches. Ten epochs configured, not completed. |
| Validation recovery | Epoch 3 completed after preserving 71 original responses and generating F08–F10 in fresh GPU process with same checkpoint; zero further optimizer updates. |
| Checkpoint selection | Step 54 (epoch 1) best under existing composite. Step 108 and 162 retain distinct strengths. Monitor patience 5, min_delta 0, two epochs without improvement, early_stopped=false. |
| Test | Exploratory policy excludes test; no held-out test accuracy or final end-to-end log established. |
| Next direction | Stop unchanged training and investigate reliability/evidence use are recommendations, not a user-approved new design. |

### 1.1 Executed configuration

Source: [run-local workflow status](https://drive.google.com/file/d/1DGQOtlAhTLt2pb33Cf8VJ7IazuPxp9_9/view), [actual train config](https://drive.google.com/file/d/16bUNhYH5m_zd1GJXt49hOSHnXxOPDib-/view), [exploratory policy](https://drive.google.com/file/d/1ajPNUXI4BlB3BKeudqhn1n1MqdPxnra7/view), archived run-local code and logs.

| Parameter | Actual or recorded value |
|---|---|
| Base / revision | Qwen/Qwen3-VL-4B-Instruct, b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Starting repository commit | 16966430d03ee0e7e9fe79dbade8bdcfc6b7befd; run-local code subsequently patched and archived separately |
| Method | One shared decoder-only QLoRA, NF4/BF16 configuration; assistant-only token-averaged causal CE, selective logits, no new loss head |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Optimizer | Nonpaged AdamW 8-bit (departure from planned paged optimizer), LR 1e-4, weight decay .01, betas .9/.999, gradient clip 1, warmup .05 |
| Accumulation / seed | 8 / 42; 425 microbatches per epoch, 54 updates including partial group |
| Context / generation | 65,536 token cap (rather than original 32,768 proposal), SDPA, 8,192 max new tokens, generation seed 42 |
| Hardware (recovery workflow) | NVIDIA RTX Pro 6000 Blackwell DC-2-48Q MIG 2g.48gb, 47.6448 GiB visible VRAM, one device, CUDA 12.8, Torch 2.8.0+cu128, capability 12.0 |
| Cache | Decoded RGB cache 40 GiB, reduces repeated media preparation |
| Inputs | Actual task-specific native visual samples, independent CV candidates and expected protocol; B1 removes external evidence, B2/M1 use full evidence. Actual per-example processor grids, frame counts, dimensions, tokens and media hashes in logs; do not substitute provisional visual defaults for measured inputs. |

The saved configuration specifies ten epochs; do not infer that a three-epoch schedule was configured. Step 54 was resumed in a new output directory under migrated training/monitoring code; [resume migration](https://drive.google.com/file/d/1v4nJw2xxHjlzmyunNgwvGvwzBn_SI_WN/view) records same optimizer, scheduler, RNG and training examples, retrospective epoch-1 composite, ten-update rolling recovery interval. Original epoch 3 validation interrupted after 71 responses. [Recovery completion](https://drive.google.com/file/d/15x-pfT30N0Q0oVnei3J28mOa8BSQBngV/view) records three new responses, 71 preserved, no optimizer updates. Recovery lineage records prefix SHA256 458c6eab6e9ece93a20cea5b9d76e32b86a05ce28b47538908cdbc725fe4a00d, adapter SHA256 9dbf0b167884e668a3483f337d7bce4e87b448656e0e5a11fc66bf12b7393d77, optimizer SHA256 5701b4f36b0c7f6b08460e1fe44bc8320054c325edd158bf63448c0b722165f4. All three checkpoint results are from the same training lineage, not independent training replicates. Actual cloud stop state and full checkpoint payload integrity were not independently checked in this documentation pass.

## 2. Matched validation results

All five VLM response sets contain the same 74 IDs. Original strict metrics and recovered semantic metrics must remain distinct. The latter use reference-independent extraction of recoverable records from malformed responses; they measure annotation agreement, not independently adjudicated visual truth. B0 is specialist-only projections on shared capabilities, not a full VLM system. Percentages below are F1 unless specified; N/A means unsupported comparison.

| Metric | B0 | B1 | B2 | M1 ep1 | M1 ep2 | M1 ep3 |
|---|---:|---:|---:|---:|---:|---:|
| A object class | 62.9 | 8.2 | 54.1 | 13.9 | 16.6 | 11.3 |
| A object box@0.5 | 61.7 | 2.9 | 48.0 | 9.3 | 9.0 | 4.7 |
| B complete action | N/A | 0.0 | 2.0 | 45.2 | 48.5 | 55.0 |
| C grounding@0.5 | N/A | 0.0 | 6.3 | 69.6 | 69.6 | 81.5 |
| E verb@0.5 | 41.0 | 1.0 | 2.9 | 56.3 | 47.4 | 29.5 |
| E verb + both objects@0.5 | 38.0 | 0.2 | 1.8 | 48.6 | 42.2 | 26.6 |
| E complete action@0.5, recovered | N/A | 0.2 | 0.8 | 43.0 | 39.4 | 25.6 |
| E complete action, labels/roles ignoring time | N/A | — | — | 64.0 | 64.2 | 41.7 |
| E step@0.5 | 91.1 | 0.0 | 0.9 | 88.9 | 92.0 | 82.6 |
| F step@0.5 | 92.4 | 0.0 | 31.7 | 92.8 | 93.8 | 94.4 |
| Composite v1 | N/A | 7.9528 | 16.1315 | 61.9265 | 61.8527 | 56.7517 |

Large B/C/E improvements versus frozen B1/B2 demonstrate improved task-conditioned structured prediction, but frozen outputs were frequently structurally incompatible. The comparison does not isolate perceptual learning from instruction following or serialization. No confidence intervals, independent replicate seeds, visual adjudication or external-lab generalization are established.

### 2.1 Composite and checkpoint monitoring

Original composite weights: action 35%, temporal 25%, procedure 20%, objects/relationships 10%, compliance 10%. D excluded due to unavailable adjudicated targets; compliance computed over 64 scored-family responses. Raw strict validity over all 74 differs from composite compliance (which combines parse/schema validity).

| Dimension | Epoch 1 % | Epoch 2 % | Epoch 3 % | Weighted change ep3 minus ep1 (pp) |
|---|---:|---:|---:|---:|
| Actions | 60.8939 | 60.6968 | 53.1576 | -2.71 |
| Temporal | 55.2480 | 52.1639 | 49.9449 | -1.33 |
| Procedure | 89.5196 | 90.6125 | 86.5705 | -0.59 |
| Objects/relationships | 7.7273 | 8.5159 | 5.3368 | -0.24 |
| Compliance | 81.25 | 85.9375 | 78.125 | -0.31 |
| Total | 61.9265 | 61.8527 | 56.7517 | -5.1748 |

Actions and temporal terms explain about 78% of decline; shared E predictions affect several terms, so these are not independent capability failures. Raw schema-valid counts across 74: 58/55/50. No validation teacher-forced loss. Step 54 leads step 108 by only 0.0738 pp under this exploratory composite; not a strong superiority claim. Preserve original composite, strict reports and all checkpoints.

### 2.2 E joint reconstruction: concentrated runaway generation

| Quantity (24 windows) | ep1 | ep2 | ep3 |
|---|---:|---:|---:|
| Reference complete actions | 336 | 336 | 336 |
| Recovered predictions | 367 | 365 | 695 |
| Recovered matches | 151 | 138 | 132 |
| Precision | 41.1% | 37.8% | 19.0% |
| Recall | 44.9% | 41.1% | 39.3% |
| Recovered F1@0.5 | 42.9587% | 39.3723% | 25.6062% |
| Strict predictions / matches | 293 / 120 | 365 / 138 | 225 / 118 |
| Strict F1@0.5 | 38.1558% | 39.3723% | 42.0677% |
| Valid responses / cap hits | 21 / 0 | 24 / 0 | 20 / 3 |

Strict scoring paradoxically improves because invalid responses become empty predictions, removing their excessive false-positive denominator along with true positives. Report both, never select a checkpoint solely by strict E F1.

| Example | Ref | ep1 pred | ep2 pred | ep3 pred |
|---|---:|---:|---:|---:|
| E09 | 27 | 42 | 57 | 136 |
| E12 | 20 | 21 | 41 | 138 |
| E15 | 23 | 26 | 31 | 137 |
| E16 | 12 | 20 | 21 | 59 |
| Total | 82 | 109 | 150 | 470 |

Four pipetting-related windows contribute 470/695 (67.6%) of ep3 predictions; remaining 20 windows have 225 predictions for 254 reference events. E09 emits 83 left-hand close micro_tube records versus 3 annotated; E12 emits 60 releases and 53 presses with yellow pipette versus 5/4; E15 emits 69 presses and 67 releases versus 6/6, often alternating at 0.1 s; E16 emits 27 presses and 27 releases on eight-channel pipette versus 2/2. E09/E12/E15 reach cap, E16 has duplicate JSON key. These establish structural instability and are consistent with autoregressive repetition/temporal fragmentation, not proof that every unmatched event is visually false.

Post-hoc common-valid 18 E cases: F1 46.53/47.64/46.63%; 10 of all 24 improve and 14 deteriorate ep1→ep3. Selection on validity is biased and not a deployment policy. Exact dedup alone raises ep3 E F1 only to 29.2%; time-shifted repetitions and missing events remain.

### 2.3 A scene/object generation: persistent failure

| Quantity (10 images) | ep1 | ep2 | ep3 |
|---|---:|---:|---:|
| Reference objects | 349 | 349 | 349 |
| Recovered predictions | 1851 | 1522 | 1937 |
| Exact duplicates | 1129 | 680 | 492 |
| Invalid first boxes | 289 | 287 | 23 |
| Class matches | 153 | 155 | 129 |
| Class + box matches | 102 | 84 | 54 |
| Cap hits | 10 | 9 | 10 |
| Schema valid | 0 | 1 | 0 |
| Class F1 after exact dedup | 28.2% | 26.0% | 14.2% |
| Box F1@0.5 after exact dedup | 19.0% | 14.1% | 6.0% |

A training targets contain 1,828 objects / 50 images (17–49 per image, median 37), 45 annotated relationships across 40 relationship-enabled examples. Validation targets have 28–42 objects/image; ep3 generates ~194/image. Improved box validity does not imply localization accuracy. No checkpoint matches any of nine reference relationships; eight A validation examples request objects and relationships, long lists often prevent relation generation. Stronger B0/B2 object agreement motivates detector-grounded reconciliation instead of independent exhaustive coordinate generation, while retaining missed-object discovery/correction and relational understanding. This is a proposal, not an approved architecture change.

### 2.4 D verification regression and evidence alignment

| Diagnostic (10 D cases) | B2 | ep1 | ep2 | ep3 |
|---|---:|---:|---:|---:|
| Exactly one assessment of queried external candidate | 10 | 9 | 0 | 0 |
| Recovered assessments | 10 | 10 | 39 | 63 |
| Assessments referencing output-local action IDs | 0 | 1 | 39 | 63 |
| Schema valid | 0 | 8 | 0 | 0 |

D01 ep1 references actionformer_atomic_operation_0012; ep3 instead references A001/A002/A003. Candidate reference failure is independent of underlying assessment truth. D excluded from SFT; interference from E's local action IDs is plausible, not causally established. Separate candidate-reference adherence, assessment accuracy, correction and uncertainty; no adjudicated D accuracy.

F generated steps 97/97/98, of which 97/97/97 match supplied MS-TCN++ label with tIoU≥0.5 (one-to-one); both boundaries within 0.1 s: 86/95/75. This demonstrates reconstruction of supplied information, not independent video-based procedural reasoning. B2 A exact class+box candidate equality 122/143 recovered records (many-to-one count), with reduced retention and increased output counts after SFT. Corrected candidate boundaries or missed-event recovery require independent comparison; evidence references do not establish causal visual reliance.

## 3. Training dynamics and runtime

| Family | Examples/epoch | Supervised tokens/epoch | Token share | ep1 CE | ep2 CE | ep3 CE |
|---|---:|---:|---:|---:|---:|---:|
| A | 50 | 80520 | 23.72% | .4049 | .3348 | .3079 |
| B | 75 | 3825 | 1.13% | .1665 | .0696 | .0688 |
| C | 75 | 3238 | 0.95% | .4385 | .3072 | .2953 |
| E | 150 | 208340 | 61.36% | .1462 | .1090 | .1018 |
| F | 75 | 43592 | 12.84% | .1954 | .1616 | .1554 |
| All | 425 | 339515 | 100% | .216881 | .170749 | .159046 |

All 1,275 actual microbatches contribute. Overall loss declines 26.7%; A/E constitute 85.08% of supervised tokens, B/C 2.08%. Example shares (11.8/17.6/17.6/35.3/17.6%) differ from token shares. CE sums are normalized by supervised tokens within each accumulation group; corpus shares are **not exact gradient weights**. Teacher forcing predicts each token given correct preceding targets, whereas autoregressive inference conditions on generated tokens. Long repetitive schemas can amplify mistakes and failure to terminate despite declining training CE. Exposure bias, memorization and task interference remain hypotheses; no validation CE or controlled intervention.

| Timing (minutes, rounded; sum of logged phases, not total VM billed time) | ep1 | ep2 | ep3 |
|---|---:|---:|---:|
| Training forward/backward | 97.0 | 97.0 | 97.0 |
| Training input prep | 99.4 | 1.3 | 1.1 |
| Validation input prep | 18.6 | 0.2 | 0.2 |
| Validation generation | 84.1 | 79.8 | 98.1 |
| A generation alone | 54.7 | 49.8 | 54.0 |

Warm decoded RGB caching nearly eliminates repeated media preparation. Runaway A outputs alone cost ~50–55 min per validation epoch; ep3 E generation also increases to 34.6 min from 22.4/21.8. Improving generation reliability can reduce expense without reducing scientifically relevant resolution, FPS or context.

## 4. Evaluation limitations and validity boundaries

- Strict invalid-to-empty policy removes excess predictions; recovered evaluator can credit otherwise unusable outputs, accepts duplicate keys implicitly and does not enforce clip upper interval bound in all semantic interval checks. Preserve both scores and original raw failures.
- Composite mixes correlated E metrics and overlaps parsing/schema penalties. Some matching ignores ordering; reference agreement does not measure all temporal reasoning. D lacks assessed targets. B/C ten cases each; A nine reference relationships; 74 cases share 24 recordings. No independent population-level inference.
- Annotation-grounded training and validation are not visual adjudication. Unmatched does not equal hallucination; annotated does not guarantee visibility. Raw videos were not in CPU audit. High procedural agreement can reflect specialist reproduction, not independent comprehension.
- Frozen baselines' schema mismatch confounds semantic improvement. B0 unsupported fields are N/A. No claims of trained backbone superiority, generalization, independent procedural inference, final execution-log reliability, or test performance.
- Existing score remains historical. Proposed separate layers: semantic recognition; temporal boundaries/concurrency/order; procedural sequence/reconstruction; structural reliability/termination/references; evidence utilization (retention, correction, supplementation); evidence-grounded correctness and uncertainty; computational performance. Any changed evaluator needs versioning and prospective fixed policy.

## 5. Interpretation and proposed research direction (NOT approved)

The supplied follow-up recommendation retains Qwen and existing specialists, suspends unchanged M1 training, and investigates representation and task interference rather than attributing results to backbone failure. Preserve earlier v2.10 shared-adapter baseline as historical control. No new architecture, experiment, spending, or model change is authorized here.

1. **Phase I, checkpoint diagnostics without retraining (proposed):** controlled constrained decoding/repetition controls and termination; compare existing verbose JSON vs compact tuples, candidate-linked records and separated action/procedure outputs. Grammar constraints prevent syntax errors but not semantic repetition; bounds must not use validation ground-truth counts. Test natural-language scene descriptions/description-first extraction. Compare full video+CV+SOP, video-only, specialist-only, video+CV, video+SOP, CV+SOP; omissions induce distribution shift relative to full-evidence SFT, so interpret cautiously. Review incorrect/missing specialist candidates to assess visual correction, copying and introduced errors. Optimize on separate train-recording development diagnostics, preserve official test split.
2. **Phase II, training redesign (proposed):** compare compact targets/simple contracts, example-normalized loss (mean of per-example token CE), family-balanced loss (weighted mean of family-specific example losses; justify weights), and task-specialized vs shared LoRA. Retain same base model, visual sampling and adapter settings initially to isolate changes. Include adjudicated verification supervision and consider evidence dropout; expand natural-language and open-ended scene/interaction tasks. No assumption that separate adapters outperform shared. LR/rank/epoch sweeps low priority until mechanisms understood; backbone replacement deferred. The supplied proposal calls sequential candidates M2 (compact), M3 (plus balanced loss), M4 (specialized); these are provisional labels, **not** the earlier v2.10 M2 auxiliary-head definitions, and must be reconciled before adoption.
3. **Phase III, integration (proposed):** specialist candidates plus common VLM backbone with scene, action/temporal, verification adapter responsibilities; temporal action graph containing entities, events, relations, evidence; procedural reasoning; execution log. Deterministically construct IDs, overlaps, ordering and final serialization where possible. Compare graph-based composition vs direct generation on recording-level reconstruction. Specialist hypotheses remain revisable, never oracle truth. Adapter number, decomposition and interface open. Preserve broad scope (objects, states, concurrency, procedural deviations, uncertainty, external generalization and streaming).

```mermaid
flowchart TD
 V[Lab video] --> S[Spatial and temporal specialists]
 V --> Q[Shared Qwen backbone]
 Q --> A[Scene adapter]
 Q --> B[Action and temporal adapter]
 Q --> D[Verification adapter]
 S --> G[Temporal action graph]
 A --> G
 B --> G
 D --> G
 G --> P[Procedural reasoning]
 P --> L[Evidence-grounded execution log]
```
Proposed architecture sketch from supplied follow-up, not implemented or agreed. Additional evaluation priorities: repeated/concurrent/dense events, object multiplicity/similar equipment, specialist errors/omissions, deviations or actions outside SOP, partial visibility and genuine ambiguity. Retain step 54 for joint reconstruction/verification, 108 for E procedural/compliance/object class, 162 for focused recognition/grounding/F steps; don't treat post-hoc per-task checkpoint selection as unbiased final performance.

## 6. Reproducibility and source inventory

Primary source: [LabCV_epochs1-3_CPU_audit.zip](https://drive.google.com/file/d/1vaEjblMDGgaEj5pLHrHG_vOuaaEYH2G4/view) in [supplied Drive folder](https://drive.google.com/drive/folders/1whTwXErtped1YijEMXWuFv2onRCFN-YX), 2,139,666 bytes, 54 files, SHA256 29a3f3833b82af3a56f9844e23f36ab8e746e3ce2e3f17591e6cfbe2cb0edf0a. This documentation pass retrieved the ZIP, checked CRC and all 53 listed member SHA-256 digests (all match), and inspected saved analyses, logs and run metadata. The prior CPU analysis reports successfully running both scripts and reproducing the three saved semantic composites to 1e-12, checking reference/response hashes and the preserved prefix. This documentation pass did not rerun the audit scripts, GPU inference, original strict evaluator, B0 or inspect raw video. No new experimental results or formal releases created.

Run links:
- [Recovered ep3 run and checkpoint provenance](https://drive.google.com/drive/folders/1KvzDDUkcfKIKDTImlbtPzXEBl42QgR1E); [ep3 validation](https://drive.google.com/drive/folders/1Eh31LucX9AioaeNBhWI1RQFXwcyXFEwx); [ep2 validation](https://drive.google.com/drive/folders/1S3KV4w8bt1dk9IZlbnO9c0EYlea6YRyX); [ep1 retrospective score](https://drive.google.com/drive/folders/1tkSur-Ra-QBraBhHb3WyxnqnQXaTuHMx).
- [B1](https://drive.google.com/drive/folders/1azbzrcLeVj4WmXCLodRDcGKMfPQECM0f), [B2](https://drive.google.com/drive/folders/1BGZq5g76FmoJecqosEwXdyoc4TZOhJxU), [validation data](https://drive.google.com/drive/folders/1o1HY6Ohi5SaO50dcrnGOq7MWVlKdw4gW), [train500 inspection data](https://drive.google.com/drive/folders/1n5CGDu9h83BkTL6dMWmxtnIzZef3PER-), [run-local source](https://drive.google.com/drive/folders/1iuUmp-a8hI6TmYtZOtD3LIhU-7vPGdNw). Run-local source differs from GitHub preparation snapshot; do not silently assume they are identical.
- Dataset SHA256 from workflow: train examples dae24d25c058492f72ad5dc4e319184b83765044e2f4bc7fccf31381b8f80842; train evidence 5848a11e308f4801d43f28ef5c3527bc1ffb3271e5363d2a89ce6f4e7198df24; train source manifest 659ed3543e6dcf5601cf8c8e105abbd3a8797730668b13b57377a9686797fb76. Valid examples 70340c81065b02cc75e7652f157319c2caf2a06d7607d756e026e6141a145091; valid evidence 7836f7b8556fce7184cec67868431f1a6ff8cd75e69ec466175328ff53ff0973; valid source manifest 058bd67aa159bf3b930bda448f102ad3d5c7460066baa885bcc45df8a74d7419. Semantic evaluator a25332288977137fe8bb72abd21c90ede7c86ace2b5e7fa40c93bae16f3704f4.
- Audit bundle contains README, SHA256SUMS.json, compare.py, audit_evidence.py, archived evaluators and run-local train/infer/data/render code, raw B1/B2/epoch responses, original strict and semantic metrics, B0 report, training targets and validation evidence, full microbatch/update logs, monitor state, recovery lineage and original partial manifest. Derived tables: composite.csv, all_metrics.csv, case_metrics.csv, case_diagnostics.csv, family_diagnostics.csv, paired_example_changes.csv, paired_subsets.csv, dedup_sensitivity.csv, train_loss.csv, target_structure.csv, evidence_alignment.csv, E_action_signature_counts.csv, recomputed semantic JSON. Saved strict reports/B0 reused, not independently regenerated.

Reproduction of prior CPU analysis (not a new execution instruction): extract archive, enter LabCV_CPU_audit, run python compare.py and python audit_evidence.py (NumPy, SciPy, pandas). Preserve originals. Supplied conversation exports: "Assess test prep status.pdf" (13 pp, comparative evaluation, tables and failure analysis) and "Assess test prep status (1).pdf" (3 pp, proposed next research direction). No user approval of the proposed redesign is present in these exports.

**Remaining documentation/verification gaps:** full setup chronology, original P0 and T0 reports, per-epoch hardware/actual total resource cost, actual final VM state, full archive/checkpoint payload and full-split dense receipt verification, approval of validation image substitutions, visual supervision and release, final test evaluation. Do not infer these from successful exploratory training. No code changes, dataset modification or new compute authorized by this record.
