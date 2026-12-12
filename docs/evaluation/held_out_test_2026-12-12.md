# Held-out FineBio evaluation: December 12, 2026

Completed evaluation of the existing specialist-guided execution reconstruction system. This record supersedes prior statements that the official test partition has not been evaluated. No additional training, architecture changes, or checkpoint selection on test scores are authorized.

## 1. Design and provenance

Scientific questions: (1) can the system reconstruct annotated execution on unseen recordings under the existing input/output contract; (2) what changes after correction-supervised continuation; (3) how sensitive is reconstruction to incorrect specialist evidence; (4) do independently aligned specialist predictions provide complementary information?

- Official test partition: 35 recordings, five participants, three nonoverlapping windows per recording (one centered in each chronological third), at most 24 seconds each. Natural selection does not use labels, model predictions or observed model errors. All 105 windows have annotated procedural references. Sampled 2519.0165 seconds of 7350.8435 seconds (34.27%). This is a window-level evaluation, not whole-recording reconstruction or cross-laboratory validation.
- Natural execution is the primary scope. Secondary challenges use the middle window, fixed seed 42, annotation-informed corruption/eligible omission or repetition edits and shared-hypothesis paired views. No replacement for ineligible edits. The four edited base windows are P4_TEST_03_02, 07_02, 13_02 and 14_02. Synthetic edits and remapped cached hypotheses are not genuine newly observed procedural deviations or fresh specialist inference. Shared hypotheses do not imply identical complete prompts.
- Actual conditions: 105 original, 39 prediction corruption (35 ordinary corruptions plus four original-side contrast views), four edited, four combined (edited-side contrast views). Total 152 per model; four exact contrast pairs. Pooled results combine correlated variants and are diagnostic, not a population-weighted natural-execution estimate.
- Inputs: native overview video at 4 FPS, 768 x 576; cached MS-TCN++ procedural hypotheses, ActionFormer atomic hypotheses, independent SOP context and recording-wide step candidates; local atomic score floor .2 and cap 96. No reference-guided inspection clips. Evaluator-only references separate from model-facing inputs. Reference corrections use prior deterministic reliability masks, not a new human visual audit.
- Same correction-first and five-field steps output contract, greedy decoding, context ceiling 65,536 and generation cap 1,408 across VLMs. Frozen base Qwen/Qwen3-VL-4B-Instruct revision b5de4d4fe33c25175f7c795d8926a4915d264377, decoder NF4 quantization, BF16 computation, SDPA. Original environment torch 2.8.0+cu128, torchvision 0.23.0+cu128, transformers 4.57.3, peft 0.18.0, bitsandbytes 0.48.2, accelerate 1.11.0; NVIDIA RTX Pro 6000 Blackwell DC-2-48Q MIG 2g.48gb. Model audit reports zero trainable parameters at inference.
- M0 = frozen quantized base; E0 = Phase IV p4-v1 step 100 (Phase IV E2, before correction-supervised training); E3 = correction-supervised step 396; E5 = correction-supervised step 644. E5 is the final reconstruction checkpoint, E3 the intermediate correction comparison, not a new test-selected winner. E3 added to queue before primary E0/M0 completion. Shared correction prompt is not native to M0/E0 training histories, so differences include output adaptation.
- Actual sequence E5/E0/M0 natural then their expanded evaluations; E3 natural and expanded appended. B0 not separately evaluated on test by user decision; native specialists evaluated independently. Historical B0-relative recovery/rejection/damage diagnostics remain in the original VLM evaluator and must be labeled accordingly.

### Archived inputs and outputs

Authoritative export: `LabCV_Final_Test_Results.tar.gz`, SHA-256 `9140a63d0739997440b441a5bb0f97451cf1583ad65f47dc5c573332b836a6c6`. VM directory `/mnt/disks/labcv/phase4/final-test-v1`. Intended remote backup directory `columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4/final-test-v1/`; remote receipt/VM shutdown not independently verified. Archive includes all raw generations and scores, frozen manifest, input/reference records, source and media receipts, coverage and eligibility records, per-scope/model metrics and model audits. Excludes frame cache, actual video files, weights and executable source. All six dataset hashes checked against frozen manifest; all 608 unique model-case records present, and 420 natural-case records reused byte-for-byte in expanded outputs (not additional generations).

| Artifact | SHA-256 |
| --- | --- |
| Frozen manifest | 8d5414602b75bf0e6657de7f4c319a53ad0fdef32c0c166a6bab8a194736807e |
| Frozen test runner | 904373d2b4bb9a5874b73fb2157bf6d40d00dfa9537519f0f68c3ce62bc7e5fb |
| Frozen config | 0e39145f550ecb640734601f460a97b2de4c9e0026a6d6cad567c591b8222ade |
| Specialist archive | 50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88 |
| E0 adapter weights | f54f293803c7dba8c1fb4ad32cb26577cca474f528668424e67ab867dac5dba2 |
| E3 adapter weights | 752241506504c07de71b8a904e46ad533e70e4f9dca65ea3fa69e58e6c9975c0 |
| E5 adapter weights | cce2e481409437833e6c9a1f213b78c63f3a652c87c89e2ec1a00aa7fb8e1abd |

Source setup package `LabCV_Final_Test_Setup.zip` (external); original source hashes are in frozen manifest. Staging uses official test IDs, source metadata, test annotations, cached specialist archive and original trainer/reference modules. Preparation freezes manifest; inference uses `bash launch.sh evaluate --scope natural --model E5` and `--scope all` for each model; per-case results allow resume and natural reuse. These are reproducibility notes, not authorization to rerun.

## 2. Primary natural execution (105 windows)

Percentages except counts and seconds. Original evaluator, no dropped malformed cases. Step F1 micro-aggregates same-label one-to-one temporal matches. Object and description scores are matched-step reference overlap, not independent object detection or visual factuality. Sequence score is archived normalized edit similarity.

| Metric | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Step F1@.3 | 15.08 | 13.21 | 90.16 | 91.33 |
| Step F1@.5 | 14.53 | 12.61 | 85.25 | 86.09 |
| Step F1@.7 | 12.85 | 10.21 | 74.43 | 76.60 |
| Object F1 | 2.56 | 10.87 | 74.87 | 75.22 |
| Description token F1 | 0.57 | 8.68 | 74.74 | 75.95 |
| Sequence similarity | 10.71 | 7.49 | 90.79 | 92.38 |
| Matched boundary MAE (s) | 0.840 | 0.903 | 0.823 | 0.808 |
| Valid step logs /105 | 28 | 9 | 102 | 104 |
| Full schema valid /105 | 2 | 1 | 100 | 103 |
| Generation cap hits | 32 | 24 | 0 | 0 |
| Enabled correction F1 | 0.00 | 0.00 | 17.35 | 7.82 |

E5: 263 matched steps / 305 predictions / 306 references at .5; precision 86.23%, recall 85.95%. At .7, 234 matched. E5 is 1.92 percentage points below the independently aligned model-visible MS-TCN++ step F1 (88.01%); matching implementations should be reconciled before treating tiny differences as exact. E5 improves structured reconstruction under a shared prompt, but does not demonstrate net procedural localization improvement over MS-TCN++.

Raw-response inspection in the December 12 analysis identified out-of-window intervals, noncanonical objects and malformed correction entries in M0; E0 often generated incomplete or invalid correction-first output. Exploratory relaxed extraction (parseable JSON only, retain label/time, ignore other field validity; optionally clip to requested window) yielded strict / relaxed / clipped step F1: M0 14.53/16.48/30.42; E0 12.61/29.95/29.95; E3 85.25/85.62/85.62; E5 86.09/86.27/86.27. These secondary diagnostics were reported in the analysis conversation, not part of the frozen evaluator; preserve as exploratory, and reproduce from raw outputs before using as definitive report values. The matched-prompt advantage is not a pure perception improvement or an optimized comparison of each checkpoint's own prompting regime.

## 3. Challenge and pooled results

| Step F1@.5 (%) | n | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 105 | 14.53 | 12.61 | 85.25 | 86.09 |
| Prediction corruption | 39 | 8.82 | 13.14 | 68.88 | 66.67 |
| Edited | 4 | 0.00 | 0.00 | 66.67 | 60.61 |
| Combined | 4 | 0.00 | 0.00 | 54.55 | 48.48 |
| Pooled diagnostic | 152 | 12.14 | 11.95 | 79.17 | 78.66 |

| Pooled metric | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Step F1@.3 (%) | 12.52 | 12.35 | 85.50 | 84.94 |
| Step F1@.7 (%) | 10.63 | 9.96 | 68.48 | 68.47 |
| Object F1 (%) | 1.97 | 10.39 | 70.24 | 69.50 |
| Description F1 (%) | 0.45 | 9.38 | 71.18 | 71.25 |
| Sequence similarity (%) | 8.89 | 7.38 | 85.39 | 85.98 |
| Valid step logs /152 | 38 | 14 | 145 | 149 |
| Full schema valid /152 | 5 | 2 | 140 | 146 |

E5 falls 19.42 pp from original to corruption, E3 16.37 pp. These are condition-specific aggregate differences, not paired causal treatment effects (the natural scope has additional windows). All models 0/4 exact contrast pairs both sequences correct, 0/2 reference repeat flags detected. Edited/combined sample counts are extremely small. No claim of reliable deviation detection.

## 4. Explicit corrections and reconstruction-relative diagnostics

Correction operation schema insert/remove/modify/merge/split with from/to occurrences and evidence. Enabled-target matching is separate from the final steps list and from independent visual evidence verification. Pooled targets 339 total, 224 enabled; enabled precision excludes predictions matched to masked references as implemented by the archived scorer. Distinguish all predicted corrections from scored enabled predictions.

| Pooled correction metric | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Enabled precision (%) | 0.00 | 1.56 | 31.03 | 22.39 |
| Enabled recall (%) | 0.00 | 0.45 | 12.05 | 6.70 |
| Enabled F1 (%) | 0.00 | 0.69 | 17.36 | 10.31 |
| Enabled matches /224 | 0 | 1 | 27 | 15 |
| Scored enabled predictions | 16 | 64 | 87 | 67 |
| All predicted corrections | 16 | 65 | 92 | 75 |
| Consistent complete outputs /152 | 0 | 0 | 121 | 125 |

Natural enabled reference count 152; E3 17/44 predictions, E5 7/27. E5 natural correction F1 declines 9.53 pp relative to E3. Pooled enabled correction F1 declines 7.05 pp. Earlier development exhibited the same direction of explicit correction deterioration. The earlier analysis classified 189/224 enabled targets as timing modifications; this is an annotation-derived correction distribution, not the prevalence of actual procedural mistakes. No new manual verification.

The archived VLM scorer internally constructs B0-style deterministic step occurrences from specialist evidence (MS-TCN++ step label/time, clipped to window; ActionFormer overlap association for objects/descriptions). B0 is not a separately evaluated model condition here. These diagnostics are relative to that candidate assembly and do not measure independent perception or causal contribution of ActionFormer.

| Natural recovery diagnostic | E3 | E5 |
| --- | ---: | ---: |
| Recovered /38 unmatched references | 2 | 3 |
| Preserved /268 matched references | 258 | 260 |
| Damaged /268 | 10 | 8 |
| Rejected /35 unmatched candidates | 2 | 3 |
| New unmatched predictions | 11 | 10 |
| Net reference matches | -8 | -5 |

| Pooled recovery diagnostic | E3 | E5 |
| --- | ---: | ---: |
| Recovered /85 | 4 | 5 |
| Preserved /374 | 359 | 358 |
| Damaged /374 | 15 | 16 |
| Rejected /95 | 15 | 16 |
| New unmatched predictions | 17 | 24 |

Recovery may reflect timing changes rather than recognition of a genuinely missing operation. Rejection may reflect displacement, relabeling or incomplete output rather than correct error detection.

## 5. Independent specialist evaluation (CPU)

Source: executed [specialist_analysis.ipynb](https://colab.research.google.com/drive/16SHYu1AIOM-oPmjyo-ZTBTidweQobPjS), December 12. The notebook completed with return code 0, all 35 recordings and 105 natural windows, and saved `LabCV_Specialist_Results_20261212T085737807060Z.zip` under Drive `lab-cv/FineBio_v2_pretrained_models/final_test_specialist_analysis/`. Source package `LabCV_Specialist_Analysis.zip`, input package `LabCV_Specialist_Inputs.tar.gz`; original specialist archive `FineBio_data/results/full_cv_v1/specialists_test_v1.tar` ([Drive file](https://drive.google.com/file/d/15SRWcgJdQoCIvEBo7VL6qMsg5iGXbYaA/view)). Notebook aggregate results inspected; individual exported alignments have not yet been independently joined with VLM results.

| Metric (%) | Full 35 recordings | Raw 105 windows | Model-visible 105 windows |
| --- | ---: | ---: | ---: |
| MS step F1@.5 | 92.65 | 87.87 | 88.01 |
| AF verb+manipulated+affected tuple F1@.5 | 38.22 | 40.60 | 40.84 |
| AF verb F1@.5 | 42.57 | 44.28 | 44.55 |
| AF manipulated role F1@.5 | 41.46 | 43.92 | 44.16 |
| AF affected role F1@.5 | 43.21 | 44.90 | 45.14 |

Full-recording ActionFormer diagnostic confidence-ranked mAP = 33.25% averaged over the documented temporal IoU thresholds. Independent diagnostic evaluation, not exact reproduction of the official benchmark. Atomic tuple has no hand-side component. Frame/segment and atomic tasks differ, so their scores are not equivalent measures of understanding.

Complementarity: associate reference atomic occurrences to reference procedural steps by unique maximum positive temporal overlap, reporting ambiguous ties separately. Match predictions to references independently by class and temporal IoU. This is annotation-conditioned coverage, not an inference-time fusion method, and temporal overlap does not establish functional membership.

| Scope | MS matched steps | MS missed steps | Atomic recall within MS matched | Atomic recall within MS missed | Missed steps with any correct atomic evidence / assessable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full recordings | 504 | 46 | 4534/6916 = 65.56% | 195/344 = 56.69% | 45/46 |
| Raw windows | 268 | 38 | 1859/2681 = 69.34% | 62/114 = 54.39% | 26/36 |
| Visible windows | 268 | 38 | 1857/2681 = 69.27% | 62/114 = 54.39% | 26/36 |

Within model-visible missed steps, 10/36 have all associated atomic references matched, 16/36 partial, 10/36 none; two missed steps have no associated atomic annotation. Evidence filtering loses two matched atomic occurrences in the MS-matched stratum and none in the MS-missed stratum at the evaluated operating point. This does not establish preservation of all useful information or optimal filtering. Correct atomic constituents do not uniquely identify a procedural step.

E5 recovers three missed references overall, despite the available complementary atomic information. A plausible bottleneck is integration of fine-grained evidence into procedural corrections. Exact recovery conditional on atomic coverage requires joining per-step alignments, verifying matching identity and denominators; not yet done. Observational association is not causal proof of using or ignoring ActionFormer/video. No independent visual adjudication of unmatched events.

## 6. Resource and uncertainty notes

| All 152 cases per model | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Generated tokens | 135932 | 114926 | 66718 | 63109 |
| Mean tokens/case | 894 | 756 | 439 | 415 |
| Generation time (s) | 4600.89 | 5385.67 | 3467.25 | 3325.11 |
| Mean generation seconds | 30.27 | 35.43 | 22.81 | 21.88 |
| Cap hits | 57 | 31 | 1 | 0 |

Total recorded generation 4.66 hours, excluding other runtime components; prior analysis reported about 0.42 hours recorded preparation. Wall-clock time and billed GPU time are distinct. Earlier analysis reported peak allocated 10.59 GiB M0 and 12.71 GiB for adapter runs. No new training or inference was performed to document these results.

E5 minus E3 natural differences: +0.84 pp step@.5, +2.17 pp step@.7, +0.36 pp object, +1.21 pp description, +1.59 pp sequence. Exploratory earlier paired recording bootstrap (10,000 resamples) reported approximate 95% intervals of [-0.97,+2.82] pp step@.5, [-1.17,+2.12] object, [-0.79,+3.49] description. These secondary analysis estimates are not in the frozen metrics; reproduce before formal reporting. Recording-level grouping does not account fully for participant dependence (five participants), and challenge variants are correlated. Do not infer superiority from small differences.

## 7. Conclusions and remaining work

- Strong matched-prompt structured reconstruction gains after correction supervision, especially schema compliance, object/description agreement and efficient completion. E0/M0 prompt mismatch and malformed output preclude attributing the entire gain to visual understanding.
- On natural windows E5 retains most correct specialist occurrences but recovers few missed steps; no net procedural localization improvement over the native procedural specialist demonstrated.
- E3 has better explicit correction and challenge reconstruction than E5; E5 slightly better natural reconstruction. This replicates a development tradeoff, not a new test-driven checkpoint selection.
- Complementary specialist evidence exists, but reliable exploitation and genuine visual verification remain unresolved. Synthetic challenges do not establish authentic procedural-deviation detection.
- Preserve all predictions and original test partition. Do not tune on test results or claim this split remains untouched for future model selection. No cross-lab or autonomous full-recording performance established.
- Remaining submission work: exact per-step alignment join, representative visual review, reproducible working demo, final report and video. No further training recommended for the current deadline.

See [prior development results](../phases/correction_supervised/completed_epochs_1_5.md), [cross-phase summary](results_summary.md), [metrics](metrics.md), and [current status](../CURRENT_STATUS.md).
