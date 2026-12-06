# LabCV / SteMy: Phase IV counterfactual execution reconstruction training

> **Navigation note (2026-12-06):** Historical design or setup record; superseded for immediate implementation. See [current status](../../CURRENT_STATUS.md). Original dated file: [`docs/decisions/2026-12-05_LabCV_Phase_IV_Counterfactual_Execution_Training_Plan.md`](https://github.com/Fei-Q/lab-cv/blob/4743d3627478e852dd88bae10aa9f3f7e8e74fbb/docs/decisions/2026-12-05_LabCV_Phase_IV_Counterfactual_Execution_Training_Plan.md). Original status labels below are retained as historical context.

**Date:** December 5, 2026 (ET)  
**Status:** Agreed research direction; proposed implementation and numerical settings. Documentation only. Dataset construction, repository code changes, GPU execution and expenditure are not initiated by this record.  
**Predecessor:** [Phase III training and execution plan](../03_execution_reconstruction/design.md).  
**Main roadmap:** [ACTIVE v2](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_PROCEDURE_CONDITIONED_CV_QWEN_TRAINING_ROADMAP.md).  
**Working designation:** Phase IV / P4, a new versioned continuation of the completed Phase III execution adapter. The term Phase IV is a documentation convention, not a new architecture.

## 0. Executive decision and scope

Continue the existing specialist-assisted VLM architecture. Prioritize a broader, error-enriched training distribution, a minimal execution-log representation and selective visual inspection rather than adding another learned temporal segmentation, reliability or planning component. Complete a defensible offline recording-to-log system within the existing course-project deadline (approximately December 12). Keep the longer-term goals of independent visual understanding, procedural verification, online operation and generalization alive.

The primary scientific questions are:

- RQ2: Can a domain-adapted VLM recover and correct missing, repeated, merged, misclassified or mistimed specialist hypotheses while retaining correct ones?
- RQ3: Does supplying original footage alongside unreliable specialist evidence improve actual execution reconstruction and distinguish machine prediction errors from deviations in the observed procedure?

Independent visual observation (former RQ1) is deferred as a primary training objective. No separate observation-only adapter or required independent visual pass. The system must not infer that an expected operation occurred simply because the SOP requires it.

### 0.1 Decision register

| Agreed direction | Status / qualification |
|---|---|
| MS-TCN++ and ActionFormer retained, optional existing DETR where available | Frozen replaceable specialists; no new specialist training required |
| Single Qwen-based verification and documentation task | No A–F multitask revival, no standalone atomic detector objective |
| Existing architecture A retained | Deterministic evidence organization and one local multimodal VLM request; no mandatory text-only VLM planner |
| Architecture B, a unified hierarchical temporal network | Deferred potential replacement for existing specialists, not an additional stacked refiner |
| Architecture C, learned reliability/routing | Deferred unless simple rules and VLM inspection demonstrably insufficient |
| Paired candidate corruption and edited-video omission/repetition | Agreed direction; exact perturbations, counts and edit eligibility provisional |
| Five-field named JSON | Agreed; flags encouraged vocabulary, not closed taxonomy |
| Automated preparation | Agreed; no requirement for exhaustive manual annotation; structural preflight, limited spot-checks where feasible, retrospective audit |
| Warm-start Phase III E3 | Preferred; fresh optimizer, fixed backbone/LoRA; exact settings provisional |
| Multiscale visual input | Recommended working policy below; processor feasibility and measured resource requirements govern final configuration |
| OpenAI API / larger hosted model | Optional comparator, not required; no paid calls or external footage transfers authorized |

## 1. Empirical rationale

### 1.1 Historical results

[Phase II results](../02_visual_only_training/results.md) document weak independent visual perception: trained dense action complete-tuple F1 21.70% untimed and 3.45% at tIoU 0.5, object category collapse, and stereotyped temporal grounding comparable to a training-median prior. The [November 27 zero-shot 8B study](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_pilot_v2_20261126/2026-11-27_ZERO_SHOT_PILOT_FINDINGS.md) and [4B screen](../../../experiments/qwen3vl_comparisons/findings/qwen3vl_4b_20261127/2026-11-27_4B_A0_B0_FINDINGS_AND_DECISION.md) are exploratory and do not establish intrinsic model-size limits. Dense short clips, higher FPS and description-first prompting did not alone solve the tested recognition tasks.

Phase III execution-v1 completed on the GPU VM in run-v2: 150 train and 15 validation windows, three epochs, 57 optimizer updates, final checkpoint step-00057. Results below are the reported metrics from the exported Execution_v2_results.tar.gz and prior CPU-side discussion; the private archive is not committed here. These are local-window development metrics, not held-out test or full-recording results.

| Metric (%) | B0 deterministic specialist assembly | M0 frozen Qwen | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|---:|
| Step F1@0.3 | 90.57 | 0 | 78.00 | 89.52 | 89.52 |
| Step F1@0.5 | 88.68 | 0 | 76.00 | 87.62 | 87.62 |
| Step F1@0.7 | 69.81 | 0 | 54.00 | 74.29 | 76.19 |
| Object F1 | 70.38 | 0 | 58.97 | 69.91 | 70.32 |
| Description token F1 | 64.70 | 0 | 51.86 | 62.21 | 62.18 |
| Strict valid responses | 15/15 | 0/15 | 11/15 | 14/15 | 14/15 |

M0's zero scores were dominated by output contract failures and do not establish zero semantic understanding. E3 had the same step-label sequence as B0 in 14/15 cases, no newly recovered step occurrences, and largely unchanged timestamps. It filtered some objects correctly, but also removed correct objects. An illustrative failure merged two annotated pipetting occurrences; another attributed subsequent centrifuge operations to the preceding wash-buffer step. Prior analysis found 242/247 generated operation clauses corresponded exactly to local ActionFormer phrases under normalized string matching. This does not establish whether those phrases describe visually observed truth. The prior targets capped unique atomic tuples and systematically supplied result:null, and excluded annotation-negative windows. These choices limited repetition, outcome and rejection supervision.

The previous sampling policy used 16–32 separately timestamped images, with uniform and candidate-guided sampling, median effective rates approximately 0.89/1.03 FPS train/valid. Historical Phase II used video-oriented inputs, including nominal 4 s at 8 FPS and 16/30 s at 4 FPS. The historical [J0/H0 experiment](../../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md) planned 187 overlapping VLM calls for one ~170 s recording and was prohibitively slow in that setup. These facts motivate one contextual call per window and selective dense sampling, not an independent dense pass.

Interpretation: existing specialists are useful; Qwen can learn structured assisted reconstruction but has not demonstrated independent verification or reliable missed-step recovery. More identical epochs are not the preferred intervention. The hypothesis that the training distribution encourages copying is plausible, not causally established.

## 2. Architecture and interfaces

```mermaid
flowchart TD
    V[Original laboratory video] --> A[ActionFormer atomic hypotheses]
    V --> M[MS-TCN++ step hypotheses]
    V --> D[Optional existing DETR]
    A --> I[Deterministic timestamp alignment and window selection]
    M --> I
    D --> I
    V --> S[Sparse full-window coverage and optional dense clips]
    I --> S
    I --> Q[Single Qwen3-VL adapter]
    S --> Q
    P[Independent SOP] --> Q
    Q --> L[Deterministic recording-level reconciliation]
    P --> L
    L --> O[Five-field execution sequence]
```

I3D or other existing feature extraction remains upstream of the specialists as required by their checkpoints. Cache reuse is permitted; distinguish cache-backed evaluation from fresh-video end-to-end evaluation. Do not add FACT as a simultaneous temporal specialist, a new three-head step-refinement network, learned reliability model, independent VLM observer or mandatory planner. Retain original specialist predictions and provenance, including alternatives and gaps. Adapters must consume stable typed evidence contracts so a later unified hierarchical model can replace the specialists rather than duplicate them.

Organize candidates by recording time and temporal overlap, retain independent source IDs, original scores (uncalibrated), labels, intervals, coverage and uncertainty. Associate atomic hypotheses with overlapping procedural candidates without claiming semantic membership. Preserve unassigned activity. Supply the SOP separately; it is normative and not a reference execution. Include compact recording-wide candidate context and relevant local evidence without transmitting redundant lengthy descriptions. No reference labels or edit metadata at inference.

Use one model invocation per local window initially. Reconcile overlapping outputs deterministically, preserving separate same-label occurrences where supported, and mark unresolved conflicts instead of blindly merging. A missing required step is a recording-level assessment, not a conclusion from one local window. No mandatory global visual pass or text-only VLM planning stage for this revision. Routing can be based on gaps, inconsistent temporal boundaries, unassigned actions and ordinary transitions; additional learned routing requires evidence of incremental utility.

## 3. Dataset construction

### 3.1 Sources, diversity and splits

Reuse original FineBio recordings, procedural annotations, atomic action annotations, independent SOP mapping, and cached genuine MS-TCN++/ActionFormer outputs; optional DETR only when its coverage and timestamp mapping are sound. Preserve official 161 training / 30 validation / 35 test recording splits (local available subset may differ). All derivatives and overlapping windows of one source recording stay in its split. Preserve participant separation where applicable, audit recording and participant IDs, and leave test data untouched. Select training demonstrations only from train.

Start from the prior 150 training windows and 15 validation windows; audit diversity and augment underrepresented protocols, step labels, participants, durations and occurrence counts using eligible train recordings. Do not assume 150 is the final number of unique base clips. Select examples with actual natural specialist disagreement as well as routine evidence. Include adequately covered candidate-negative/annotation-negative regions, but do not label unannotated activity as definitely absent. Vary event positions and include multiple occurrences to reduce temporal priors. Verify complete versus clipped occurrences and flag evaluation boundary fragments consistently.

Report source coverage, unique clips, unique recordings, participants, protocol distribution, label frequencies, actual frame counts, source split, natural versus synthetic disagreement, variants per source, and model-visible tokens. Avoid overweighting a few clips with many derivatives. Preserve the original manifest, annotations, previous experiment code/configurations and raw predictions unchanged.

### 3.2 Paired counterfactual design

Two different interventions must be distinguished:

| Condition | Video | Candidate evidence | Reference target |
|---|---|---|---|
| Original | Original | Genuine cached predictions | Annotation-derived execution |
| Prediction corruption | Same original | Intentionally modified | Same execution |
| Synthetic execution deviation | Edited source intervals | Remapped/simulated evidence | Edited execution |
| Combined | Edited | Remapped and intentionally corrupted | Edited execution |

For SOP A → B → C, pair original footage A B C with evidence A C (recover B), and edited footage A C with the same evidence A C (do not hallucinate B). Also pair original and edited footage with equivalent positive hypotheses for B. Repeat variants may show A B B C versus one predicted B. A repetition is not automatically a violation; compare occurrence count and protocol allowance separately. Matching candidate labels alone is not necessarily exact matching of all metadata; control timestamps, durations and other textual cues where feasible, and document remaining differences.

Tentative mixture over materialized training records: 25% original, 35% prediction-corrupted original footage, 25% edited execution with simulated evidence, 15% edited plus corrupted evidence. These proportions are suggestions, not fixed user-authorized counts. Majority modified examples preferred, retain substantial unmodified inputs to protect correct-prediction retention. Generate multiple versions per underlying clip, sharing media where possible; rotate or sample variants rather than multiply every epoch's workload indiscriminately. Prior suggestion of up to 600 variants from 150 base windows is illustrative, not a committed dataset size or compute budget. Natural specialist errors can occur in any unmodified condition.

### 3.3 Candidate perturbations

Prioritize deletion of a whole occurrence, false insertion/splitting, merging consecutive same-label occurrences, plausible label substitution, boundary shifts, omitted atomic hypotheses, cross-step misassignment and plausible object substitutions. Maintain realistic time ranges, candidate score distributions and source semantics. Preserve the true target for original-video variants. Remove all redundant information that reveals deleted hypotheses (global/local candidate lists, derived summaries, objects, overlap associations). Do not expose synthetic markers or use the reference to route inspection. A source-wide dropout is auxiliary and not a dominant training condition; the aim is assisted verification, not specialist replacement.

For a paired experiment, hold the visual input constant across candidate-only variants, including sampling times and resolution. If a future routing experiment changes the selected frames in response to corrupted evidence, record that separately. Generate plausible transformations on genuine predictions; if reference-seeded hypotheses are used for a controlled diagnostic, explicitly label them in provenance as simulated, not genuine outputs. Avoid exposing reference labels through the input builder.

### 3.4 Video editing and timestamp remapping

Initially prioritize conservative omission and repetition of complete annotated occurrences. Reordering is lower priority and only eligible when semantic continuity is defensible; do not make arbitrary rearrangement or synthetic video generation required. Build a piecewise source-to-edited timeline, with segment occurrence IDs so a repeated source interval maps to distinct edited occurrences. Use decoded presentation timestamps, account for video timebase and cuts; half-open intervals [start,end). Encode actual edited video or a deterministic virtual clip manifest that produces exactly the same frames, with physical materialization where needed. Record explicit source intervals, output intervals, edit type, seed, media hash, source frame indices/PTS, and transformation version.

For every retained source segment [a,b) placed at output offset o, intersect each annotation/candidate interval with [a,b), then map endpoints x to o+(x-a). Drop empty intersections. Duplicate intervals for repeated segments, keep distinct occurrence IDs, preserve native labels and laterality/object roles in metadata. Track cut-clipped events and avoid incorrectly combining fragments across edits. Remap spatial observations by timestamp and frame identity; never fabricate boxes, tracks or object state labels. Recompute affected derived evidence and target intervals. Validate decoded durations, bounds, monotonic ordering and reference-to-frame mappings. Do not overwrite FineBio.

For omitted reference steps, keep SOP unchanged. Annotate the edited execution with the omitted occurrence and its context as synthetic provenance; represent missing required steps only where full relevant coverage and protocol mapping justify it. Repeated clips yield additional reference occurrences. Do not label permitted repetitions as failures. Preserve source video and original targets.

Transform existing cached specialist outputs by the same mapping for initial synthetic examples to avoid rerunning costly inference. These are SIMULATED specialist predictions for edited videos, not measured model outputs on those videos. Model responses to actual edited footage with freshly run specialists are a separate optional evaluation if resources permit.

Editing can produce unrealistic discontinuities (hands, tube position, liquid level, camera motion), impossible state transitions or missing causal prerequisites. Automated constraints: complete intervals where feasible, sufficient surrounding context, avoid cuts through important atomic operations, check label/protocol order and object continuity from available metadata, reject severe structural problems, record reasons. Editing quality and biological plausibility cannot be guaranteed programmatically. Include matched sham cuts or equivalent encoding controls where practical to detect edit-artifact shortcuts. Synthetic deviations are not evidence of recognition of genuine human mistakes or biochemical outcomes. Do not treat a video splice as a physically executed laboratory experiment.

## 4. Visual input and processing order

Recommended initial settings (not optimized or frozen):

| Setting | Proposed default |
|---|---|
| Full-frame resolution | 768 x 576, preserve aspect ratio |
| Reconstruction window | 15–30 s, ~3 s overlap; adjust for long steps and boundaries |
| Uniform overview | 1 FPS throughout window |
| Dense inspection | Optional 1–2 native video clips at 4 FPS, 4–8 s each |
| Total visual input | At most 64 frames per request, including all overview and dense frames |
| Qwen calls | One per window initially |

First align existing predictions. Then form overlapping windows across the recording, including gaps and background. Sample the overview independently of reference labels; allocate optional dense footage around plausible conflicts, gaps, unexplained atomic activity and transitions. Supply timestamped overview images and native dense video segments together if the processor handles this reliably; otherwise use timestamped images or separate regularly sampled segments with correct timing. No fictitious uniform FPS over disjoint samples. Keep recording-relative timestamps and explicit clip offsets. Deduplicate overlapping frames where possible. If the cap would be exceeded, retain full-window coverage and shorten or downsample lower-priority dense clips. Validate actual visual tokens, PTS, temporal patching/padding, image/video counts, processed resolution and GPU memory before full training. Nominal FPS is not proof of observability.

For a missed event outside a specialist candidate, window coverage makes inspection possible but does not guarantee that it appears in any sampled frame. Do not assume a sparse pass is exhaustive. Dense coverage is optional within the same unified task, present in both training and inference. No additional VLM observation pass.

## 5. Minimal output schema and supervision

Use a top-level steps array with exactly five named fields per occurrence, optionally abbreviated consistently in a versioned schema if necessary. Use recording-relative seconds. Illustrative schema:

```json
{
  "steps": [
    {
      "step": "add_wash_buffer",
      "time": [12.5, 24.0],
      "objects": ["pipette", "micro_tube"],
      "desc": "Added wash buffer to the tube.",
      "flag": "pass"
    },
    {
      "step": "spindown",
      "time": null,
      "objects": null,
      "desc": null,
      "flag": "missing"
    }
  ]
}
```

The example is illustrative, not a reviewed training label. For observed occurrences use a label, finite interval, involved object list, concise description and a flag. Use null for unavailable fields rather than fabricating evidence. Missing records have null time/objects/desc and appear in the appropriate procedural position after recording-level reconciliation; distinguish actual missing versus not observed/insufficient coverage. Do not invent times for absence. Multiple occurrences of the same step remain separate. If window clipping matters, retain it in external metadata and deterministic assembly, rather than add mandatory model-output fields.

Encourage flag terms pass, fail, repeat, missing, uncertain; allow natural-language qualifications (e.g. "repeat; permitted by SOP", "uncertain; transfer obscured"). They are not closed categories. Pass means agreement with observable requirements, not scientific success; fail requires a supported procedural violation. A machine-prediction correction is not a human execution failure. Use null or an appropriately qualified flag for unavailable correctness supervision; do not automatically mark all reference steps pass or all model disagreements fail. When repeat/missing labels are mechanically known from edits, still distinguish synthetic execution structure from genuine observed correctness. Infer protocol-level missing only when coverage and required occurrence identity support it; otherwise report not observed/uncertain. Use deterministic comparison for candidate differences, not verbose error records. No separate result, issues or verification fields. Visible consequences may be included concisely in desc, with no assumptions about liquid volume, reagent identity or biochemical outcomes.

Derive step identity, intervals, object membership and descriptions from available annotations. Preserve meaningful repeated actions, avoid collapsing all identical tuples into one, and avoid arbitrarily long exhaustive atomic lists. Keep text concise and avoid converting annotation-inferred effects into observed claims. Distinguish annotation-derived supervision from visual adjudication. Optional correctness labels without reliable supervision should be omitted from the loss where practical or represented explicitly as unknown; document the actual strategy. Retain source and edit provenance outside generated JSON.

## 6. Automated preparation and quality control

The preparation pipeline should run predominantly on CPU against source footage and caches already on the VM/Drive. Automate source inventory, diversity audit, window selection, edit eligibility, edits and time maps, annotation transformations, candidate perturbations, frame sampling, target building, verification and versioned manifests. Reuse source media and cached visual preprocessing across variants; avoid duplicate physical files when safe. Do not require hundreds of manually reviewed clips. Use resumable stages with per-record receipts and deterministic seeds; preserve prior results. Do not initiate paid compute or transfer media externally without approval.

Before launch: verify asset hashes and coverage, split integrity, timestamp alignment, no missing labels/invalid intervals, nonempty reference where appropriate, intended perturbation actually changes candidate-reference agreement, global/local consistency, no reference leakage, occurrence counts and repetition preservation, token lengths, flag supervision availability and sample/recording diversity. Produce summary tables and a sample preview manifest. Limited spot-check (~8–12 base clips if feasible) is recommended, not exhaustive review; prioritize edit joins, omissions, repetitions and negative examples. User prefers automation and limited manual effort. If spot-checks are deferred, record this explicitly and limit claims accordingly. Structural failures block training; weak semantic supervision is a disclosed limitation, not a reason to fabricate ground truth.

After training, audit a mixture of random, corrected, damaged, failed and visually ambiguous cases. Review original and edited footage, not just model output or annotations. Independently version corrections without overwriting source references. A retrospective audit can reveal flaws but does not retroactively turn the training labels into visually verified truth; keep both original and revised evaluation versions and disclose post hoc choices.

## 7. Model training and resource management

Preferred initialization: Phase III E3 adapter at /mnt/disks/labcv/execution/run-v2/checkpoints/step-00057/adapter (recorded remote backup receipt; verify weights and config before use). Preserve E3 and all previous checkpoints unchanged; create a new run directory with distinct remote backup destination.

| Parameter | Proposed initial configuration |
|---|---|
| Backbone | Qwen/Qwen3-VL-4B-Instruct, same pinned revision b5de4d4fe33c25175f7c795d8926a4915d264377 |
| Quantization | Existing NF4/BF16 setup |
| Vision encoder | Frozen |
| LoRA | Existing decoder modules, rank 16, alpha 32, dropout 0.05 |
| Optimizer | Fresh optimizer/schedule, not resume old optimizer state |
| LR | 5e-5 tentative continued-adaptation setting |
| Effective batch | 8 initial reference setting; verify memory and token budget |
| Epochs | 2 initially, optional third subject to validation and explicit budget |
| Objective | Assistant-only supervised generation of corrected execution records; termination supervision |
| Checkpoints | Every 5 optimizer updates and each epoch, subject to measured storage cost |
| Eval | Fixed matched development screen per epoch; full matched evaluation after selection |

Exact sample counts, variant sampling, training schedule, generation ceiling, loss weighting, total tokens, runtime budget and compute allocation require confirmation after CPU inventory and processor feasibility test. A combined intervention (data, flags/schema and visual representation) cannot isolate which individual factor caused any improvement. E3 remains baseline. Warm-start may inherit copying biases; fresh LoRA is a later alternative if needed, not another required run.

Prior Phase III logged ~79 min optimizer-update time for 450 example presentations (about 10.5 s/presentation), excluding preprocessing, evaluation and other overhead. New clip representations and variants can change per-example cost; shared decoding is not equivalent to shared forward/backward computation. Estimate from actual measured throughput and input lengths; no promised runtime. Avoid unattended job failures: preflight manifest uniqueness, confirm process alive and progressing before leaving; monitor process/PID, heartbeat age, stage, elapsed/remaining time, examples/updates/epoch, loss, token counts, GPU/host resources, validation metrics, traceback and checkpoint/backup receipts. Report explicit failure or stale status; do not confuse saved status with live process. Save frequent checkpoints, verify remote backup and preserve raw logs. Runtime cap does not stop the VM unless an explicitly authorized shutdown mechanism exists. No automatic paid infrastructure changes.

## 8. Evaluation

Maintain Phase III B0 and E3 as historical controls, and compare on the same new inputs where compatible; original schema/prompt mismatch is a confound, so use deterministic field projection or separate format diagnostics rather than silently rescore invalid outputs. Frozen Qwen optional matched reference. New trained checkpoint provisional designation P4 (avoid confusing it with Phase III E3).

| Condition | Purpose |
|---|---|
| Original recordings, genuine evidence | Preserve ordinary performance |
| Original recordings, held-out corrupted evidence | Correct machine errors |
| Matched edited omissions/repetitions, simulated evidence | Distinguish synthetic actual execution deviations |
| Edited videos + corrupted evidence | Resist both SOP and candidate shortcuts |
| Selected original/corrupted inputs without video | Estimate text/prior contribution; distribution-shift diagnostic |
| Same/similar hypotheses with contrasting footage | Test visual sensitivity |
| Complete recording inference | Chronological coverage, occurrence reconciliation, final log usability |

Report step F1 at tIoU .3/.5/.7, object precision/recall/F1, sequence edit similarity, occurrence counts, boundary errors, schema validity, termination and generation cap separately. Report correction rate among initially wrong candidates, damage rate among initially correct candidates, missing occurrence recovery, false-positive rejection, repeat count/split/merge accuracy and true synthetic omission detection, with explicit denominators. Distinguish annotation agreement from verified truth. Preserve same-label occurrences in matching; use one-to-one occurrence matching and separate missing records from observed intervals. Do not score repeat as fail without SOP constraints. Evaluate clipped short boundary fragments consistently and separately; preserve historical scorer and report any revisions. Description token overlap is not factual accuracy; retrospectively audit factual claims, unsupported statements, timing association and usefulness. Report raw predictions, parser outcomes, per-case results and costs. Group related variants by source clip/recording for uncertainty and avoid treating derivatives as independent samples.

Compare E3 versus P4 on ordinary and challenge conditions; compare full versus text-only on a selected matched subset; do not infer visual grounding from improved F1 alone. If model repairs the same omissions without footage, procedural priors or residual leakage may explain the apparent success. Keep official test untouched until model/configuration selection. Genuine human procedural deviations and generalization beyond FineBio remain unestablished by synthetic examples.

## 9. Execution sequence and next decision gates

1. Inventory assets and existing E3/configuration; run automated diversity audit.
2. Generate candidate-only paired variants, preserving all provenance and source splits.
3. Construct conservative edited omission/repetition variants and transform annotations/cached evidence; validate timestamps, edit eligibility and target semantics.
4. Prepare overview/dense media and five-field targets; emit manifests, distribution report and structural tests; limited visual review where feasible.
5. Confirm final counts, resource budget, processor compatibility and training configuration before full GPU launch.
6. Continue adaptation from E3 with fixed per-epoch development evaluation and stop gates for output collapse, damage to correct predictions or stalled learning.
7. Evaluate original, corrupted and edited conditions separately; perform retrospective visual audit.
8. Complete cache-backed full-recording inference and deterministic reconciliation, then verify fresh-video path when feasible.

Success is an interpretable, reliable execution log, not necessarily higher segmentation F1 than the specialists. If P4 fails, diagnose visual observability, supervision quality, candidate dependence, input selection and reasoning before adding architecture. Consider replacing specialists with a unified model only if the bottleneck is temporal recognition; consider stronger VLM or API comparator only if semantic/visual capability is limiting; learned routing only if demonstrated to improve useful inspection under a budget. No additional component is currently required.

## 10. Literature rationale and limits

Relevant literature supports the design principles, not the exact proposed implementation:

- [FineBio](https://link.springer.com/article/10.1007/s11263-025-02523-2): domain-specific hierarchical supervision; mock experiments and incomplete visual ground truth limit claims.
- [PREGO, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html): distinguish recognized action from expected progression.
- [EgoPER, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html): normal-execution modeling and procedural error recognition.
- [CaptainCook4D](https://aria-research-lab.github.io/projects/CaptainCook4D/): genuine procedural error recordings and taxonomy, a longer-term external comparator.
- [VideoMind](https://arxiv.org/abs/2503.13444): localized temporal verification and planning; does not require reproducing its multiple adapter architecture.
- [AXG-Reasoner, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_AXG-Reasoner_Error_Detection_and_Explanation_in_Long_Task_Videos_with_CVPR_2026_paper.html): segmentation plus localized VLM evidence reasoning.
- [Making the V in VQA Matter](https://arxiv.org/abs/1612.00837): complementary visual examples challenge text-only shortcuts.
- [Diffusion Action Segmentation](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Diffusion_Action_Segmentation_ICCV_2023_paper.html): conditional denoising of temporal sequences motivates prediction corruption, not a new diffusion component.
- [MS-TCN++](https://arxiv.org/abs/2006.09220) and [FACT](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_FACT_Frame-Action_Cross-Attention_Temporal_Modeling_for_Efficient_Action_Segmentation_CVPR_2024_paper.html): existing temporal refinement and frame/action interaction explain why stacking another segmentation network is not justified without incremental evidence.

See the repository's [video-language reference review](../../references/03_video_language_models_grounding.md) and [procedural reasoning/error review](../../references/05_procedural_reasoning_errors.md). This record synthesizes the preceding discussions and historical experiment reports, not a new systematic review. The numerical settings and edit policies are provisional. No new data, model, code or experiments have been produced by this documentation update.
