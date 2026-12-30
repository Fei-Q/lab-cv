# Lab-CV Phase 4: Research Decisions and DualDETR Adaptation Plan

**Date:** 2026-12-28  
**Project:** COMS 4991-10, Deep Learning for Computer Vision  
**Phase:** 4, atomic event detection and interaction recognition (building on Phase 3).
**Status:** Conceptual design consensus; implementation, hyperparameters, resource allocation and experiment execution pending approval.

## 1. Executive summary

The next research direction is to adapt an existing temporal action detector to laboratory activity recognition, beginning with DualDETR and the existing FineBio I3D features. This is an incremental alternative to immediately redesigning Qwen or developing a new end-to-end video backbone.

The first objective is to establish whether a query-based detector with explicit start/end and center/duration refinement improves atomic event detection relative to our existing ActionFormer baseline. The second is to test whether a shared event representation can identify an action's manipulated object, verb and optional affected target without treating these as unrelated predictions or requiring a separate classifier for every possible tuple.

The longer-term Lab-CV objective remains evidence-grounded reconstruction of real laboratory execution, including procedural steps, object interactions, overlapping events, uncertain observations, and deviations from expected protocols. A closed-vocabulary temporal detector is a component of that system, not the full system.

**Agreed starting direction:**
1. Retain the existing FineBio feature extraction and official data partitions.
2. Establish a comparable standard DualDETR baseline before modifying the architecture.
3. Adapt the semantic prediction interface to a coherent event tuple, retaining DualDETR's temporal localization mechanisms.
4. Compare shared-query factorization and an explicitly association-aware variant if the initial results warrant it.
5. Keep Qwen and existing procedural specialists available for later integration, verification and higher-level reasoning.

**Deferred:** new feature extraction, Qwen internal-layer surgery, joint end-to-end VLM training, dedicated spatial object trackers, complex multi-branch relation queries, simultaneous architecture/backbone changes, and full online deployment.

**No claim of novelty or improved performance has been established.** DualDETR is a reasonable candidate because its design directly addresses temporal localization and overlapping events. Its gains on other benchmarks do not guarantee transfer to FineBio. A useful research contribution would require a controlled comparison, an identifiable failure mode, and evidence that the adaptation addresses it.

---

## 2. Why reconsider the previous system?

### 2.1 Phase 3 findings

The prior work evaluated frozen and fine-tuned VLMs, specialist-assisted reconstruction, direct video extraction, focused grounding, and cross-view transfer. The following results are from the current Phase 3 research report; different rows correspond to different tasks, systems or evaluation panels and are not one common benchmark.

| Finding | Reported result | Implication |
|---|---|---|
| Direct event extraction | Untimed F1 improved from 46.9% to 55.2%; timed F1 at minimum 50% overlap improved from 15.6% to 19.4%. | Semantic extraction is more successful than temporally precise event localization. |
| Exact description and time | 355 of 1,588 reference events matched correctly, 22.4% recall. | Direct extraction alone misses many required events. |
| Structured extraction | Final direct variant produced valid lists for 114/120 cases; M0/E5 failed the required list format in the corresponding 120-case evaluation. | Format compliance and recognition quality must be evaluated separately. |
| Focused grounding | Mixed to expanded focused evaluation: 15/45 to 28/45 text answers; timed answers 0/15 to 2/15. | Narrowing the task can improve answers, but timing remains difficult. |
| E5 compact reconstruction | Mean latency 25.05 to 17.93 s, a 28.4% reduction; strict step F1 76.11% to 83.61%. | Representation and task formulation can affect quality and cost without changing the foundation model. |
| Independent procedural understanding | E5 vs LabOS: step ID 14.5% vs 50.6%; current step 34.0% vs 47.7% in their respective reported comparison. | The specialist-trained reconstruction adapter is not necessarily the best general-purpose recognizer. |
| Interaction recognition | Video-only vs specialist-assisted complete action/object/hand matches: 3/60 vs 20/60. | Specialists supply useful evidence but do not solve all visual recognition errors. |
| Incorrect specialist inputs | Predictions frequently followed misleading specialist evidence. | A reconstruction VLM is not automatically an independent visual verifier. |
| View transfer | Existing first-person specialists transferred poorly to third-person footage. | Third-person or mixed-view validation and training are necessary before deployment. |
| Training coverage | Reported coverage increased from 28.9% to 96.8% after data expansion; much of the expanded supervision was not independently verified. | More coverage does not establish annotation correctness or evidence grounding. |

Earlier E5 validation also showed step F1 at tIoU 0.5 of 87.62% versus 88.68% for the specialist baseline and at tIoU 0.7 of 76.19% versus 69.81%. It recovered only 3 of 38 missed reference steps in the analyzed setting. These observations motivate improving the underlying event evidence rather than expecting post-hoc language generation alone to restore missing observations.

The experiments do not establish that Qwen is generally incapable of laboratory understanding, that DualDETR will solve the observed issues, or that LabOS is superior under a fully controlled common protocol. Literal labels, valid schemas, annotation coverage, visual observability and temporal overlap influence the reported measurements.

Source: [LabCV Phase 3 Research Report](https://chatgpt.com/library?file_id=libfile_20fffbb0bb9481918d2ac5a49763af90&account_id=personal). Historical experiments and reproducibility materials: [Phase 3 evaluation archive](https://github.com/Fei-Q/lab-cv/tree/phase-3/eval).

### 2.2 Revised scientific question

Can we improve the perception of individual laboratory events before procedural reconstruction, especially:

- Which action occurred?
- Which object was manipulated?
- Which object, if any, was affected?
- When did that event begin and end?
- Which components belong to the same event when several interactions overlap?
- Which claims are directly supported by visual evidence, and which require verification?

A more accurate event detector could improve downstream reconstruction, but the downstream effect must be measured separately. A stronger event detector may still lack spatial grounding, open-vocabulary understanding, reasoning over procedural goals or recognition of unusual states.

### 2.3 Proposed record representation

Atomic action output:

```
{
  "start": 12.4,
  "end": 14.1,
  "object": "pipette",
  "verb": "aspirate",
  "target": "microtube"
}
```

Illustrative values only. The representation proposed in discussion is <object, verb, target>, plus a temporal interval, confidence and optional evidence metadata. Use the dataset's actual vocabulary for controlled experiments.

- Object: manipulated entity, instrument or acted-on object in the operational annotation convention.
- Verb: operation performed.
- Target: affected entity when the operation has one; otherwise an explicit null role.
- Hand: omitted from the simplified user-facing tuple because the intended operations are performed with hands. Hand identity, spatial location and original hand annotations remain valuable internal evidence, especially for disambiguating simultaneous events. Preserve them in the source data. Do not silently discard hand-specific official metrics.
- Distinguish a genuine absent target (null), a target that exists but is unknown/unobserved, and an unmatched query (no event). These are different conditions.
- Preserve distinct overlapping actions. Two identical labels can correspond to different events. Define any official benchmark deduplication separately from this semantic representation.

Definitions must respect FineBio's annotation conventions; the English word "object" alone does not resolve directionality. Role labels are supervised, and a role's physical grounding requires separate evidence.

---

## 3. Architecture directions considered before selecting the incremental approach

### 3.1 Whole-system alternatives

The earlier discussion used lettered alternatives at two levels (system architecture and event candidate generation). They are distinguished here to avoid conflating them.

| System option | Mechanism | Advantages | Decision/rationale |
|---|---|---|---|
| A: One multitask VLM adapter | One Qwen model/adaptation handles event extraction, grounding, procedural reasoning and possibly verification via prompts. | Simplest deployment interface; can share representations. | Deprioritized as the sole perception architecture. Previous results suggest precise timing and role recognition warrant dedicated supervision. Tasks may compete for capacity. Retain as a meaningful comparison. |
| B: Shared VLM with specialized adapters | One frozen foundation backbone, separate task-specific LoRAs for perception, grounding, reasoning, etc. | Reuses model weights; specialized supervision; can preserve broad prior knowledge. | Viable long-term. Separate adapters may require repeated model passes, particularly if they modify early layers. Not the immediate proof of concept. |
| C: Shared visual backbone with prediction heads | Reuse one video feature tensor for temporal detection, object/interaction predictions and possibly procedural segmentation. | Reduces redundant feature extraction; supports parallel tasks and joint training. | Promising long-term, potentially in combination with B. Establish task-specific baseline and compatibility first. |
| D: Hybrid specialists plus VLM | Dedicated CV models perform reliable perception tasks; VLM verifies, reasons, or integrates outputs. | Existing evidence of useful specialist contribution; components can be evaluated and replaced independently. | Retain conditionally. Avoid treating specialist evidence as ground truth, and avoid excessive duplicated compute. |
| E: Replace foundation backbone | Adopt a different video-native or predictive video model. | Potentially better visual/temporal representations or efficiency. | Not selected now. Too many changes before establishing which bottleneck matters. |

B and C are compatible: a shared Qwen visual encoder could supply features to task-specific heads while separate LoRAs provide language reasoning or verification. They need not be trained simultaneously. A frozen shared backbone can reduce stored parameters compared with independent models; genuine inference savings require computations and compatible activations to be reused. Merely loading one model with multiple adapters does not ensure one forward pass. A visual encoder may be shareable while language-side passes still repeat.

Fine-tuning existing task-specific models usually has lower development risk than implementing an entire architecture from scratch. It may exploit pretrained representations and established optimization. However, pretrained classifiers and temporal patterns can be poorly matched to new data; feature modality, dimensions, normalization and sampling rates constrain checkpoint compatibility. A pretrained model is not automatically preferable to training a smaller task head on frozen features. Training cost, inference cost, and engineering effort are distinct.

### 3.2 Event candidate-generation alternatives

An event candidate denotes a potential interaction instance, including its interval and a representation of its content. It is not necessarily a fully classified event, a known object, or a hand.

| Candidate option | Intuition | Mechanism | Decision |
|---|---|---|---|
| A: Temporal-first dense predictions | Look across the timeline for plausible events. | Dense features at multiple scales predict classes and boundaries or produce proposals for later recognition. ActionFormer is a related example. | Keep existing ActionFormer baseline and optionally class-agnostic proposal experiments. |
| B: Learned event queries | Allocate a set of trainable candidate slots, then let each retrieve evidence and predict an event. | DETR/TadTR; content-conditioned proposals and aligned dual representations in DualDETR. | Selected starting point. Offers a natural event-level representation and explicit instance assignment. |
| C: Object/interaction-first | Identify relevant entities, then determine what happened between them and when. | Spatial features, role-guided attention, detection/tracking, relation reasoning; inspired in part by Rendezvous and HOI literature. | Defer explicit spatial architecture pending evidence and feature availability. |

These options are not mutually exclusive. Dense proposals can initialize event queries; event queries can attend to spatial evidence; spatial role predictions can refine event classifications. The relevant question is whether combining mechanisms addresses an observed error without introducing unnecessary complexity.

ActionFormer is not literally a two-stage proposal classifier: its original one-stage design jointly predicts class scores and boundary distances at dense temporal positions. Rendezvous does not require an external detector or track-first pipeline: it uses instrument-guided spatial attention and relationship modeling. These are inspirations, not exact descriptions of either paper.

---

## 4. Literature and architectural mechanisms

### 4.1 DETR and TadTR: how queries become different events

**DETR** (Carion et al., 2020) detects spatial objects as a set. The image encoder produces features. A fixed number of learned query embeddings enter the decoder. Each query attends to image evidence, interacts with other queries through self-attention and predicts a class and bounding box. The queries are initially trainable vectors, not preassigned object names or fixed anchors.

The mechanism is supervised set prediction:
1. Compute predicted objects from all query slots.
2. Use Hungarian matching to assign predictions one-to-one to reference objects, minimizing class and localization costs.
3. Train matched queries toward their assigned objects.
4. Train unmatched queries as no-object predictions.

Different slots acquire useful specialization over training, but there is no guarantee that query 17 always represents a particular class or location. Matching is recomputed for inputs, and query cooperation is also learned through attention. The mechanism discourages duplicate detections because only one query is matched to a given reference event, although duplicate predictions can still occur. DETR does not require conventional NMS for its native set output.

**TadTR** adapts this idea to temporal action detection. Instead of an image grid and a 2D box, the input is a sequence of video features and the prediction is a temporal segment with center and duration. Learned query embeddings are shared across input videos. An initial temporal reference position is obtained from the queries; temporal deformable attention learns offsets and weights for a limited number of informative feature locations rather than attending to every temporal position indiscriminately. Subsequent decoding refines the candidate segment. An actionness branch estimates localization quality for scoring. Training assigns whole action instances through class and segment matching.

The following distinction matters: a temporal reference is a coordinate telling attention where to sample, whereas a query content vector encodes what evidence the candidate is looking for. These representations can be learned jointly. Standard TadTR begins from learned queries; DualDETR initializes from evidence-derived encoder proposals.

A plain image DETR is not a direct FineBio temporal baseline. A valid comparison would use an analogous temporal query detector such as TadTR, or a single-decoder temporal DETR with the same features and training setup.

Sources: [DETR paper](https://arxiv.org/abs/2005.12872), [DETR repository](https://github.com/facebookresearch/detr); [TadTR paper](https://arxiv.org/abs/2106.10271), [TadTR repository](https://github.com/xlliu7/TadTR). Both repositories have been released under Apache-2.0; confirm the exact code/checkpoint terms before reuse. TadTR's released THUMOS14 two-stream I3D setup is useful as a reference, not a ready-made laboratory detector.

### 4.2 ActionFormer: dense temporal detection

ActionFormer uses a temporal feature pyramid, local self-attention and anchor-free classification/regression heads. At each temporal position and scale, the model predicts action class scores and distances to start/end boundaries. Predicted segments are consolidated using score filtering and soft-NMS.

Unlike DETR-derived methods, candidates are tied to dense temporal locations rather than a set of decoder query slots. There is ordinarily one regressed interval per position and feature scale, although multiple locations/scales can represent overlapping events. This does not make overlapping events impossible, but nearby events with difficult-to-separate boundaries are a plausible source of error.

FineBio's original ActionFormer-based atomic detection investigated component labels and a complete action-label representation. Reported average mAP (tIoU 0.3 through 0.7) was approximately 34.1% for complete atomic action labels, 60.0% for verbs, 41.6% for manipulated objects, and 50.5% for affected objects; complete action mAP at 0.5 was 36.5%. These results indicate a difficulty with full event semantics, but do not isolate boundary error, role recognition error, or association failure because the metrics/tasks differ.

Sources: [ActionFormer](https://arxiv.org/abs/2202.07925), [official implementation](https://github.com/happyharrycn/actionformer_release), [FineBio](https://arxiv.org/abs/2402.00293), [FineBio implementation](https://github.com/aistairc/FineBio).

### 4.3 Rendezvous: associating interaction components

Rendezvous is a surgical action triplet recognition architecture for instrument, verb and target. Its problem is closely related to our proposed object/verb/target representation. Correct independent component predictions do not imply correct triplet identification.

The model uses:
- Instrument class activation maps to derive localized instrument evidence.
- Class activation guided attention (CAGAM) to condition verb and target features on instrument information.
- Multihead mixed attention to model associations among component and triplet representations.
- Frame-level triplet prediction, rather than direct start/end interval localization.

Illustration: a frame can contain a pipette transferring liquid to a tube and a second hand holding a rack. Correctly recognizing the pipette, rack, tube, transfer and hold does not establish which action applies to which object. Interaction recognition requires role and instance association.

Rendezvous's ablation reported triplet AP of 17.6 for its multitask baseline, 20.0 for Tripnet, 23.4 for Attention Tripnet, and 29.9 for Rendezvous in the authors' reported setup. This supports the motivation for modeling associations, not an expected FineBio gain. Rendezvous does not directly solve continuous temporal localization.

Rendezvous in Time (RiT) adds temporal context, including attention over historical frame representations, for current-frame surgical triplet prediction. It is more relevant to bounded-past recognition, but frame-level online predictions are not themselves completed event intervals.

Sources: [Rendezvous](https://arxiv.org/abs/2109.03223), [Rendezvous in Time](https://arxiv.org/abs/2211.16963).

### 4.4 DualDETR: why it is a stronger starting candidate than plain temporal DETR

The central observation in DualDETR is that whole-event semantics and precise boundary localization benefit from different representations.

A question such as "is this pipetting?" depends on pooled evidence about the action. "Exactly when did pipetting start or end?" depends on the transitions into and out of the event. A boundary transition may contain weak action semantics while an event's middle contains limited boundary evidence.

DualDETR uses two aligned levels:
- **Instance-level query:** represents the entire event, using center and duration; supplies activity classification.
- **Boundary-level queries:** separate start and end representations, each focused on a boundary.

Joint initialization ensures that all three representations correspond to the same candidate event. Mutual refinement connects their estimated positions across decoder layers.

The paper reports the following MultiTHUMOS results (same published benchmark table, not our own experiments):

| Model | Average mAP, tIoU 0.1:0.1:0.9 | mAP at tIoU 0.5 |
|---|---:|---:|
| TadTR | 27.4 | 29.1 |
| ActionFormer | 29.6 | 33.3 |
| TriDet | 30.7 | 34.3 |
| DualDETR | 32.6 | 35.2 |

The paper's sequential ablation attributes gains of approximately +2.0, +1.51 and +2.09 points to the progressively added dual-branch design, alignment and joint initialization. These are incremental gains in that ablation sequence, not independent causal estimates or transferable promises. Overlap handling and boundary refinement are plausible benefits for fine-grained laboratory events. The limitation remains that feature quality can dominate: a precisely localized segment with indistinguishable objects can still receive the wrong tuple.

Source: [DualDETR, CVPR 2024](https://arxiv.org/abs/2404.00653), [supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Zhu_Dual_DETRs_for_CVPR_2024_supplemental.pdf). The [authors' repository URL](https://github.com/MCG-NJU/DualDETR) is given in the paper. Its direct availability, license, checkpoint coverage and exact feature-loader compatibility were not confirmed during discussion. Verify before committing to a fine-tuning path.

---

## 5. DualDETR implementation concept and proposed adaptations

### 5.1 Original architecture in detail

Input: cached video features (FineBio's RGB + flow I3D features, subject to actual feature audit).

```
video -> T x feature_dim
             |
       projection + temporal encoder
             |
       dense encoder proposals (class scores, intervals)
             |
       select K candidate events
             |
      joint aligned query initialization
             |
    +--------+------------+----------+
    |                     |          |
    instance query      start      end
    (center,duration)    query      query
    |                     |          |
    instance decoder      boundary decoder
    |                     |          |
    class + interval   start offset  end offset
    +--------+------------+----------+
             |
      mutual temporal refinement
             |
       one event per candidate
```

The encoder converts the input sequence to contextualized temporal features. An encoder prediction head supplies class scores and segment coordinates at temporal positions. Top-scoring proposals provide an evidence-dependent initialization. Unlike purely learned fixed candidate content, this lets different videos initialize different candidate intervals and features.

For each selected candidate, the encoder content is split into aligned instance and boundary query representations (paper: D/2 for instance and D/4 for each boundary). The instance uses center/duration; the start and end queries use their respective temporal references. Each participates in self-attention, temporal deformable cross-attention to encoder features and feed-forward processing. Offset predictions refine the coordinates, using bounded reference parameterization. Center/duration produces one interval; start/end produce another. Mutual refinement exchanges information between these parameterizations, averaging corresponding coordinate estimates and using them to update references for later decoder layers.

Thus, the two branches do not independently propose unrelated actions. They are different representations of the same event. They differ in the information most useful for their predictions.

Original semantic classification is attached to the instance representation. Temporal predictions are learned in all three representations. Hungarian assignment operates on complete aligned instances, using class and localization costs; focal classification, L1 and temporal overlap losses, including auxiliary supervision at encoder/decoder levels, support training. Exact weights and implementation details must be checked against available source code.

Published examples use six encoder and five decoder layers, with query counts that vary by benchmark (150 MultiTHUMOS, 25 Charades, 96 TSU). We should not automatically reuse these settings. FineBio's maximum concurrent and per-window event counts, feature length, memory and recall should determine the experimental configuration.

### 5.2 Stage 1 vs Stage 2 within the adapted detector

The proposed conceptual separation is:

| Stage | Purpose | Retain from DualDETR | Change |
|---|---|---|---|
| 1: Candidate initialization | Find promising temporal regions and create candidate-specific content representations. | Input projection, temporal encoder, dense encoder proposals, top-K selection and aligned initialization. | Initially adapt the class vocabulary only. Consider class-agnostic eventness later as a separate intervention. |
| 2: Event refinement and recognition | Refine boundaries and predict the semantic roles of each event. | Instance and boundary queries, deformable attention, mutual refinement, temporal regression, event-level matching. | Replace or supplement the single complete-action classification with a shared event-level semantic tuple predictor. |

This staging describes the internal temporal detector. It is separate from historical numbered evaluation stages and from the larger system's downstream procedural reasoning. Stage 1 does not need to know the final exact object/verb/target tuple before Stage 2 can refine it. Conversely, candidate initialization must maintain enough recall for Stage 2; an event removed by top-K selection cannot be directly recovered by its own discarded query.

### 5.3 Are there four independent prediction heads?

No. Four output fields (object, verb, target, time) do not imply four independent models or four unrelated detections.

For query i, the decoder produces an event representation z_i. Initially, apply three semantic classification heads to that same z_i. Retain the existing temporal localization machinery rather than introducing a fourth independent time model.

```
              candidate event i
                      |
          refined event embedding z_i
           /          |           \
    object logits  verb logits  target logits
           \          |           /
              coherent tuple
                      |
      aligned instance/start/end timing estimates
                      |
       [start, end, object, verb, target]
```

There can be several implementation-level heads: three semantic prediction heads, existing temporal regression heads, and an event/no-event scoring mechanism. The point is that each prediction shares the same event identity and training assignment.

**How are the roles learned?** The manipulated-object head is supervised against manipulated-object labels; the affected-target head against target labels. Both see the candidate's visual representation, but their losses teach different roles. The model may learn that a pipette is often manipulated and a tube is affected during transfer, but it must also recognize cases where a tube is manipulated. The presence of a role-specific classification head alone does not establish that the model learned visual directionality rather than statistical co-occurrence.

**How is timing associated with semantics?** The instance and boundary queries were initialized from the same encoder proposal and remain aligned throughout decoding. The matched event contributes semantic and localization losses jointly. Boundary queries need not independently predict the verb or identify objects.

**Is the association problem solved?** No. A shared query and event-level assignment establish which predictions are packaged together; they do not guarantee the tuple is correct. The event embedding may contain evidence about several overlapping actions and the predictions may combine incompatible components. This is the central reason to test a relationship-aware extension if simple shared-query prediction proves insufficient.

### 5.4 Baseline semantic interface versus compositional interface

**M1: Standard detector.** Use a single joint action classifier over the canonical FineBio complete action vocabulary (reported 244 classes, verify exact training/evaluation definitions). Predict the interval as in DualDETR. This establishes whether changing the temporal detector alone helps. Complete-class supervision naturally binds the components but cannot freely generalize to unseen combinations.

**M2A: Shared-query factorization.** Replace the single semantic classifier with object, verb and target heads, all attached to the same instance embedding. The target head includes a null category where warranted by the vocabulary. Use a separate event score or compatible no-event mechanism; unmatched candidates must not be treated as events with null targets. A shared complete-action auxiliary head is optional, but can bias the model toward known combinations and is a separate design choice.

For each reference event j and candidate i, a conceptual matching cost is:

```
C(i,j) = w_o C_obj(i,j) + w_v C_verb(i,j) + w_g C_target(i,j)
       + w_l L1(segment_i, segment_j) + w_iou (1 - tIoU(i,j))
       + optional eventness cost
```

Here the weights are unspecified pending validation. Use classification costs appropriate to the adopted losses. Match the entire event once, not separately for object, verb and target. Apply semantic losses for matched references, mask genuinely unknown labels, and distinguish unmatched/background predictions. Preserve the original temporal loss and refinement unless testing a targeted change.

Factorization reduces dependence on one class per observed combination, shares evidence across events and facilitates component-level diagnostics. It may enable novel tuples from trained component vocabularies, but this must be tested on genuinely held-out combinations; independent heads may predict invalid or implausible pairs.

**M2B: Explicit association, conditional on M2A errors.** Candidate approaches, ordered by increasing complexity:
- A small association MLP or tuple compatibility scorer using z_i and distributions or embeddings of candidate components. Score multiple tuples, retaining uncertainty.
- Conditional prediction, for example p(object | z) p(verb | object,z) p(target | object,verb,z). Feed soft distributions or candidate embeddings rather than a single hard upstream argmax to reduce error propagation.
- Separate role query representations that exchange information through attention, only if simpler association scoring demonstrably fails and the available features justify richer structure.

An association module trained on complete tuples should improve joint compatibility while still permitting evidence-supported rare combinations. Avoid a hard list of permitted combinations if claiming compositional generalization. Protocol plausibility is not visual proof.

Rendezvous motivates these variants, but its spatial instrument-conditioned attention cannot be faithfully implemented with temporally pooled I3D features alone. A lightweight conditional/compatibility module is the lower-risk adaptation, not a reproduction of Rendezvous.

### 5.5 Candidate initialization caveat

The standard encoder proposal head may still rank known complete action classes even after a compositional decoder is added. That is acceptable for a controlled initial comparison if explicitly documented, but imposes a possible bottleneck for novel combinations.

A subsequent class-agnostic eventness proposal head followed by compositional decoding could improve generalization or recall. This changes candidate generation, so compare it separately rather than quietly modifying both stages at once. Reserve free learned queries or mixed dense/free initialization for later only if proposal recall is limiting.

---

## 6. Other mechanisms considered and why they were deferred

### 6.1 Three refined research directions

| Direction | Implementation | Hypothesis and necessary evidence | Current decision |
|---|---|---|---|
| Stronger pretrained features | Replace I3D with frozen motion-sensitive VideoMAE or spatially rich Qwen vision features; optionally train temporal adapters. | Better feature representations distinguish subtle verbs, small objects and transitions. Probe recognition on matched clips/regions before changing detector architecture. | Deferred. Evaluate existing I3D first. |
| Object-grounded event queries | Let temporal candidates access role-conditioned spatial features or sparse object supervision. | Localizing the manipulated and affected entities helps disambiguate simultaneous interactions and verifies visual role attribution. | Deferred until a spatial feature source and adequate supervision exist. |
| Interaction-aware compositional decoding | Predict components from one event query, then learn their compatibility or conditional dependencies. | Event-level shared and conditional representations reduce wrong associations and support shared learning across combinations. | Selected as a potential minimal adaptation after the standard detector baseline. |

These directions correspond to different error sources: representation quality, localization/role grounding and semantic association. They should not be combined before measuring which is limiting.

Earlier suggestions were more ambitious: object-conditioned temporal queries, content-initialized plus free candidate queries, and interacting subqueries for each component. Subsequent literature review reduced the justification for immediately building them. Content-based query initialization is already present in DualDETR and related dense-to-sparse work; component-query interaction and relation queries have substantial prior art. Combining mechanisms is not by itself a research contribution.

### 6.2 Spatial object grounding: what it would actually add

A temporal feature vector indicates that an event resembles a known action. It does not necessarily identify the pixels or physical object instance responsible.

Possible increasing levels of groundability:
1. Learn spatial attention conditioned on a candidate and role (weakly supervised). Attention is not automatically a reliable explanation.
2. Supervise spatial role maps on annotated frames, if labels identify the manipulated and affected entities. Inspect actual bounding-box and relationship annotation availability before designing training.
3. Use explicit object detection and tracking, then construct candidate interactions from tracks and temporal evidence. Greater instance specificity but more annotation, engineering, tracking and deployment requirements.

FineBio provides spatial object supervision on sampled frames, not dense complete tracks for every event. Reported coverage includes 1,346 egocentric and 589 third-person annotated frames and roughly 71,548 boxes; confirm counts, view, label roles and correspondence in the actual release before use. A category box annotation is not automatically an event-specific manipulated/target assignment.

Useful oracle experiments: classify actions at ground-truth intervals; optionally supply ground-truth object labels or spatial regions on reviewed samples. These isolate representation/association bottlenecks from detection, but are diagnostic upper-bound conditions, not deployable inference measurements. Never leak these inputs into normal evaluation.

Related work includes [HOTR](https://arxiv.org/abs/2104.13682), which jointly predicts image human-object interactions using transformers; [ST-HOI](https://arxiv.org/abs/2105.11731), on spatiotemporal HOI; [VRDFormer](https://openaccess.thecvf.com/content/CVPR2022/papers/Zheng_VRDFormer_End-to-End_Video_Visual_Relation_Detection_With_Transformers_CVPR_2022_paper.pdf), on recurrent video relation queries; [VrdONE](https://arxiv.org/abs/2408.09408), on end-to-end video visual relation detection; and [DITA](https://www.sciencedirect.com/science/article/pii/S0925231224006854), on temporal detection. These establish nearby architectural precedents, not equivalence to the laboratory problem.

### 6.3 AdaTAD: temporal adaptation of a pretrained backbone

AdaTAD inserts residual temporal adapter modules into a pretrained video backbone rather than updating every backbone parameter. Conceptually:

```
x -> frozen pretrained block -> x'
                                |
                  down projection (bottleneck)
                  nonlinear transformation
                  temporal depthwise convolution
                  channel mixing + residual
                  up projection
                                |
                  x' + scaled adapter output
```

A small temporal convolution, typically kernel size 3 in the paper's design, lets adjacent time positions exchange information while a bottleneck controls parameter count. The up projection uses zero initialization to initially preserve the pretrained representation; the adapter learns task-relevant temporal changes. The paper reports roughly 4.7% trainable parameters in a representative configuration.

Why this differs from ordinary LoRA: LoRA is a low-rank update of a weight transformation. AdaTAD adds explicit temporal operations between pretrained blocks. It can alter how neighboring time samples influence features; it is not necessarily mergeable into a static linear layer.

Why this differs from a temporal transformer on cached features: internal adapters modify intermediate backbone features, so training still involves forward passes and gradients through frozen parts of the network. External temporal adapters on cached I3D embeddings are cheaper but cannot refine the backbone's earlier visual information. AdaTAD also explores a side-pathway variant for memory efficiency. Symmetric temporal convolutions in an offline system can use future evidence; a causal online implementation requires modifications.

Representative THUMOS14 results in the AdaTAD paper comparing cached-feature baselines to adaptation variants were approximately 57.6 to 68.8 (small), 64.7 to 71.5 (base), and 66.5 to 73.5 (large), with reported memory values of approximately 2.5, 4.9 and 11 GB in their respective adapter configurations. These are benchmark-specific configurations, not a FineBio expectation, and are not a controlled cost comparison against our Qwen setup.

Potential future use: adapt VideoMAE or a compatible Qwen visual encoder to laboratory motion, preserving strong pretrained weights while learning temporal features. This requires access to raw video, intermediate representations, an appropriate temporal layout, gradient handling and a new resource budget. It is not necessary for the initial DualDETR experiment.

Sources: [AdaTAD](https://arxiv.org/abs/2311.17241), [code](https://github.com/sming256/AdaTAD).

### 6.4 Would vanilla Qwen features transfer to laboratory objects?

This is an empirical question. Qwen's original vision encoder may distinguish general objects and their spatial properties; it was not specifically trained on our laboratory object/role detection task. General visual knowledge does not guarantee fine-grained lab categories, subtle material states or temporal interaction evidence.

If existing E5 adapters modify only language-model modules, the frozen visual representation may be identical to vanilla Qwen. Inspect adapter target names and visual preprocessing rather than assume a fine-tuned Qwen generated stronger visual features. A language-side adapter can improve structured generation without improving the underlying vision encoder.

A fair transfer probe would:
- Freeze the vanilla visual encoder.
- Extract features at known points (e.g. pre-merge patch features, intermediate DeepStack levels, or merged features).
- Train a small controlled probe on training-only ground-truth spatial regions or intervals.
- Compare with I3D and possibly VideoMAE or DINOv2 under comparable frame sampling, resolution and splits.
- Measure component recognition, small-object errors, interval detection and actual feature extraction cost.

Qwen3-VL uses spatiotemporal patching and spatial token merging; for the 4B model, the published config gives visual hidden size 1,024, 24 visual blocks, temporal patch size 2, spatial patch size 16 and spatial merge size 2. The nominal vision encoder is on the order of hundreds of millions of parameters, depending on what is counted. Retaining patch grids increases storage and computation compared with pooled temporal embeddings. A short temporal patch does not imply reliable long-range motion estimation by the vision encoder alone. Model variant and extraction layer must be specified.

A shared feature experiment previously considered a 2×2 design (I3D vs Qwen features, ActionFormer vs DualDETR). This would separate architecture and feature effects, but was postponed because it entails additional extraction and interfaces before a basic detector adaptation is established.

Alternatives include [VideoMAE](https://arxiv.org/abs/2203.12602) and [VideoMAE V2](https://arxiv.org/abs/2303.16727) for pretrained video representations; [DINOv2](https://arxiv.org/abs/2304.07193) for spatial visual features; and X3D for lower-cost video feature extraction. [Cambrian-S](https://arxiv.org/abs/2511.04670) is relevant for predictive sensing, surprise-based video processing and memory; using Qwen as a feature extractor is conceptually related to shared visual computation, but does not reproduce Cambrian-S's predictive mechanisms.

Sources: [Qwen3-VL](https://arxiv.org/abs/2511.21631), [4B configuration](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json).

## 7. Feature extraction, training and inference costs

### 7.1 Why use existing I3D features now?

FineBio's established two-stream pipeline uses RGB and optical-flow I3D features, each typically 1,024 dimensions. The concatenated atomic-action input is therefore expected to be 2,048 dimensions per temporal feature. The actual cached files, channel order, timestamps, stride and modality must be verified rather than inferred from shape alone.

The reported FineBio preprocessing uses videos resized to a longer side of 640 pixels, RAFT optical flow (Sintel pretrained), and Kinetics-pretrained I3D. Atomic features are computed from 16-frame windows with stride 4; procedural step features use 21-frame windows with stride 1. At 30 FPS, these correspond to approximately 7.5 and 30 feature positions per second, respectively, subject to padding and actual video timebases. Atomic features are the appropriate initial input for atomic detection.

This is a relatively efficient experimental setup because extraction has already occurred. Training a temporal detector from random initialization on frozen I3D features is not equivalent to training a full video foundation model from scratch. It is a much smaller supervised problem, with established input representations and an existing comparator.

Potential limitations:
- I3D's original representation is trained for generic action recognition rather than laboratory-specific objects and role directions.
- Pooled embeddings may lose location, small objects, contact evidence and precise state information.
- Optical-flow extraction is expensive if not cached.
- First-person features and a first-person-trained detector do not automatically transfer to third-person views.
- Feature sampling imposes a practical limit on how directly short transitions can be represented, even if a model predicts continuous-valued boundaries.

Use the existing features for controlled architecture comparisons first. This does not imply I3D is the best deployable extractor.

### 7.2 What do published compute figures actually tell us?

| Component | Published/illustrative figures | Interpretation |
|---|---|---|
| I3D | About 12M parameters and 108 GFLOPs per 64-frame clip per stream in reported configurations. Two streams require approximately twice the model parameters/forward computations, excluding optical flow. | Established but not especially lightweight when processing sliding clips from RGB and flow. The FineBio window differs from the quoted benchmark. |
| RAFT | Original paper reports roughly 100 ms per 1088×436 pair on GTX 1080 Ti (10 iterations), and around 550 ms on 1080p in its reported setting. | Flow can dominate preprocessing cost. Hardware, image size, iterations and batching matter. |
| DualDETR detector | Paper: roughly 21.77M parameters, 80.3 GMACs and 69 ms latency for a reported Titan Xp/Q150 configuration. | Cached-feature detector, not raw-video pipeline latency. |
| ActionFormer detector | Paper's comparison: approximately 27.9M parameters, 45.3 GMACs and 224 ms latency on A100; TriDet 167 ms on A100. | Different devices and evaluation settings; cannot conclude DualDETR is 3× faster on our hardware. |
| X3D-M | About 3.8M parameters and 4.73G operations per reported 16-frame clip. | Potential cheaper RGB video encoder; transfer accuracy needs testing. |
| VideoMAE Base | About 87M parameters and 180G operations per reported 16-frame clip. | Larger video representation; potentially stronger motion semantics, not automatically cheaper. |
| Qwen vision encoder | One cited image-inference profiling study reported 12.36, 12.56, 24.91 and 180.10 ms on H100 for images of size 256², 512², 1024² and 2048² respectively. | Image profiling only, hardware-specific; insufficient to infer video extraction or complete VLM generation latency. |

FLOPs and MACs, temporal crop lengths, batch sizes and accounting conventions differ. These figures are not an apples-to-apples benchmark. Sources: [I3D](https://arxiv.org/abs/1705.07750), [RAFT](https://arxiv.org/abs/2003.12039), [X3D](https://openaccess.thecvf.com/content_CVPR_2020/papers/Feichtenhofer_X3D_Expanding_Architectures_for_Efficient_Video_Recognition_CVPR_2020_paper.pdf), [VideoMAE](https://arxiv.org/abs/2203.12602), [DualDETR](https://arxiv.org/abs/2404.00653), [Qwen profiling reference](https://arxiv.org/abs/2604.04929).

Illustrative scale calculations:
- At 10 optical-flow pairs/s on 30 FPS video, flow extraction alone would take approximately 3 times the footage duration. For 14.5 hours of single-view video that is about 43.5 GPU-hours, before I3D and I/O. This is an illustrative rate, not measured FineBio performance or a prediction on our VM.
- At 7.5 feature vectors/s, 2,048 float32 values per vector, 14.5 hours of footage gives about 3.2 GB decimal of atomic features, excluding padding, metadata, additional views, step features and compression.

Published DualDETR training used two Titan Xp GPUs with batch size 16 per GPU in a reported configuration. TadTR has short training runs reported using existing offline features. Neither establishes our training time or memory requirements. An 8–12 GB GPU might be a practical first feasibility test for cached-feature training, not an established minimum. Model sequence length, number of queries, batch size and software implementation may dominate.

### 7.3 Qwen vs I3D in deployment

A Qwen visual-only feature pathway avoids LLM autoregressive generation and potentially avoids separate RAFT/I3D passes. It can also share visual computation with a VLM verifier if feature interfaces are compatible. However, keeping full Qwen visual patch tokens, resizing images, sampling frames, merging tokens and retaining intermediate features have their own costs. Full Qwen generation is a different workload from encoder-only feature extraction.

Our previous VLM latency results primarily measured task inference/reconstruction, not the individual cost of video decode, feature extraction, optical flow and detector inference. They must not be interpreted as a measured extraction benchmark. There is no empirical result yet showing that I3D is faster or slower than Qwen visual-only extraction on our actual deployment hardware and footage.

After a proof of concept, measure separately:
1. Read/decode and frame sampling.
2. Optical flow.
3. RGB/flow I3D inference or alternative visual encoder inference.
4. Detector inference with cached versus live features.
5. Qwen vision and language generation, including repeated verification passes.
6. End-to-end latency, sustained throughput, peak VRAM and CPU RAM, disk I/O and stored feature footprint.

Use identical clips, hardware, preprocessing definitions and explicit batch/precision settings where possible. Compare accuracy at comparable latency or sampling budgets. Consider RGB-only I3D as an ablation, cheaper motion features, X3D, VideoMAE and Qwen encoder-only. Multi-camera processing increases compute unless representations or processing schedules can be shared.

### 7.4 Training and inference tradeoffs by method

| Method | Training | Inference | Main risk |
|---|---|---|---|
| Fine-tune an existing temporal detector checkpoint | Small adaptation and potentially faster convergence; new label heads required. | Essentially unchanged architecture; pretrained status does not reduce FLOPs. | Feature, vocabulary and domain mismatch. |
| Train temporal detector from random initialization on cached pretrained features | No upstream gradient/extraction; accessible comparison if compatible checkpoint unavailable. | Same detector compute as an equivalent fine-tuned architecture. | More optimization required; no inherited temporal detector priors. |
| Freeze shared VLM vision encoder, train prediction heads | Extract once or run frozen encoder with no training gradients through it; task supervision is focused. | Potential shared feature computation; no autoregressive generation for head outputs. | Features may omit motion or object-role details; storage can grow. |
| Internal temporal adapters / LoRA | Fewer trainable parameters than full fine-tuning, but backbone activations and backward computation remain. | Small adapter overhead, but repeated task passes possible; some LoRAs can be merged. | Memory, cross-task interference and architecture dependence. |
| End-to-end multitask backbone | Jointly learn perception representations and tasks. | Potential single shared forward path; efficient if engineered correctly. | High training cost, competing losses, insufficient data, hard-to-attribute improvements. |
| Multiple independent specialists | Each can use a suitable feature/execution path. | Duplicate computation and model residency unless features are shared or models scheduled. | System integration and inconsistent predictions. |

A shared backbone is an efficiency strategy, not a requirement for scientific progress. [Standley et al. (2020)](https://proceedings.mlr.press/v119/standley20a.html) provides relevant prior evidence that multitask performance depends on which tasks are trained together; sharing is not always beneficial.

---

## 8. Incremental experiment proposal: order, controls and decisions

### 8.1 Experiment ladder

The following experiment names are local to this proposal, not existing Qwen M0/E5 checkpoint names.

| ID | Configuration | Question |
|---|---|---|
| D0 (earlier discussion: M0) | Existing FineBio ActionFormer, same features and official partitions. | What is the baseline when evaluated under the chosen atomic-event definition? |
| D1 (M1) | Standard DualDETR, complete-action classifier, same features and partitions. | Does query-based dual temporal refinement improve detection without changing semantic representation? |
| D2a (M2A) | D1 with shared-query object/verb/target factorization. | Does compositional supervision improve component and complete-event recognition? |
| D2b (M2B) | D2a with a small explicit association or conditional predictor. | Does modeling component dependencies reduce incorrect tuples and role pairing? |
| Optional D1-single | Matched single-instance temporal query decoder or compatible TadTR. | Is a gain attributable to query-based detection generally or the additional dual-boundary refinement? |
| Optional D3 | Class-agnostic proposal initialization, alternative features, or spatial role grounding (one change per comparison). | Which diagnosed residual bottleneck is worth addressing next? |

Only the starting direction is agreed. D2b, D3 and all optional branches are conditional, not an execution queue. D1 first establishes an interpretable baseline. Depending on results, test D2a or investigate a basic configuration problem; do not proceed automatically through all models.

### 8.2 Checkpoint and implementation options

1. Inspect official DualDETR code release, dependencies, license, data interface and checkpoint availability.
2. If a compatible pretrained temporal detector exists, replace the classifier with the target vocabulary and fine-tune under the approved protocol. Document which weights transferred, frozen or reinitialized.
3. If no compatible checkpoint exists, train the temporal detector on cached FineBio features while retaining the published architecture. This is not foundation-model training from scratch.
4. Existing TadTR and ActionFormer implementations and [OpenTAD](https://arxiv.org/abs/2502.20361) ([repository](https://github.com/sming256/OpenTAD)) offer modular references, loaders and training/evaluation mechanisms. Confirm whether the required exact DualDETR model is supported; do not assume.
5. If source code is inaccessible or incompatible, report the limitation and obtain agreement on a faithful reimplementation, compatible framework port or TadTR fallback. Do not label a modified architecture as an officially reproduced DualDETR baseline.

A comparison of pretrained D1 with random-initialized D0 could conflate initialization and architecture effects. Use existing official baseline as a historical comparator, and where practical train matched baselines with comparable feature inputs, optimization and initialization conditions. Preserve both. Tune on validation only. Equal train steps are not necessarily equal compute or convergence; report both.

### 8.3 Data and input controls

FineBio: 226 trials, 32 participants, seven protocols, approximately 14.5 hours of egocentric footage; official train/validation/test trial counts 161/30/35. Use official splits without allowing views of a trial or repeated recordings to leak across partitions.

Before implementation, audit:
- Existing atomic I3D features: shape, channels, dtype, file IDs, missing trials, time axis, feature stride, alignment, source view and extraction provenance.
- Annotation vocabulary: complete action labels, object/verb/affected target mappings, optional roles, hand-specific labels, concurrent events, repeated same-class intervals and unknown values.
- Actual evaluation schema for the 244-class complete action label set and any deduplication/hand handling. Preserve official benchmarks and provide a separate explicitly documented simplified tuple evaluation if needed.
- Train/validation/test separation of vocab statistics and any threshold or tuple prior construction. Do not use test labels to create decision rules.
- Window length, clipping, max event density and decoder query count. Top-K proposal capacity is bounded by available positions; too few queries or too-short windows can reduce recall regardless of recognition quality.
- If whole recordings exceed memory limits, choose window overlap and boundary handling before testing. Native DETR-style set prediction avoids NMS inside a single set, but overlapping windows still require a defined cross-window stitching/deduplication policy.

Initially evaluate the same view and cached feature modality as the baseline. Third-person transfer and mixed-view training are later explicit tasks. Do not use held-out test recordings to resolve engineering choices.

### 8.4 Metrics and diagnostics

**Primary comparative evaluation**
- Official complete-action temporal mAP across FineBio's tIoU thresholds 0.3, 0.4, 0.5, 0.6, 0.7, including individual thresholds.
- Component temporal mAP for object, verb and affected target where meaningful. For a factorized decoder define how component confidence combines with event confidence and how duplicates are handled.
- Exact tuple detection mAP for <object, verb, target> under a declared role/hand policy. Keep it separate from official label metrics if different.
- Precision/recall, query utilization, proposal recall and event counts.
- Latency and peak memory, with feature extraction included or excluded explicitly.

**Error decomposition**
1. Missed candidates vs matched-but-wrong predictions: compare proposal recall and final recall.
2. Boundary localization: start/end absolute error, interval length bias and tIoU on carefully defined matched events.
3. Semantics: complete tuple accuracy vs correctly detected components, on predicted and ground-truth intervals.
4. Association: wrong role, wrong component pairing among concurrent actions, physically inconsistent tuple, repeated same-class confusion.
5. Event characteristics: duration, number of concurrent events, short actions, protocol, category frequency and camera view.
6. Generalization: rare or held-out combinations of known components; this is a separate experiment and must not contaminate official splits.
7. Human review: ambiguous labels, occluded events, unannotated but observed actions and potential false positives against incomplete references.

Use the same matching conventions when interpreting paired comparisons. Per-component recognition success and complete tuple success have different denominators if separately matched. To study association failures, also evaluate all components under the same event assignment. In any oracle evaluation report that reference intervals or object inputs were supplied. Unknown target labels should be masked rather than counted as true null targets.

Choose confidence scoring, thresholds, matching weights, loss weights, window size, candidate counts and optimizer schedules on training/validation with explicit policies. A product of component probabilities is a possible joint score but can penalize uncertainty and calibration differently from a flat classifier; compare score definitions separately if needed. Do not introduce implicit score advantages.

Report multiple independent seeds when feasible and trial-level paired bootstrap intervals (grouping dependent events/views by trial). Avoid treating frames or thousands of overlapping events from one experiment as independent statistical units. Retain per-trial raw outputs, configurations, logs and metrics.

### 8.5 Decision gates and interpretation

| Observation | Next research question |
|---|---|
| D1 improves boundary metrics and complete detection | Proceed to D2a to isolate semantic factorization. Evaluate downstream utility later. |
| D1 improves timing but not semantics | Compare component recognition on reference intervals; consider association or representation limits. |
| D1 has low recall before decoding | Inspect proposal generation, query count, temporal windows and feature alignment before adding semantic heads. |
| D1 underperforms ActionFormer | Check implementation fidelity, checkpoint initialization, label mapping, optimization, event density and postprocessing. Do not automatically infer that all query methods are inferior. Decide whether continuing D2a has independent scientific value. |
| D2a improves components but not tuples | Test a small association-aware decoder (D2b), including same-event matched diagnostics. |
| D2a already predicts coherent tuples | Avoid adding association complexity without measurable benefit. |
| Oracle intervals/roles expose feature-level errors | Probe stronger features or localized spatial evidence rather than add more temporal layers. |
| Offline gains fail third-person transfer | Investigate view/domain adaptation, not only architecture. |

No numerical acceptance threshold or GPU spending limit was agreed. Define them before execution. No experiment has yet been run as a consequence of this discussion. A pilot or sanity check requires the same explicit authorization as implementation.

---

## 9. Integration into Lab-CV after perception proof of concept

The larger system should remain modular enough to separate direct visual perception, verification and procedural reasoning.

```
Recorded lab video (one or multiple views)
        |
  visual / temporal features
        |
  candidate detection + event refinement
        |
  event list: interval, object, verb, target, uncertainty
        |
  targeted evidence retrieval / verification when warranted
        |
  procedural grouping and ordering
        |
  evidence-grounded execution log and possible deviations
```

### 9.1 Candidate events and procedure reconstruction

A chronological list of atomic events can be merged with current procedural-step specialist outputs (MS-TCN++/ASFormer or other tested models). Sort by timestamp and group related actions while preserving overlaps and uncertainty. Higher-level inference can propose step boundaries, distinguish alternative sequences and identify conflicts between observations and expected protocol.

The procedural model should not convert expected steps to observed events without evidence. Inference from neighboring actions or protocol context must be labeled as inference. An incomplete detector result is not proof an action did not occur. An isolated recognized action does not by itself establish correct procedural completion.

Qwen can remain useful for flexible reasoning, verification of selected video regions, interpreting unusual states and generating structured logs. Existing E5 may serve as a relevant reconstruction/verification comparator, but past susceptibility to erroneous specialist evidence motivates independent tests. Do not assume its fine-tuning makes it a reliable visual arbiter.

### 9.2 Targeted second-pass verification

Potential triggers:
- Low event confidence or incompatible component distributions.
- Conflicting predictions among the step and atomic specialists.
- Ambiguous role assignments, short/overlapping events or incomplete evidence.
- Potential mismatch with an expected step, without presupposing the protocol is correct.

Retrieve the relevant video interval and spatial evidence when available. The verifier should explicitly accept, revise, reject or mark the event unresolved and record its evidence. Compare verifier impact using actual footage, incorrect specialist input and controlled counterfactual pairs, rather than simply evaluating output plausibility.

This is a downstream research direction, not required for the initial detector test. It preserves the earlier distinction between sequence construction, inspecting suspicious regions and resolving inconsistencies.

### 9.3 Deployment: offline first, online later

The immediate research requirement is offline video-to-execution-log performance. A hood-mounted webcam deployment is a longer-term target. Third-person occlusion, viewpoint and object scale differ from wearable recording, so accuracy must be validated before operational use.

Vanilla offline DualDETR uses contextualized sequences that can include future evidence; it is not causal by default. A streaming variant would need finite past windows, causal feature extraction/attention or a bounded look-ahead policy, explicit provisional events, event finalization and overlapping-window state/stitching. Report algorithmic look-ahead and model compute separately. Detection latency for a completed event cannot be smaller than the necessary evidence horizon.

Possible deployment options include local GPU inference, a workstation serving internal endpoints to capture computers, or a shared inference service for multiple hoods. Remote deployment introduces bandwidth, queueing, availability, privacy and access-control requirements. These are system design alternatives, not hardware recommendations until measured throughput and accuracy are available.

---

## 10. Novelty, feasibility and publication strategy

### 10.1 What is realistic?

- Reusing a published detector and frozen cached features is the lowest-risk route to a lab-specific baseline.
- Fine-tuning a compatible available checkpoint is likely easier than full new-model training. Existing code and a matched feature extractor reduce engineering and compute uncertainty, but cannot guarantee an accuracy gain.
- Incremental changes to semantic heads or association scoring are feasible on the scale of this project. They are testable without redesigning the VLM.
- Designing a multi-object, spatiotemporal, end-to-end shared Qwen system from the outset has higher annotation, feature, optimization and integration requirements. Failure would be harder to attribute.
- A negative, well-controlled comparison may still identify a useful bottleneck and guide subsequent feature or grounding work.

### 10.2 What might support a workshop paper, student research venue or preprint?

A defensible contribution would answer a specific question not already resolved by generic architecture work. Potential framing:

**How do query-based temporal localization and compositional interaction recognition affect fine-grained laboratory event detection, especially when multiple actions overlap?**

Possible evidence:
- Reproducible controlled baseline across detector architectures using identical laboratory video features.
- Error decomposition that distinguishes boundary localization, component recognition and association.
- A lightweight association-aware extension justified by observed failures and compared with simpler heads.
- Optional controlled tests of rare combinations, viewpoint transfer, spatial evidence or downstream execution-log improvement where supported.
- Explicit performance/compute tradeoffs and annotation limitations.

A routine application of DualDETR to FineBio alone may be useful engineering but does not necessarily establish publication-level novelty. Factorized heads, aligned queries, attention-guided interactions, dense proposal initialization, shared backbones and temporal adapters all have prior art. Novelty cannot be claimed simply because they are combined. Prioritize a measurable scientific finding and a clear efficiency or accuracy improvement over architectural complexity. Conduct a fresh targeted novelty search before drafting any claim.

### 10.3 Remaining alternatives, preserved for future work

| Alternative | Why it was considered | Why not now / revisit trigger |
|---|---|---|
| Direct prompt/LoRA-only Qwen for all recognition | Broad pretrained grounding and a simpler interface. | Timing and interaction recognition remain weak in previous conditions; retain as baseline/verifier. |
| Fine-tune TadTR directly | Available established query-based temporal framework and checkpoints. | DualDETR offers explicit complementary instance/boundary localization; retain TadTR/single decoder comparison or fallback. |
| Original DETR-style spatial boxes then events | Physical objects and roles can anchor interactions. | Existing features are temporally pooled and spatial annotations sparse; revisit after localization errors are isolated. |
| Train completely new event transformer | Full architectural flexibility. | High engineering and attribution risk; use published framework first. |
| Immediately replace I3D with Qwen features | Potential one shared encoder and less redundant extraction. | Unproven lab role/verb transfer, extra extraction and unclear temporal representation; test later with controlled probes. |
| AdaTAD-inspired internal temporal adaptation | Adapt pretrained visual representations efficiently. | Larger training workload than cached features; justified if frozen feature probes are limiting. |
| Add dense/free/role-specific interacting queries together | Potential recall and association improvements. | Many changes at once, existing precedent, uncertain benefit; isolate query and association failures first. |
| Rendezvous-like explicit instrument guided spatial modules | Directly tackles manipulation/target associations. | Spatial tensors and suitable role evidence required; minimal shared-query association first. |
| Hard action grammar or fixed tuple whitelist | Prevent invalid predictions. | May suppress rare, anomalous or unseen legitimate interactions; use probabilistic compatibility and separate reasoning. |
| Simultaneously train temporal, object, step and VLM reasoning heads | Shared visual computation and potentially positive transfer. | Negative transfer, incompatible objectives and high attribution risk; establish task baselines first. |
| Online and multi-camera first | Matches eventual hood deployment. | Streaming causality, calibration and transfer create additional variables; prove offline performance and then expand. |

---

## 11. Items to resolve with the user before implementation

- [ ] Confirm D0/D1 comparison and whether the first concrete implementation step is code/checkpoint inspection only or includes an actual reproducibility run.
- [ ] Verify the official DualDETR repository, license, checkpoints, framework versions and available support; select an approved fallback if unavailable.
- [ ] Inspect FineBio I3D feature files and timestamp alignment, atomic ground truth and vocabulary.
- [ ] Decide the exact official-complete-action versus simplified-triplet outputs, handling hand identity, unknown roles and optional targets.
- [ ] Determine candidate/window setup based on training data density, memory and baseline convention.
- [ ] Agree on evaluation protocol, seed count, training budget, stopping criteria, scoring and reporting.
- [ ] Decide whether D1 is initialized from a compatible published checkpoint or trained on cached features, and how to control baseline initialization differences.
- [ ] Predefine conditions under which D2a, D2b, stronger features, spatial grounding or third-person adaptation are pursued.
- [ ] Record execution plan and versioned code/configuration before any training.

No project code, GitHub branch, data, model checkpoint or prior result has been modified by this document.

## 12. Reproducibility pointers and reference index

**Project artifacts**
- [Current Phase 3 report](https://chatgpt.com/library?file_id=libfile_20fffbb0bb9481918d2ac5a49763af90&account_id=personal)
- [Earlier Phase 3 evaluation and next-system handoff](https://chatgpt.com/library?file_id=libfile_d913d6906d9c8191ae672c74257f2ca6&account_id=personal)
- [Project repository](https://github.com/Fei-Q/lab-cv); [Phase 3 evaluation archive](https://github.com/Fei-Q/lab-cv/tree/phase-3/eval)
- [Literature matrix](https://docs.google.com/spreadsheets/d/150qfxBD2EwCbs9snA3X1uRvSHVxIstGG5b0APVAU-Wk/edit?gid=0#gid=0)
- Previously recorded Drive locations: [atomic features](https://drive.google.com/drive/folders/1AtolcxANmL-ZEtxUnJoeV5V9YrH6W0Dt), [step features](https://drive.google.com/drive/folders/1MjNQZOubW3UL512HfFuBIqlciuylAnfC), [atomic annotations](https://drive.google.com/drive/folders/1rJf5MrtL0EhW4arySWTql3kznO1BIV_z). Verify access and contents before use.

**Priority literature**

| Source | Main relevance |
|---|---|
| [FineBio](https://arxiv.org/abs/2402.00293), [journal version](https://doi.org/10.1007/s11263-025-02523-2) | Primary data, atomic action and procedural annotations, official baselines. |
| [DETR](https://arxiv.org/abs/2005.12872) | Learned set queries, cross-attention, one-to-one assignment. |
| [TadTR](https://arxiv.org/abs/2106.10271) | Temporal deformable attention, query-based action detection. |
| [ActionFormer](https://arxiv.org/abs/2202.07925) | Dense multiscale anchor-free temporal baseline. |
| [DualDETR](https://arxiv.org/abs/2404.00653) | Joint proposal initialization and aligned boundary/instance refinement. |
| [Rendezvous](https://arxiv.org/abs/2109.03223) | Component association and instrument-conditioned visual evidence. |
| [Rendezvous in Time](https://arxiv.org/abs/2211.16963) | Past-frame interaction context, online frame-level prediction. |
| [AdaTAD](https://arxiv.org/abs/2311.17241) | Parameter-efficient internal temporal adaptation. |
| [HOTR](https://arxiv.org/abs/2104.13682), [ST-HOI](https://arxiv.org/abs/2105.11731), [VRDFormer](https://openaccess.thecvf.com/content/CVPR2022/papers/Zheng_VRDFormer_End-to-End_Video_Visual_Relation_Detection_With_Transformers_CVPR_2022_paper.pdf), [VrdONE](https://arxiv.org/abs/2408.09408) | Instance-centric and spatiotemporal relation query precedents. |
| [DITA](https://www.sciencedirect.com/science/article/pii/S0925231224006854) | Nearby temporal query-generation precedent. |
| [I3D](https://arxiv.org/abs/1705.07750), [RAFT](https://arxiv.org/abs/2003.12039) | Existing RGB/flow representations and preprocessing. |
| [VideoMAE](https://arxiv.org/abs/2203.12602), [VideoMAE V2](https://arxiv.org/abs/2303.16727), [DINOv2](https://arxiv.org/abs/2304.07193), [X3D](https://openaccess.thecvf.com/content_CVPR_2020/papers/Feichtenhofer_X3D_Expanding_Architectures_for_Efficient_Video_Recognition_CVPR_2020_paper.pdf) | Alternative representation and cost tradeoffs. |
| [Qwen3-VL](https://arxiv.org/abs/2511.21631), [Cambrian-S](https://arxiv.org/abs/2511.04670) | Shared pretrained VLM features, video sensing and higher-level video understanding. |
| [Which Tasks Should Be Learned Together in Multi-task Learning?](https://proceedings.mlr.press/v119/standley20a.html) | Task sharing and negative transfer. |
| [OpenTAD](https://arxiv.org/abs/2502.20361) | Standardized implementations and comparative temporal detection tooling. |

**Documentation scope and caveats:** This document consolidates the public research discussion, previous Phase 3 findings and cited literature into an actionable decision record. It is a synthesis rather than a verbatim transcript. The identifier D0/D1/D2 is introduced here to avoid confusion with existing M0/E5 VLM checkpoints. Exact experiment hyperparameters, artifact contents, checkpoint availability, source licenses and deployment performance still require verification. Numerical comparisons reproduced from earlier reports or literature are not newly measured project results. The accepted direction is incremental DualDETR adaptation using existing I3D features, not preapproval to carry out every optional experiment.
