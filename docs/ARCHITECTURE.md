# Current architecture and interface contracts

**2026-12-06 ET.** Distinguish the executed Phase IV pipeline from the approved next representation. No new backbone, adapter family or GPU execution authorized here.

## Executed pipeline

```mermaid
flowchart TD
    V[Source recording / virtual edited timeline] --> M[Timestamped visual samples]
    S[Frozen MS-TCN++ procedural predictions] --> A[Align candidate intervals]
    F[Frozen ActionFormer atomic predictions] --> A
    M --> Q[Qwen3-VL-4B-Instruct + decoder QLoRA]
    A --> Q
    O[Independent expected SOP] --> Q
    Q --> L[Window execution log]
    A --> B[Deterministic B0 assembly]
    L --> E[Evaluator]
    B --> E
    R[Reference annotations and evaluator-only provenance] --> E
```

MS-TCN++ provides local and recording-wide step hypotheses; ActionFormer supplies candidate atomic actions and object roles, not ground truth. Align to the requested recording-relative timeline, with uncalibrated scores. Preserve source IDs and edited timeline mappings externally. The expected SOP specifies what should happen; never infer reagent identity, transfer success or a locally missing expected step solely from it. B0 is a deterministic baseline, not a Qwen model.

Qwen uses a shared QLoRA adapter, frozen vision encoder, pinned revision `b5de4d4fe33c25175f7c795d8926a4915d264377`. Phase III E3 warm-started P4; P4 E2 is the preferred next initialization. Dense DETR/BoT-SORT and broader spatial evidence exist as earlier optional research assets, but were not supplied in the executed Phase IV dataset. Do not make them mandatory or claim current results depend on them.

### Input and output of executed P4

Timestamped individual images (nominal 1 FPS overview, selected dense 4 FPS regions, 64-image cap, 768×576), local atomic/procedural candidates, global procedural candidates and compact independent SOP. Native V1/V2/V3 and A3 changed visual inputs only at inference, with some prompt and multi-pass differences. See [dataset implementation](decisions/2026-12-06_LabCV_Phase_IV_Dataset_and_Implementation.md) and [video experiments](decisions/2026-12-06_LabCV_Phase_IV_Visual_Input_Experiments.md).

Output is one JSON object with `steps`; every occurrence has `step`, `time`, `objects`, `desc`, `flag`. Preserve repeated occurrences and recording-relative seconds (virtual output timeline for edited footage). Use null where unknown under the contract. Ordinary correctness is not automatically verified, and absence of a step in a local window is not proof of protocol omission. Current evaluation is window-level; a reliable end-to-end recording aggregation and review workflow still needs demonstration.

## Approved next representation (not yet trained)

```mermaid
flowchart TD
    W[Full window at 4 FPS] --> Q[Same backbone and P4 E2 initialization]
    I[Optional detail clips at 12 or 16 FPS] --> Q
    S[Same procedural and atomic candidates] --> Q
    O[Independent SOP] --> Q
    Q --> C[Corrections with supporting evidence]
    C --> L[Complete steps log]
    C --> E[Correction and consistency evaluation]
    L --> E
```

Use native videos with 768×576 geometry. Select detail intervals adaptively by operation duration and context budget during data preparation. Do not tell the model why an interval was selected. The planned data mix contains overview-only, error inspection and confirmation clips; shared-evidence counterfactual pairs remain overview-only. The reported manifest has 705 detailed and 472 overview-only examples; 860 error and 215 confirmation clips. Exact token lengths, memory and visual-review changes remain pending.

Target schema (illustrative):

```json
{
  "corrections": [
    {
      "op": "modify",
      "from": [{"step": "spindown", "time": [12, 15]}],
      "to": [{"step": "vortex", "time": [11, 14]}],
      "evidence": ["place microtube on vortex mixer"]
    }
  ],
  "steps": [
    {"step": "vortex", "time": [11, 14], "objects": ["micro tube", "vortex mixer"], "desc": "Placed microtube on vortex mixer.", "flag": null}
  ]
}
```

Operations: insert 0→1, remove 1→0, modify 1→1 (label/time/both), merge multiple→1, split 1→multiple. Both sides are arrays of step/time objects. No changes: empty corrections. Evidence is brief relevant atomic actions, interactions or state changes; empty if not supported. Annotation-derived training evidence is not direct visual verification. Generate corrections before steps, check consistency. Retain exact original steps targets except separately approved/versioned training annotation amendments. The final log represents actual observed or supported activity, not ideal protocol.

## Responsibilities and unresolved boundaries

| Component | Status |
| --- | --- |
| Video and specialist temporal alignment | Executed on Phase IV snapshot; native multi-video inference demonstrated |
| Corruption and virtual omission/repetition | Executed deterministic preparation; simulated deviations, no genuine new specialist inference |
| Explicit correction and evidence targets | Reported prepared; ambiguity audit and training loss policy pending |
| Native-video SFT with detailed clips | Pending runner, exact context and training memory verification |
| Adaptive inspection selector | Deferred; A3 intervals supplied by evaluator |
| Cross-window reconciliation | Longer-term product requirement, not established by window metrics |
| Independent visual verification | Priority extraction notebook prepared; review pending |
| Spatial grounding, calibrated uncertainty, streaming | In research scope, optional/deferred for this immediate run |

See [correction-supervised design](decisions/2026-12-06_LabCV_Correction_Supervised_Training.md), [evaluation methodology](evaluation/metrics.md) and [operations](operations/training_and_inference.md). Do not confuse the intended interface with validated model behavior.
