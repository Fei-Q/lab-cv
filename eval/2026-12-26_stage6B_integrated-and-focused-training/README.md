# Stage 6B: integrated continuation and focused inspection (completed)

Compare two continuations from 6A step 200, using the same 800 clips, one epoch, 100 updates, new AdamW, decoder peak LR 2e-5 and vision 1e-5. A continues integrated event extraction (800 examples); C allocates 400 integrated and 100 each focused object, action, interaction and temporal cases. Focused inspection conditions on a narrowly phrased question about the same whole clip, rather than requiring exhaustive reconstruction; it does not implement crop/zoom or a separate visual encoder. No specialist/context inputs, no counterfactuals. See exact archived source, plans, training metadata, and [source README](source/README.md).

## Validation

Matched 120 integrated cases and 60 focused questions (15 per task); same validation data, no test. Full model output validity and performance are distinct.

| Checkpoint | Integrated valid | Untimed F1 | tIoU .5 F1 | Integrated s/case | Focus valid | Exact text (45) | Temporal IoU >= .5 (15) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6A | 83.3% | 46.93% | 15.59% | 18.67 | 15/60 | 0 | 0 |
| 6BA | 88.3% | 50.44% | 16.01% | 18.07 | 15/60 | 0 | 0 |
| 6BC | 90.8% | 51.45% | 17.79% | 17.77 | 60/60 | 15 | 0 |

C's 15 text agreements comprise object 10, action 3, interaction 2. Format mismatch limits A and 6A comparison. C's focused latency 3.87 s versus 4.38 s for A. Despite equal counts, focused targets comprise 4,521/152,074 supervised tokens (2.97%), temporal 1,409 (<1%). A processes 278,484 supervised tokens; both take roughly 1.98 hours each. Consequently the experiment compares practical training mixes, not equal supervised-token exposure. An exact phrase match is neither necessary nor sufficient for semantic correctness.

Proceed with C as working initialization and increase coverage/short-answer contribution rather than repeatedly train separate adapters. This is a pragmatic decision under GPU cost constraints, not evidence of causal superiority of one training objective.

## Reproduction / archive

Runtime source matches plan code hash. Reuse authorized Stage 6A run inputs and weights; follow source README. Results contain public aggregate breakdowns by view, protocol, duration, annotation status and task, both training curves and approved plans. Complete private result archive includes 6A, 6BA and 6BC; receipt includes every member's SHA256. Case outputs, labels, review keys and weights are not redistributed.
