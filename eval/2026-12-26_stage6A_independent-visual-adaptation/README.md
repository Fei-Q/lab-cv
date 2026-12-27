# Stage 6A: independent visual adaptation (completed)

Scientific question: can a Qwen3-VL-4B-Instruct adapter learn direct integrated event extraction from video without relying on specialist predictions, protocol text, or execution history? Stage 4 demonstrated cross-view transfer limitations; the deployment decision is TPV by default (hood-mounted cameras), with FPV retained for diversity. The goal is procedural reconstruction, not replication of FineBio's task taxonomy.

## Design and reproduction

- Mixed-view training, 800 camera clips/600 underlying windows across all 161 official train trials, 22 participants, seven protocols; 200 each T1/T2/T5/FPV. Independently sampled 6/12/24-second clips, native video input at 4 FPS and 640px long edge. 120 validation clips; no test access.
- Compact JSON event list, e.g. `[[[0.8,1.6],"Pick up pipette"]]`. Each item is a relative start/end interval and short visible event description. No separate object IDs, positional source/target slots, duplicate historical events or predicted protocol steps. Prefer consistent vocabulary, accept synonyms in principle; current exact phrase scoring is not semantic evaluation.
- Qwen3-VL-4B-Instruct M0 initialization; decoder and visual LoRA (rank 16, alpha 32, dropout 0.05), BF16, assistant-only loss, 8 examples/update, 200 updates (2 epochs). 556,968 supervised tokens; approximately 3.93 hours training. See exact plan/config/parameter names and training curve.
- Annotation conversion collapses duplicates and avoids claims about liquid transfer or plunger motion not safely identifiable from TPV. Coarse review of 10 training and 10 validation TPV clips; 790/800 training and 110/120 validation clips remain weak annotation references. No unreviewed annotation-empty windows become negatives. Identity synchronization assumed, not independently frame-verified.
- Source matches frozen code hash. Follow [source README](source/README.md) on VM with authorized archives, published vocabulary, correct review files and mapping from original private package. The public source deliberately omits mapping, per-case review decisions, post-review case notes and clips (receipt hashes retained); it is not a standalone dataset. Stage6A_VM_v2 is the actual source, not initial v1.

## Results

120 held-out validation clips: M0 and E5 fail strict output schema on all 120; their strict zero score is not evidence of zero visual understanding. Stage 6A obtains 100/120 valid outputs (83.3%), untimed phrase F1 46.93%, timed event F1 15.59% at tIoU >= .5 and 6.22% at .7, 18.67 seconds/case. Subsequent focused panel (60) shows 15/60 schema-valid outputs and zero exact text agreement (format-limited). See aggregate JSON, coverage, original plan, and the Stage 6B matched comparisons. These metrics measure annotation-derived agreement, not demonstrated factual correctness. Full result archive includes 6A and 6B together; see Stage 6B receipts.

Next: preserve integrated extraction while improving targeted question answering through a continuation comparison.
