# Research phases

Chronological research record; current direction and next steps are maintained in [CURRENT_STATUS.md](../CURRENT_STATUS.md). Each phase index links its design, actual preparation and findings when available. Experiment-specific implementation documents remain alongside their code.

- [Model selection and frozen baselines](00_model_selection/README.md): Initial and expanded Qwen comparisons are preserved with their experiment code and raw-output specifications. The early provisional 8B selection was later superseded by 4B for practical integrated training.
- [Phase I: integrated multitask training](01_multitask_training/README.md): Completed exploratory M1. Epoch 1 selected by the historical composite; later phases supersede the immediate multitask training plan.
- [Phase II: visual-only training](02_visual_only_training/README.md): Three completed task-specific pilots; independent dense recognition and temporal grounding remained limited.
- [Phase III: execution reconstruction](03_execution_reconstruction/README.md): Completed execution-v1 run-v2; E3 selected, near deterministic baseline but weak evidence of independent correction.
- [Phase IV: counterfactual execution training](04_counterfactual_training/README.md): Completed expansion, two training epochs, full development validation and native-video/targeted-inspection inference. E2 retained as preferred continuation. The initial plan is historical.
- [Correction-supervised continuation](correction_supervised/README.md): Current direction within Phase IV; no formal Phase V designation. Visual audit and supervision masks finalized; five epochs completed through update 644. [Completed results and provenance](correction_supervised/completed_epochs_1_5.md). E3 and E5 retained for different capability comparisons; no further run approved.

[Cross-phase results](../evaluation/results_summary.md) · [Historical decisions](../archive/README.md)
