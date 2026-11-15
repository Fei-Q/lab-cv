# SteMy literature reviews

**Purpose:** Source-grounded research notes grouped by problem, not by the model currently selected. Architecture decisions and implementation priorities belong in [`docs/decisions/`](../decisions/README.md).

**Review date:** 2026-11-15. Literature status, release availability, and benchmark results should be rechecked before publication.

## Completed topic

| Topic | Review | Paper-level analyses | Scope |
| --- | --- | --- | --- |
| 01. Laboratory Procedure Understanding & Assistance | [Thematic review](./01_laboratory_procedure_understanding/README.md) | [Paper notes](./01_laboratory_procedure_understanding/papers/) and [comparative matrix](./01_laboratory_procedure_understanding/comparison.md) | Laboratory video-to-step/action understanding, protocol alignment, assistance, documentation; what has actually been demonstrated and what remains unverified |

## Future topic taxonomy (not yet researched in this directory)

02. Video Action Recognition & Temporal Localization; 03. Video-Language Models; 04. Procedural Reasoning, Hierarchical State & Protocol Alignment; 05. Laboratory & Procedural Video Datasets; 06. Hand-Object Interaction; 07. Object Detection, Grounding & Tracking; 08. Evidence-Grounded Video Reasoning & Reliability; 09. Model Adaptation & Domain Generalization; 10. Evaluation & Methodology; 11. Procedural Error Detection & Intervention; 12. Online / Streaming Video Understanding; 13. Scientific Workflow Automation & Documentation; 14. Human-AI Interaction.

Create these **one topic at a time** after source review. Avoid duplicate paper summaries: give each work one primary note and cross-link it from related topics.

## Review conventions

- **Demonstrated:** authors evaluated the stated task/metric on the stated samples. **Author interpretation:** the paper's explanatory claim, not independently verified. **SteMy inference:** our hypothesis or design consequence requiring validation.
- Report the actual input format, output, training population, evaluation population, metric, and split for every number.
- Do not compare different datasets' accuracy, F1, temporal mAP, binary-error accuracy, protocol-quality scores, or latency as if they measured the same thing.
- Prefer peer-reviewed papers, followed by openly labeled preprints and official dataset/model cards; treat engineering demonstrations separately from controlled model evaluations.
- `Not observed` is not equivalent to `did not occur`; protocol expectations are not visual ground truth.
- Cite original papers and public artifacts via persistent URLs. Notes contain analysis and paraphrase rather than reproducing full copyrighted text or copies of figures.
- Keep dataset licenses, possible training/evaluation overlap, prompt leakage, and missing error labels visible in comparisons.
