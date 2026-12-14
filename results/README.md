# Empirical results

Numerical evidence for the separately submitted report, with the original evaluation scopes preserved. [MANIFEST.json](MANIFEST.json) records input/archive SHA-256, member/file digests, source status and a mapping for all 19 numerical report tables. Methods and scoring definitions are in [Methods](../docs/METHODS.md). Execution lineage and data access are in [Reproducibility](../docs/REPRODUCIBILITY.md) and [Data access](../docs/DATA_ACCESS.md).

## Development

- [Phase III original selection](development/phase3_selection.json) and [57 update records](development/phase3_updates.jsonl): 15 validation windows, 52 annotated procedural steps. Includes specialist assembly, frozen VLM and three training epochs.
- [Phase IV original selection](development/phase4_selection.json) and [100 update records](development/phase4_updates.jsonl): original 35-case training screen; selected epoch 2 is E0. This is not the full 136-case comparison.
- [Reported development tables](development/reported_tables.json): displayed values and scope notes from the supplied report source, including dataset composition, model selection, spatial and temporal specialist diagnostics, Phase I/II activity recognition, initial reconstruction, 136-case cross-stage comparison, and 49/50-case visual-input comparisons. Cells are stored as displayed strings (including counts, dashes, units and rounded values); related immutable historical records are linked per table. This is a transcription of numerical tables, not independent re-evaluation. Original full Phase IV validation and native-video/inspection result exports and earlier pilot/activity-recognition result archives were not recovered in this stage. Where original metrics are available, they take precedence over rounded report-derived cells.

## Correction-supervised validation

| File | Scope |
| --- | --- |
| [correction_metrics.json](validation/correction_metrics.json) | All 11 original aggregate objects: B0 and E3/E4/E5 full 136-case overview; seven 52-case annotation-guided detail screens (steps 50, 100, 148, 272, 396, 520, 644) |
| [correction_updates.jsonl](validation/correction_updates.jsonl) | Exact original 644 optimizer update records; presentations field is cumulative, not per-update |
| [correction_epochs.json](validation/correction_epochs.json) | Five per-epoch summaries calculated from update logs: update range, sample presentations, token-weighted loss, supervised tokens and logged update duration |

Training presentations: 1,177 + 4 × 990 = 5,137. Logged update duration 40.8208 hours is not total runtime or cloud billing. The 52-case and 136-case results must not be compared as matched input conditions without restricting to identical case IDs and references.

## Held-out test

| File | Scope |
| --- | --- |
| [reconstruction_natural.json](test/reconstruction_natural.json) | 105 unmodified windows (primary); all 35 official test recordings; M0/E0/E3/E5 |
| [reconstruction_all.json](test/reconstruction_all.json) | 152 correlated cases/model (105 natural + 39 prediction corruption + 4 edited video + 4 combined); diagnostic, not independent additional samples |
| [specialist_metrics.json](test/specialist_metrics.json) | Original independent specialist aggregate export: full 35 recordings, raw 105 windows, model-visible 105 windows |
| [specialist_ap_by_class.csv](test/specialist_ap_by_class.csv) | Exact original confidence-ranked atomic AP by class/threshold |

The reconstruction JSON files preserve the complete original aggregate and separate by-condition metric objects for each model, including counts, thresholds, validity, correction operations and timing. Numeric values are unchanged; JSON objects are combined and reserialized to reduce file clutter. All eight aggregate files and eight by-condition files are represented. The original per-file byte hashes and archive identity are recorded in the manifest; byte-identical originals remain in the authoritative archives. The original specialist metrics and AP CSV are copied byte-for-byte.

### Main test results (percent, except counts)

| Metric | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Natural step F1@.5 | 14.53 | 12.61 | 85.25 | 86.09 |
| Natural step F1@.7 | 12.85 | 10.21 | 74.43 | 76.60 |
| Natural object F1 | 2.56 | 10.87 | 74.87 | 75.22 |
| Natural description F1 | 0.57 | 8.68 | 74.74 | 75.95 |
| Natural full schema valid /105 | 2 | 1 | 100 | 103 |
| Pooled enabled correction F1 | 0.00 | 0.69 | 17.36 | 10.31 |

M0/E0 use the same correction-first prompt although not trained for that schema; improvements are partly output adaptation. Model-visible MS-TCN++ step F1@.5 is 88.01%; E5 preserves 260/268 initially correct steps and recovers 3/38 missed reference occurrences. No separate B0 VLM test condition. The independent specialist analysis reports complementary atomic coverage for 26/36 assessable missed procedural steps; it does not establish which individual corrections used that evidence.

## Provenance and verification

Stage 2C independently reproduced scores for all 608 unique held-out model-case outputs (1,028 stored records including 420 byte-identical reused natural cases); eight aggregate and 20 condition tables match within 1e-12. Repeat with the [read-only CPU archive verifier](../src/evaluation/reconstruction/held_out/verify_archive.py). No new inference.

Stage 3 recovered the original [specialist result archive](https://drive.google.com/file/d/1PIQNzXnoiVJf_kLOHfeOvxdYX5umCKcl/view) (SHA-256 ba92aac1487f8e02710e46d688fa4f416b8fa817afa21cf51e02985f7ac463fd). ZIP integrity, executed script SHA-256, frozen test manifest and specialist input-cache hash agree. Across all three scopes, six count fields in each of the matched/missed step groups independently sum to the original complementarity totals from the saved per-step CSVs. This is an aggregate reconciliation, not a rerun of native inference or temporal alignment. The full alignment and case CSVs remain externally accessible to authorized users only. The separate original specialist input archive has not been recovered.

159 numerical cells in the supplied report's primary and supplementary tables were checked against recovered aggregate files at their displayed precision. This is a targeted verification, not a claim that every report cell or earlier experimental archive was independently revalidated. Five correction epoch summaries were reproduced from the original update logs, which end at step 644 / 5,137 presentations.

Do not commit raw predictions, input/target records, reference annotations, per-recording alignments, footage or weights. Full raw result archives, including model audits, manifests and original byte-identical metrics, remain external; the prior [aggregate archive](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/results/LabCV_Final_Results_Summaries.zip) remains preserved. No report source or PDF is included.
