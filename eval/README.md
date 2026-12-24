# LabCV Phase 3 evaluation

Completed 2026-12-23 to 2026-12-24, UTC. This branch archives the two post-training diagnostic experiments; it does not replace the original LabCV reconstruction pipeline, notebooks or training results on main.

| Experiment | Focus | Completed |
|---|---|---:|
| [2026-12-24_stage1_lsv-procedural-monitoring](2026-12-24_stage1_lsv-procedural-monitoring/) | Published LSV transfer benchmark, text and swapped-video controls | 6,065 inference jobs, five models |
| [2026-12-24_stage2_finebio-capability-diagnostics](2026-12-24_stage2_finebio-capability-diagnostics/) | FineBio validation recognition, temporal and procedural reasoning, oracle and grounding diagnostics | 2,880 inference jobs, five models |

Both stages evaluate VLMs **without specialists**. The E3/E5 adapters were trained on specialist-conditioned reconstruction; these diagnostic results should not be compared directly to the historical full-system F1. Stage 1 M0 and 32B, Stage 2 E3 and optional multiview/COCO panels were not run. Preflight jobs are separate from totals. Stage 2 labels are annotation-derived agreement references, not human-verified visual facts.

- Read individual experiment READMEs for commands, methodology, corrections, metrics and interpretation.
- Source files correspond to the actual successful code fingerprints. The corrected E5 adapter config hash is included. Historical baseline config and original plans are retained for provenance. The corrected setup script and CPU verification/replay utilities were added after the runs and do not change the inference architecture.
- Complete exported predictions, summaries, panel references and available SQLite databases/logs are packaged in ZIPs for efficient Git storage; use Python's standard library zipfile to extract. The intermediate baseline database is explicitly incomplete for Cambrian; the complete parsed JSONL and scores are in the final report archive. No datasets, source recordings, checkpoint weights, or credentials are distributed.
- Source assets must be acquired separately under their applicable data/model access terms. See original project's provenance [commit b704fe2](https://github.com/Fei-Q/lab-cv/tree/b704fe23e69d3d8713b68f20dac3a7215d030089). Do not treat derived evaluation artifacts as a license to redistribute source FineBio data.
- Run `python3 eval/verify_results.py` from repository root to audit archive checksums and result counts and verify code fingerprints using CPU only. See SHA256SUMS.txt for exact files.

**Conclusion:** E5 shows modest transferable verb-recognition gains, but no improvement in full event tuple agreement. Strong context dependence, output failures, hand bias and the boundary panel's imbalanced target positions constrain claims about grounding and temporal localization. Ground-truth atomic observations assist step recognition compared with text only, but remain insufficient for reliable reasoning. Proceed with a targeted architecture study of specialist/VLM complementarity, structured temporal events and localized verification rather than broad model scaling.
