# LabCV Phase 3 evaluation

Completed experiments 2026-12-23 to 2026-12-25, UTC. This branch archives the post-training diagnostic, specialist-fusion, cross-view, and efficiency experiments; it does not replace the original LabCV reconstruction pipeline, notebooks or training results on main.

| Experiment | Focus | Completed |
|---|---|---:|
| [2026-12-24_stage1_lsv-procedural-monitoring](2026-12-24_stage1_lsv-procedural-monitoring/) | Published LSV transfer benchmark, text and swapped-video controls | 6,065 inference jobs, five models |
| [2026-12-24_stage2_finebio-capability-diagnostics](2026-12-24_stage2_finebio-capability-diagnostics/) | FineBio validation recognition, temporal and procedural reasoning, oracle and grounding diagnostics | 2,880 inference jobs, five models |
| [2026-12-24_stage3_specialist-fusion](2026-12-24_stage3_specialist-fusion/) | Matched specialist complementarity, joint extraction, crossed evidence and step fusion | 692 inference jobs, two models; CPU comparison |

| [2026-12-25_stage4_cross-view-perception](2026-12-25_stage4_cross-view-perception/) | FPV-to-TPV transfer and matched-budget dual view | 900 full jobs + 40 preflight |
| [2026-12-25_stage5_schema-and-incremental-progression](2026-12-25_stage5_schema-and-incremental-progression/) | CPU timing audit, V1 preflight, V2 native schema/history ablations | 8,945 archived CPU records; 256 V2 jobs including 60 preflight |

Stages 1 and 2 evaluate VLMs **without specialists**. Stage 3 compares video-only, specialist-only and fused evidence, reusing the frozen Stage 2 validation panel. The E3/E5 adapters were trained on specialist-conditioned reconstruction; these diagnostic results should not be compared directly to the historical full-system F1. Stage 1 M0 and 32B, Stage 2 E3 and optional multiview/COCO panels were not run. Preflight jobs are separate from totals. Stage 2 labels are annotation-derived agreement references, not human-verified visual facts.

- Read individual experiment READMEs for commands, methodology, corrections, metrics and interpretation.
- Source files correspond to the actual successful code fingerprints. The corrected E5 adapter config hash is included. Historical baseline config and original plans are retained for provenance. The corrected setup script and CPU verification/replay utilities were added after the runs and do not change the inference architecture.
- For Stages 1 and 2, complete exported predictions, summaries, panel references and available SQLite databases/logs are packaged in ZIPs for efficient Git storage; use Python's standard library zipfile to extract. The intermediate baseline database is explicitly incomplete for Cambrian; the complete parsed JSONL and scores are in the final report archive. No datasets, source recordings, checkpoint weights, or credentials are distributed.
- Source assets must be acquired separately under their applicable data/model access terms. See original project's provenance [commit b704fe2](https://github.com/Fei-Q/lab-cv/tree/b704fe23e69d3d8713b68f20dac3a7215d030089). Do not treat derived evaluation artifacts as a license to redistribute source FineBio data.
- Run `python3 eval/verify_results.py` from repository root to audit archive checksums and result counts and verify code fingerprints using CPU only. Stage 3 includes the exact runnable source and public aggregate tables plus fingerprints of the complete privately retained data and raw results. The verification script audits the public Stage 3 archive and its recorded completion counts; full replay requires authorized private inputs and result ZIP. See SHA256SUMS.txt for exact published files.

**Conclusion:** E5 shows modest transferable verb-recognition gains, but no improvement in full event tuple agreement. Strong context dependence, output failures, hand bias and the boundary panel's imbalanced target positions constrain claims about grounding and temporal localization. Ground-truth atomic observations assist step recognition compared with text only, but remain insufficient for reliable reasoning. Proceed with a targeted architecture study of specialist/VLM complementarity, structured temporal events and localized verification rather than broad model scaling.

**Stage 3 conclusion:** Fusing video with atomic specialist candidates improves joint role/hand agreement over video-only recognition but does not consistently improve specialist-only predictions. Wrong crossed evidence dominates verb decisions, and step fusion does not exceed the deterministic MS-TCN++ midpoint baseline. Prioritize synchronized cross-view perception and compact output schemas, followed by targeted evidence verification.


## December 25 update

- [Current system direction and training proposals](2026-12-25_next-system-direction/): TPV-default mixed-view perceptual adaptation, integrated event extraction, discovery/inspection roles, persistent history, efficient specialist alternatives, focused next experiments and research links. Proposals do not authorize new training.
- Stages 4 and 5 preserve exact source snapshots, tests, public aggregate tables, exact private archive/member hashes and CPU verification notes. Restricted recordings, stills, per-case outputs, annotation-derived inputs, and review keys remain in authorized private storage, following Stage 3 policy. V1 full GPU evaluation unavailable; V2 complete. See experiment READMEs for reproduction and scope.

## December 26–28 update: Stage 6 perceptual training

| Experiment | Focus | Status |
|---|---|---|
| [Stage 6A](2026-12-26_stage6A_independent-visual-adaptation/) | Mixed-view independent integrated event extraction | Complete, 200 updates |
| [Stage 6B](2026-12-26_stage6B_integrated-and-focused-training/) | Integrated-only versus integrated + focused continuation | Complete, 100 updates per branch |
| [Stage 6D](2026-12-27_stage6D_expanded-task-balanced-training/) | Expanded data coverage and example-balanced loss | Complete, 450 updates, 720 new checkpoint evaluations |
| [Stage 6E](2026-12-27_stage6E_lower-lr-continuation/) | Lower-LR continuation on same data | Complete, 450 updates, 360 new checkpoint evaluations |
| [Stage 6 research decisions](2026-12-25_next-system-direction/STAGE6_DECISIONS_2026-12-27.md) | Schema, training, adaptive inspection, persistent history and deferred specialists | Updated |

Stage 6 uses official training and validation splits; no test outcomes. Public aggregates and source snapshots are provided with exact private archive/member fingerprints, excluding case-level predictions, derived annotations, visual review keys and video. The Stage 6D original and runtime sources are distinct because of an explicitly recorded monitoring/evaluation integrity incident. See per-stage READMEs. Run `python3 eval/verify_stage6.py` for public checksums and source identity.

Stage 6E finished Dec 28 UTC. All 17 exported runtime source files match the previously archived prepared source exactly. The final checkpoint improves focused temporal mean IoU (0.206 to 0.356) and integrated F1 at tIoU .7 (7.99% to 9.78%), but reduces focused exact text agreement (28/45 to 23/45) and integrated validity (95.0% to 90.8%) relative to 6D-450. Retain both checkpoints for task-specific diagnostics; no blanket superiority or evidence that multitask training necessarily fails. No further training is authorized by this archive.

## December 29 update: Phase 4 temporal detection

- [Current progress and direction](2026-12-29_phase4-current-progress.md), including Stage 6A audit context and Stage 6 follow-up.
- [Phase 4 research plan and literature](2026-12-28_phase4-research-plan.md)
- [D1: atomic DualDETR](2026-12-29_phase4_D1_atomic-dualdetr/) (completed, 37.18% validation joint mAP)
- [D2A: compositional DualDETR](2026-12-29_phase4_D2A_compositional-dualdetr/) (completed scratch and warm GPU runs; see December 30 results)

No official test evaluation or TPV feature extraction completed in Phase 4. Retain raw data, weights and case-level predictions in authorized private storage.

## December 30 update: D2A outcomes and open-vocabulary direction

- [D2A results and scratch diagnostic](2026-12-30_phase4_D2A_results-and-diagnostics/RESULTS.md): both runs complete, scratch collapse (best 0.00461% joint mAP), warm 40.52% versus D1 37.18%. Aggregate metrics and CPU reproduction script included. No causal attribution of the gain or confirmed collapse root cause.
- Prospective class-agnostic event proposals, TPV feature pilot, open-vocabulary object discovery and dynamic event-to-object association are documented in the results discussion. No new training or test evaluation authorized.
