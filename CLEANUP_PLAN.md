# Submission cleanup plan (approved December 14, 2026)

Scope: final report's implemented methods and empirical evidence, with emphasis on E0–E5 source/data lineage, held-out evaluation, independent specialist analysis and the working demo. The final report is submitted separately. No new model experiments, training, GPU allocation, dataset edits or architectural changes are authorized by this plan.

Branches:
- main: working demo, initial commit d4f704ad19e0e0695c59ef6abe7ed89bc992fbca.
- archive/research-history: complete original tree + recovered exact source packages and aggregate provenance, verified at 5be65f8577ec6f8a065c06d4c960d09c418fd8c5. No cleanup of archive.
- submission-cleanup: incremental changes; merge only after verification and user review.

Target layout:
```text
README.md
.gitignore
docs/
  METHODS.md
  REPRODUCIBILITY.md
  DATA_ACCESS.md
src/
  specialists/
  training/
    initial_model/
    correction_supervised/
  evaluation/
    reconstruction/
    specialists/
assets/
  finebio/
  checkpoints/
  manifest.json
results/
  development/
  validation/
  test/
demo/
```
Configurations and tests stay with associated implementations. Preserve original hash-pinned package internals and working-directory assumptions; do not consolidate distinct historical versions by rewriting algorithms. Keep restricted data and large weights external. No separate report, configs, tests or experiments top-level tree needed.

## Progress and gates

- [x] Preserve research history and recovered packages. Archive commit 5be65f8577ec6f8a065c06d4c960d09c418fd8c5.
- [x] Stage 1: synthesize canonical methods, reproducibility and data access guides; update navigation and record plan. Historical paths retained during migration to avoid breaking old source-linked documentation. They are not active operating guidance.
- [x] Stage 2A: correction-supervised E1–E5 source consolidated in src/training/correction_supervised/ (77 exact source/provenance files, manifest and guide). All 22 base CPU tests and six GPU-patch CPU tests passed; four continuation CPU tests passed and one historical-export test skipped. All 644 updates/5,137 presentation IDs and execution hashes matched the completed run. Original training payload remains external; GPU reproduction not rerun. Legacy source paths temporarily retained pending Stage 6 link/dependency audit.
- [x] Stage 2B: initial reconstruction and E0. Recovered actual Phase III and E0 run-local source from Drive reports. 28 exact files in src/training/initial_model/, 18/18 pinned code hashes, E0 manifest matches E1–E5 source lineage; Phase III 450 presentations/57 updates and E0 800 presentations/100 updates verified. Retained five original package tests/audit files; syntax and focused CPU checks passed. Full historical test suite/GPU reproduction not rerun. Original data and weights remain external; legacy Phase III monitor.py absent. Legacy paths retained until final audit.
- [x] Stage 2C: evaluation source consolidated in src/evaluation/ (10 original held-out/specialist package files and 68 exact historical development package files, with new source manifest/guide and read-only regression). All five original final-test package checksums, 15 trainer hashes, six frozen input hashes and runner/config digests pass. Recomputed all 608 unique held-out outputs (1,028 stored records including 420 byte-identical reused natural cases), eight aggregate and 20 condition tables with 1e-12 tolerance; six specialist CPU unit tests pass. Original scorers remain in training directories; no fresh inference or real-data specialist rerun. Development source matched archived Git identity; full historical suites and input archive verification not rerun. Legacy paths retained until Stage 6.
- [x] Stage 2D: temporal specialists consolidated in src/specialists/. Original ZIP checksum and all 13 archived source file identities verified. Exact temporal.py, demo-compatible common.py (one external-manifest packaging line), original CPU tests and extracted temporal dependencies retained; original normalization/grouping referenced in hash-pinned trainer, not duplicated. Original and adapted runner each passed six CPU tests, four new evidence tests passed, three real feature arrays validated. No GPU/weight load or fresh inference; distinct final-test cache generation driver/receipts not independently recovered. Demo unchanged until Stage 5; legacy paths retained for final audit.
- [x] Stage 3: results consolidated under results/ with 13 data/provenance files and guide. Original 11 correction validation aggregate objects, eight held-out aggregate and eight by-condition files, original 644 correction updates/5,137 presentations, Phase III/E0 original selection and update logs, recovered specialist aggregate and AP files, and 12 report-derived numerical tables. 19 report table labels indexed; 159 displayed numerical cells matched available originals. Original specialist result ZIP recovered, source/manifest/cache hashes matched, and all three complementarity scopes reconciled against original per-step CSV counts. Raw alignments and inputs external; original earlier pilot/full Phase IV validation/visual result archives not recovered. No new inference.
- [x] Stage 4: assets/ canonical layout, 29 file identities/19 external folder locations, read-only verifier and optional demo config. E0/E3/E5 weight bytes and MS-TCN++ match expected hashes, Phase III and other adapter files/ActionFormer/test cache verified through Drive metadata; three partial features and six original archives verified; two source videos match current Drive checksums. All 13 locally staged files pass verifier, missing-file check returns nonzero. Complete trainer/E5 results/v5 replay have persistent private Drive access; created verified private handoff and standalone replay ZIP in existing owner-only final_demo. No permission changes; reviewer access, full dataset/cache, GPU/processor/optimizer state and separate specialist input archive not verified. Partial feature ZIP external with individual feature links; Stage 5 integrates paths.
- [x] Stage 5: demo integration. Canonical assets/archives discovery (v5 preferred), backward-compatible v4 upgrade preserving local previews, canonical specialist runner and staged path defaults, notebook setup and four-case regression. All four HTML exports and local CPU notebook runs passed; 272 case scores and 12 aggregate metrics matched. Explicit missing/mislabeled/corrupt archives rejected; legacy v4 preserved. Original viewer and GPU/model source unchanged; redundant identical native runner copies removed. Existing compatible environment used, no fresh dependency installation. Browser playback blocked by runtime local-file policy; Colab/GPU execution unverified. No changes to main/archive.
- [ ] Stage 6: final README, removal and merge. Remove superseded docs and source trees from submission branch after replacements and link/dependency audit. Confirm code hashes, tests, asset access, ignored data, scope and final README. Verify archive unchanged. Remove this temporary plan from final submission tree (retain via Git history). Merge without force-push.

## Stage 1 disposition map

The original docs directory is preserved in the [immutable archive](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/docs). Stage 1 establishes the three canonical documents rather than deleting old paths while legacy implementation READMEs still refer to them. Final deletion is explicitly Stage 6 after Stage 2–5 migrations. Review basis: original repository inventory, current architecture, executed phase-specific records and evaluation methodology, archived source packages and manifest, the supplied report's methods/results/appendix scope, and demo code documentation. Earlier roadmaps and literature reviews are classified by scope/status rather than re-adjudicated as new research.

| Original group | Destination or reason to archive |
| --- | --- |
| ARCHITECTURE, PROJECT_SCOPE, PROJECT_SCOPE_AND_ROADMAP, CURRENT_STATUS | METHODS + REPRODUCIBILITY; superseded progress/roadmaps archived |
| COURSE_SUBMISSION | Report submitted separately; demo and access instructions in REPRODUCIBILITY/DATA_ACCESS; old AI policy superseded by user's TA clarification |
| docs/evaluation | METHODS scoring; REPRODUCIBILITY provenance; exact results retained for Stage 3 |
| docs/operations | REPRODUCIBILITY execution and environment; DATA_ACCESS inventory; live monitoring/backup history archived |
| phases/00–02 | METHODS development trajectory; original results for Stage 3, not early implementation recovery |
| phases/03–04 | METHODS executed dataset/configuration and E0 lineage; REPRODUCIBILITY original source/run archive; exact results for Stage 3 |
| phases/correction_supervised | METHODS finalized supervision/model/metrics; REPRODUCIBILITY exact E1–E5 execution and verification; Stage 3 metrics |
| docs/archive, docs/decisions, docs/references | Archive branch only after final link audit; no duplication of speculative plans or literature in final submission |
| Old root README and AGENTS | Interim navigation and research safeguards replaced; final README in Stage 6 |

Stage 1 does not certify all historical docs as individually scientifically revalidated. All original records remain byte-preserved in the archive. New guides reconcile actual final data and run hashes, current held-out evaluation status, final v5 demo, and archive verification. Stage 3 consolidated relevant reported results, including recovered specialist results. External asset access and the original specialist input archive remain open. E0 and Phase III exact run-local code recovered in Stage 2B. No changes to model/data/scoring/implementation or main during Stage 1.
