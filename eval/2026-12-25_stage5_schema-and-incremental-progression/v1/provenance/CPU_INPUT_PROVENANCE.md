# Inputs
- Stage 1 archived output archives from Fei-Q/lab-cv, branch phase-3, eval/2026-12-24_stage1_lsv-procedural-monitoring/results/.
  - baselines-complete.zip, Git blob b8a51ae6061b6905021ea7d3c5340317a73fd795
  - labcv-e3-e5-complete.zip, Git blob 89d6bbbdac9c602e53d678f317a7d741799ee475
- Stage 2 stage2_predictions.jsonl, sources.json, panel_manifest.json are unchanged copies from LabCV_Stage2_Results_20261224-163751.zip in the Stage 4 preparation workspace (report/predictions.jsonl and panel/).
- No video or reference labels were embedded into Stage 5. sources.json is used solely for verification of the 30 official validation video assets. Annotation hash keys are not used for selection, inputs or scoring.
- vendor/stage1 contains the unchanged Stage 4 archived Stage 1 backend, common functions (including checkpoint verification), and config. No GitHub writes were made.
