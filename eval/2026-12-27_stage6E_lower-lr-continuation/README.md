# Stage 6E: lower-LR continuation (prepared, not executed)

Continue 6D-450 on exactly the same 3,600 rows and validation panels for 450 more updates, with unchanged visual/decoder LoRA, per-example objective, inputs and task mix. Fresh AdamW; decoder peak 1e-5, visual 5e-6; shuffle seed 45 instead of 44. Evaluate steps 225 and 450 (360 total cases). Rationale: D's later improvement and early regression motivate a lower-LR continuation with no expensive duplicate control. This tests a practical next training phase, not an isolated causal effect of LR.

See [exact prepared package](source/README.md) for commands. All seven CPU tests and archive-based mock queue integration passed, including induced evaluation failure and recovery. No live GPU preflight/training/evaluation or new measured performance as of this archive. Parent weights and manifests verified at VM preparation; no test access. Monitor explicitly excluded from scientific source hash, includes last progress/completion and refresh timestamps, stale/failed worker and PID diagnostics, and restartable queue. Original package receipt retained. Expected wall time about 10.3 hours training plus 1.2–1.5 hours evaluation; estimate, not measured.

Do not confuse planned configuration with results.
