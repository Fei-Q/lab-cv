# Correction-supervised native-video training

Current continuation of Phase IV; run p4-correction-v1.

- [Base trainer](base/README.md): exact LabCV_Correction_Training_Run source, preparation/finalization, supervision masks, native media, evaluation, checkpoint and monitoring scripts. [Input contract](base/INPUTS.md), [data hashes](base/data_file_hashes.json), [CPU tests](base/RUNNER_CPU_TESTS.txt).
- [CPU prefetch patch](patches/cpu_prefetch/README.md): exact first resume-only patch. It permits a larger frame-cache cap and overlaps CPU prep with GPU computation.
- [GPU speed patch](patches/gpu_speed/README.md): exact second patch, applied after the first. Includes run_training.py and gpu_speed.py, profiling, continuous prefetch, optional RAM feature cache and selective checkpointing. [Test record](patches/gpu_speed/CPU_TESTS.txt).
- [Aggregate provenance](provenance/): final training distribution, visual audit summary and source hashes; no example-level targets.
- [Implementation and observed run state](../../../../docs/phases/correction_supervised/implementation_and_run.md).

The base package, CPU patch and GPU patch are successive snapshots. Do not overwrite the original base runner or flatten the patches: installers verify exact predecessor hashes and require a paused existing run. For the active VM, the source of truth is its installed code and runtime revision receipts, not a fresh checkout. Use the actual complete ZIPs with their original directory names and data; the source-only Git import intentionally omits generated data and does not recreate a training-ready directory. The GPU profile selects measured optimizations on the VM; CPU tests do not establish actual speed or GPU equivalence.

No training or VM action is authorized by this publication.
