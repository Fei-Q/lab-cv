# Course submission and reproducibility plan

**2026-12-09 ET.** Planning and engineering checklist, not the final course report, not implemented functionality and not authorization for further experiments. See [current status](CURRENT_STATUS.md) and [completed correction-supervised experiments](phases/correction_supervised/completed_epochs_1_5.md).

## Submission requirements

The user-provided newer announcement specifies December 16, 2026, 11:59 PM; no late submissions; 6–8 report pages excluding references, ICML template, authors/contributions section; video limited to three minutes per person, including a short working end-to-end demo, clear audio and visible presentation; GitHub link and README with project overview and run instructions. The [original course notebook](https://drive.google.com/file/d/1PwHO6QpkN9a4UTnGtiD1WbIzWR2fFH-H/view) instead lists December 14, a minimum ten-page report and both notebook/PDF. Verify the current portal's notebook/format requirements; the newer announcement supersedes conflicting date/page guidance provisionally. Original AI policy requires student-authored implementation and report, understanding every line of submitted code, and inline/bibliographic attribution of external work. Student should review prior AI-assisted scripts, clarify any uncertain boundary with instructor, author report and implementation, and distinguish personal contribution from prior model/data/code and AI assistance. This repository record supports source review and reproducibility rather than supplying submission prose.

## Frozen research boundary

Retain all five correction-supervised epochs, B0 and earlier phase results. E5 (644) is the suggested demonstration candidate for execution reconstruction, E3 (396) is useful for explicit-correction comparisons. Selection is based on development validation, not test. No E6 or major architecture/training change before the deadline is approved. Further diagnostic inference (including video dependence), held-out evaluation and demonstration implementation require explicit agreement. No claim of production readiness, autonomous inspection, whole-recording reconciliation, or verified correctness.

## Demonstration scope

Existing pipeline consumes prepared temporal windows, cached specialist evidence and video, plus independently supplied SOP. Model produces raw correction and step logs. Prove the existing inference path can reload the pinned backbone and adapter and run on an example; preserve raw responses, schema errors and timestamp units. Review actual footage and show the input, specialist candidates, generated corrections, reconstructed timeline, object/description details, and evidence for successes and failures. Reference annotations are evaluator-only and must not be injected as observed facts. Avoid annotation-guided detail in a claim of autonomous inference; if used, label it diagnostic.

Preferred demo starts from raw video and executes specialist feature extraction and inference, alignment and VLM reconstruction. Whether that is currently runnable on a fresh video has not been verified. If specialist inference is precomputed, disclose it and demonstrate actual VLM inference from video plus cached specialist predictions. Do not describe this as autonomous raw-video-to-log or full recording reconstruction. An honest CPU replay of genuine saved predictions is useful for reviewers without GPU, but does not constitute fresh inference. A recorded GPU inference demonstration can shorten actual waiting time with labeled edits.

## Proposed interface and reproduction

A single local inference entrypoint shared by a remote Jupyter kernel and optional lightweight Gradio viewer is preferred over new service architecture; notebook/interface are not yet implemented. Use SSH forwarding to the VM, no public server requirement. GUI is optional and should not displace the reliable CLI or notebook. No persistent API, database or production service is needed for this submission. Hardware baseline: NVIDIA RTX PRO 6000 Blackwell, 48 GB nominal MIG; exact demo memory/latency not yet measured. The [infrastructure](operations/infrastructure.md) and [execution guide](operations/training_and_inference.md) describe the existing pinned environment and historical runner, not a tested clean-install command.

- Record exact repo commit, dependencies, backbone revision, adapter checkpoint and hashes, expected asset layout, media/annotation licenses and access.
- Document what the run needs (source video, SOP, specialist evidence, prepared inputs/weights or feature extraction). Avoid committing restricted footage or large private weights; provide permitted samples and instructions to obtain dependencies. Verify instructor access to the private repo and permitted artifacts.
- Provide a small student-authored inference example and CPU replay/evaluation workflow if needed; use the same scorer and explicit input assumptions. Test from a clean environment before claiming reproducibility.
- Preserve raw predictions, metrics, manifests, logs, checkpoint/backup receipts and prior results. No cleanup or refactoring needed now.
- Prepare reviewed qualitative examples and tables contrasting baseline, checkpoints, schema vs semantic metrics, explicit vs implicit corrections and visual limitations. Show actual demo outputs, not a synthetic mockup.
- Write the report independently with attribution; record the video within the time limit; verify audio, links, format and submission access before deadline.

## Deferred SteMy research

After submission, revisit visual dependence, verification-first learning (including missing-event discovery), supervision/loss balance, uncertainty, autonomous targeted inspection, temporal reconciliation, and broader dataset/generalization tests. These are research options, not agreed implementations.
