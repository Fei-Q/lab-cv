# Approved December 5 execution-system direction

**Scope for the final week:** protocol-conditioned execution documentation. Retire standalone A–F tasks and visual-only LoRA experiments for this deliverable. Reuse frozen specialist models and one Qwen3-VL-4B-Instruct adapter; no specialist training, synthetic corruption, or edited-video training initially.

## System
1. Organize MS-TCN++ steps, ActionFormer operations and available DETR observations by recording timestamp. Associate actions with overlapping candidate regions and preserve unmatched actions and gaps. Do not impose SOP order or resolve contradictions in software.
2. Text-only frozen Qwen proposes an execution sequence and identifies suspicious regions from the full expected SOP and compact evidence timeline.
3. The same multimodal reconstruction adapter inspects suspicious local regions first, then documents remaining groups of steps with selective timestamped frames. Reuse already processed regions if possible. No mandatory recording-wide visual pass.
4. Assemble local outputs into one chronological log. Each actual occurrence has a step label, timestamp interval, involved objects, concise execution description, supported observable result or unknown, and optional evidence/uncertainty flags. Keep repeated steps distinct. SOP is expected behavior, never evidence of execution.

## Input preparation and pilot (approved direction; numerical defaults provisional)
- 150 training and 15 validation windows, roughly 100 routine and 50 natural-disagreement training windows; official split/participant separation, all seven protocols where data permit.
- Candidate-driven windows covering one to four neighboring predicted steps or a gap; use reference labels only for targets and stratified example selection. No reference-based frame selection, no test access.
- Full SOP, recording-wide procedural predictions, local atomic/step evidence, available local DETR, 16–32 selected frames at 768×576. Frame times are recording-relative. No dense enumeration or full recording video.
- Targets use native reference step labels, clipped intervals and flags, object categories from temporally associated atomic annotations, compact operation-derived prose. Outcome unknown unless supported; no fabricated deviation labels. Repeat native labels separately; do not force a unique SOP occurrence ID when identical native labels occur repeatedly. FineBio reference agreement is not proof of visual correctness.
- Fresh decoder QLoRA (NF4/BF16), rank 16, alpha 32, dropout .05, frozen vision, LR 1e-4, effective batch 8, one epoch (19 updates), conditional second only if useful; same existing environment/revision, checkpoint every five updates and epoch, verified backups. Default planned output cap 1024, subject to measured target length. Training implementation not part of this input package.
- Minimal validation: inspect five examples, one real smoke pass, matched frozen baseline and one epoch on 15 fixed validation cases. Compare labels/timestamps, involved objects, factual descriptions and format; actual outcome/flag correctness requires visual review. Integrate complete recordings after pilot. Preserve original data, caches, prompts, targets, run-local configs and outputs.

## Current scope
Input preparation only. No GPU, model load, LoRA training, repo mutation, or resource allocation has been performed by this package. Future training and system integration still need scripts. The full recording-level data is on the existing VM/Drive, not present in the chat container.

## Implementation update

Training/evaluation scripts added; see TRAINING.md. No model runs initiated by packaging.
