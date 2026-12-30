# Lab-CV Phase 4 | Stage 1B: paper-based DualDETR (D1)

**Status:** Implemented and CPU-tested on synthetic data. No FineBio training, real validation, or CUDA inference has been executed. This is an original, paper-based reimplementation, not the authors' code or a reproduced published checkpoint.

**Scientific question:** Does aligned instance/boundary query decoding improve temporal localization and complete laboratory atomic-event detection on the same frozen FineBio I3D features as our ActionFormer D0 baseline? The architecture introduces no VLM features or role-factorized classifier yet, so those effects remain separately testable.

Source: [Zhu et al., Dual DETRs for Multi-Label Temporal Action Detection, CVPR 2024](https://arxiv.org/html/2404.00653v1), Sections 3.1–3.6, 4.1 and Appendix A. The authors' [advertised GitHub repository](https://github.com/MCG-NJU/DualDETR) was inaccessible during the previous task. The project owner approved a paper-based implementation and reasonable deviations. We do not claim benchmark reproduction or exact parameter equivalence.

## 1. What is implemented

```
                cached T × 2048 RGB+flow I3D
                              |
           input projection -> temporal deformable encoder (6)
                              |
           dense class/interval predictions at each feature
                              |
             top-K encoder-scored proposals (K ≤ 150)
                              |
         gather same feature & interval for each candidate
               /              |                 \
         instance (128)     start (64)        end (64)
         center,duration    start time        end time
               |              |                 |
         self-attention + deformable cross-attention + FFN
               |              |                 |
         interval offsets   start offset     end offset
               \              |                 /
                  simultaneous mutual refinement
                   (repeat for 5 decoder layers)
                              |
                 244-class logits + fused interval
                              |
                   one event per retained query
```

- The encoder uses learned, multihead, sparse temporal offsets and attention weights with differentiable linear sampling; not global dense encoder attention.
- Three content streams use channel slices of the same selected encoder feature, and attend to matching encoder feature slices. Boundary streams together constitute the second decoding branch.
- Instance and boundary positions are initialized from the **same proposal**. Start/end and center/duration derive from its interval. They are not independently detected actions.
- Each layer predicts offsets through sigmoid/inverse-sigmoid updates. Simultaneous refinement implements Equations 6 and 7: the fused start/end is the mean of the instance-derived endpoints and independent boundary estimates. Both branches receive the same refined proposal in their coordinate convention. Enforce valid positive ordered intervals if the unprojected estimates cross or exceed valid support.
- Instance content generates complete-action logits. The final instance embedding is exposed as `event_embedding`, ready for a later role-head adaptation.
- Classification uses sigmoid focal loss; an unmatched query is a background candidate with all-zero class target, distinct from a genuine no-affected-object label.
- Hungarian matching assigns complete event instances. A matched candidate's class and localization losses supervise its aligned branches together. Encoder and intermediate decoder layers are supervised.

## 2. Run the smallest useful steps first

You need the earlier [Stage 1A package](https://chatgpt.com/library?file_id=libfile_706910823064819186bb96d18c692937&account_id=personal) to have successfully prepared the inputs. Its audit checks the original features and official train/validation counts; D1 never consumes test records.

Stage 1A need not have executed GPU D0 inference to prepare D1, but run the matched D0 validation baseline before interpreting D1's results.

On the VM, upload and extract this ZIP:

```bash
unzip LabCV_Phase4_DualDETR.zip
cd LabCV_Phase4_DualDETR

STAGE1=/mnt/disks/labcv/phase4-atomic/stage1a-v1
OUT=/mnt/disks/labcv/phase4-atomic/d1-v1

./dual.sh prepare --stage1-out "$STAGE1" --out "$OUT"
```

Change the two paths if your Stage 1A uses different locations. **Preparation is CPU-only**, requiring Python + NumPy. It verifies Stage 1A manifest hashes, file presence/size, official train/validation separation and target label range. It writes:

- `window_audit.json`: actual train-window target counts, clipped target statistics, reference coverage, proposal-capacity checks.
- `train_windows.json`: crop coordinates and per-window labels.
- `validation_windows.json`: geometry only, no window target labels.
- `resolved_config.json`, immutable `plan.json` and hashes.

If the preparation fails on insufficient query capacity, use the reported windows to decide whether to increase queries or revise crop length. Do not automatically discard targets. Review crop coverage too: long atomic events may not fit, and excessive clipping can degrade true boundary learning.

### Preflight (explicit optional GPU check)

The model requires Python 3.9+, PyTorch, NumPy, SciPy. Tested locally with Python 3.12, PyTorch 2.5.1+CPU, NumPy 2.3.5, SciPy 1.17.0. It uses standard PyTorch modules and SciPy Hungarian matching, no custom CUDA extension. Use the existing GPU environment if compatible; do not reinstall over working environments unnecessarily. Early PyTorch versions with inference_mode and batch_first MHA may work, but are not execution-verified. Check:

```bash
python -c 'import torch, numpy, scipy; print(torch.__version__, torch.cuda.is_available())'
nvidia-smi
```

After checking the audit and agreeing to the configuration, run the preflight as a deliberate separate action:

```bash
./dual.sh preflight --out "$OUT" --device cuda:0
```

This runs a single high-density real training batch forward/backward, checks gradients and measures peak allocated memory. It performs **zero optimizer updates**, writes a receipt tied to the plan/device, and does not use validation labels. CUDA has not been tested here. Memory from this preflight does not include steady-state AdamW optimizer state.

A CPU preflight is also available with `--device cpu` for diagnosis.

### Training (only after explicit approval and passing preflight)

```bash
PLAN=$(sha256sum "$OUT/plan.json" | awk '{print $1}')
./dual.sh train --out "$OUT" --run d1 --approve-plan "$PLAN"
```

The command executes the full training config. This is not part of the CPU prepare or preflight. The supplied default is 30 epochs; decide the GPU budget after inspecting actual window count and preflight time. For a shorter pilot, copy `config.json`, explicitly adjust `train.epochs`, `train.eval_every` and `train.lr_drop_last_epochs` (must be less than epochs), then prepare a separate output with `--config /path/to/pilot.json`. Never edit a frozen plan in place.

Read-only monitor from another shell:

```bash
watch -n 5 "./dual.sh monitor --out '$OUT' --run d1"
```

Runtime reports actual worker progress timestamp/age, phase, epoch, optimizer updates, estimated training time (excluding validation), PID liveness, stale/dead warnings and log. A monitor refresh is not progress. Monitoring code is outside scientific hashes. The shared local lock coordinates Stage 1A and D1 workers under the same VM user; it cannot prevent unrelated GPU jobs. Check VM activity first.

Checkpoints use `last.pt` (complete epoch optimizer/model/EMA/RNG state) and `best.pt` (best validation average joint mAP). Checkpoint files have SHA-256 sidecars. Interrupted training can resume from a completed epoch using a **new run ID** and the same immutable plan, for example:

```bash
./dual.sh train --out "$OUT" --run d1_resume --approve-plan "$PLAN" \
  --resume "$OUT/runs/d1/last.pt"
```

Only resume our trusted locally produced checkpoint, not arbitrary downloaded pickles. Epoch ordering is seeded separately by epoch. CUDA grid-sample backward may be nondeterministic, so optimizer-state resumption is supported but bitwise-identical CUDA execution is not asserted. A resumed best checkpoint may refer to the prior run if the later run does not improve it. No partial-epoch resumption.

### Results and official metrics

Every five epochs and the final epoch, run development validation using the EMA model on all 30 official FPV validation recordings. The common scorer (same logic as D0) calculates atomic mAP@0.3:0.1:0.7, projected verb/manipulated/affected mAP, per-class AP and matched start/end boundary errors. Store raw above-floor window candidates, retained full-recording predictions and per-epoch metrics. No test partition is accessed. Select best checkpoint by average **joint label** validation mAP.

For the appropriate best epoch, run the pinned FineBio evaluator as a separate CPU step in the original compatible temporal environment:

```bash
# Replace epoch_005 with the actual best epoch.
./dual.sh score-native --out "$OUT" \
  --predictions "$OUT/runs/d1/validation/epoch_005/predictions.json"
```

Only the actual official evaluator output is called native. It verifies the pinned source file SHA from Stage 1A. A missing Torch/pandas/scikit-learn or native evaluator dependency is not a reason to silently relabel the common scores as official. This native scoring path is source-checked but not execution-verified in our local environment.

Compare D1's projected component scores against D0's **joint-projected** panel, not D0's easier separately decoded marginal component heads. Compare the same validation recordings and thresholds. D0 is the already trained released checkpoint; D1 is freshly trained temporal layers, so any difference also reflects the initialization/training regime unless we add a matched retrained D0 later.

Private export after completion or failure:

```bash
./dual.sh export --out "$OUT" --run d1 \
  --archive "$HOME/LabCV_Phase4_DualDETR_Results.zip"
```

This excludes model checkpoint bytes by default (use `--include-weights` only if needed). Predictions and paths are private project artifacts; do not upload the archive to public GitHub.

## 3. Implementation fidelity and explicit deviations

| Design | Paper | This implementation |
|---|---|---|
| Encoder attention | Temporal deformable attention (Eq. 1) | Exact general mechanism, standard PyTorch grid_sample with learned offsets/weights. Single feature level. No optimized custom kernel. |
| Initialization | Dense encoder scores and intervals, same proposal initializes 3 queries | Retained. Dense head on full encoder vector; one center/duration anchor per temporal feature, regressed from initial width 0.12 of the crop. Top K max class sigmoid score. |
| Content division | D/2 instance, D/4 each boundary | Retained literally. D=256, 128/64/64. This hidden size/head count is our engineering choice, not a verified official configuration. |
| Decoder | Self-attn, deformable cross-attn, FFN; separate levels | Retained; separate start/end modules, point queries sample in feature-step units, instance offset scaled by proposal width. Separate learned position MLP. |
| Refinement | Equations 3, 5–7, simultaneous per layer | Retained; add endpoint validity projection for reversed/out-of-range estimates, derive all positions from the fused valid interval, stop gradient through updated reference coordinates between layers. Content remains differentiable across layers. |
| Classification | Instance-level linear classifier / focal loss | Retained, adapted to 244 native FineBio complete-action classes. Unmatched query all-zero target. |
| Matching | Focal classification, tIoU, L1 with weights 6/2/5 | Retained, standard focal positive-minus-negative cost, one Hungarian assignment per prediction stage shared by all role-aligned branches. |
| Optimization | Class/IoU/L1 weights 2/2/5, losses at final encoder and decoder layers | Retained. Extra raw branch L1 (weight 1) to stabilize independent endpoint heads; final + mean auxiliary + encoder instead of unspecified official aggregation. |
| Layer counts | 6 encoder, 5 decoder | Retained. |
| Training regime | AdamW 2e-4; WD .05; 30 epochs MultiTHUMOS; LR 2e-5 last 3; EMA, clipping, seed 42 | Retained as starting defaults, batch 2 (not paper's 32), FP32, clipping 1, EMA .999. No pretrained temporal checkpoint. |
| Queries | 150 MultiTHUMOS, fewer other datasets | 150 default but audited against actual valid training positions/target density; reject overload before training. |
| Windows | MultiTHUMOS 256 features; train stride .75, inference .25 | Retained as starting defaults. FineBio ~34 seconds at 30 FPS; dynamic shorter final/video windows, native center-time grid. |
| Window labels | Paper not fully specified | Include all intersecting train events, clip to window; preserve original reference events. Audit long/partially clipped events and capacity. |
| Output | Sparse class scores and segments, no NMS | Top-1 class per query (FineBio one full tuple/instance); .001 score floor; overlapping inference windows partition ownership by predicted center, no NMS or cross-window interval merging; full-record cap 2,000 to match D0's ceiling. |

Paper's reported MultiTHUMOS implementation contains ~21.77M parameters. Our default model has **7,160,942 trainable parameters** (measured in a synthetic CPU instantiation). The count, hidden layers, attention kernel, proposal anchor, initialization, scoring, batch size and loss aggregation differences prevent claiming an exact official reproduction. These choices preserve the main architecture rather than approximating it with unrelated global-attention branches.

Key possible failure modes:
- I3D pooled features may not contain enough visual information to distinguish small objects/roles.
- If dense proposal recall is low, later stages cannot recover every missed event. Current raw outputs include per-window decoded predictions; propose adding encoder proposal recall and branch-specific diagnostics after a pilot if needed.
- Ownership can discard valid edge predictions, and nearby centers can still duplicate. Long actions may be clipped across windows. Do not present the no-NMS strategy as evidence that overlap handling is solved.
- Small batch and fresh temporal initialization may affect convergence. D1 vs D0 is not a clean architecture-only causal ablation. If warranted, train a matched single-decoder or ActionFormer baseline after this proof of concept.
- Frame-independent I3D feature extraction, temporal model and hardware cost are separate; no full system inference cost is established.
- No spatial grounding, role-conditioned attention, direct VLM adaptation or open-vocabulary recognition in D1.

## 4. CPU validation evidence

Run `python -m unittest discover -s tests -v` with PyTorch, NumPy and SciPy. The included CPU test log records eight successful tests:

1. Parallel mutual refinement exact numeric check and valid interval projection.
2. Exact linear sampling at known feature locations.
3. Proposal alignment, dimensions, masked-padding invariance, positive segment lengths and gradients through instance/start/end branches.
4. Unmatched/empty windows and explicit rejection of capacity overflow.
5. Tiny synthetic one-batch learning; loss 14.4733 → 2.9492 in 35 updates. This confirms optimization wiring, not generalization.
6. Window geometry, ownership, exact target deduplication.
7. Full default 6-encoder/5-decoder, 150-query, 244-class forward/backward with 2×256×2048 synthetic features and padding; finite loss, 7,160,942 parameters.
8. Miniature end-to-end CPU run: synthetic Stage1A manifests, immutable plan, real prepare and preflight, two training epochs, four updates, validation, metrics and reloadable checkpoints.

No real FineBio data, source checkpoint, GPU, or test set used. Native evaluator execution, actual data preparation and CUDA behavior must still be validated on the VM. No expenditures or repository edits made.

## 5. Stage 2 remains a separate experiment

Once D1 produces a reliable baseline, the exposed instance representation is where we will add object/verb/target heads. Retain the aligned temporal branches and localization mapping. Matching should use one complete tuple plus time, not independently match components. The first factorized variant should avoid extra relation branches unless the errors justify them. Do not change backbone, localization, query initialization and semantic interface together before measuring D1.

Project decision record: [Phase 4 Research Plan](https://chatgpt.com/library?file_id=libfile_c4bcce11c5108191921a0d46cf2c1766&account_id=personal).
