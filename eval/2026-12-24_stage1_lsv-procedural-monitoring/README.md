# Stage 1: LSV procedural monitoring and mistake detection

**Run dates:** 2026-12-23 to 2026-12-24 (UTC). Experiment on the standalone VLMs, not the full specialist-assisted LabCV pipeline.

## Question and conclusions

Can general-purpose, lab-adapted, and previously trained LabCV VLMs transfer to published LSV procedural monitoring, and do their answers track video rather than prompt/history?

| Model | Step ID accuracy | Step balanced accuracy | Current step accuracy | Advancement balanced accuracy | Skipped-step balanced accuracy | PMD binary balanced accuracy | PMD error-option accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen7 | 37.25% | 34.47% | 24.41% | 28.91% | 49.61% | 28.66% | 21.14% |
| LabOS7 | 50.59% | 49.38% | 47.66% | 53.71% | 51.17% | 41.00% | 20.73% |
| Cambrian7 | 25.49% | 22.82% | 22.46% | 45.51% | 46.68% | 50.00% | 6.10% |
| E3 | 15.69% | 14.49% | 32.42% | 46.48% | 42.58% | 48.05% | 17.89% |
| E5 | 14.51% | 7.64% | 33.98% | 49.02% | 43.95% | 46.97% | 17.48% |

- Per model: 255 step-ID cases, 512 advancement/current-step cases (256 underlying windows with two history variants), 246 PMD cases, plus 200 matched controls (50 cases/task x 2 monitoring tasks x 2 conditions). All five completed 1,213 jobs each. No runtime failures in final native runs. M0 and 32B models were not evaluated here.
- E3/E5 are specialist-conditioned reconstruction adapters used without specialists. E3/E5 returned 104/101 null step IDs and hit the generation cap on 50/49 further step-ID cases. E5 accuracy among 105 usable IDs was 37/105. Short constrained decisions and deterministic record assembly warrant investigation; formatting alone does not explain performance.
- Current-step accuracy with clean vs skipped-last-step history: E3 108/256 vs 58/256; E5 112/256 vs 62/256. E5 control (50 matched native/text/swap): 21/50 native, 21/50 text, 23/50 swapped scored against original target; only 3/44 jointly parseable native/swap outputs changed. Protocol text/history can dominate video. Advancement metric denotes a changed step ID, not necessarily forward motion.
- PMD has 15 error-free and 231 erroneous clips. E3/E5 binary accuracy 90.24%/88.21% is below always-error 93.90%; both identify 0/15 correct procedures. E3/E5 predict ERROR_SURFACE 233/246 and 228/246 times. Cambrian predicts CORRECT throughout. Do not present the imbalanced binary accuracy as successful error recognition.
- Not a controlled comparison of model capacity; Cambrian uses different native preprocessing. LSV overlap with public/adapted training data has not been established. Paired clips and repeated participants/windows invalidate naive independent-case inference. Error detection, evidence-supported generation, and full execution reconstruction remain distinct.

## Artifacts

- [scripts/](scripts/): final fingerprint-matching runner, worker, backend, parser/report interface, preparation, audit, registration, monitor, merge, tests. `ORIGINAL_PLAN.md` and `setup_env.original.sh` are historical plans, not current execution guidance. Their CPU/GPU status statements were written before execution.
- [baselines-complete.zip](results/baselines-complete.zip): final official report and all native/text/swap per-case JSONL for Qwen7, LabOS7, Cambrian7, including raw generations, references, prompts, parsed fields, provenance and compute.
- [baselines-intermediate-snapshot.zip](results/baselines-intermediate-snapshot.zip): original VM source, full dependencies, preflight logs/DB, historical invocation manifests, audit and intermediate main database. **Cambrian had only 42 native rows when this earlier database was exported.** Use the complete report archive for final scores. No complete baseline SQLite was exported.
- [labcv-e3-e5-complete.zip](results/labcv-e3-e5-complete.zip): complete E3/E5 run, SQLite, preflight, plans, invocations, logs, reports and per-case exports. Only the Stage 1 subtree was extracted from the later combined export; Stage 2 separately archived in its own folder.
- [baselines](results/baselines/) and [E3/E5](results/labcv-e3-e5/): unpacked summaries for browsing.
- Results use the **official LSV scorer** downloaded at the pinned revision by prepare.py. Supplemental text/swap diagnostics are ours and not official benchmark scores.

## Exact code and bug corrections

The SHA256 of concatenated config.json, common.py, backends.py, worker.py and attention string `sdpa` is:
- Baselines: `1819782afd0966618d61164d4a8cce03eec03e563272df8f5646ebc33a606b9c` (archived original config).
- E3/E5: `5bf10a170c2825715fda443be3936747f4666787565a4b19d42c10e7e8847c07` (current config).
- Only the malformed E5 adapter_config SHA256 was corrected between runs; its weights hash is unchanged. The exact current config also matches the Stage 2 database hash. Do not edit fingerprint metadata or merge these two databases with merge_runs.py. When aggregating metrics, combine report-level results instead.

Actual Blackstone VM: RTX Pro 6000 Blackwell DC-2-48Q MIG, driver 580.159.03, Torch 2.8.0+cu128, torchvision 0.23.0+cu128. SDPA, batch 1, greedy, no quantization; per-video policy in config.json. Early Qwen/LabOS failure was due to PEFT target module mismatch and Qwen2.5 VL dense video attention allocating a 62 GiB mask. Working Qwen environment: Transformers 4.57.3, PEFT 0.19.1, Accelerate 1.11.0, qwen-vl-utils 0.0.11. Qwen3: same Transformers/Accelerate with PEFT 0.18.0 and qwen-vl-utils 0.0.14. Cambrian: Transformers 4.37.0, PEFT 0.12.0, Accelerate 0.23.0, Diffusers 0.30.3, hub 0.25.2, open-clip-torch 2.24.0, NumPy 1.26.4. Upstream Cambrian's torchtext 0.18 and PEFT 0.4 pins are incompatible with the working stack; install the pinned editable code **without dependencies** after the observed freeze. Do not revert to Diffusers 0.24 (missing UNet import). The missing torchtext and PEFT metadata discrepancy were known but import and inference succeeded. The new setup_env.sh reconstructs these pins; it is a post-run reproduction aid not a fresh GPU-tested installer. CPU, Qwen and Cambrian full freezes preserved; Qwen3 full transitive freeze not exported, so exact core versions are pinned and runtime provenance is the authoritative verification.

The original E3/E5 adapter files are not included. Use authorized historical checkpoint directories (E3 step-00396, E5 step-00644) or verified backups documented in the project's source commit. register_labcv.py verifies both config and weight checksums and registers the exact Qwen3 base including a cached snapshot if available. No approximate replacements. Do not overwrite historical weights or bypass the hash check.

## Reproduce from a fresh GPU/CPU host

Python 3.10, ffmpeg/ffprobe, Git, NVIDIA CUDA 12.8 compatible driver; persistent disk with adequate space for weights and LSV media. No GPU instances are automatically created. Pin revisions from scripts/config.json, including LSV `91eaf452d8ff2eeb1d5767d4198d1f6a965183c5`.

```bash
cd scripts
export ROOT=/absolute/persistent/lsv-stage1-v2
bash setup_env.sh "$ROOT" cpu
export CPU="$ROOT/envs/cpu/bin/python"
# Only set up the selected backends; run once each in new environments.
bash setup_env.sh "$ROOT" qwen
bash setup_env.sh "$ROOT" cambrian
bash setup_env.sh "$ROOT" qwen3
# Verify register points to actual local authorized weights.
"$CPU" register_labcv.py --root "$ROOT" --e3 /path/to/E3/adapter --e5 /path/to/E5/adapter --base-snapshot /path/to/pinned/qwen3/snapshot
"$CPU" prepare.py --root "$ROOT" --models qwen7 labos7 cambrian7 labcv_e3 labcv_e5
"$CPU" audit.py --root "$ROOT" --probe
"$CPU" tests.py --root "$ROOT"
```

If disk is scarce, prepare only the selected group and use the existing pinned model cache. For exact historical baseline fingerprint make a separate copy of scripts and replace its config.json with config.baselines.recorded.json **before** baseline inference (do not register E5 with the obsolete checksum). Use the current corrected config for E3/E5 and Stage 2. Run isolated directories, one GPU process at a time, in tmux. Preflight must succeed for the same selected models/tasks/conditions before run; no skip-preflight.

```bash
# From the baseline copy of scripts:
for MODEL in qwen7 labos7 cambrian7; do
  "$CPU" stage1.py preflight --root "$ROOT" --run stage1 --models "$MODEL" --gpus 0 --batch-size 1 --conditions native text swap --retry-errors || exit 1
  "$CPU" stage1.py run --root "$ROOT" --run stage1 --models "$MODEL" --gpus 0 --batch-size 1 --conditions native text swap --retry-errors || exit 1
done
# From current scripts, after the preceding group finishes:
for MODEL in labcv_e5 labcv_e3; do
  "$CPU" stage1.py preflight --root "$ROOT" --run stage1-labcv --models "$MODEL" --gpus 0 --batch-size 1 --conditions native text swap --retry-errors || exit 1
  "$CPU" stage1.py run --root "$ROOT" --run stage1-labcv --models "$MODEL" --gpus 0 --batch-size 1 --conditions native text swap --retry-errors || exit 1
done
"$CPU" monitor.py --root "$ROOT" --run stage1-labcv
"$CPU" report.py --root "$ROOT" --run stage1-labcv
```

For baseline report use the baseline run name. Restart identical command after repair; successful rows are skipped. See historical plan for details of deterministic control selection, preprocessing, output limits and data preparation. Each worker commits per-case SQLite records. The failed preflight attempts are preserved; never count preflight as full evaluation.

### CPU replay, no inference

After preparing metadata only (`"$CPU" prepare.py --root "$ROOT" --metadata-only`), use the newly added `replay_official.py --root "$ROOT" --archive ../results/baselines-complete.zip` (or E3/E5 archive) to re-parse native raw responses using the pinned official package and verify numeric primary scores. Existing exported full summaries and controls can be examined directly without downloads. This does not fabricate the missing final baseline DB. The top-level verify_results.py verifies both complete result archives against summary counts plus code and panel fingerprints with Python standard library only.

## Next steps

Retain M0 and E5 as candidate initializations; test short event decisions, use video/context conflicts for targeted verification; avoid another broad benchmark or larger backbone until targeted perception and procedural reasoning studies clarify deficiencies. See Stage 2 for object roles, hand laterality, counterfactual video evidence and compositional event accuracy.
