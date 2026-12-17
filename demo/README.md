# LabCV demo

Interactive demonstration of laboratory-video execution reconstruction using saved predictions or fresh GPU inference. Examples 1–3 use E5 (checkpoint 644); Example 4 uses E3 (checkpoint 396). No training is required.

**Start with CPU replay.** It requires one authorized data archive and no GPU, model weights, Drive mount or cloud service. It loads genuine saved predictions from selected FineBio validation windows, recomputes annotation-agreement metrics and generates the approved interactive execution-log viewer. These examples are retrospectively selected, not representative samples. The later held-out evaluation is documented separately in the repository.

## 1. Run the demo

### Local (recommended)

1. Clone the repository, or open an existing checkout, containing this `demo/` directory. Python 3.10+ is required.
2. Download the [complete four-example bundle (28.8 MB ZIP)](https://drive.google.com/file/d/1H6623LdMzJBToiySCGTNbmG-Ibel6dll/view?usp=drivesdk) and place `LabCV_demo_assets_private_v5_complete.zip` in `assets/archives/` without extracting. It includes all four short clips, protocol context, specialist inputs, saved VLM outputs, references and 136 paired validation outputs. No original full videos, feature arrays or model weights are required for replay.
3. From the repository root:

```bash
python3 demo/launch.py
```

The launcher creates a local Python environment, installs CPU dependencies once, validates and extracts the data, then opens the notebook. Select **Run All Cells**. The default is Example 3, with the available video preview. To use an already compatible Python environment, add `--current-env`.

To open the interactive browser frontend instead, without starting Jupyter:

```bash
python3 demo/launch.py --view
```

This generates an index of all four interactive demonstration pages, each with synchronized video playback. GitHub's source preview does not execute embedded JavaScript.

Other commands:

```bash
python3 demo/launch.py --check
python3 demo/launch.py --test
python3 demo/launch.py --example P4_VALID_0003_01
python3 demo/launch.py --assets /path/to/LabCV_demo_assets_private_v5_complete.zip
```

The first command checks data readiness without models, the second recomputes archived validation metrics, and the third selects another example. `--assets` is optional if using the standard file name/location. The local environment is ignored by Git. See [asset staging](../assets/README.md) for checksum verification and the optional fresh-inference paths. Dependency installation requires network access on first use; subsequent runs reuse the environment.

### Google Colab (optional)

Open [the demo notebook in Colab](https://colab.research.google.com/github/Fei-Q/lab-cv/blob/main/demo/LabCV_demo.ipynb). The link targets the default submission branch. When using another branch, open its notebook and set LABCV_REPO_REF to that branch in the first setup cell before cloning. The notebook's first cell locates the local source or clones the repository and installs any missing CPU packages. Because the repository is currently private, an authorized reviewer must be able to open the notebook and may need a read-only fine-grained GitHub token scoped to this repository for cloning. The token is prompted without echo, is not written to the notebook, and is not embedded in the clone URL. For a public repository, leave the token blank. Do not change repository visibility just to simplify this setup.

When prompted, upload the **one private data ZIP**. It is staged automatically. No Google Drive mount or code ZIP is necessary. Run all cells in a CPU runtime. If embedded HTML playback is blocked, use the notebook's commented `files.download(str(view_path))` command to open the exported private HTML locally. Colab itself has not been execution-tested; local Jupyter and CLI replay are the primary verified paths.

## 2. Examples and interpretation

| Case | Recording | Interval (original recording) | Demonstration |
|---|---|---|---|
| `P4_VALID_0003_01` | P32_06_01 | 26.5942–52.1845 s | Normal reconstruction |
| `P4_VALID_0007_03` | P05_03_01 | 10.6126–40.0380 s | Missing-step reconstruction under controlled input corruption; incomplete explicit reporting |
| `P4_VALID_0024_01` (default) | P05_04_02 | 184.2294–208.2294 s | Timing corrections; correction/log inconsistency |
| `P4_VALID_0010_02` (Demo example) | P09_05_01 | 199.5947–223.5947 s | Epoch 3, checkpoint 396: omitted lid closure recovered and explicitly reported; replay by default |

The controlled case deliberately removes two specialist pipetting hypotheses; it is not a naturally occurring model failure. The archived E5 output reconstructs both omitted steps and matches all four annotated steps at temporal IoU ≥ 0.5, but reports zero explicit corrections. The shared HTML/notebook viewer distinguishes computed log differences from original correction records. This is a reconstruction success under the specified matching criterion and an explicit reporting limitation, not evidence of perfect timing or visual correctness. The displayed video is a compressed preview, not an exact inference input. Reference labels are evaluation-only, and protocol expectations are not observations. Word-token F1 measures lexical overlap rather than semantic equivalence or independently verified correctness.

## 3. Optional fresh GPU inference

| Mode | Specialist predictions | VLM | I3D features |
|---|---|---|---|
| `replay` | saved | saved | no extraction |
| `vlm` | saved | fresh | no extraction |
| `specialists_vlm` | fresh | fresh | precomputed |

On the original GPU VM, use the compatible existing environment and the existing asset paths (defaults in `labcv_demo/config.py`). If paths differ, copy `config.example.json` or `../assets/demo_config.example.json` to `config.local.json` and edit only the paths that differ. No model weights, source recordings, native CUDA extensions or finalized training-input files are automatically downloaded. For portable setup, use `--data-root /path/to/LabCV` (the same root as the training notebook). Auto checkpoint selection uses E3 for Example 4 and E5 for other cases. To use a new adapter, add `--checkpoint custom --adapter /path/to/adapter`. See [GPU setup](GPU_SETUP.md#configurable-paths-and-checkpoint-selection). First check prerequisites, then run the notebook in the explicit mode:

```bash
python demo/launch.py --current-env --mode vlm --check
python demo/launch.py --current-env --mode vlm --no-open
```

For fresh specialists, after VLM validation succeeds:

```bash
python demo/launch.py --current-env --mode specialists_vlm --check
python demo/launch.py --current-env --mode specialists_vlm --no-open
```

You may stage the separate authorized features ZIP by adding `--features /path/to/LabCV_demo_features_partial_private.zip` to the specialist command. The canonical runner source is under [src/specialists/native](../src/specialists/native/); there is no separate code ZIP to extract. It still requires the native FineBio checkout, original temporal Python environment and checkpoints. The launcher uses Jupyter's default localhost binding; use SSH port forwarding on the VM, with the printed token. Detailed prerequisites and provenance: [GPU_SETUP.md](GPU_SETUP.md).

GPU modes are implemented but have not been smoke-tested with the actual checkpoint. The full raw-video-to-I3D stage is not implemented. No silent fallback to replay occurs after an inference failure.

## 4. Data access and example footage

The complete replay bundle contains four compressed preview clips, protocol context, model inputs, saved responses, reference annotations and the original 272 parsed validation records. It does not contain full recordings, model weights or executable source code. FineBio requires approved access to videos and annotations; distribute the bundle and derived HTML only to authorized recipients under the applicable terms. See [FineBio access instructions](https://github.com/aistairc/FineBio#download) and [data access](../docs/DATA_ACCESS.md).

### Upgrade an existing local demo

If you previously ran the older two-clip bundle, close Jupyter and preserve its extracted directory before launching the complete archive. From the repository root:

```bash
if [ -d demo/demo_assets ]; then
  mv demo/demo_assets "demo/demo_assets_backup_$(date +%Y%m%d_%H%M%S)"
fi
python3 demo/launch.py --view
```

The launcher prefers the complete ZIP over older v5/v4 archives. Existing extracted directories are not overwritten automatically. Keep the complete ZIP in `assets/archives/`. No full recording download is necessary for replay. The preview clips are for display, not exact fresh model inputs; see [GPU setup](GPU_SETUP.md) for inference requirements.

The original two-clip archive remains available for provenance. The owner-side `package_demo_assets.py` script generated the completed bundle without altering saved model outputs or evaluation data.

## 5. Verification

`python demo/launch.py --test` checks all staged case identities and archived counts and recomputes six metrics for each model across 136 paired validation examples. This checks parsed-output annotation agreement, not model training or generation. See [TEST_STATUS.md](TEST_STATUS.md) for the current four-case regression and limitations. The shared viewer includes the revised input/output labels and log-change comparison; the model-scoring implementation is unchanged. No new training or paid compute is part of this package.

Example 4 uses the archived E3 response, not the final E5 adapter. All three reference steps match at temporal IoU ≥ 0.5; the one reported insertion matches the reference and the correction/log consistency check passes. Two expected timing modifications were not reported. The 136-case E5 aggregate archive and scoring are unchanged. Fresh E3 inference is now configured for this example; GPU execution remains unverified.
