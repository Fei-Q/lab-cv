# LabCV demo

Interactive demonstration of laboratory-video execution reconstruction using saved predictions or fresh GPU inference. Examples 1–3 use E5 (checkpoint 644); Example 4 uses E3 (checkpoint 396). No training is required.

**Start with CPU replay.** It requires one authorized data archive and no GPU, model weights, Drive mount or cloud service. It loads genuine saved predictions from selected FineBio validation windows, recomputes annotation-agreement metrics and generates the approved interactive execution-log viewer. These examples are retrospectively selected, not representative samples. The later held-out evaluation is documented separately in the repository.

## 1. Run the demo

### Local (recommended)

1. Clone the repository, or open an existing checkout, containing this `demo/` directory. Python 3.10+ is required.
2. Download the [demo data bundle (14.4 MB ZIP)](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view) and place it in `assets/archives/` without extracting. It contains four examples' protocol descriptions, input predictions, reference annotations, saved model responses, available video previews, and 136 paired validation outputs. The code is already in GitHub. No full recordings, feature arrays or model weights are required for replay. If provided a completed four-clip bundle, use that instead. Older archive locations and v4 remain supported.
3. From the repository root:

```bash
python3 demo/launch.py
```

The launcher creates a local Python environment, installs CPU dependencies once, validates and extracts the data, then opens the notebook. Select **Run All Cells**. The default is Example 3, with the available video preview. To use an already compatible Python environment, add `--current-env`.

To open the interactive browser frontend instead, without starting Jupyter:

```bash
python3 demo/launch.py --view
```

This generates an index of the available demonstration pages. V5 adds Example 4 (Demo example; epoch 3), with video, and automatically stages that new case on existing v4 installations without overwriting previously extracted footage. Example 3 includes synchronized footage; Examples 1 and 2 work as timelines until their authorized recordings are staged. For a pre-exported private HTML file, open it directly in a browser. GitHub's source preview does not execute embedded JavaScript.

Other commands:

```bash
python3 demo/launch.py --check
python3 demo/launch.py --test
python3 demo/launch.py --example P4_VALID_0003_01
python3 demo/launch.py --assets /path/to/LabCV_demo_assets_private_v4.zip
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
| `P4_VALID_0010_02` (Demo example) | P09_05_01 | 199.5947–223.5947 s | Epoch 3, checkpoint 396: omitted lid closure recovered and explicitly reported; replay only |

The controlled case deliberately removes two specialist pipetting hypotheses; it is not a naturally occurring model failure. The archived E5 output reconstructs both omitted steps and matches all four annotated steps at temporal IoU ≥ 0.5, but reports zero explicit corrections. The shared HTML/notebook viewer distinguishes computed log differences from original correction records. This is a reconstruction success under the specified matching criterion and an explicit reporting limitation, not evidence of perfect timing or visual correctness. The displayed video is a compressed preview, not an exact inference input. Reference labels are evaluation-only, and protocol expectations are not observations. Word-token F1 measures lexical overlap rather than semantic equivalence or independently verified correctness.

## 3. Optional fresh GPU inference

| Mode | Specialist predictions | VLM | I3D features |
|---|---|---|---|
| `replay` | saved | saved | no extraction |
| `vlm` | saved | fresh | no extraction |
| `specialists_vlm` | fresh | fresh | precomputed |

On the original GPU VM, use the compatible existing environment and the existing asset paths (defaults in `labcv_demo/config.py`). If paths differ, copy `config.example.json` or `../assets/demo_config.example.json` to `config.local.json` and edit only the paths that differ. No model weights, source recordings, native CUDA extensions or finalized training-input files are automatically downloaded. First check prerequisites, then run the notebook in the explicit mode:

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

The current v5 ZIP contains the original predictions, reference labels, protocol and specialist evidence for all four examples, plus compressed previews for Examples 3 and 4. The four examples are selected validation windows, not full recordings. The original 272 parsed validation records support aggregate CPU metric recomputation. The ZIP contains no required executable source code.

FineBio requires approved access to videos and annotations. The ZIP and any derived HTML containing these assets should be provided only to authorized recipients; a private GitHub repository by itself does not establish permission to redistribute. See [FineBio access instructions](https://github.com/aistairc/FineBio#download) and [our data guide](../docs/DATA_ACCESS.md). Reviewers with the demo bundle do not need the full dataset for replay.

### Prepare a complete four-clip bundle (project owner)

The original v5 bundle is complete except for the two missing previews. Obtain the authorized recordings [P32_06_01.mp4](https://drive.google.com/file/d/1C4_I5gQw070T8uR4RlrDmPLzP9x5qDqH/view) and [P05_03_01.mp4](https://drive.google.com/file/d/1oXeH6G4CJnDLufy9zXVIbJ9iZ3xtia6o/view), and put them in one local folder. With FFmpeg/FFprobe installed, run from the repository root:

```bash
python3 demo/package_demo_assets.py \
  --archive assets/archives/LabCV_demo_assets_private_v5.zip \
  --media-root /path/to/authorized/recordings \
  --output /path/to/output/LabCV_demo_assets_private_v5.zip
```

This creates a separate replay ZIP with all four short clips, preserving original inputs, outputs, references and validation records. It never includes full recordings, changes access permissions or overwrites the original archive. The internal integrity manifest is regenerated; the new ZIP has a different external checksum from the original v5 archive. Give this one ZIP to authorized reviewers for their fresh checkout. For an existing checkout that already has staged assets, run `demo/prepare_assets.py --media-root /path/to/authorized/recordings` in the demo Python environment to add missing clips without replacing predictions.

The preview intervals are extracted from the original recording frame ranges; they are display clips, not the exact model input. Fresh inference needs the additional resources in [GPU_SETUP.md](GPU_SETUP.md).

## 5. Verification

`python demo/launch.py --test` checks all staged case identities and archived counts and recomputes six metrics for each model across 136 paired validation examples. This checks parsed-output annotation agreement, not model training or generation. See [TEST_STATUS.md](TEST_STATUS.md) for the current four-case regression and limitations. The shared viewer includes the revised input/output labels and log-change comparison; the model-scoring implementation is unchanged. No new training or paid compute is part of this package.

Example 4 uses the archived E3 response, not the final E5 adapter. All three reference steps match at temporal IoU ≥ 0.5; the one reported insertion matches the reference and the correction/log consistency check passes. Two expected timing modifications were not reported. The 136-case E5 aggregate archive and scoring are unchanged. No fresh E3 inference is configured.
