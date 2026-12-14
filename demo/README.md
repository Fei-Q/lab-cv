# LabCV demo

Interactive demonstration of the laboratory-video execution reconstruction pipeline (Qwen3-VL-4B, final adapter checkpoint 644). The demo reuses the existing models, archived results and evaluation contract. No new model training or architectural changes are introduced here.

**Start with CPU replay.** It requires one authorized data archive and no GPU, model weights, Drive mount or cloud service. It loads genuine saved predictions from selected FineBio validation windows, recomputes annotation-agreement metrics and generates the approved interactive execution-log viewer. These examples are retrospectively selected, not representative samples. The later held-out evaluation is documented separately in the repository.

## 1. Run the demo

### Local (recommended)

1. Clone the repository, or open an existing checkout, containing this `demo/` directory. Python 3.10+ is required.
2. Download the authorized [LabCV_demo_assets_private_v5.zip](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view) and place it in `assets/archives/` (legacy repository-root or `demo/` locations also work). V4 lacks Example 4; v5 is preferred across locations. **Do not unzip it or commit it.** The launcher stages it automatically.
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

After committing the source under `demo/`, open [the demo notebook in Colab](https://colab.research.google.com/github/Fei-Q/lab-cv/blob/main/demo/LabCV_demo.ipynb). This link targets the final main branch. While reviewing submission-cleanup, open that branch in Colab and set LABCV_REPO_REF to submission-cleanup in the first setup cell before cloning. The notebook's first cell locates the local source or clones the repository and installs any missing CPU packages. Because the repository is currently private, an authorized reviewer must be able to open the notebook and may need a read-only fine-grained GitHub token scoped to this repository for cloning. The token is prompted without echo, is not written to the notebook, and is not embedded in the clone URL. For a public repository, leave the token blank. Do not change repository visibility just to simplify this setup.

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

## 4. Data access and submission

- **Commit source only.** The delivery archive contains the ordinary `demo/` directory; the archive itself is not part of the repository. `demo_assets/`, `demo_runs/`, `demo_viewers/`, model weights, local configuration, ZIPs and video/feature files are ignored.
- The private data archive contains actual selected-case inputs, preview, reference annotations, B0/E5 outputs, the 272 unchanged case-level evaluation records (136 paired validation cases) and the original temporal-runner manifest. It contains no executable source code required to run the demo. All original per-file records are preserved, and the new integrity manifest checks the extracted contents.
- FineBio is controlled access. Redistribution permission for video, annotations and derivative data is unconfirmed. Provide the data ZIP and HTML exports only to authorized recipients under the applicable terms. See [FineBio access instructions](https://github.com/aistairc/FineBio). If a TA is not authorized, the repo code alone is inspectable, but cannot replay the actual private examples. Do not claim the repo alone is data-complete.
- Confirm that the TA has access to the repository and the permitted private archive before submission. No changes to repository visibility or Drive sharing are needed for the local workflow.
- The later held-out test results are documented separately in [results](../results/README.md); this notebook reproduces the historical 136-case validation comparison, not that held-out test.

## 5. Verification

`python demo/launch.py --test` checks all staged case identities and archived counts and recomputes six metrics for each model across 136 paired validation examples. This checks parsed-output annotation agreement, not model training or generation. See [TEST_STATUS.md](TEST_STATUS.md) for the current four-case regression and limitations. The shared viewer includes the revised input/output labels and log-change comparison; the model-scoring implementation is unchanged. No new training or paid compute is part of this package.

Example 4 uses the archived E3 response, not the final E5 adapter. All three reference steps match at temporal IoU ≥ 0.5; the one reported insertion matches the reference and the correction/log consistency check passes. Two expected timing modifications were not reported. The 136-case E5 aggregate archive and scoring are unchanged. No fresh E3 inference is configured.
