# Lab-CV: Evidence-grounded laboratory video understanding

Final project for COMS 4991-10, Deep Learning for Computer Vision.

Lab-CV reconstructs a chronological execution log from first-person laboratory video, fallible temporal specialist predictions and independent protocol context. The system combines frozen MS-TCN++ procedural-step predictions and ActionFormer atomic-action predictions with Qwen3-VL-4B-Instruct, adapted by correction-supervised QLoRA. It produces both structured explicit correction records and an execution log containing steps, intervals, objects, action descriptions and flags.

## Run the demonstration

### 1. Explore the saved results (CPU, recommended)

Download the [demo data bundle (ZIP, 14.4 MB)](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view). It contains the inputs and saved outputs for four selected FineBio examples: protocol descriptions, specialist predictions, reconstructed execution logs, reference annotations and available short video clips. It also contains the 136 paired validation results used to recompute the aggregate metrics. No full recordings, model weights or source code are needed in this ZIP.

Clone this repository, install Python 3.10+, and place the ZIP in `assets/archives/` without extracting it. From the repository root, choose one interface:

```bash
python3 demo/launch.py --view   # Interactive browser viewer
python3 demo/launch.py          # Jupyter notebook; Run All Cells
```

Both interfaces run the same CPU replay workflow. They display the original saved model outputs and recompute evaluation metrics; neither runs model inference. The launcher installs dependencies and extracts the ZIP automatically.

All four examples can be inspected. The supplied ZIP currently includes video clips for Examples 3 and 4; Examples 1 and 2 have complete input/output timelines and annotations but need their preview clips for synchronized playback. The project owner can prepare a four-clip bundle using the [packaging instructions](demo/README.md#prepare-a-complete-four-clip-bundle-project-owner). Reviewers receiving that bundle do not need to download the original recordings.

### 2. Run fresh inference (GPU, optional)

| Notebook mode | What runs | Required assets |
| --- | --- | --- |
| `replay` | Loads saved specialist and VLM outputs; recomputes metrics | Demo ZIP only; CPU |
| `vlm` | Runs the trained E5 VLM using saved specialist predictions | Demo ZIP, original video, finalized inference inputs, Qwen3-VL backbone, E5 adapter, compatible CUDA environment |
| `specialists_vlm` | Runs MS-TCN++ and ActionFormer, then the E5 VLM | All VLM assets plus specialist weights, precomputed I3D features, FineBio code and native specialist environment |

For fresh inference, follow the [GPU setup guide](demo/GPU_SETUP.md), configure the local asset paths and select the desired mode:

```bash
python demo/launch.py --current-env --mode vlm
python demo/launch.py --current-env --mode specialists_vlm
```

Choose one command. The specialist mode starts from precomputed I3D features, not raw-video feature extraction. Example 4 uses the archived E3 checkpoint and is replay-only. Fresh GPU and Colab execution have not been independently smoke-tested. See [detailed demo instructions](demo/README.md) for case selection, prerequisites and optional Colab setup.

### Data access and full reproduction

FineBio videos and annotations require approved access. The demo bundle is therefore supplied separately to authorized reviewers; the dataset license does not automatically permit redistribution of short excerpts. For full training or evaluation, follow [FineBio's access instructions](https://github.com/aistairc/FineBio#download), stage the original data and checkpoints using our [asset guide](assets/README.md), and run the commands in [Reproducibility](docs/REPRODUCIBILITY.md). The full dataset is not needed for CPU replay.

## Approach

```text
Laboratory video ───────────────┐
MS-TCN++ step predictions ──────┤
ActionFormer atomic evidence ───┼── Qwen3-VL + QLoRA
Independent protocol context ───┘          │
                                          ▼
                             Execution log + corrections
```

The initial reconstruction adapter (E0) is followed by five correction-supervised epochs (E1–E5), with reliability-masked targets for proposed corrections. The correction-supervised run comprises 644 optimizer updates and 5,137 example presentations. FineBio's recording-level splits are preserved. Prediction corruption and edited execution provide controlled challenge conditions, distinct from naturally occurring specialist errors.

## Main results

The primary held-out evaluation covers 105 unmodified windows across all 35 official test recordings. The 47 additional challenge cases per model are correlated diagnostic variants, not independent test samples.

| Natural-window metric | M0 | E0 | E3 | E5 |
| --- | ---: | ---: | ---: | ---: |
| Step F1 @ IoU 0.5 (%) | 14.53 | 12.61 | 85.25 | 86.09 |
| Step F1 @ IoU 0.7 (%) | 12.85 | 10.21 | 74.43 | 76.60 |
| Object F1 (%) | 2.56 | 10.87 | 74.87 | 75.22 |
| Description token F1 (%) | 0.57 | 8.68 | 74.74 | 75.95 |
| Full schema valid (/105) | 2 | 1 | 100 | 103 |

Independently aligned model-visible MS-TCN++ step F1 @ IoU 0.5 is 88.01%. E5 improves reconstruction relative to M0 and E0 under the common correction-first output prompt, but does not exceed that specialist result. M0 and E0 were not trained for the correction-first schema, so the comparison partly reflects output-format adaptation. On the pooled challenge and natural cases, enabled explicit correction F1 is 17.36% for E3 and 10.31% for E5. Reliable explicit correction remains unresolved. Annotation agreement does not establish independent visual correctness or whole-recording procedural verification.

See [results](results/README.md) for all original aggregate metrics, training curves and provenance; [methods](docs/METHODS.md) defines the scoring and experimental conditions.

## Repository guide

| Path | Contents |
| --- | --- |
| [src/specialists/](src/specialists/README.md) | Temporal specialist runners and evidence integration |
| [src/training/initial_model/](src/training/initial_model/README.md) | Recovered Phase III and E0 executed source |
| [src/training/correction_supervised/](src/training/correction_supervised/README.md) | Exact E1–E5 source snapshots, ordered optimization patches, continuation scripts and tests |
| [src/evaluation/](src/evaluation/README.md) | Held-out evaluation, independent specialist analysis and development evaluation code |
| [assets/](assets/README.md) | Authorized external asset inventory, local layout and read-only checksum verifier |
| [results/](results/README.md) | Development, validation and held-out numerical evidence |
| [demo/](demo/README.md) | Notebook, viewer and replay/inference entry points |
| [docs/](docs/README.md) | Methods, reproducibility and data access |

The historical training packages retain their original internal structure and source identities. See [reproducibility](docs/REPRODUCIBILITY.md) for the execution lineage and [data access](docs/DATA_ACCESS.md) for exact prerequisites. The original research history and recovered packages are preserved at [archive commit 5be65f8](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5). The final report is submitted separately.

## Data and attribution

FineBio recordings, derived training examples, raw generations and large checkpoints remain external. The original dataset and third-party models retain their respective terms; access to the source code does not grant permission to redistribute those assets. See the [data access guide](docs/DATA_ACCESS.md) and the [methods guide](docs/METHODS.md) for dataset/model provenance. The submission contains our orchestration, data preparation, model adaptation, evaluation and demonstration code; it does not claim authorship of the pretrained backbones, specialist architectures or FineBio dataset.
