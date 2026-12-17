# Lab-CV: Evidence-grounded laboratory video understanding

Final project for COMS 4991-10, Deep Learning for Computer Vision.

Lab-CV reconstructs a chronological execution log from first-person laboratory video, fallible temporal specialist predictions and independent protocol context. The system combines frozen MS-TCN++ procedural-step predictions and ActionFormer atomic-action predictions with Qwen3-VL-4B-Instruct, adapted by correction-supervised QLoRA. It produces both structured explicit correction records and an execution log containing steps, intervals, objects, action descriptions and flags.

## Run the demonstration

### 1. Explore the results (CPU, recommended)

Download the [four-example demo bundle (ZIP, 28.8 MB)](https://drive.google.com/file/d/1H6623LdMzJBToiySCGTNbmG-Ibel6dll/view?usp=drivesdk). It contains four short laboratory video clips, their protocol context, specialist predictions, reference annotations, saved VLM responses and paired validation results for metric recomputation. No full recordings or model weights are needed.

1. Clone the repository and install Python 3.10+.
2. Place `LabCV_demo_assets_private_v5_complete.zip` in `assets/archives/` without extracting it.
3. From the repository root, choose one interface:

```bash
python3 demo/launch.py --view   # Interactive HTML viewer
python3 demo/launch.py          # Jupyter notebook; Run All Cells
```

Both interfaces load the same saved predictions, display the four video-aligned examples and recompute evaluation metrics on CPU. Neither executes the models. Dependencies and data staging are handled by the launcher.

### 2. Run fresh inference (GPU, optional)

| Mode | What runs | Additional requirements beyond the demo ZIP |
| --- | --- | --- |
| `replay` | Saved specialist and VLM outputs; metric recomputation | None |
| `vlm` | Fresh VLM inference with saved specialist predictions | Original video, finalized inference inputs, Qwen3-VL backbone, selected E3/E5 or compatible custom adapter, compatible CUDA environment |
| `specialists_vlm` | Fresh MS-TCN++ and ActionFormer inference, followed by VLM inference | All VLM requirements plus specialist weights, precomputed I3D features, FineBio code and native specialist runtime |

See [GPU setup](demo/GPU_SETUP.md) to configure the required assets and optional external `--data-root`. Select the mode with `python demo/launch.py --current-env --mode vlm` or `--mode specialists_vlm`. Fresh specialist inference starts from precomputed features; raw-video I3D extraction is not included. Auto checkpoint selection uses E3 for Example 4 and E5 for the others; both support fresh VLM inference. Controlled omissions use saved specialist predictions. GPU and Colab execution remain unverified on a clean runtime.

### Data access and reproduction

The four-example bundle is provided to authorized reviewers separately because FineBio restricts access to its videos and annotations. No full-dataset access is needed for replay. For full reproduction, see [FineBio access instructions](https://github.com/aistairc/FineBio#download), [asset setup](assets/README.md) and [reproduction commands](docs/REPRODUCIBILITY.md). See [demo instructions](demo/README.md) for Colab, example selection and upgrading an older local bundle.

## Additional training (GPU, optional)

Use [LabCV_training.ipynb](src/training/LabCV_training.ipynb) or the [configurable fine-tuning runner](src/training/README.md) to initialize E0, E3 or E5 and train additional updates on the original finalized training split. Set a single data root and optionally override individual asset paths. CPU planning verifies source/input hashes and lists missing files without loading a model. GPU execution is explicit; each new run uses a fresh optimizer and saves its own checkpoints. The demo-only ZIP is not a training dataset.

The original E1–E5 training and exact checkpoint-resumption code remain in [correction_supervised/](src/training/correction_supervised/README.md). For original-experiment reproduction follow [Reproducibility](docs/REPRODUCIBILITY.md). The new fine-tuning notebook's CPU path is tested; GPU training and Colab are not yet execution-verified.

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
