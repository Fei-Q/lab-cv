# Lab-CV: Evidence-grounded laboratory video understanding

Final project for COMS 4991-10, Deep Learning for Computer Vision.

Lab-CV reconstructs a chronological execution log from first-person laboratory video, fallible temporal specialist predictions and independent protocol context. The system combines frozen MS-TCN++ procedural-step predictions and ActionFormer atomic-action predictions with Qwen3-VL-4B-Instruct, adapted by correction-supervised QLoRA. It produces both structured explicit correction records and an execution log containing steps, intervals, objects, action descriptions and flags.

## Run the demonstration

**CPU replay is the recommended review workflow.** It uses genuine archived predictions, recomputes metrics, and displays an interactive video-aligned execution log without downloading model weights or requiring a GPU.

1. Clone this repository with authorized GitHub access and install Python 3.10 or later.
2. Obtain the authorized private [LabCV_demo_assets_private_v5.zip](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view). Place the ZIP in `assets/archives/` without extracting it. Access must comply with FineBio's terms; contact the project owner if access is needed.
3. From the repository root, run:

```bash
python3 demo/launch.py --view   # Interactive HTML viewer
python3 demo/launch.py          # Jupyter notebook (Run All Cells)
python3 demo/launch.py --test    # CPU replay regression checks
```

The launcher sets up the local Python environment and stages the data. Initial dependency installation requires internet access. Four retrospectively selected validation examples are available; examples 3 and 4 include video previews, while examples 1 and 2 need authorized footage for playback. Example 4 demonstrates lid-closure recovery with a correct explicit insertion (epoch 3, checkpoint 396); the other examples use epoch 5.

See [demo instructions](demo/README.md) for example selection and optional Colab setup. [GPU inference](demo/GPU_SETUP.md) is optional, requires the original compatible environment, exact assets and precomputed I3D features for fresh specialist inference, and has not been execution-verified on a clean runtime. CPU replay is not fresh inference.

## Approach

```text
Laboratory video ───────────────────────────────────────┐
MS-TCN++ step predictions ───┐                           │
ActionFormer atomic evidence ├── Multimodal input ──────┼── Qwen3-VL + QLoRA
Independent protocol context ┘                           │          │
                                                         └──────────┘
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
