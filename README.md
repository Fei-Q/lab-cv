# Lab-CV: evidence-grounded laboratory video understanding

COMS 4991-10, Deep Learning for Computer Vision. Reconstruct actual laboratory operations from first-person video, fallible temporal specialist predictions and independent protocol context. The final model uses Qwen3-VL-4B-Instruct with correction-supervised decoder LoRA, frozen MS-TCN++ and ActionFormer. It produces explicit correction records and a chronological execution log.

The final held-out evaluation covers 105 natural windows from all 35 official test recordings. E5 step F1@.5 is 86.09%, object F1 75.22%, description token F1 75.95%; independently aligned MS-TCN++ step F1@.5 is 88.01%. These measure annotation agreement, not autonomous verified whole-recording execution. Reliable correction remains unresolved.

## Run the demo

Obtain the authorized private [LabCV_demo_assets_private_v5.zip](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view), place it in assets/archives/ without extracting (legacy demo/ and repository-root paths also work), and use Python 3.10+:

```bash
python3 demo/launch.py --view
python3 demo/launch.py
```

The first opens the four-example HTML viewer; the second opens the notebook. CPU replay uses saved model outputs, no GPU. See [demo instructions](demo/README.md) and [optional GPU setup](demo/GPU_SETUP.md). The fourth example uses archived E3, not E5. The private asset ZIP is external and subject to access restrictions.

## Technical documentation

- [Methods](docs/METHODS.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Data access](docs/DATA_ACCESS.md)
- [Empirical results](results/README.md)
- [External asset staging and verification](assets/README.md)

This is the temporary submission-cleanup branch. See the [approved cleanup plan](CLEANUP_PLAN.md) for status and planned directory layout. The full pre-cleanup research history and recovered experiment packages are preserved in [archive/research-history](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility). Legacy source and document paths remain during staged migration; no change to the trained models, datasets, scores or demo implementation is implied. The report is submitted separately.
