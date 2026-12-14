# Original temporal specialist runner

`common.py` and `temporal.py` are from the project's `labcv_gcp_inference_v1_1.zip` (2026-11-29), using the official FineBio checkout at commit `cb8d16ef13c7c9901418c13bcbaa50a3bdf3a2c3`. Only the temporal components needed by `run_specialists.py` are included; the spatial models and training-split batch setup are not needed for this demonstration.

`common.py` has one packaging-only change: `LABCV_SPECIALIST_MANIFEST` may specify the original manifest externally. The manifest is supplied with the authorized private assets, not committed as code. The original inference logic and model configurations are preserved. See the project historical specialist runner README under `scripts/gcp_specialist_inference/` and upstream FineBio for environment setup and model provenance.

Do not invoke the historical `temporal.py` training-split CLI for this demo; use `run_specialists.py` with a validation recording instead. The native model files/checkpoints are not redistributed here.
