# External assets

Local layout and exact identity checks for the final submission. This is an **asset manifest**, not a distribution of the FineBio dataset or model weights. The repository contains no new raw footage, features, private examples or checkpoint weights. Keep private resources outside Git. Access depends on the original license and the owner's authorization; the new Drive files are owner-only. No sharing permissions were changed.

## Quick start: CPU replay

Download [LabCV_demo_assets_private_v5_complete.zip](https://drive.google.com/file/d/1H6623LdMzJBToiySCGTNbmG-Ibel6dll/view?usp=drivesdk) (28,801,066 bytes, private Columbia Drive). Place the ZIP at assets/archives/LabCV_demo_assets_private_v5_complete.zip; do not extract it for replay. From the repository root:

```bash
python3 assets/verify_assets.py --profile replay
python3 demo/launch.py --assets assets/archives/LabCV_demo_assets_private_v5_complete.zip --view
```

If using a launcher from outside the repository root, pass an absolute archive path. The launcher discovers the complete archive automatically. All four examples include video clips; no GPU, model weights or full dataset is required for replay. The older v5 archive remains supported; to upgrade an existing extracted installation, see [demo instructions](../demo/README.md#upgrade-an-existing-local-demo).

For training reproduction and validation rescoring, download the separate [private submission handoff](https://drive.google.com/file/d/1Sjj0U24UwxcHnnD6XvNSzoea3ycM4PpP/view) (19,612,599 bytes). This wrapper contains the three exact original archives: complete correction trainer, E5 raw results and v5 replay. Extract its archives/ directory into assets/; preserve the original nested archive bytes. Do not distribute the larger handoff to a demo-only reviewer. The original [E5 raw results](https://drive.google.com/file/d/1gw1bZI3MBQ7w6uEQUhjR5imVmzfrQp5t/view), [final held-out results](https://drive.google.com/file/d/1j8jLtikixJ98B9QzYrRiIzCs9AvV8rBM/view) and [specialist results](https://drive.google.com/file/d/1PIQNzXnoiVJf_kLOHfeOvxdYX5umCKcl/view) also have persistent Drive copies. The handoff and replay archive were uploaded under the existing private [final_demo folder](https://drive.google.com/drive/folders/1E8HJgy1A8m4rum34oaK75f8M2lpnBnuu); metadata readback matches their local SHA-256 and byte sizes.

## Local layout

```text
assets/
  manifest.json
  verify_assets.py
  demo_config.example.json
  archives/                       # original ZIP/TAR files
  finebio/
    reference/                    # see hash-pinned trainer references
    sample/
      media/valid/                # selected full source MP4s
      FineBio_data/
        ckpts/                    # point to checkpoints/specialists
        features/
          i3d_features_step_segmentation_fpv/
          i3d_features_atomic_operation_detection_fpv/
    prepared/
      LabCV_Correction_Training_Run/
      phase3/dataset_snapshot/
      phase4/dataset_snapshot/
    full/                         # only as needed for reproduction
    FineBio/                      # pinned native code checkout
  checkpoints/
    PhaseIII/                     # step 57
    E0/                           # step 100
    E1/ E2/ E3/ E4/ E5/           # correction-supervised lineage
    specialists/                  # frozen native model weights
    hf_cache/                     # pinned Qwen backbone
  env_temporal/                   # optional original native environment
```

The manifest has 29 individually identified file assets and 19 external folder locations. Each file includes its expected local path, byte size, SHA-256, verification status, and direct Drive link or nested archive locator where available. Use exact filenames; do not rename adapter files. Full FineBio train/valid/test partitions, annotations, prepared inputs, checkpoints and cache files remain in their original authorized locations. Download only the required scope. Canonical reference vocabulary and protocols already exist in [the hash-pinned trainer](../src/training/correction_supervised/base/reference); do not copy or modify them here.

All paths are relative to assets/. Original training/evaluation launchers still use their recorded filesystem layout and hash checks, not these new paths automatically. For resumption, preserve the complete checkpoint directory including adapter, processor, hashes.json, manifest and trusted local state; the verifier's adapter profiles cover only the three frozen adapter files, not full training state. Keep the original trained base and exact source snapshots separately; see [Reproducibility](../docs/REPRODUCIBILITY.md).

## Verify assets before use

```bash
python3 assets/verify_assets.py --list
python3 assets/verify_assets.py --profile replay
python3 assets/verify_assets.py --profile correction_archives
python3 assets/verify_assets.py --profile held_out_rescore
python3 assets/verify_assets.py --profile final_adapters
python3 assets/verify_assets.py --profile native_weights --profile demo3_features
```

Use --root /absolute/local/assets if staging externally and --asset ID to verify one file. Multiple flags may be combined. The read-only standard-library script hashes files in chunks, checks exact sizes and rejects missing files or mismatched bytes. A passing profile checks those files only; it is not an environment install, full dataset integrity audit, GPU test, permission check or training readiness guarantee. The original trainer and evaluator perform additional lineage, source, dataset, token and media checks. No downloader is included: private Drive authentication and licensing must be handled by the authorized user.

## Optional fresh-inference staging

Copy the sample JSON to demo/config.local.json or pass the absolute path via --config. Its relative paths are resolved from demo/ by the existing configuration reader. Stage the complete trainer package (not just source), original full video, selected E3/E5 or custom adapter files and pinned Qwen cache. For specialists, install the original compatible native environment and checkout, stage both feature arrays and both checkpoint files. The existing native runner expects weights under FineBio_data/ckpts; create a symlink to assets/checkpoints/specialists or copy the exact files there if necessary, without replacing an existing directory. The example config points to src/specialists/native; this is the byte-identical canonical source replacing the former bundled runner. Use original checkpoint and trainer hash verification. Do not use compressed previews for exact model input. Example 4 selects E3 automatically; the other examples select E5. Use `--checkpoint` to override, and `--adapter` for a custom adapter directory. Both notebooks accept `LABCV_DATA_ROOT` (or set `DATA_ROOT` directly). Fresh GPU execution and environment setup have not been tested.

## Verification in Stage 4

- E0, E3 and E5 adapter weights retrieved from Drive, locally SHA-256 checked against original expected hashes; each safetensors header declares 504 tensors and 33,030,144 parameters. No model was loaded.
- Phase III weight/config identities match the recorded E0 warm-start hashes by Drive metadata. All nine E0/E3/E5 adapter file checksums match frozen_config.json (three weight byte reads and metadata for configs/README); not all processor/training-state files were downloaded.
- MS-TCN++ actual downloaded bytes match expected SHA-256; ActionFormer and frozen test-cache Drive SHA-256 match original expected values. Their full bytes exceed the earlier connector retrieval threshold and were not downloaded.
- Six supplied original archive identities verified, three partial feature member digests verified, two locally present original demo video files match current Drive checksums. Remaining two videos have Drive checksums recorded, not local readback; historical video identity must also match original receipts for exact inference.
- All 13 available staged file checks passed with the actual verifier; deliberately missing ActionFormer correctly returned nonzero. Both new Drive ZIP metadata identities and owner-only permissions verified. Original trainer data and E5 raw result archive members retain exact hashes.
- Separate specialist input archive, complete media caches, full checkpoint states, full dataset, GPU runtime and reviewer permissions remain unverified. Partial feature ZIP not uploaded; individual original feature links are in manifest. No remote training or inference, no dataset modifications, no changes to the historical launchers or model implementation.

See [data access](../docs/DATA_ACCESS.md) for dataset terms and external historical assets. The final report is submitted separately.
