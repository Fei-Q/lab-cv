# Demo verification (Stage 5, December 14, 2026)

- Local source staging used a clean demo workspace and an existing compatible Python environment. No fresh dependency installation was tested.
- The original GitHub viewer, GPU wrapper, media helper, native specialist source, training manifest and metric implementation were preserved. New path/staging changes were tested before commit.
- The authorized v5 archive was discovered automatically under assets/archives/; all four HTML pages and the index were generated.
- CPU regression verified all four selected cases, including the epoch-3 insertion and checkpoint 396, and all 272 paired B0/E5 validation case scores plus 12 aggregate metrics.
- Full notebook execution in a local CPU kernel passed separately for all four cases, including aggregate verification and standalone HTML export.
- Existing v4 installation upgraded to v5 without replacing an existing local preview sentinel; repeated staging was idempotent. Nonexistent explicit archives, incomplete/mislabeled v5 archives and a damaged fourth-case member were rejected; the damaged upgrade preserved the original v4 cases.
- The canonical specialist runner path resolves to src/specialists/native, whose two runner files have identical Git blob identities to the former bundled copies.
- HTML structure, expected labels, embedded preview presence and reference/correction summaries were checked. Automated browser interaction/playback was not verified: Chromium blocked local file navigation in the test environment. Example 3 and Example 4 have embedded preview clips; Examples 1 and 2 require separately authorized source video.
- Colab cloning/upload, fresh GPU inference, original specialist environment installation, and full raw-video-to-I3D extraction are not verified. No new GPU inference/training or remote compute was performed. The fourth example is E3 replay-only.

Use python3 demo/launch.py --test for CPU scoring checks and python3 demo/launch.py --view for HTML export. See [asset setup](../assets/README.md) and [demo instructions](README.md).

## December 16: Complete four-clip bundle

The completed archive contains all four video previews, with 330/330 member hashes verified and all four frame counts matching their metadata (766, 881, 719, 720). Compared with the original two-clip v5 ZIP, only the two new clips, their metadata, asset manifest and integrity manifest differ. Saved predictions, protocol inputs, reference annotations and aggregate evaluation records are byte-identical. The new private Drive copy matches the uploaded file's SHA-256 and byte size. Launcher discovery and Colab upload filename acceptance were updated; full notebook, browser and GPU execution were not rerun for this packaging update. The historical test record above describes the previous two-clip bundle.

## December 16: Portable GPU workflow update

Fresh VLM inference now supports the original E3 and E5 adapters and compatible custom adapters. Auto selects the archived checkpoint for each case. The selected historical adapter hashes are checked against the pinned manifest, and custom adapters are labeled separately. CPU checks against the actual original trainer and completed four-example bundle verified exact reconstructed system/user prompts and frame plans for all four examples. The original E3 evaluation manifest records the same 1408-token generation cap. A byte-identical copy of the updated configuration module was exercised for external-root resolution, automatic E3/E5 selection, sample-media fallback and custom adapter directory resolution. No GPU was available in this environment. The updated notebooks and fresh GPU inference/training have not been end-to-end execution-tested, and Colab setup remains unverified. The historical CPU replay results and original training code are unchanged.
