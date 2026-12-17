# Data, model and artifact access

The repository is private. FineBio footage, annotations, I3D features, dataset-derived prompts/targets, private result records and model weights are external unless redistribution is explicitly permitted. A GitHub branch is not a separate permissions boundary: users with repository access can inspect archived branches. Do not change sharing or upload restricted data just to simplify submission.

## 1. Dataset and reference sources

Official source: [FineBio repository](https://github.com/aistairc/FineBio), [data access and license instructions](https://github.com/aistairc/FineBio), [FineBio paper](https://doi.org/10.1007/s11263-025-02523-2). Use first-person recordings, official split bundles, original temporal annotations and pretrained features. Obtain authorization before distributing footage or derivatives, including demo HTML containing embedded video. Official release terms and current reviewer entitlement have not been independently confirmed in this cleanup.

Existing private locations documented for authorized project members:
- [FineBio Drive root](https://drive.google.com/drive/folders/13WtBx_b95DDHCdQH8k8Dr_ttuT-H3wrR)
- [Validation footage](https://drive.google.com/drive/folders/11a02_5LhFDj0T7Jg1CfBCg4phahgVHbc)
- [Action annotations](https://drive.google.com/drive/folders/1rJf5MrtL0EhW4arySWTql3kznO1BIV_z)
- [Step features](https://drive.google.com/drive/folders/1MjNQZOubW3UL512HfFuBIqlciuylAnfC), [atomic features](https://drive.google.com/drive/folders/1AtolcxANmL-ZEtxUnJoeV5V9YrH6W0Dt)
- [SOP](https://drive.google.com/file/d/14lObzVG_T7ZJEdTPu-DJOuhHITDcmL6A/view) and [vocabulary](https://drive.google.com/file/d/1i0gWYu2iy1I5kxBZYzOgIcXeD_1ka6S6/view)
- [Prior Columbia Drive backup](https://drive.google.com/drive/folders/16MhGesnoIeDvZ6u7CBJu2NMZZG2H-6Jm)

These links are recorded project locations, not fresh access or permission checks. Keep reference/protocol hashes identical to the original trainer. Current exact reference files are in the [base source snapshot](https://github.com/Fei-Q/lab-cv/tree/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/scripts/labcv_pipeline/phase4/correction_supervised/base/reference). Do not copy restricted data into Git. The canonical [asset layout and staging guide](../assets/README.md) and [manifest](../assets/manifest.json) are implemented. They provide individual expected hashes, local paths and external locations without committing data or weights.

## 2. Mode-specific requirements

| Workflow | Required external assets |
| --- | --- |
| CPU HTML/notebook replay | LabCV_demo_assets_private_v5_complete.zip (single archive); no full weights, GPU or FineBio download |
| Fresh VLM | Authorized replay inputs, original full source video, original finalized trainer/data, selected E3/E5 or compatible custom adapter config and weights, pinned Qwen backbone/processor, compatible GPU runtime |
| Fresh specialists + VLM | Above plus pinned FineBio checkout, native specialist runtime, released MS-TCN++/ActionFormer weights and both I3D feature arrays for the recording |
| Full E1–E5 reproduction | Complete original E0 run/source snapshot and adapter, full finalized correction training package, original train/validation recordings and receipts, ordered continuation/patch packages, matching environment |
| Final test | Original finalized trainer/reference, 35 authorized test videos/annotations, official split/metadata, cached test specialist archive and M0/E0/E3/E5 model assets |
| Independent specialist analysis | Original metadata/train split, vocab, test annotations, cached test specialist archive and frozen test input files; no VLM weights |

The original video-to-I3D extraction is not implemented by the demo. The partial authorized feature ZIP contains only three arrays (both for Example 3); it is not a complete FineBio feature set. Do not use lossy preview clips for exact fresh inference.

## 3. Checkpoints and features

The pinned base model is [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/b5de4d4fe33c25175f7c795d8926a4915d264377). Inference adapter configuration and weights must be staged at checkpoint/adapter/{adapter_config.json,adapter_model.safetensors}; training resumption additionally requires original optimizer, scheduler, RNG, manifest and hashes.

| Asset | Recorded location / identity |
| --- | --- |
| Phase III selected adapter | execution/run-v2/checkpoints/step-00057/adapter in original BASE |
| E0 (Phase IV E2) | phase4/runs/p4-v1/checkpoints/step-00100/adapter |
| E1/E2/E3/E4/E5 | phase4/runs/p4-correction-v1/checkpoints/step-00148, step-00272, step-00396, step-00520, step-00644 |
| E5 Drive checkpoint | [step-00644 folder](https://drive.google.com/drive/folders/14wmUfHBvbckKFJ9su2Kk_4wsfp3X4oyL) |
| MS-TCN++ weights | [Private copy](https://drive.google.com/file/d/168iE13repGBM1pt6faDb6KxkGkFJzeBQ/view); FineBio_data/ckpts/mstcn.model |
| ActionFormer weights | [Private copy](https://drive.google.com/file/d/19Tzfb9EVP7MXZja-jcZlHs6dFtNzHQ0u/view); FineBio_data/ckpts/actionformer.pth.tar |
| Test specialist prediction archive | [specialists_test_v1.tar](https://drive.google.com/file/d/15SRWcgJdQoCIvEBo7VL6qMsg5iGXbYaA/view) |

SHA-256 identity from original recorded manifests. Stage 4 independently read and checked E0/E3/E5 weight bytes and MS-TCN++ bytes. Drive metadata matches the expected ActionFormer and test-cache hashes; full files were not downloaded. All E0/E3/E5 adapter config and README metadata hashes match the frozen test configuration. Phase III's weight/config metadata hashes match E0 warm start. Full processor and optimizer state remains unverified. See [manifest](../assets/manifest.json):

| File | SHA-256 |
| --- | --- |
| E0 adapter_model.safetensors | f54f293803c7dba8c1fb4ad32cb26577cca474f528668424e67ab867dac5dba2 |
| E3 adapter_model.safetensors | 752241506504c07de71b8a904e46ad533e70e4f9dca65ea3fa69e58e6c9975c0 |
| E5 adapter_model.safetensors | cce2e481409437833e6c9a1f213b78c63f3a652c87c89e2ec1a00aa7fb8e1abd |
| E5 adapter_config.json | aca5e0959903ea23297bf5cfea965f61c8a4e302c95ba2a5d45839b3c06451 |
| mstcn.model | 54332a08f8be319ee81f0e2e98fc04c69dc467468d58a37501499f1e6e27e6df |
| actionformer.pth.tar | 20498a7a50ca028439c8320af73d60525097e38d5ea1e3555b4df3a1ed397fb4 |
| specialists_test_v1.tar | 50424cfcd84b45e1b8a87954550017235ec67b92627a52e000dba460604c2b88 |

Step and atomic feature arrays go under FineBio_data/features/i3d_features_step_segmentation_fpv/ and i3d_features_atomic_operation_detection_fpv/, respectively, named <recording>.npy. Original specialist runner validates model hashes and feature shape. The exact feature contents and source media hashes must be verified where corresponding receipts exist. Do not conflate identical shape with identical features.

## 4. Required archive inventory

The [archive provenance manifest](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/manifest.json) contains the full recovered source package checksums, exact data hash verification and unresolved dependencies; source packages are available on the archival branch. The following data-bearing archives must stay external and intact.

| Archive | Contents / verification | SHA-256 |
| --- | --- | --- |
| Execution_v2_results.tar.gz | Phase III source, snapshot and results; previously recorded | 6676f7fee07f6e14dcb3173f17dfa6ec2a14d56178c156fe9523fe57b9013d25 |
| Phase_IV_Results.tar.gz | E0 original run-local code, manifest, dataset_snapshot; previously recorded | a599371ba8cb89598919d62bec17f9d6d34ff294764e9ff91d4408fb4187de82 |
| Phase_IV_Full_Validation_Results.tar.gz | E0 matched development outputs; previously recorded | 3d103c2469e4296b00370fd61c953248899c20aa43126ae8518711b3813b93c8 |
| LabCV_Correction_Training_Run.zip | Full base source and exact finalized data; supplied package verified | 62fd59e8699c663cf252f176626fa9a460f860aa487053ae53fc5f6d51384b1b |
| LabCV_Epoch5_Results.tar.gz | 644 updates, exact validation records and run metadata; supplied verified | f1d8efdd9c6ee0039a3f4a7b16f8259b3cba6df135cdced27924fd7e8e438b6d |
| LabCV_Final_Test_Results.tar.gz | Frozen held-out manifest, raw outputs and per-model metrics; supplied verified | 9140a63d0739997440b441a5bb0f97451cf1583ad65f47dc5c573332b836a6c6 |
| LabCV_demo_assets_private_v5_complete.zip | Four demo cases with all four previews, 272 paired E5/B0 validation records | 9a648ef1ba80354e10edf3528cd4d0adfea6e3f03fcc1d7390a059dc7f1e9c4c |
| LabCV_demo_assets_private_v5.zip | Four demo cases, integrity manifest, previews for 3/4, 272 paired E5/B0 validation records; supplied archive | e6006016b4e69649e06ee701bac4442cb761e14945254a35c9a96c04f95b2d70 |
| LabCV_demo_features_partial_private.zip | Three authorized I3D arrays; supplied archive | eb6e6399e90461ff72b8c2fd256cb14eb2a86b961e4a594276627af4ac4fbe3b |

Stage 4 verified persistent Drive access to [E5 raw results](https://drive.google.com/file/d/1gw1bZI3MBQ7w6uEQUhjR5imVmzfrQp5t/view), [final held-out results](https://drive.google.com/file/d/1j8jLtikixJ98B9QzYrRiIzCs9AvV8rBM/view), and the original full trainer inside the newly uploaded [private handoff](https://drive.google.com/file/d/1Sjj0U24UwxcHnnD6XvNSzoea3ycM4PpP/view). Standalone [v5 CPU replay ZIP](https://drive.google.com/file/d/1q5C8j1aijVxP41tWYQgIkGw_vNtMBaHm/view) is separate to minimize unnecessary sharing. Both new uploads have verified SHA-256 and owner-only permissions. No access permissions changed. The archival [aggregate summaries](https://github.com/Fei-Q/lab-cv/blob/5be65f8577ec6f8a065c06d4c960d09c418fd8c5/reproducibility/results/LabCV_Final_Results_Summaries.zip) omit data-bearing raw examples. Stage 3 recovered [LabCV_Specialist_Results_20261212T085737807060Z.zip](https://drive.google.com/file/d/1PIQNzXnoiVJf_kLOHfeOvxdYX5umCKcl/view), SHA-256 ba92aac1487f8e02710e46d688fa4f416b8fa817afa21cf51e02985f7ac463fd. Original aggregate metrics and per-class AP are in [results/test](../results/README.md); raw case and alignment CSVs remain external under authorized access. The separate LabCV_Specialist_Inputs.tar.gz has not been recovered.

Stage 2B located the original initial-training backups: [Phase III report](https://drive.google.com/drive/folders/1aLzSXe3bvTgOtpZLEGjkQqCOsn0lEqRa), [dataset snapshot](https://drive.google.com/drive/folders/1eCF90GTMnd17hfkVftTWzpcUfDZVMmrT); [E0 report](https://drive.google.com/drive/folders/1804sF5F5Ud33jRMsVjJiy3pGvhljzuWn), [dataset snapshot](https://drive.google.com/drive/folders/1Idm92-wN6YUGwvZN3FnEvG0_L9J5j-oX); [Phase III checkpoints](https://drive.google.com/drive/folders/1oq4A990LOZJX3rsl4lF1PK5WqK5CQ0b5), [E0 checkpoints](https://drive.google.com/drive/folders/1ysiqm_VizZO5Y9dXGfoCCuoEaamKJ8DE). The executed source, manifests and logs were retrieved and verified, not the entire original data/media/weight payload. See [initial model manifest](../src/training/initial_model/SOURCE_MANIFEST.json).

## 5. Existing local paths and demo staging

Original BASE=/mnt/disks/labcv layout: media/{train,valid,test}, source/, phase4/datasets/phase4-v1, phase4/runs/p4-v1, phase4/runs/p4-correction-v1, phase4/final-test-v1, env_qwen_v210_blackwell_cu128 and hf_cache. Original trainer default ~/LabCV_Correction_Training_Run; original specialist checkout and FineBio_data path configured separately. These are recorded original paths, not verified current host state. Backup remote historically columbia:lab-cv/v2_outputs/labcv_v2.10_gpu_runs/phase4. Do not overwrite an original run or assume remote/VM is online.

For CPU replay, download the [complete four-clip ZIP](https://drive.google.com/file/d/1H6623LdMzJBToiySCGTNbmG-Ibel6dll/view?usp=drivesdk), stage it under assets/archives/ and run python3 assets/verify_assets.py --profile replay. Place the file in assets/archives/ under its original complete filename. The launcher auto-discovers this canonical path; alternatively pass --assets with its absolute path (or place it beside/inside demo/) without extracting. v4 remains compatible but does not include Example 4. The selected cases are:

| Case | Recording | Source interval (s) | Checkpoint |
| --- | --- | --- | --- |
| P4_VALID_0003_01 | P32_06_01 | 26.5942–52.1845 | 644 |
| P4_VALID_0007_03 | P05_03_01 | 10.6126–40.0380 | 644 |
| P4_VALID_0024_01 | P05_04_02 | 184.2294–208.2294 | 644 |
| P4_VALID_0010_02 (demo example) | P09_05_01 | 199.5947–223.5947 | 396 |

The completed replay bundle contains compressed previews for all four examples. Full recordings are only needed for fresh inference. [P32_06_01](https://drive.google.com/file/d/1C4_I5gQw070T8uR4RlrDmPLzP9x5qDqH/view), [P05_03_01](https://drive.google.com/file/d/1oXeH6G4CJnDLufy9zXVIbJ9iZ3xtia6o/view), [P05_04_02](https://drive.google.com/file/d/11euBoMvqhCeDCUtPXgk2_JWun6LWmDJQ/view), [P09_05_01](https://drive.google.com/file/d/1jzLWGU16lp6cbDl0aKKDc46F2_47EFXV/view). For exact fresh inference use full original recording, not preview. Use local config or the [demo staging instructions](../demo/README.md); no need for full data just to inspect the saved demo. Example 4 reconstructs the deliberately omitted lid-closure candidate and explicitly reports one correct insertion (two expected timing modifications not reported). All four are retrospectively selected validation examples, not a test estimate.

Verify archive hashes before extraction, compare per-file manifests, keep originals read-only, and keep local generated data, credentials, caches, model weights and HTML exports ignored by Git. Confirm TA access to the private repository and authorized asset bundle independently. The report is submitted separately.
