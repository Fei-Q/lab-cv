# Four-task FineBio to Qwen pilot

**Status:** Code is committed. No model inference or cloud provisioning has been started for this pilot. The previously completed FineBio model predictions remain unchanged.

## Why these four tasks

We want to know whether auxiliary specialist evidence improves Qwen's reconstruction of *visible* lab activity, not merely its reproduction of FineBio labels.

| Specialist | Existing output | Contribution |
|---|---|---|
| MS-TCN++ | 30 validation videos, step intervals | Coarse procedural context |
| ActionFormer | 30 videos, timestamped fused atomic operation proposals | Fine action candidates |
| DINO / Deformable DETR | 183 sparse validation images, boxes and object names | Two alternatives for the same object detection task |
| Modified DINO | 183 sparse images, hand states, offsets | Hand and interaction hypotheses; **not verified contact relations** |

Input paths relative to the Columbia Drive folder MyDrive/lab-cv:

- v2_outputs/mstcn_valid_batch/{video_id}/segments_all.json
- v2_outputs/actionformer_valid_batch/{video_id}/candidates_all.json
- v2_outputs/spatial_three_model_audit_v1/dino/{video_id}/{frame_stem}.json
- v2_outputs/spatial_three_model_audit_v1/deformable_detr/{video_id}/{frame_stem}.json
- v2_outputs/spatial_three_model_audit_v1/hand_object_dino/{frame_stem}.json
- FineBio_data/videos_fpv/videos_fpv_valid/{video_id}.mp4
- FineBio_data/object_detection_images/{frame_stem}.jpg

## Initial four conditions

The same model, source frames, task instructions, prompt schema and greedy decoding are used under each condition:

| Condition | Evidence |
|---|---|
| video_only | Video frames alone |
| steps_actions | Video + MS-TCN++ procedural steps + ActionFormer atomic proposals |
| full_dino | Video + steps + actions + DINO object boxes + modified-DINO hand candidates |
| full_deformable_detr | Same as full_dino, substituting Deformable DETR objects |

Two pilot clips from different participants yield **8 Qwen calls**. The default 6-second windows are centered on existing spatial validation JPGs P05_02_02_004219.jpg and P32_07_01_004286.jpg. Each input contains nine images resized to at most 448 pixels on the longest edge and asks Qwen for natural-language scene context plus time-ordered event JSON; generation is capped at 512 new tokens.

This is **not a finalized evaluation**. Selecting spatial-annotation JPGs as anchors makes these diagnostically convenient clips, but not independent annotation-blind event sampling. Spatial detections describe the central image only. The MS-TCN++ / ActionFormer predictions cover the enclosing video timeline and are clipped to the sampled window. Hand/object offsets are not validated hand-object edges. All model scores remain uncalibrated. No reference annotation labels or boxes are supplied to Qwen.

## CPU preparation in Colab (or local)

Use the **Columbia Drive account**, mount MyDrive at /content/drive, and run the following terminal commands in Colab (prefix each with ! in notebook code cells). ffmpeg and ffprobe must be available.

~~~bash
git clone https://github.com/Fei-Q/lab-cv.git /content/labcv-repo
python -m pip install pillow
python /content/labcv-repo/scripts/prepare_four_task_pilot.py \
  --labcv-root /content/drive/MyDrive/lab-cv
~~~

Output ZIP:

MyDrive/lab-cv/v2_outputs/cv_qwen_four_task_pilot_v1/mini8_input_bundle.zip

The ZIP contains only sampled frames, time metadata, fallible CV hypotheses and prompt text. No weights, raw videos or reference annotations are transferred. The full original native predictions are retained unchanged. Parameters such as window length, frame count, image size, anchor frames and candidate limits are CLI-overridable.

## GPU execution on a preexisting GCP VM

Copy the ZIP to your VM (or GCS-mounted persistent disk), clone the repo, and install a **CUDA-enabled** PyTorch build compatible with the GPU driver. Then:

~~~bash
python -m pip install 'transformers>=4.57.1,<5' \
  'accelerate>=1.10,<2' 'bitsandbytes>=0.48' \
  pillow safetensors huggingface_hub sentencepiece

python scripts/run_four_task_qwen_pilot.py \
  --bundle ~/mini8_input_bundle.zip \
  --out ~/labcv_four_task_runs --dry-run

# Run one Qwen generation first:
python scripts/run_four_task_qwen_pilot.py \
  --bundle ~/mini8_input_bundle.zip \
  --out ~/labcv_four_task_runs --max-new-calls 1

# If the first output is valid, complete the other conditions:
python scripts/run_four_task_qwen_pilot.py \
  --bundle ~/mini8_input_bundle.zip \
  --out ~/labcv_four_task_runs --max-new-calls 8
~~~

The runner uses a 4-bit prequantized Qwen3-VL-8B-Instruct checkpoint (unsloth/Qwen3-VL-8B-Instruct-bnb-4bit) and the official Qwen processor, with greedy generation. It records raw outputs, source clips, input/prompt identity, token counts, GPU peak memory and elapsed seconds. Each output is written immediately; reruns skip completed matching conditions. An NVIDIA L4 (24 GB) is a reasonable hardware candidate, **not yet verified for this precise runner**. Stop cloud billing and copy results to Drive/GCS after completion.

## Interpretation

Compare correct observations, omissions, inaccurate hand/object roles, unsupported events, temporal ordering, and the degree to which CV labels bias Qwen's interpretations. Do not claim a model ranking from two clips.

If temporal hints help, split the MS-TCN++ versus ActionFormer effects next. If full hints help more, isolate the effects of objects and hand hypotheses. Longer-window, independently sampled, human-reviewed execution logs and a video-first reconciliation pass remain required before drawing end-to-end conclusions. Refer to the [active v2 roadmap](../../../docs/archive/historical_decisions/2026-11-28_ACTIVE_V2_FOUR_TASK_FINEBIO_AUDIT_AND_CV_QWEN_INTEGRATION_ROADMAP.md) for the broader goal and alternative approaches.

**No GPU inference, data rewrite, fine-tuning, or paid resource was started by adding these files.**
