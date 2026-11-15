# 03. Video-Language Models & Grounded Reasoning

**Literature review | November 15, 2026**  
**Purpose:** Explain how modern video-language models (VLMs) ingest RGB video, learn and generate descriptions, associate events with timestamps, retain long context, and fail when they substitute plausible narratives for visual evidence. Assess model selection, instruction/fine-tuning methods, and reliability for SteMy's **offline video → observed steps and hand-level actions → evidence-linked experimental record**.  
**Scope:** General video VLM architectures, temporal grounding, context/memory, parameter-efficient adaptation, video reasoning, and factuality benchmarks. Detailed temporal action detectors are in [Topic 02](./02_video_action_temporal_models.md); laboratory domain systems and FineBio/LSV are in [Topic 01](./01_laboratory_procedure_understanding.md). This is a **research reference**, not a replacement for the [active SteMy roadmap](../decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).

**Central distinction:** A video VLM can produce fluent procedural descriptions without correctly *observing* individual actions, their actors/objects, or their start/end times. **Good video question-answering accuracy, valid JSON, and plausible protocol order do not establish a reliable execution log.**

A typical video VLM processes frames `F_t` through a visual encoder `E_v`, maps visual tokens into an LLM-compatible space using a projector/resampler `P`, and autoregressively generates text conditional on video tokens and instructions:

```text
Video → sampled frames + capture timestamps
              ↓
       Vision encoder E_v
              ↓
    projector / token compressor P
              ↓
Video tokens + textual question / protocol → language model → response tokens
```

The visual token budget constrains how many **frames**, how much **spatial detail per frame**, and how much **long-term context** can enter the model. Model architecture and prompt data formatting are different from the ultimate outputs we wish to learn (step/event intervals and observed-action records).

## 1. Papers at a glance

Click a title for its detailed explanation; follow the source link for the original publication or official model. Papers are grouped by **problem addressed**. Different benchmark scores are not comparable unless video frames, evaluation splits, metrics and input modalities match.

| Paper / artifact | Year / evidence status | Question / output | Core technique | SteMy significance |
| --- | --- | --- | --- | --- |
| [LLaVA](#llava-2023-how-to-connect-a-vision-encoder-and-an-llm) ([paper](https://proceedings.neurips.cc/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html)) | 2023, NeurIPS | Image-to-language instruction following | Frozen vision encoder, projector, instruction tuning | Foundation of modern VLM training, not a video model |
| [Video-LLaVA](#video-llava-2024-unified-image-and-video-alignment) ([paper](https://aclanthology.org/2024.emnlp-main.342/)) | 2024, EMNLP | Video question answering / dialog | Shared image-video alignment before projection | Why image alignment helps but does not ensure temporal localization |
| [LLaVA-Video](#llava-video-2025-synthetic-video-instruction-supervision) ([paper](https://openreview.net/forum?id=EELFGut39K)) | 2025, TMLR | Video captioning / QA | 178K videos, ~1.3M generated instruction examples | Training data coverage versus faithful event labels |
| [VideoLLaMA 3](#videollama-3-2025-vision-centric-training-and-token-compression) ([paper](https://arxiv.org/abs/2501.13106)) | 2025, technical preprint | Image/video language reasoning | Variable-resolution vision encoder, similarity token pruning | Small-object detail vs temporal token cost |
| [InternVideo2.5](#internvideo25-2025-long-and-rich-context-representations) ([paper](https://arxiv.org/abs/2501.12386)) | 2025, technical preprint | Rich long-video perception | Hierarchical token compression, dense visual supervision and preference tuning | Possible strong encoder/teacher, expensive to retrain |
| [Qwen2.5-VL](#qwen25-vl-2025-dynamic-fps-and-absolute-time) ([report](https://arxiv.org/abs/2502.13923), [7B model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)) | 2025, technical report / open model | Open-ended video and spatial responses | Dynamic resolution, window attention, absolute-time positional encoding | Primary matched base for LabOS 7B and feasible open model |
| [Qwen3-VL](#qwen3-vl-2025-interleaved-time-and-multiscale-visual-features) ([report](https://arxiv.org/abs/2511.21631), [8B model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)) | 2025, technical report / open model | Long-video understanding and time grounding | Interleaved mRoPE, DeepStack, textual timestamps | Newer general candidate; compare against lab adapter |
| [TimeChat](#timechat-2024-timestamp-aware-long-video-tokens) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Ren_TimeChat_A_Time-sensitive_Multimodal_Large_Language_Model_for_Long_Video_CVPR_2024_paper.html)) | 2024, CVPR | Dense captions, grounded moment QA | Timestamp-aware frames, sliding video Q-Former | How variable-duration video becomes time-aware tokens |
| [VTimeLLM](#vtimellm-2024-learning-start-and-end-times) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_VTimeLLM_Empower_LLM_to_Grasp_Video_Moments_CVPR_2024_paper.html)) | 2024, CVPR | Start/end time for described events | Three-stage, boundary-aware training | FineBio temporal interval supervision, not just clip labels |
| [Momentor](#momentor-2024-segment-level-instruction-supervision) ([paper](https://proceedings.mlr.press/v235/qian24a.html)) | 2024, ICML | Fine-grained video moment comprehension | Moment-10M generated segment-level instruction examples | Sufficient timestamp supervision matters |
| [Grounded-VideoLLM](#grounded-videollm-2025-visual-motion-and-discrete-time-tokens) ([paper](https://aclanthology.org/2025.findings-emnlp.50/)) | 2025, EMNLP Findings | Temporal sentence grounding and grounded QA | Two-stream motion/appearance, discrete time tokens, curriculum | Relevant if VLM gets actions right but event intervals wrong |
| [Time-R1](#time-r1-2025-rewarding-correct-temporal-grounding) ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7801b29c93b599b8d0c44138596bdeed-Abstract-Conference.html)) | 2025, NeurIPS | Text query → correct video interval | Grounding RL with verifiable rewards | Possible post-SFT improvement, not the first experiment |
| [MovieChat](#moviechat-2024-sparse-visual-memory) ([paper](https://openaccess.thecvf.com/content/CVPR2024/html/Song_MovieChat_From_Dense_Token_to_Sparse_Memory_for_Long_Video_CVPR_2024_paper.html)) | 2024, CVPR | Long-video QA | Short-/long-term sparse visual token memory | Compression may omit brief laboratory gestures |
| [Video-XL](#video-xl-2025-visual-summarization-kv-tokens) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Shu_Video-XL_Extra-Long_Vision_Language_Model_for_Hour-Scale_Video_Understanding_CVPR_2025_paper.html)) | 2025, CVPR | Hour-scale video QA | Visual Summarization Tokens and KV compression | Long context does not imply all actions retained |
| [Video-RAG](#video-rag-2025-visual-aligned-external-information) ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f593c9c251d4d7cf14d4ab9861dfb7eb-Abstract-Conference.html)) | 2025, NeurIPS | Long-video QA with retrieval | OCR/audio/object auxiliary text + video retrieval | Use external evidence carefully; don't mistake OCR/protocol for video fact |
| [VideoChat-Online](#videochat-online-2025-pyramidal-streaming-memory) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Online_Video_Understanding_OVBench_and_VideoChat-Online_CVPR_2025_paper.html)) | 2025, CVPR | Online video QA | Pyramid memory; interleaved video/dialogue tuning | Later causal use; not a current latency gate |
| [LoRA](#lora-2022-low-rank-adaptation) ([paper](https://openreview.net/forum?id=nZeVKeeFYf9)) | 2022, ICLR | Parameter-efficient adaptation | Frozen weights + low-rank trainable matrices | Practical fine-tuning after pretrained VLM benchmark |
| [QLoRA](#qlora-2023-quantized-frozen-model-with-adapters) ([paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)) | 2023, NeurIPS | Low-memory language-model fine-tuning | NF4 quantization, double quantization, paged optimizers + LoRA | May reduce VRAM, with multimodal compatibility caveats |
| [Video-R1](#video-r1-2025-rewarded-video-reasoning) ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8eb3976840e08b80dda9667562574246-Abstract-Conference.html)) | 2025, NeurIPS | Video reasoning QA | SFT warm start + temporal GRPO | Why reasoning rewards can help yet also learn shortcuts |
| [EgoSchema](#egoschema-2023-long-horizon-egocentric-qa) ([paper](https://papers.neurips.cc/paper_files/paper/2023/hash/90ce332aff156b910b002ce4e6880dec-Abstract-Datasets_and_Benchmarks.html)) | 2023, NeurIPS D&B | Multiple-choice QA over ~3-minute clips | Human curated questions with long temporal dependencies | Camera perspective and contextual memory, not full event logs |
| [TempCompass](#tempcompass-2024-controlled-temporal-perception) ([paper](https://aclanthology.org/2024.findings-acl.517/)) | 2024, ACL Findings | Speed/order/direction understanding | Videos with matched static content but changed motion | Test whether model uses *temporal evidence* |
| [LongVideoBench](#longvideobench-2024-referring-reasoning-across-time) ([paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/329ad516cf7a6ac306f29882e9c77558-Abstract-Datasets_and_Benchmarks_Track.html)) | 2024, NeurIPS D&B | Long video with interleaved text QA | Explicit reference to earlier video context | Long context retrieval vs accurate short action enumeration |
| [Video-MME](#video-mme-2025-broad-video-qa-and-input-policy) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html)) | 2025, CVPR | Broad video-language QA | 900 videos, 2,700 questions, varied length/modalities | Why frame budgets and subtitles confound model rankings |
| [MotionBench](#motionbench-2025-short-and-fine-motion) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Hong_MotionBench_Benchmarking_and_Improving_Fine-grained_Video_Motion_Understanding_for_Vision_CVPR_2025_paper.html)) | 2025, CVPR | Fine motion comprehension | Motion-focused QA; higher FPS and TE Fusion | Short manipulations missed by sparse sampling |
| [VidHalluc](#vidhalluc-2025-temporal-hallucination-and-counterfactual-pairs) ([paper](https://openaccess.thecvf.com/content/CVPR2025/html/Li_VidHalluc_Evaluating_Temporal_Hallucinations_in_Multimodal_Large_Language_Models_for_CVPR_2025_paper.html)) | 2025, CVPR | Hallucinated actions, order, transitions | 5,002 paired videos; DINO-HEAL spatial reweighting | Evaluation of invented execution events |

## 2. Individual paper summaries and evaluation

### LLaVA (2023): How to connect a vision encoder and an LLM

**Task and inputs.** LLaVA, originally an **image-language** system, answers natural-language questions about an image. It is included because it established a widely reused training recipe for the video models below, not because it can natively localize events in a lab recording.

**Architecture and training mechanism.** A pretrained vision transformer (often CLIP) maps the image to a sequence of visual features. A learned **projector** maps those features to the embedding dimension expected by a pretrained language model. In a first **alignment stage**, the model learns to connect visual concepts to language using image–caption pairs while freezing much of the backbone. In a subsequent **visual instruction-tuning stage**, image + question + target answer examples teach the model to respond to user instructions. The standard supervised objective is **next-token cross-entropy** over the desired answer, not a spatial/temporal detection loss:

`L_SFT = -sum_j log p_theta(answer_token_j | image_features, prompt, earlier_answer_tokens)`.

**Reported evidence.** The NeurIPS 2023 paper introduced multimodal instruction data generated with GPT-4 and evaluated conversational/image reasoning capabilities, including **92.53% on ScienceQA in the authors' fine-tuned configuration**. This is **not a video result** and does not show accurate timestamped actions. A VLM can learn to fluently answer with plausible image details while still grounding them imperfectly.

**SteMy evaluation.** Useful for understanding why lab-specific SFT can change **output vocabulary, format and recognition** with relatively little training. A FineBio VLM must learn a schema for *what actually occurred*, not merely polite laboratory reports; next-token training can reward frequent protocol patterns unless labels and negative/ambiguous video examples constrain it. [Paper](https://proceedings.neurips.cc/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html).

### Video-LLaVA (2024): Unified image and video alignment

**Research question.** How can a language model interpret both images and video without learning unrelated visual representations for the two modalities?

**Architecture.** The authors use a unified visual encoder/feature space for images and video before mapping those features through a projector into the LLM. Video is represented by a **sampled sequence of frame features**. Joint image/video training shares concepts such as "pipette", "hand" or "tube" across modalities. The key phrase *alignment before projection* means visual streams are better aligned in their visual representation **before** the language-model connector; it does not introduce a learned frame-to-protocol event graph.

**Training and evaluation.** The EMNLP 2024 paper uses shared visual training and compares video question-answering with Video-ChatGPT on **MSRVTT, MSVD, TGIF and ActivityNet**. It reports improvements of **5.8, 9.9, 18.6 and 10.1 points**, respectively, on the authors' evaluated QA metrics. These tasks emphasize answered questions about short clips, and the score changes cannot be interpreted as increased temporal action mAP.

**SteMy implication.** A strong visual–text alignment may improve tool recognition and broad action descriptions. But a small uniform set of frames can miss a subsecond pipette press even if the model knows the noun *pipette*. Use this as a historical model architecture example, not the leading current fine-tuning candidate. [Paper](https://aclanthology.org/2024.emnlp-main.342/); [implementation](https://github.com/PKU-YuanGroup/Video-LLaVA).

### LLaVA-Video (2025): Synthetic video instruction supervision

**Research question.** Can large-scale generated video descriptions and question-answer pairs improve general video-language instruction following without humans labeling millions of videos?

**Method.** The researchers assemble **LLaVA-Video-178K** from approximately **178,510 source videos**, yielding **~1.3 million** instruction records (about 178K captions, 961K open-ended questions, and 196K multiple-choice questions). They first generate detailed video descriptions using a strong teacher and then produce diverse questions/answers from the descriptions, manually filtering and refining samples. The student video VLM learns to generate these text targets from sampled video frames. The key assumption is that the generated training text accurately reflects the video; **teacher errors can be copied into the student**.

**Results and status.** The paper was published in **Transactions on Machine Learning Research (June 2025)**, following a 2024 preprint. The authors evaluate Video-MME, LongVideoBench and other QA benchmarks and report advantages from their video-centric instruction data. These scores do not show timestamped enumeration of every atomic operation or every physical step in an untrimmed lab recording.

**Relevance.** Synthetic instructions could supplement FineBio *only if they preserve actual observed events*. For our first VLM SFT, **ground-truth FineBio event intervals should be the authoritative target**; VLM-generated paraphrases or extra QA must be screened so they do not introduce expected-but-absent steps. This study is evidence for training-data diversity, not permission to treat generated narrations as physical ground truth. [TMLR paper](https://openreview.net/forum?id=EELFGut39K); [project/dataset](https://llava-vl.github.io/blog/2024-09-30-llava-video/).
