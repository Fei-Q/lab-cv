> **DOCUMENT STATUS: [SUPERSEDED] (2026-11-28) as an implementation-planning authority.** This literature review remains a usable historical research reference, **not an obsolete factual source**. Current approved architecture: **[[ACTIVE v2] CV-Guided VLM Execution Reconstruction](../archive/historical_decisions/2026-11-28_ACTIVE_V2_CV_GUIDED_VLM_EXECUTION_LOG_IMPLEMENTATION.md)**. Paper findings and source citations below are preserved.

---

# [SUPERSEDED] 03. Video-Language Models & Grounded Reasoning

**Literature review | November 15, 2026**  
**Purpose:** Explain how modern video-language models (VLMs) ingest RGB video, learn and generate descriptions, associate events with timestamps, retain long context, and fail when they substitute plausible narratives for visual evidence. Assess model selection, instruction/fine-tuning methods, and reliability for SteMy's **offline video → observed steps and hand-level actions → evidence-linked experimental record**.  
**Scope:** General video VLM architectures, temporal grounding, context/memory, parameter-efficient adaptation, video reasoning, and factuality benchmarks. Detailed temporal action detectors are in [Topic 02](./02_video_action_temporal_models.md); laboratory domain systems and FineBio/LSV are in [Topic 01](./01_laboratory_procedure_understanding.md). This is a **research reference**, not a replacement for the [active SteMy roadmap](../archive/historical_decisions/2026-11-15_ACTIVE_offline_vlm_protocol_roadmap.md).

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

### VideoLLaMA 3 (2025): Vision-centric training and token compression

**Problem.** Video VLMs must trade off preserving small visual features against processing many frames. A uniformly resized, fixed number of tokens per frame can obscure writing, small tools or brief contacts; keeping all high-resolution frame tokens makes a long video prohibitively expensive.

**Architecture.** VideoLLaMA 3 uses a **variable-resolution image encoder**, so larger images can produce more patches rather than being forced into one fixed coarse grid. For video, it removes or merges **similar visual tokens** across nearby frames to compress redundant content. Its training proceeds in four stages: (1) adapt the vision encoder for variable-resolution inputs; (2) align vision and language on broad image–text data; (3) multitask instruction tuning, including video samples; and (4) additional video-centric tuning. This differs from training a purpose-built I3D segmenter because the final output is generative language, not a fixed vocabulary of intervals.

**Evidence and limitations.** The 2025 technical report reports improved performance on several image and video QA/reasoning tests. The claimed advantage relies partly on training data and instruction tuning, so raw benchmark rankings do **not** isolate token compression as the cause. Similar-looking frame patches may encode an important tiny motion (e.g., a pipette plunger moving by a few millimeters), precisely the content a similarity-based compression rule risks discarding.

**SteMy implication.** Better spatial resolution is a plausible path for resolving small tools; token compression may preserve long context at the cost of short-event fidelity. Compare per-action recall as a function of sampling FPS and frame resolution *before* choosing a more complicated visual tower. [Technical report](https://arxiv.org/abs/2501.13106); [code](https://github.com/DAMO-NLP-SG/VideoLLaMA3).

### InternVideo2.5 (2025): Long and rich context representations

**Question.** Can one model maintain enough long-term video context **and** fine visual information for localization, segmentation-like understanding and detailed video QA?

**Mechanism.** InternVideo2.5 introduces **adaptive hierarchical token compression** rather than retaining every image patch at full resolution for the complete video. Coarse representations summarize broad intervals; more detailed features are retained or allocated to portions considered informative. The reported **long-and-rich-context** pipeline also incorporates **dense visual annotations** (such as tracking/segmentation) into multimodal post-training, including **direct preference optimization (DPO)** to prefer outputs better aligned with detailed observations. DPO compares preferred and rejected output pairs; it differs from ordinary SFT, which maximizes likelihood of a single reference response.

**Evidence.** The authors report strong performance on long- and short-video understanding benchmarks, with the tested compact representations enabling inputs **at least six times longer** than the original model configuration. This is an **author-reported technical preprint** as of this review, not a replicated SteMy performance claim. Longer encoded video and preference-tuned spatial reasoning do not automatically imply precise subsecond action timestamps, and the data/parameter changes complicate attributing gains to compression alone.

**SteMy implications.** A high-capacity comparison or teacher candidate when a 7B–8B open VLM cannot retain relevant visual context. But adding a separate large teacher is expensive and may not be necessary for 3–5-minute FineBio clips. First establish an input-sampling/recall curve for our actual operations. [Paper](https://arxiv.org/abs/2501.12386); [official implementation](https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo2.5).

### Qwen2.5-VL (2025): Dynamic FPS and absolute time

**Task and architecture.** Qwen2.5-VL is an open model family for image/video questions, visual grounding and structured outputs. It uses a **vision transformer (ViT)** that can process images at variable resolutions with windowed attention, reducing the cost of comparing every spatial patch to every other patch. A **vision–language connector** passes the video representation into a pretrained language model. The model is trained on diverse multimodal data, including video descriptions and temporal localization.

**How video time enters the model.** Instead of treating frames only as token positions 1, 2, 3..., Qwen2.5-VL supports **variable frame-rate input** and **absolute-time-aligned multimodal rotary positional embeddings (mRoPE)**. For video tokens the temporal positional component encodes capture time alongside spatial height/width position. This matters because sampling a 30-FPS video at 2 FPS or 5 FPS should not make the same 5-frame separation imply the same elapsed time. Dynamic FPS input does **not** guarantee that model-generated decimal timestamps equal ground truth; the model still has to learn which frames provide event evidence and how to translate them to answer tokens.

**Models and training.** The report covers multiple sizes (including **3B, 7B, 32B and 72B** released family variants). Visual pretraining, multimodal alignment/instruction tuning and general language optimization are much larger than any FineBio-specific training budget. We should adapt an existing checkpoint rather than pretrain its visual backbone.

**Reported evaluation.** The technical report shows competitive visual QA, object grounding, OCR and long-video temporal tasks and describes event localization at *second-level resolution* on its tested benchmarks. These results are not equivalent to recognizing every FineBio hand operation averaging ~0.9 seconds or correctly assigning manipulated/affected roles.

**Direct SteMy value.** **Qwen2.5-VL-7B-Instruct is the matched base for the publicly released LabOS-VLM-7B LoRA adapter**. Comparing those two on the same video windows and annotation parser isolates some effects of laboratory adaptation without confounding backbone family/model scale. Because LabOS training used FineBio and JoVE, **check overlap** before calling its FineBio validation independent generalization. A base-vs-adapter gain can reflect learned procedure priors as well as better visual observation; use video-only/protocol-conditioned tests. [Technical report](https://arxiv.org/abs/2502.13923); [7B model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct); [LabOS adapter](https://huggingface.co/cong-lab/labos-vlm-7b).

### Qwen3-VL (2025): Interleaved time and multiscale visual features

**Question.** Can a newer VLM reason over much longer multimodal sequences while retaining more image detail and more explicit video timing?

**Architecture.** Qwen3-VL introduces **interleaved multimodal rotary position embeddings**, so text, images and video receive coordinated position encodings rather than treating video timestamps as an unrelated side-channel. It uses **DeepStack**, which combines *intermediate* vision-transformer features with the language model rather than passing only the final vision-layer output. Early and intermediate vision features may preserve local spatial information lost in later semantic pooling. It also aligns video frames to **text-readable timestamps**, which can help the model associate descriptions with approximate video time. These are **architectural improvements claimed and tested by the authors**, not proof of accurate action intervals in FineBio.

**Release and evidence.** The official technical report (arXiv **2511.21631**, posted November 2025) documents long-context and multimodal benchmarks across dense/MoE variants, including **8B**. The official `Qwen/Qwen3-VL-8B-Instruct` model card lists **Apache-2.0**, relevant to potential SteMy reuse. Its benchmark tables mix perception, language, reasoning and long-context tests, often on different sampling/token budgets; we should avoid assuming that a model topping a broad QA benchmark also has the best small-object temporal grounding.

**SteMy implication.** **Qwen3-VL-8B-Instruct** is a reasonable newer *general-purpose* comparator against base Qwen2.5-VL-7B and its laboratory LoRA. Unlike the matched base/adapter comparison, a Qwen3-vs-Qwen2.5 difference mixes model architecture, pretraining data, tokenization and training recipes. Test the same 30 FineBio validation recordings with **documented frames, timestamp mapping, prompt and evaluation** before attributing gains to time encoding. [Official report](https://arxiv.org/abs/2511.21631); [8B card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

### TimeChat (2024): Timestamp-aware long-video tokens

**Problem.** Early video VLMs commonly compressed all sampled frames to a **fixed number of tokens**, irrespective of recording duration. A 15-second clip and a 15-minute video therefore might compete for a similar visual memory budget, and textual timestamps were not consistently connected to the visual features.

**Architecture.** TimeChat encodes each selected frame together with **its timestamp** and uses a **sliding video Q-Former** (a learned query-based token resampler) on successive groups of frames. Each sliding group produces a compact set of video tokens; the number of such groups can grow with video duration. This is a way to retain some order/time locality without feeding all frame patches into the LLM. The language model is then instruction-tuned to answer questions about video moments and produce time-associated captions.

**Training and evaluation.** The authors construct approximately **125,000 examples over six time-sensitive instruction types** and test dense video captioning, temporal grounding and highlight detection. Relative to the paper's compared video-LLM baselines, they report **+9.2 F1 on YouCook2**, **+5.8 HIT@1 on QVHighlights**, and **+27.5 Recall@1 at IoU 0.5 on Charades-STA**. These are **different tasks/metrics**: dense-caption F1, highlight ranking, and text-query moment retrieval, not a shared accuracy score for complete experiment reconstruction.

**SteMy lesson.** Associating video features with timestamps during encoding is useful, but sampled frames may still omit short manipulations. TimeChat supports treating **temporal grounding as a specifically trained task**, not assuming a model trained only on generic QA can infer precise event intervals from language fluency. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Ren_TimeChat_A_Time-sensitive_Multimodal_Large_Language_Model_for_Long_Video_CVPR_2024_paper.html); [code](https://github.com/RenShuhuai-Andy/TimeChat).

### VTimeLLM (2024): Learning start and end times

**Problem.** A model may correctly answer "someone closes a cap" but assign the action to the wrong seconds. The output **content** and its **interval** must therefore be learned jointly rather than merely adding "include timestamps" to a general caption prompt.

**Three training stages.** VTimeLLM uses (1) image–text data to align features with LLM language, (2) **videos containing multiple annotated events** to teach when one event begins and ends relative to others, and (3) video instruction examples that ask about specific moments. The video encoder and projector turn sampled frames into tokens; the trained language model emits answers with time boundaries. The key intervention is **boundary-aware supervision**, not a new object-tracking head. If a training answer contains a correct event description and an incorrect time span, ordinary text likelihood alone can still reward the description; accurate temporal targets and explicit temporal evaluation are necessary.

**Evidence.** CVPR 2024 evaluates temporal sentence grounding, dense video captioning and video dialogue and reports gains over the authors' video-LLM baselines. Temporal grounding matches predicted start/end to reference moments via tIoU; QA/dialogue evaluation measures different competencies. The model is not trained to guarantee that an expected-but-absent protocol instruction receives **no interval**, a gap for SteMy.

**SteMy lesson.** FineBio already provides two timing levels (steps and subsecond atomic operations). Turn these into **model targets with absolute recording seconds**, and compare a text-only operation-label prompt against an operation-plus-interval prompt. An increase in prose quality with no improvement in temporal matching is not a successful action-localization result. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_VTimeLLM_Empower_LLM_to_Grasp_Video_Moments_CVPR_2024_paper.html); [implementation](https://github.com/huangb23/VTimeLLM).

### Momentor (2024): Segment-level instruction supervision

**Research question.** Can a video LLM learn to refer to **specific segments** at scale when manually timestamping millions of training clips is too expensive?

**Method.** Momentor builds **Moment-10M**, an automatically generated collection of segment-level video instructions. The training data associates a sampled video and one or more relevant time spans with questions, descriptions or localization answers, teaching the LLM to use temporal concepts rather than only video-level semantics. Its approach is more data-centric than hand-designing a temporal detector. It still requires model representations of sampled video frames and language outputs conditioned on instructions.

**Evaluation and caveats.** ICML 2024 reports strong zero-shot fine-grained temporal comprehension and localization relative to selected video-LLM baselines. The training labels are **automatically constructed**, so they can be plentiful but contain teacher-generated timing/description errors. A reported advantage on segment-level question answering does not prove exhaustive recognition of every simultaneous operation; the benchmark asks about particular moments rather than every observed hand-object event.

**SteMy lesson.** Large-scale **timestamp-specific instruction data** may be more relevant than generic video captions for action interval accuracy. But with FineBio we already have human-annotated intervals for the primary task, so we should use those labels rather than replace them with auto-generated guesses. Future synthetic examples may improve generalization only after independent verification. [ICML paper](https://proceedings.mlr.press/v235/qian24a.html).

### Grounded-VideoLLM (2025): Visual motion and discrete time tokens

**Question.** Why do ordinary video LLMs perform acceptably on global descriptions yet fail to identify exact moments?

**Architecture.** Grounded-VideoLLM separates **intra-frame appearance** (objects and scene details within a frame) from **inter-frame temporal relations** (how the scene changes). A **two-stream visual encoder** extracts these complementary signals, avoiding a pure mean-pooling representation that may erase motion. The output text includes **discrete temporal tokens**, representing position/interval information in a structured vocabulary. A staged training curriculum proceeds from easier video captioning to increasingly fine-grained grounding and grounded video QA, so the model gradually learns what time tokens mean.

**Evidence.** Published in **Findings of EMNLP 2025**, it evaluates **temporal sentence grounding**, **dense video captioning** and **grounded VideoQA**, reporting improvements over compared video models. Gains mix architecture and training-data/curriculum changes, so the paper does not isolate whether its two-stream backbone alone explains every improvement.

**SteMy lesson.** There are two separate potential bottlenecks: the visual tokens may lack motion, or the LLM may lack an accurate representation of event time. Diagnose by testing **whether the model names the correct verb but places it at the wrong time**, versus missing the action entirely. If grounding is the dominant failure, temporal-target SFT and discrete timestamp formatting are defensible first interventions before adding an independent action detector. [Peer-reviewed paper](https://aclanthology.org/2025.findings-emnlp.50/).

### Time-R1 (2025): Rewarding correct temporal grounding

**Problem.** A VLM trained through supervised fine-tuning on video–answer pairs can learn the format of timestamped responses yet generalize poorly to new event expressions or recordings. The authors study whether **reinforcement-learning post-training** improves temporal grounding.

**Method.** Time-R1 starts with a video-language model already capable of responding to interval questions and applies **reasoning-guided RL with verifiable reward** for temporal grounding. For a text query and known reference span, an objective can reward matching predictions with the correct interval and penalize incorrect ones. The work also introduces **TimeRFT**, a task-specific training set/curriculum that progresses to harder samples, and **TVGBench**, a balanced evaluation subset assembled from existing grounding benchmarks. This differs from unverified human preference scores: the target interval provides a checkable supervisory signal.

**Evidence and limits.** NeurIPS 2025 reports improved temporal video grounding across multiple benchmark settings using less training data than some prior video-language approaches. The training still requires trustworthy reference intervals, its reward reflects the *chosen metric*, and it may optimize localization on **given text queries** rather than discovering all events. Rewarding an interval's overlap does not necessarily verify a manipulated object's identity or whether a protocol-required operation was visually completed.

**SteMy implication.** A follow-up option if FineBio **LoRA/SFT** produces good event labels but weak temporal spans. An RL stage adds GPU/time and reward-design complexity; it should only be introduced after straightforward event-interval supervision is evaluated, with the same held-out clips. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7801b29c93b599b8d0c44138596bdeed-Abstract-Conference.html); [project](https://xuboshen.github.io/Time-R1/).

### MovieChat (2024): Sparse visual memory

**Problem.** Video duration may exceed an LLM's input-token budget even if the physical video file is easy to store. A fixed number of uniformly sampled frames can lose earlier events, while retaining dense visual tokens for every frame makes attention and KV memory costly.

**Architecture.** MovieChat introduces a **short-term memory** that holds detailed representations of recent frames and **long-term sparse memory** that retains selected/merged historical visual tokens. Redundant nearby features are compressed so the assistant can answer questions after processing longer recordings without allocating a full-resolution token array for every observed frame. The method is inspired by human memory organization, but the actual contribution is an engineered token-storage policy, not a validated model of human cognition.

**Evidence.** CVPR 2024 introduces **MovieChat-1K** (around 1,000 long videos with roughly **14,000 human-annotated questions**) and reports improved long-video QA and lower per-frame memory growth compared with selected video-language models. Its paper illustrates processing up to thousands of frames under a 24-GB GPU comparison; those measurements depend on image resolution, architecture and what exactly was included in VRAM. They cannot be reinterpreted as guaranteed real-time inference or preservation of subsecond motion.

**SteMy implication.** Relevant when reconstructing a full experiment with steps separated by minutes. The key risk is **irrecoverable event omission from compression**: two near-identical frames may differ only in whether a tiny pipette tip touched a surface. The offline pipeline can instead keep the original recorded video and revisit selected timestamps when an event is uncertain, rather than relying solely on lossy hidden memory. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Song_MovieChat_From_Dense_Token_to_Sparse_Memory_for_Long_Video_CVPR_2024_paper.html).

### Video-XL (2025): Visual summarization KV tokens

**Question.** Can a video LLM process **hour-scale footage** without maintaining every visual feature token through the entire language-transformer context?

**Architecture.** Video-XL uses a **Visual Summarization Token (VST)** for an interval of frames. The LLM's attention **key/value (KV)** representations associated with visual content are condensed into the token's summary state, which is carried into later contexts. This reduces the token/memory load while maintaining cross-interval semantic information. It differs from an ordinary frame average because the summarization is integrated with the language model's learned attention representation. A summarized token is still **lossy**: it cannot guarantee that every microscopic motion survives.

**Evidence.** CVPR 2025 evaluates hour-scale video QA and long-video benchmarks and reports improvements in accessible context and competitive QA against contemporaneous approaches under tested hardware conditions. The paper documents model-specific memory and processing tradeoffs; these are not directly applicable to Qwen2.5-VL without adapting code and testing tokenization. Results on question answering are not precision/recall for every short operation.

**SteMy assessment.** Prefer a **controlled offline chunking** baseline first: retain complete source video, ask for event candidates within timestamped windows, merge and recheck them. If this fails because step interpretation genuinely requires long-range context, compare a summary-memory approach like Video-XL. An extra compression layer is not automatically beneficial when the target is a small, potentially one-frame critical action. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Shu_Video-XL_Extra-Long_Vision_Language_Model_for_Hour-Scale_Video_Understanding_CVPR_2025_paper.html); [code](https://github.com/VectorSpaceLab/Video-XL).

### Video-RAG (2025): Visual-aligned external information

**Motivation.** A video may contain relevant words, instrument labels, spoken instructions and object identities that sampled visual patches alone cannot capture reliably. Video-RAG asks if **training-free retrieval augmentation** can provide those signals to an existing VLM.

**Method.** The system runs external extractors such as **audio transcription, optical character recognition (OCR) and object detection**, associates their text with time-aligned video segments, and retrieves the most relevant textual observations for a user question. It then prompts a video LLM with both selected frames and retrieved auxiliary information. Unlike fully retraining a large long-context backbone, this can be a **plug-in inference pipeline**; the additional tools still incur preprocessing work and may be erroneous.

**Evaluation.** The paper appears in **NeurIPS 2025** and reports improvements on video QA benchmarks including **Video-MME, MLVU and LongVideoBench**. The authors report a 72B-model configuration exceeding some proprietary baselines under their conditions. That comparison mixes model size, modality inputs and tool-generated text; it is not evidence that retrieval alone improves every FineBio action interval or reduces hallucination.

**SteMy implication.** A useful future component for **instrument model numbers, barcode labels, spoken commands and logged metadata**, which may be present outside pixels processed by the VLM. But provenance is essential: an OCR-read reagent label, a written protocol's expected reagent, and an actual experimentally verified reagent transfer are **different evidence types**. The user should see how any logged fact was obtained, rather than a retrieval system silently elevating expected facts to observations. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f593c9c251d4d7cf14d4ab9861dfb7eb-Abstract-Conference.html).

### VideoChat-Online (2025): Pyramidal streaming memory

**Task.** VideoChat-Online studies **online video QA** where questions arrive at different points during an ongoing stream and may refer to earlier, current or anticipated future events. It introduces **OVBench** to explicitly test these situations, unlike benchmarks that show the completed recording before asking any question.

**Architecture.** A **Pyramid Memory Bank (PMB)** stores video tokens at several levels of detail. Dense short-term temporal memory retains recent motion; a main level preserves representative historical content; another level retains selected higher-resolution spatial details. When a level fills, a similar/redundant older frame can be evicted or compressed into a lower-memory level. The architecture coordinates memory updates with the LLM's **KV cache**, preventing full reconstruction of the entire historical context for every user prompt. An offline-to-online training procedure interleaves frames with dialogue/response supervision to teach answers at actual query times.

**Evidence.** CVPR 2025 reports **54.9% overall on OVBench** for the authors' model in the cited ablation setup versus **30.9% MovieChat** and **31.2% Flash-VStream** under the supplementary comparison, with **8.71 GB** reported VRAM versus **16–17 GB** for those baselines. These values describe the paper's **OVBench multiple-choice/QA evaluation and tested configurations**, not SteMy event detection accuracy or a cross-hardware guarantee. The data is intentionally queried at live points, which imposes a causal information limit absent from offline reconstruction.

**SteMy implication.** A well-supported architectural reference for a **future streaming assistant**. It is not necessary to impose this design on the current offline VLM. Later, we can compare an offline teacher against a causal prefix-only model to identify which earlier actions rely on later evidence, then decide whether memory distillation is warranted. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Online_Video_Understanding_OVBench_and_VideoChat-Online_CVPR_2025_paper.html).

### LoRA (2022): Low-rank adaptation

**Research problem.** Updating every parameter of a pretrained 7B+ VLM is expensive in memory, optimizer state and storage. Often a domain-specific task needs relatively limited changes to language-layer behavior, not a complete new multimodal model.

**Mechanism.** For a pretrained weight matrix `W ∈ R^(d_out × d_in)`, **LoRA** freezes `W` and learns two thin matrices `A ∈ R^(r × d_in)` and `B ∈ R^(d_out × r)`, producing

`W_adapted x = W x + (alpha/r) B A x`,

where rank `r` is much smaller than either full dimension. The update trains `r(d_in + d_out)` parameters instead of `d_out d_in`. If applied to language attention projections, this can change the model's responses to laboratory video tokens without retraining all visual layers. LoRA reduces **trainable parameter/optimizer memory**, but **does not eliminate the memory for the frozen base weights, visual activations, video frames or long-sequence attention**.

**Evidence.** ICLR 2022 evaluated LoRA on text models such as RoBERTa, GPT-2 and GPT-3, showing comparable task accuracy with far fewer trained weights than full fine-tuning in the tested setups. These results were **not obtained on FineBio video**. Whether low-rank adapters suffice for precise small-object recognition depends on whether the frozen visual representation already contains the decisive evidence.

**SteMy implication.** Use LoRA as the **first practical SFT adaptation mechanism** after a pretrained VLM benchmark. Save adapter/base version, which modules are adapted, `r`, `alpha`, dropout, and frozen vision status. If FineBio SFT produces correct output syntax but poor small-operation recall, simply increasing language-adapter rank may not recover missing visual information. [ICLR paper](https://openreview.net/forum?id=nZeVKeeFYf9); [LoRA code](https://github.com/microsoft/LoRA).

### QLoRA (2023): Quantized frozen model with adapters

**Problem.** Even if the only trainable parameters are LoRA adapters, storing a 7B+ pretrained language model at 16-bit precision occupies substantial GPU memory, before video encoder features and optimizer activations.

**Method.** **QLoRA** stores the frozen language-model weights in **4-bit NormalFloat (NF4)**, quantizes associated scaling constants (**double quantization**) and uses memory-management strategies (**paged optimizers**) for gradient/update spikes. During forward/backward passes, low-rank adapter matrices are still trained while the frozen quantized base contributes activations and gradients. The aim is to lower the base-weight memory footprint without directly updating the 4-bit weights.

**Reported evidence.** NeurIPS 2023 shows that a **65B text LLM** could be fine-tuned on a **single 48-GB GPU** using the authors' setup, with competitive text instruction benchmark results. This does **not** imply a 65B video VLM with full high-resolution video context fits the same GPU: visual tower weights, video patches, KV activations and sequence length have additional costs. Quantization can also interact with specific multimodal model kernels and gradient checkpointing.

**SteMy implication.** Consider QLoRA if normal 7B/8B LoRA does not fit the available Colab hardware. Verify Qwen-specific processor/model, bitsandbytes/CUDA support and whether the vision tower remains at its required precision. Measure **full GPU peak memory for the actual FineBio video windows**, not a text-only parameter calculation. Report whether any quantization causes an empirical drop in event recognition/temporal localization. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html).

### Video-R1 (2025): Rewarded video reasoning

**Research question.** When RL post-training rewards a final answer, will a video model genuinely use **temporal visual evidence**, or will it learn to answer from text/one frame shortcuts?

**Method.** Video-R1 combines a **supervised reasoning warm start** (`Video-R1-CoT-165k`) with subsequent RL data (`Video-R1-260k`) containing image and video examples. The authors introduce **Temporal Group Relative Policy Optimization (T-GRPO)**: sample several candidate responses, compare rewards within the group, and incorporate temporal cues into reward/optimization so correct video-time reasoning is favored rather than generic answer plausibility. The method modifies the model's text generation policy; it is not a dedicated interval detection head.

**Evidence.** The **NeurIPS 2025 conference version** reports **37.1% accuracy on VSI-Bench** for Video-R1-7B. Earlier arXiv versions report **35.8%**; we use the conference version when citing the accepted result. Other evaluations include MVBench and TempCompass. These are **video reasoning and spatial/video QA scores**, not FineBio event mAP or measured reductions in unsupported laboratory records.

**SteMy implication.** A plausible *later* improvement if LoRA/SFT produces correct visual labels yet weak temporal reasoning. But reward design can itself reward protocol-conforming answers rather than visually correct actions. Prefer verifiable rewards defined against **observed step/operation intervals and entities**; avoid rewarding polished generated lab notes as if fluent wording established real execution. Unless SFT saturates and a reliable reward exists, RL is extra compute with unproven project yield. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8eb3976840e08b80dda9667562574246-Abstract-Conference.html); [code](https://github.com/tulerfeng/Video-R1).

### EgoSchema (2023): Long-horizon egocentric QA

**Question.** Can a model connect distant events in an egocentric recording rather than answer from a few salient frames?

**Dataset and evaluation.** EgoSchema derives **more than 5,000 human-curated five-choice questions** from Ego4D, totaling over **250 hours** of roughly **three-minute** clips. The authors introduce **temporal certificate length**: the shortest approximate span of video needed to determine the answer. A long physical clip is not necessarily a difficult temporal task if a single frame already answers the question; a high certificate length means dispersed evidence is necessary. The paper compares human and video-language answers using multiple-choice **accuracy**, where chance is **20%** for five options.

**Findings.** In the **NeurIPS 2023 evaluated systems**, even billion-parameter models achieved **under 33% QA accuracy**, while human performance was about **76%**. This does not describe 2026 models' current performance and should not be reused as proof that today's leading VLMs remain below 33%. It does demonstrate a crucial benchmark-design principle: **question dependency** matters more than the recorded video's length alone.

**SteMy implication.** FineBio step sequences may require context across several minutes (which tube was previously placed into a rack), while a short press requires high local temporal resolution. We should test both questions: (a) can the model locate the local action? and (b) can it connect that action to a preceding step? EgoSchema is a useful *diagnostic analogy*, not dense laboratory event ground truth. [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2023/hash/90ce332aff156b910b002ce4e6880dec-Abstract-Datasets_and_Benchmarks.html).

### TempCompass (2024): Controlled temporal perception

**Problem.** Many video QA examples can be solved using a **single informative frame** or background knowledge, so a model can appear good at video understanding without learning time-dependent changes.

**Benchmark construction.** TempCompass creates **conflicting videos** that share comparable static visual content but differ in **motion direction, speed, temporal order or other temporal properties**. It asks about the change using multiple answer formats, including yes/no, multiple-choice and open-ended captioning. By holding objects and scene appearance approximately fixed, the evaluation isolates whether the model actually responds to the changed **temporal evidence** rather than its static appearance.

**Evidence.** ACL Findings 2024 evaluates **nine video LLMs and three image LLMs** in the published abstract and reports substantial weaknesses across temporal aspects. Different response formats yield different apparent difficulty, and the benchmark's LLM-based evaluation of open responses is not equivalent to expert-annotated action intervals. The paired-video design supports more specific conclusions than a simple average across unpaired clips.

**SteMy implication.** Test near-identical FineBio clips where the crucial difference is **take vs place, insert vs withdraw, or left vs right hand**. If a candidate VLM outputs the same operation regardless of the reversed temporal sequence, its action understanding is probably being driven by object appearance or protocol expectations. Use human/event label verification rather than self-grading. [ACL paper](https://aclanthology.org/2024.findings-acl.517/).

### LongVideoBench (2024): Referring reasoning across time

**Research question.** Does a long video-language model retain enough specific earlier detail to answer a later question that refers back to a particular person, object or event?

**Dataset and method.** NeurIPS 2024 introduces **3,763 videos** with **6,678 human-labeled multiple-choice questions** across **17 categories**, including subtitles and varied clips up to around **one hour**. The core task, **referring reasoning**, explicitly points the model to one earlier context and asks about details that must be connected to another moment. This differs from generic video summarization: an answer may require a specific visual attribute that appeared only briefly long before the question.

**Evidence.** Published evaluations find that even advanced 2024 multimodal models struggle on some long-range referred reasoning, and accuracy can improve when models process more frames. The extent of improvement depends on model context limit, sampling rate and modality availability. **Increasing number of frames** in a benchmark evaluation is not the same as improving the model's underlying temporal reasoning independently of extra evidence.

**SteMy implication.** Relevant when a tube's later action depends on its earlier identity or placement. A hierarchical **event ledger with timestamped references** may help retrieve such context without keeping every visual token in the prompt, but whether it improves correctness should be tested. LongVideoBench is an external general QA diagnostic, not an evaluation of whether an automatically written lab record includes all events. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/329ad516cf7a6ac306f29882e9c77558-Abstract-Datasets_and_Benchmarks_Track.html).

### Video-MME (2025): Broad video QA and input policy

**Purpose.** Provide a broad video-language QA benchmark across content types and durations, with explicit audio/subtitle conditions and human-authored answers.

**Dataset.** Video-MME contains **900 videos** spanning about **254 total hours** and **2,700 multiple-choice questions** across six broad video domains. Videos range from **11 seconds to approximately an hour**. Evaluation can use frames alone, frames+subtitles or frames+audio. The dataset thus tests multimodal comprehension and long context more broadly than a short action recognition corpus.

**Important experimental detail.** The published CVPR supplementary evaluation does **not force identical frame input budgets for every tested model**. For instance, in the documented settings GPT-4o receives **384 frames**, Video-LLaVA **8**, and LLaVA-NeXT-Video **32**, while Gemini uses a duration-dependent sampling policy. The authors compare **real model inference setups** rather than isolating architecture at a shared frame budget. Published broad accuracy therefore reflects both model capabilities **and accessible visual input**. The paper also finds that subtitles and audio improve some question categories.

**Result interpretation.** The CVPR paper reports Gemini 1.5 Pro at around **75% overall** in its published settings, versus **71.9% GPT-4o**. These scores date to the specified benchmark/model versions and **must not be presented as 2026 model rankings**. They are multiple-choice answer accuracies, not precise temporal grounding, event-level recall or faithful protocol logging.

**SteMy implication.** When comparing Qwen2.5-VL, LabOS adapter and Qwen3-VL, use **matched frame budgets and exact video sampling timestamps** to assess model changes. Also report a practical default-policy comparison separately: a new model may need more frames to capture brief actions even if it achieves the same general QA score at fewer tokens. Protocol narration or an audio channel may offer context but can also mask poor visual perception. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Fu_Video-MME_The_First-Ever_Comprehensive_Evaluation_Benchmark_of_Multi-modal_LLMs_in_CVPR_2025_paper.html); [official benchmark](https://video-mme.github.io/home_page.html).

### MotionBench (2025): Short and fine motion

**Motivation.** Generic video QA often tests who/what appears or the gist of a scene rather than **which precise movement** occurred. For SteMy, the difference between pushing versus releasing a pipette plunger may last well under a second.

**Benchmark and method.** MotionBench constructs questions in **six fine-motion categories**, drawing from real and controlled/synthetic video sources. Its evaluation emphasizes transitions and motion relationships that cannot be resolved from a single static view. The paper experiments with more video frames per clip and **Through-Encoder (TE) Fusion**, which preserves/combines information across encoding stages to retain motion detail under a limited LLM token budget. Higher sampling rates can help, but may also increase redundant visual tokens and compute.

**Evidence.** CVPR 2025 reports poor fine-grained motion comprehension for many contemporary VLMs, and improvement from increased frame input and TE Fusion. This is evidence about **motion-oriented questions**, not exact FineBio hand-role labeling or temporal mAP. Results depend on synthetic/real video composition and how sampling is standardized.

**SteMy implication.** One of the strongest reasons to analyze **recall by event duration** and sample short clips more densely. If a 0.25-second action is fully visible only during that interval and frames are sampled exactly once per second at an independent, random phase, the chance of capturing at least one frame is approximately `min(1, 0.25×1)=25%`. This is a simple geometric illustration under explicit assumptions, **not an empirical FineBio statistic**. Video preprocessing choices can make an otherwise powerful VLM blind to a microaction. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Hong_MotionBench_Benchmarking_and_Improving_Fine-grained_Video_Motion_Understanding_for_Vision_CVPR_2025_paper.pdf); [dataset](https://motion-bench.github.io/).

### VidHalluc (2025): Temporal hallucination and counterfactual pairs

**Research question.** Does a video VLM actually distinguish **which action occurred**, **in what order**, and **when scenes changed**, or does it infer a plausible story from familiar objects and typical activity sequences?

**Benchmark.** VidHalluc uses **5,002 videos** designed or paired to expose visually different but semantically similar inputs, evaluated along **action**, **temporal sequence**, and **scene transition** hallucination dimensions. For example, an instruction may describe a motion that never occurs or claim two actions happened in an order contradicted by video. Unlike generic QA, these checks deliberately seek **unsupported event assertions**.

**Mitigation.** The authors introduce **DINO-HEAL**, a **training-free** method using DINOv2 spatial saliency information to reweight visual features and help the model attend to more diagnostic regions. They report an **average 3.02% improvement** across their hallucination tasks in the tested setup. This is a change in VidHalluc performance, **not** a 3.02-point validated reduction of false laboratory procedure entries, and the saliency model itself may overlook relevant tiny objects.

**SteMy implication.** Design **negative controls**: same tool but opposite operation; expected step deliberately absent from footage; overlapping hands; events before/after a scene cut; altered reference protocol. Measure unsupported-event rate and temporal-order correctness against **what the frames actually show**. A system that always emits plausible FineBio steps may be less trustworthy for scientific documentation than one that abstains when evidence is absent. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/html/Li_VidHalluc_Evaluating_Temporal_Hallucinations_in_Multimodal_Large_Language_Models_for_CVPR_2025_paper.html); [benchmark](https://people-robots.github.io/vidhalluc).

## 3. Overall comparison and evaluation

### 3.1 What the architectures can establish, and the key tradeoffs

The studies reveal several **separate technical problems**. An apparent state-of-the-art result on one does not answer the others.

| Capability | Representative methods | What changes technically | Supported benefit | Limitation relative to SteMy |
| --- | --- | --- | --- | --- |
| **General visual-language alignment** | LLaVA, Video-LLaVA, LLaVA-Video | Learn projector and multimodal instruction responses; generate broad video QA data | Better recognition and flexible language output on their QA tasks | Does not guarantee brief hand-action recall or precise intervals |
| **High-resolution / long-context token handling** | VideoLLaMA3, InternVideo2.5, Qwen2.5-VL, Qwen3-VL | Variable-resolution vision features, spatial token merging, temporal position encodings, richer visual layers | Can expose more detail or longer context within token limits | Actual short-event evidence may still be removed by sampling or compression |
| **Temporal event grounding** | TimeChat, VTimeLLM, Momentor, Grounded-VideoLLM, Time-R1 | Video timestamps, boundary-aware targets, discrete time tokens or verifiable time rewards | Improved queried moment localization or dense captioning on tested benchmarks | Queried-event recall is not exhaustive event inventory; named event might not occur |
| **Long-video memory and retrieval** | MovieChat, Video-XL, Video-RAG, VideoChat-Online | Compressed visual history, summarization KV, auxiliary OCR/audio retrieval, streaming memory | Longer videos and improved long-horizon video QA at manageable context | Summaries can erase rare, visually small, important manipulations |
| **Domain and output adaptation** | LoRA, QLoRA, Video-R1 | Update small adapter weights; optionally quantize base; optionally reward verifiable answers | Lower cost than full VLM training; improved certain reasoning/QA tasks | Cannot conjure video evidence absent from the frozen visual tower; reward can favor shortcuts |
| **Factuality diagnostics** | TempCompass, MotionBench, VidHalluc | Counterfactual frame-order/motion/action videos and ground-truth questions | Exposes temporal and visual hallucinations hidden by generic QA | Evaluation questions do not automatically provide dense lab event labels |
| **Long-context/general QA benchmarking** | EgoSchema, LongVideoBench, Video-MME | Human questions with long evidence dependencies and multiple modalities | Measures retrieval, general reasoning and effect of available frames/audio | Good multiple-choice score is not validated step logging or atomic mAP |

**(1) Video tokens, frames and the information bottleneck**

Let `f` be sampled frames per second, `D` the video duration in seconds, and `v` the average number of retained visual tokens per sampled frame. Ignoring special tokens, visual input length grows approximately as

`N_visual ≈ D × f × v`.

For an *illustrative* 60-second clip at 2 sampled FPS and 128 tokens/frame, this is **15,360 visual tokens** before the user prompt, protocol context and generated output. In a full 5-minute recording it would be **76,800 tokens** with the same policy. Real models use variable token counts and compression, so these figures illustrate scale, not a Qwen implementation contract.

The model therefore has three linked options: reduce frame sampling, reduce spatial token density, or divide/summarize the video. Each can lose different evidence:

- **Lower FPS:** misses short contacts, pipette presses or cap-release gestures.
- **Lower spatial resolution:** loses distinguishing marks on small, similar instruments and transparent tubes.
- **Aggressive memory summarization:** loses an earlier operation that becomes relevant only later in the procedure.

A larger language context window does **not** automatically solve all three. Even a 256K-token model can only reason about information included in the encoded tokens.

**(2) Language/temporal reasoning versus observed action grounding**

A generative model learns `p(text_output | video_tokens, text_prompt)`. If the training distribution almost always follows a prescribed protocol, it may produce a plausible expected step from the text prompt and history even when **the recorded motion is absent**. This is not necessarily a language-model defect separate from training: common step transitions can be statistically predictive, especially when relevant frames are undersampled.

ProBio and lab-specific studies in Topic 01 demonstrate that protocol context **can improve** activity recognition; VidHalluc and TempCompass show why temporal evidence must be independently checked. The right study is not to ban protocols permanently but to compare **video-only** versus **video + correct protocol** and a **changed-protocol control**, evaluated on what genuinely occurred.

**(3) Timestamp formatting versus correct temporal localization**

Qwen2.5-VL's time-aligned mRoPE and Qwen3-VL's textual timestamps help represent when visual features occurred. TimeChat, VTimeLLM, Grounded-VideoLLM and Time-R1 go further by **training against temporal event supervision**. The output string `start_s=12.4` is a *model claim*, not a measurement. For an action interval to be correct, it must align with annotated physical evidence.

Video VLMs may:
- **Recognize the verb correctly but choose an incorrect interval** (grounding error).
- **Place an interval on the right frames but assign the wrong verb/object** (semantic/role error).
- **Emit a step with no corresponding visible execution** (unsupported event claim).
- **Omit real short operations entirely** (coverage/recall error).
- **Correctly indicate that volume or reagent identity is not visually verifiable** (appropriate uncertainty).

These require different interventions. A better temporal loss may help the first, finer spatial input the second, grounding/negative examples the third, denser frame sampling the fourth, and explicitly separated observed/inferred states the fifth. Do not train a new full architecture before diagnosing which dominates.

**(4) Why VLM grounding and specialist action detection are not interchangeable**

Temporal action detectors from Topic 02 (ActionFormer, TriDet) typically output a scored **set of `[start,end,closed-set-class]` intervals** over video features and are evaluated by **temporal mAP**. TimeChat, VTimeLLM, Grounded-VideoLLM and Time-R1 often perform **language-conditioned moment retrieval**, which asks for the interval corresponding to a **provided query**, and report **Recall@1** at a tIoU threshold. A user asking "when was the pipette inserted?" already supplies the concept. A full experiment log must **discover all actions**, including ones not expected by the protocol and simultaneous operations by different hands.

If we convert a VLM into a FineBio interval predictor, it must be prompted or fine-tuned to **enumerate** step and operation events and provide `hand`, `verb`, `manipulated` and `affected` where observable. Evaluation needs a one-to-one matching policy that does not merge valid simultaneous operations or reward duplicate descriptions.

**(5) Is fine-tuning the 7B/8B model likely to suffice?**

LoRA/QLoRA make it feasible to test without redoing foundation-model pretraining. But **two different failures** must not be conflated:

- If the vision tower represents the relevant motion, language-layer LoRA may learn FineBio vocabulary, output structure, protocol hierarchy and more accurate association between event evidence and text.
- If selected frames omit the motion entirely or frozen visual features fail to distinguish small object contacts, language-layer LoRA cannot recover the missing observation; the model may learn stronger protocol priors and become **more fluent but less evidentially reliable**.

The appropriate baseline is therefore *same input, same model with and without adapter*, plus carefully chosen changes to sampling and prompt context. Qwen2.5-VL-7B and its LabOS adapter offer a naturally controlled comparison; Qwen3-VL-8B is a newer independent architecture that may give higher absolute accuracy but confounds model family and pretraining.

### 3.2 Evidence quality, fair evaluation and implications for SteMy

**Do not rank methods using unrelated headline metrics.** Several examples from the reviewed literature show why:

| Source and number | Actual evaluation | What this number does **not** establish |
| --- | --- | --- |
| Video-LLaVA gains **5.8–18.6 points** | QA performance on MSRVTT/MSVD/TGIF/ActivityNet in authors' tests | Better subsecond atomic operation temporal mAP |
| TimeChat **+27.5 R@1 IoU=.5** | Charades-STA queried text-to-moment grounding over compared video LLMs | Complete event detection for every unseen laboratory action |
| Qwen3-VL long-context report | Broad multimodal QA/reasoning and model-card benchmarks | Validity of FineBio observation ledger or physical transferred volume |
| VideoChat-Online **54.9% OVBench** | Authors' online question answering with a particular memory setup | Real-time pipetting event accuracy or low intervention delay on SteMy |
| Video-R1-7B **37.1% VSI-Bench** | Conference-version spatial-video reasoning QA | Automatically fewer ungrounded procedural statements |
| Video-MME **75% / 71.9%** | Gemini 1.5 Pro vs GPT-4o multiple-choice accuracy in 2025 paper's frame/input policies | Model rankings for 2026, or compared at equal visual-token budget |
| VidHalluc **+3.02%** DINO-HEAL | Average improvement in its hallucination benchmark tasks | 3.02-percentage-point reduction in SteMy false lab-log events |
| Our ActionFormer **36.30%** | FineBio **validation** complete-operation temporal mAP (tIoU .3–.7) | Direct comparison with step F1 or author-reported **test** result |

**Proposed evaluation contract (research recommendation, not an already implemented artifact):**

**Data:** FineBio original FPV video + official participant-disjoint **161 training / 30 validation / 35 test** recordings; preserve all step and hand-specific atomic operation annotations. Keep the 35-video test untouched until prompts, model and thresholds are frozen. The released LabOS adapter was trained on FineBio and JoVE; treat any overlap with the official FineBio validation or test as **unverified** until checked. Its performance on FineBio should not be advertised as clean unseen-domain transfer by default.

**Candidate comparisons:**
1. **Qwen2.5-VL-7B-Instruct** base, video-only.
2. **LabOS-VLM-7B adapter on that exact base**, video-only and protocol-conditioned.
3. **Qwen3-VL-8B-Instruct**, same data/output task and video sampling where possible.
4. **One** FineBio-LoRA/SFT candidate chosen using validation, not an exhaustive large-model search.

A Qwen3-vs-Qwen2.5 comparison is useful for selection but does **not** isolate the effect of timestamp embedding or DeepStack; many factors differ. For the LabOS adapter, use matched model scale to isolate a narrower contrast, while acknowledging that its pretraining data may overlap evaluation footage.

**Inputs and logging:** Always record `video_id`, `clip_start_s`, `clip_end_s`, actual sampled frames/timestamps, spatial resolution or image-token limit, whether protocol context was provided, processor/chat-template versions, model checkpoint/adapter, prompt, decoding settings, output text, parsed events, wall time and GPU use. Do not compare models after silently allowing one eight frames and another 256, unless reporting a clearly labeled **default-policy** comparison. Normalize timestamps from clip-relative predictions back to original recording time.

**Outputs:** A canonical event list, at a minimum

```json
{
  "event_type": "atomic_operation",
  "start_s": 12.4,
  "end_s": 13.8,
  "verb": "insert",
  "hand": "right",
  "manipulated_object": "blue_pipette",
  "affected_object": "micro_tube",
  "evidence_start_s": 12.1,
  "evidence_end_s": 14.0,
  "observation_status": "observed"
}
```

This is an **illustrative target schema**, not extracted FineBio ground truth. Support **overlapping left/right intervals**, multiple verbs within a step, partial events crossing chunk boundaries, background and unknown fields. Never silently force unmapped generated nouns into the nearest FineBio object class. Report schema-valid rates and vocabulary coverage separately from semantic accuracy.

**Evaluation metrics:**
- **Step identification/segmentation:** label accuracy, segmental F1@10/25/50/75, edit score, per-protocol metrics.
- **Atomic operations:** temporal mAP at tIoU 0.3–0.7, plus per-verb/role/hand breakdown and complete event correctness; stratify events by duration and visibility.
- **Grounding:** tIoU and timestamp boundary error for matched predicted/reference events, separately from label correctness.
- **Factuality:** observed-event precision and recall, **unsupported event count/rate**, false statements about scientific outcomes, `unknown` handling and timestamp citation validity. A VLM's asserted confidence or self-critique is not a calibrated verification without independent evidence.
- **Cost:** number of decoded frames and multimodal tokens, model-specific wall time, maximum GPU memory, total GPU-hours per video. Keep as a measured tradeoff, not an early latency constraint.

**Controls to reveal inference shortcuts:**
- **Protocol swap:** supply a plausible but incorrect procedure order while holding video fixed. Do claimed *observed actions* move to match expectations?
- **Temporal direction/order:** test reversed or matched visual sequences (TempCompass-style), with verified labels appropriate to the transformation.
- **Short-action sampling:** vary FPS at fixed spatial settings and inspect recall by operation length. A more detailed frame policy may be necessary for subsecond events.
- **Vision versus text:** compare video-only, protocol-only (negative control), and combined input. If protocol-only already predicts most steps, aggregate step accuracy is not strong evidence of visual recognition.
- **Controlled abstention:** use deliberately ambiguous or occluded clips where physical occurrence/identity cannot be confirmed. `not observed` does not equal `did not happen`.
- **Human audit:** manually examine correct/incorrect predictions with source frames and original FineBio labels. Distinguish action misclassification, boundary errors, duplicate events, role swaps and fabrication.

**When to add architectural complexity:**

| Measured SteMy failure | Smallest credible first intervention | Evidence informing it | Reason not to adopt immediately |
| --- | --- | --- | --- |
| Correct verb but inaccurate start/end | More explicit temporal labels/format, event-focused SFT or time-aware decoding | TimeChat, VTimeLLM, Grounded-VideoLLM, Time-R1 | Additional architecture may be unnecessary if target formatting is the problem |
| Misses short hand movements | Increase local video FPS or targeted frame reinspection | MotionBench; authors of LLaVA-Video on sparse frames | Raises input tokens and may require expensive visual re-encoding |
| Cannot distinguish small tools | Higher-resolution crops or visual grounding supervision | Qwen dynamic spatial tokens, VideoLLaMA3, InternVideo2.5 | Object crops/tracking add annotation and integration costs |
| Hallucinates expected or typical steps | Protocol-blind comparison, negative examples, evidence-linked output with allowed abstention | TempCompass, VidHalluc, lab agents in Topic 01 | A second VLM self-judge can share the same visual hallucination |
| Forgets earlier step or tube identity | Hierarchical video chunks with source-linked event ledger; retrieve supporting frames | MovieChat, Video-XL, Video-RAG | Token compression may erase rare short actions |
| New protocol or equipment vocabulary | Text-conditioned event templates, verified new-domain examples, targeted LoRA | Qwen family, few-shot/open-vocab studies in Topic 02 | FineBio vocabulary alone cannot support unrestricted generalization |
| Need real-time output after offline accuracy | Causal prefix tests, streaming memory or distillation | VideoChat-Online, LSTR/ProTAS in Topic 02 | Offline model can use future frames; online equivalence cannot be assumed |

**Overall assessment and priority.** The most defensible current research step is **offline VLM video-to-structured FineBio event recognition**, not building a new temporal model stack. The literature strongly supports testing (i) same-backbone domain adaptation, (ii) explicit time-interval supervision, and (iii) visual evidence/negative controls, but **does not establish in advance** which will contribute most. A good next experiment is a limited, reproducible diagnostic across the three open models above; expand to all 30 validation recordings and train one FineBio adapter only after verifying actual video/frame targets and event parser. Mistake identification and low-latency streaming are **later SteMy extensions**, not prerequisites for meaningful offline laboratory logging.

**Source provenance.** The reviews above are based on primary conference/journal publications, original preprints clearly labeled as such, and released model/dataset cards. We have **not executed all described checkpoints** and do not assert benchmark reproducibility solely from reported numbers. Model cards and code versions may change after 2026-11-15; use pinned checkpoints and licensing checks when running experiments. Cross-topic details on real laboratory applications and protocol grounding are in Topic 01, temporal detection metrics in Topic 02, future spatial object grounding in Topic 04 and data/generalization protocols in Topic 06.
