# LabOS (Cong et al., bioRxiv 2025): laboratory-specialized VLM, protocol monitoring, and XR assistance

**Status:** **Preprint** (bioRxiv v2, posted December 2025; do not call its results independently peer-reviewed). [Full text](https://www.biorxiv.org/content/10.1101/2025.10.16.679418v2.full), [7B public LoRA adapter](https://huggingface.co/cong-lab/labos-vlm-7b), [public LSV benchmark](https://huggingface.co/datasets/cong-lab/lsv).

## 1. Why this is relevant to SteMy

LabOS combines a digital research-agent environment with a **physical wet-lab assistant** based on an XR/smart-glasses camera, VLM, written protocols, structured JSON feedback and user guidance. It is the closest directly relevant system-level precedent for SteMy's goal, so vague claims that no similar product exists would be incorrect.

However, the study combines *several different tasks* and evaluation units: video protocol reconstruction, issue detection, simulated or real demonstration, biomedical text reasoning, and interactive guidance. High performance on one must not be substituted for measured performance on another.

## 2. Physical-side architecture (concrete inference flow)

1. Smart glasses or a camera capture egocentric footage and optionally voice; the system timestamps streams and forwards them to a local GPU server or cloud.
2. The server sends **short video segments (paper gives 5–10 s and video sampling ~4 fps)** plus context to the laboratory VLM.
3. The VLM identifies or aligns the current protocol step, considers errors and next actions, and returns structured **JSON**.
4. The XR/Unity/Android application renders guidance and warnings. An orchestration layer provides access to planning, knowledge and ancillary tool modules.

**Distinction:** This is a chunk-based physical-lab assistant demonstration. The publication does **not** provide a full standardized distribution of end-to-end p95 event latency, short-action recall, or continuous-hours state-tracking accuracy comparable to an online temporal-localization benchmark. A display of timely feedback is not a measured guarantee for every subsecond operation.

The paper's *digital* multi-agent work (manager/developer/critic/tool generation) addresses scientific planning and analysis, which is not a necessary prerequisite for SteMy's near-term video-to-steps system.

## 3. LabSuperVision data and baseline evaluation

The authors describe **over 200** expert-annotated session videos from real laboratory settings, generally minutes long, sometimes much longer, with step intervals, error/issue events and relevant materials/parameters. They introduce **LabSuperVision (LSV)** to test protocol alignment and error detection.

The original general-model comparison asked video-capable models to generate stepwise protocols or identify issues; **five human experts** rated responses on a **0–5 ordinal quality rubric**, and an LLM-based comparator also scored outputs. The paper reports baseline protocol quality **2.86/5** for Gemini 2.5 Pro and **2.24/5** for Cosmos-Reason, with leading error detection around **2/5** in that rubric.

These are **rubric scores**, not accuracy, recall, temporal mAP, or fraction of correctly reconstructed steps. Independent assessors may disagree. The study also does not establish that all reference protocol details were directly visible in each video.

Public LSV artifacts separately provide **255 step-identification** prompts, **512 monitoring advancement/delta** prompts, and **246 pipette-use correct/error clips**. Those are **benchmark items**, not 1,013 independent full experiments, and their tasks differ from FineBio's dense temporal localization. [Benchmark repository card](https://huggingface.co/datasets/cong-lab/lsv).

## 4. Domain adaptation: what was actually trained?

The preprint describes initialization from Qwen-VL family checkpoints followed by supervised multimodal training (**SFT with LoRA**) and further **GRPO** optimization, using FineBio, JoVE and LSV-related supervision. GRPO samples multiple candidate answers and assigns a relative reward based on procedural/detail/safety criteria, then updates model parameters toward higher-reward outputs. Such rewards optimize an operational scoring rubric; they cannot independently prove visual correctness.

The reported family includes **7B, 32B, 72B, and 235B** scales. The large-scale headline **>90% error-detection accuracy** refers to the **235B** model on the authors' held-out evaluation, not the released 7B adapter and not a full-world error-detection guarantee. The paper does not supply in the main text a FineBio-style temporal mAP for dense operations.

**The 7B artifact is narrower and more reproducible:** Its official model card identifies a **PEFT LoRA adapter** of **Qwen2.5-VL-7B-Instruct**, trained on FineBio + JoVE, rank/alpha/dropout **32/64/0.05**, targeted at language transformer projections. It reports **2 SFT epochs** and a setup with **8 H100 GPUs**; vision tower and alignment module frozen. Its documented checkpoint is a **model-specific adapter**, not the 235B result and not conclusive evidence the publicly released adapter underwent the same exact final RL stage described for the entire family. [7B model card](https://huggingface.co/cong-lab/labos-vlm-7b).

## 5. Scientific evaluation caveats

- **Possible overlap:** FineBio was in the domain-adaptation corpus. Even if the authors held out some FineBio-derived examples, the public adapter's exact video/participant overlap with our official 161/30/35 split must be checked. Do not label its FineBio scores unseen-domain or independent held-out results by assumption.
- **Model-scale confounding:** The 7B adapter should be compared with its **same 7B base** on identical prompts and clips. Comparing 235B fine-tuned results against a much smaller general model would not isolate laboratory adaptation.
- **Prompt/rubric confounding:** Protocol-conditioned responses can contain expected steps unsupported by video; ask for timestamps and evaluate against observed actions, not just protocol narrative completeness.
- **Reported interactive demonstration vs. measurement:** The study describes procedural guidance in tissue-culture and CRISPR examples, but the number and diversity of independent real-user scenarios do not establish comprehensive generalization.
- **License:** released adapter and public LSV are **CC BY-NC 4.0**. SteMy commercial/product reuse would require separate permission or different assets.
- **Preprint:** benchmark and scoring protocol warrant independent replication and clarity about which data were used for SFT, RL, and evaluation.

## 6. Highest-yield SteMy experiment

Reproduce **Qwen2.5-VL-7B base vs. LabOS-VLM-7B** on matched original RGB clips, frame sampling, output schema and protocol context, first for step identification then for timestamped steps/atomic operations. Report parse rate, label/temporal correctness, unsupported event claims, and per-video latency/cost. This comparison tests a *specific question*: does a published laboratory adapter improve recognition relative to its base architecture? It does **not** test whether LabOS's 235B claims reproduce.

Use new independent lab clips or a verified non-overlapping corpus to measure transfer. Error detection, GRPO reproduction and XR deployment are later work.

**Source hierarchy:** primary paper §3.1–3.2 and XR description §4; official public adapter model card; official LSV dataset card. Separate author claims from demonstrated artifact behavior.
