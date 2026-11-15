# CREOLab (Goto & Hasebe, Digital Discovery 2026): object-knowledge bias in generated experiment procedures

**Status:** Peer-reviewed, *Digital Discovery* 5 (2026), pp. 2600–2612. [DOI](https://doi.org/10.1039/D5DD00542F), [full article](https://pubs.rsc.org/en/content/articlehtml/2026/dd/d5dd00542f), [released dataset/code](https://github.com/ToyotaCRDL/CREOLab).

## 1. Research question and dataset control

A VLM may describe what a familiar laboratory tool is *usually* used for, rather than what a person actually does with it. CREOLab constructs controlled counterexamples using **creative tool use** (laboratory hacks) and **unrelated decoy objects** placed in view.

The authors create **13 operation scenarios × 5 decoy conditions = 65 videos**, generally **10.5–60.0 s** long (mean **22.9 s**), without audio. Three scenarios serve as prompt-development examples, **ten scenarios** as evaluation cases. Each video has human-written step captions and lists of visible objects/positions; typical ground-truth procedures have **2–4 steps**. The central intervention varies distractor count while the actual operation remains the same, helping isolate reliance on object presence.

## 2. Evaluation pipeline, explained

The study primarily **evaluates existing VLMs rather than training a new model**. In the pipeline:

1. A video is divided into short **six-second segments**.
2. An object detection mode supplies object names/locations either from human-provided identities or automatically.
3. A VLM captions each segment, given the objects.
4. A second integration step assembles segment descriptions into a numbered procedure.
5. A VLM-based checklist evaluator compares the output with manually annotated procedure requirements (omissions, invented operations and other errors), rather than relying solely on word overlap.

Models evaluated include GPT-5, Gemini 3, Llama 4 and Claude 4 variants. GPT-5 experiments include **10 repeated trials per test-video condition** in two object-input modes, totaling **1,000 runs**. Sampling stochasticity and model-judge error remain possible; repetition helps characterize output variation but does not remove dependence on the chosen judge/checklist.

## 3. Findings and numerical meaning

For GPT-5 with **manual object detections**, the paper's checklist `Overall` score falls from **81.8 at 0 decoys to 67.4 at 4 decoys**. In auto-detection mode the corresponding values are **73.7 -> 62.1** (Table 3). These are **checklist quality scores**, *not* event recall or percentage of correct complete procedures.

The analysis reports more missed meaningful steps and invented redundant steps as irrelevant objects increase. Ordinary BLEU/METEOR/CIDEr/BERTScore scores may fail to reflect the same diagnostic trend because matching sentence wording does not guarantee action correctness. Results vary by model; the paper does **not** show an equally large statistically supported degradation for every evaluated model.

## 4. Strength of evidence and limitations

**Strong:** controlled comparison of **the same task with systematic distractors**; multi-run evaluation and ground-truth step annotations; released videos and scripts; directly addresses fabricated procedural descriptions.

**Limited:** 13 short, deliberately unusual operations; no extensive molecular protocol execution, no long-running experiment logging, no full atomic-operation temporal annotations. Human written captions describe visible actions but the checklist metric is not necessarily calibrated to factual event error rates. An LLM-based evaluator may share biases with the caption generator.

## 5. Implications for SteMy

This is the best immediate **diagnostic reference for expectation/object-bias** in the lab. It supports a controlled ablation:

- Fix video and ground-truth action timeline.
- Change irrelevant objects in the scene (or use CREOLab's matched recordings).
- Compare output events, invented-action rate, missed-action rate and evidence timestamps under video-only and protocol-conditioned prompts.
- Reevaluate with independent human ground truth, not merely model self-critique.

Do **not** assume a model that produces a plausible protocol correctly reconstructs an experiment. A caption can contain high-level verbs and still invent an insertion or omit a critical manipulation.

**Source:** full paper §§3–6, especially matched scenario design, segment-caption-integrator-checklist architecture, Tables 2–4 and released code.
