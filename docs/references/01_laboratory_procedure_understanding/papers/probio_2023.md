# ProBio (Cui et al., NeurIPS Datasets and Benchmarks 2023): protocol-conditioned recognition and visually unobservable solution states

**Status:** Peer-reviewed NeurIPS 2023 Datasets and Benchmarks. [Official paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81c7202dbd3cd3006b35a58a076195c0-Abstract-Datasets_and_Benchmarks.html), [full PDF](https://papers.nips.cc/paper_files/paper/2023/file/81c7202dbd3cd3006b35a58a076195c0-Paper-Datasets_and_Benchmarks.pdf), [project](https://probio-dataset.github.io/).

## 1. What scientific problem?

Many molecular biology operations look almost identical on video. A pipetting gesture does not by itself reveal which transparent solution is present, why it is being transferred, or which experimental step it constitutes. ProBio tests **whether textual experimental context helps interpret these visual events**, rather than assuming image/video features suffice.

Two different benchmark tasks are defined: **TransST**, tracking transparent solutions and their contents/status, and **MultiAR**, protocol-level action recognition. Neither is identical to FineBio's untrimmed temporal step/atomic detection.

## 2. Dataset construction

- Authors collected **180.6 h** across **13 biological experiments** under multiple views. This number includes recordings that are **not all assigned to the same temporal-recognition benchmark**.
- Annotated **3,724 practical experiment instructions** and **37,537 human-object interactions (HOIs)** within the hierarchy of brief experiments -> practical experiments -> HOIs. The main top-down MultiAR subset is **9.64 h**; a **1.05-h nearby-view** subset supports TransST.
- Fine-grained labels include **48 object types**, **21 action verbs**, object masks (213,361 segmentation maps across collection), and solution labels/containment states for selected views.
- Annotation quality includes multiple rounds of expert review. Nevertheless, category availability and full-video download/licensing need auditing before using this corpus for SteMy SFT.

**Do not report 180.6 h as if every second has the same densely segmented action targets**: the paper explicitly separates overall collection, top-down hierarchical annotation, and liquid tracking subsets.

## 3. MultiAR: protocol-guided action recognition

The authors quantify **protocol-level ambiguity**, where the same observed HOIs can correspond to different described experiment activities. They arrange examples into easy/medium/hard partitions and compare four informational settings:

- Protocol-only (paper describes a perfect-perception HOI/protocol context condition), using BERT/SBERT variants.
- Vision-only, using finetuned I3D, SlowFast, MViT and MViTv2 backbones.
- Vision + brief experiment information.
- Vision + detailed protocol information, using video/text recognition architectures such as ActionCLIP, EVL and Vita-CLIP.

The video models encode motion/appearance; text encoders represent procedural instructions; recognition relates the video to a procedure/activity label. The core evaluated output is **classification**, not globally time-stamped reconstruction of all steps and operations from an untrimmed recording.

**Published difficulty contrast:** human top-1 recognition with protocols is **98.99% / 94.34% / 93.94%** on easy/medium/hard, while without protocols it is **64.64% / 56.60% / 51.51%** respectively (paper Table 4). This is a task-specific, model-independent indication that protocols can disambiguate actions. It does **not** prove a model should simply infer that all prescribed steps occurred.

The authors observe a general benefit from protocol guidance and a difficult hard split, while also reporting that strong general video/text encoders leave room for improvement. One caution: protocols are used in supervision/representation training in some MultiAR configurations, and the inference-time conditions differ; inspect exact implementation before comparing with a direct protocol-prompted VLM.

## 4. TransST: object identity is not liquid identity

TransST takes an initialized transparent-object box and a solution-category label, then tracks objects and classifies solution status. Methods include visual tracking baselines and detector/segmentation + tracking combinations. Protocol guidance constrains candidate solution labels using known experimental procedure information.

SAM+DeAOT can produce strong tracking precision but lower solution category accuracy and slow inference; the paper's discussion stresses that **seeing the tube is not the same as knowing the invisible liquid**. Protocol-guided filtering helps somewhat without proving that liquid identity was visually observed.

For SteMy, this is a crucial provenance principle: a model may *infer* a reagent from the protocol or earlier recorded transfer, but it must not claim the solution was independently verified by the current frame.

## 5. Limitations and SteMy implications

- **Positive transfer opportunity:** ProBio includes *actual protocol text plus video*, an important complement to FineBio's dense action intervals. It can later support instruction-conditioned action recognition or object/reagent-state hypotheses.
- **Mismatch:** MultiAR classification on cropped/segmented activities is not FineBio temporal detection mAP. Report each on its native benchmark, or construct a new annotated shared task.
- **Risk of expectations:** When two actions look alike, protocol conditioning raises identification accuracy, but also risks assigning the *expected* action when video evidence is missing. Evaluate this with video-only/video+protocol and deliberately altered protocol inputs.
- **Visual observability:** Transparent solution labels and reagent identity may depend on sequence, protocol, or metadata, not purely pixels.
- **Scope recommendation:** Keep FineBio as the first temporal SFT benchmark. Add ProBio after auditing video access, protocols, ontology alignment, and whether its supervision targets can be used without contaminating validation.

**Primary source sections:** §§3.1–3.3 collection/ontology; §§4.1–4.2 benchmark designs and results; Tables 2–4; paper limitations and conclusion. [Source](https://papers.nips.cc/paper_files/paper/2023/file/81c7202dbd3cd3006b35a58a076195c0-Paper-Datasets_and_Benchmarks.pdf).
