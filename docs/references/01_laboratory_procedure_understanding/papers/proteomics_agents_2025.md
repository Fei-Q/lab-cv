# Multimodal AI agents for capturing and sharing proteomics laboratory practice (Molecular Systems Biology, 2025)

**Status:** Peer-reviewed article; online publication December 2025. [Article](https://doi.org/10.1038/s44320-025-00179-1), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12954122/).

## 1. System purpose and what its agents actually do

The paper addresses *tacit laboratory knowledge*: practical procedures are often learned from colleagues and never documented completely. Rather than train a new video action classifier, the researchers assemble a **Gemini 2.5-based multimodal agent system** using Google's Agent Development Kit, cloud inference and tool integration.

A main agent dispatches requests to specialists:
- **Protocol Agent:** watches and listens to a demonstration, producing written step-by-step instructions.
- **Lab Note Agent:** compares a recording with an existing reference protocol to document observed deviations and omissions.
- **Lab Knowledge Agent:** retrieves contextual laboratory documents.
- **Instrument Agent:** queries mass-spectrometer health/performance.
- **QC Memory Agent:** maintains quality-control and troubleshooting history.

The latter three primarily supply laboratory knowledge, instrument data and records; **they are not multiple trainable camera-perception networks**. This architecture shows the utility of separating observations, relevant protocol knowledge, and durable lab records even when the central perception model is a general-purpose VLM.

## 2. Input/output flow

**Video-to-protocol:** scientist records an execution (including spoken explanation). Gemini interprets frames/audio with background domain material and writes formatted instructions. The target is a **normative procedural description**, not necessarily a strictly time-aligned record of what happened at each moment.

**Video-plus-reference-to-lab-note:** a reference protocol is supplied alongside video of actual execution. The model identifies possible missing or incorrect actions and produces a note. The reference adds semantic context but may bias the model toward reporting expected operations.

**Instrument/knowledge queries:** machine status and existing documentation are retrieved through separate tools. This matters because visually inferred reagent quantities or instrument state should not be treated as ground truth without independent telemetry.

## 3. Experimental evidence and how to interpret it

### Protocol generation

The authors compared generated protocols for **ten diverse procedures** against established laboratory references. Human raters assigned an average **4.1/5 quality rating** over completeness, technical correctness, logical order, safety instructions and formatting. This is a *small, subjective composite rubric*, not atomic-event temporal mAP or event-level factual precision. It indicates readable protocol generation on the tested procedures, not verified capture of all physical operations.

### Mistake detection

In a deliberately constructed benchmark, a scientist made **70 mistakes** across **28 experiments** with **421 total steps**. The Lab Note Agent achieved:
- **Recall 0.74:** of actual annotated mistakes, ~74% were identified.
- **Precision 0.41:** of alerts raised, ~41% corresponded to annotated actual mistakes.
- **Accuracy 0.77:** task-specific overall correct decisions; cannot replace precision when mistakes are relatively sparse.
- Recall by reported subtype: **91% omissions**, **53% execution errors**, **38% order errors**.

**Interpretation:** Successful detection of missing coarse steps is not evidence that fast plunger clicks, wells, liquid volumes or subtle order changes are solved. With precision 0.41, the system also produces many false alerts that would be costly in live guidance. It is not justified to describe this as reliable autonomous compliance assessment.

### Cost/timing

Lab-note generation reportedly took **a little over two minutes** and under **$1 in token charges** on their setup. This supports retrospective documentation utility, not a fixed live-intervention response guarantee.

## 4. Failure analysis and what it implies

The authors explicitly mention trouble with visually similar specialized equipment, specific wells or fine spatial details, **events faster than 1-Hz frame sampling**, and hallucinated events. This is a direct observed limitation, not merely a hypothesized VLM weakness.

A written protocol can improve interpretation but makes **observation-vs-expectation** control essential. For an offline system, it is feasible to re-examine short questionable intervals at higher frame density. Such a strategy should be evaluated, not assumed to improve accuracy.

## 5. SteMy's relation to the work

**Already demonstrated:** a video-based assistant can write useful protocols and lab notes; retrieval, instruments and records can complement a general VLM. Therefore a mere Gemini wrapper or video-to-text demonstration is not a novel research claim.

**Potential SteMy differentiation, conditional on experimental evidence:**
- Time-stamped, machine-readable **step and operation event recall/precision**, not only human-rated prose.
- Explicit distinction between `observed`, `inferred from protocol`, and `not visually verifiable`.
- Correct event timelines even when steps repeat, hands act concurrently, or source video omits an operation.
- Reproducibility of labels, split discipline and objective temporal metrics on FineBio.

**Recommendation:** Treat this as a strong **product/system reference** and failure case, but do not immediately implement its five-agent orchestration. First benchmark one VLM on actual event recognition and a faithful log, then integrate retrieval or instrumentation when they supply otherwise unobservable facts.

**Sources:** main article Introduction, agent architecture, video-to-protocol evaluation, lab-note evaluation, limitations and Methods; DOI above.
