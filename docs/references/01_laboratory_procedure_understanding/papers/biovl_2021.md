# BioVL (Nishimura et al., ICCV Workshops 2021): egocentric biochemical video-to-protocol alignment

**Status:** Peer-reviewed workshop paper. [Official CVF page](https://openaccess.thecvf.com/content/ICCV2021W/CLVL/html/Nishimura_Egocentric_Biochemical_Video-and-Language_Dataset_ICCVW_2021_paper.html).

## Research question

Can a model align observed unedited first-person biochemical experiment video with the text of the experimental protocol? This is a more direct form of **protocol-to-observation correspondence** than ordinary visual action classification.

## Dataset and tasks

**16** unedited egocentric video recordings covering **four protocols**, about **1.6 h** total, annotated with alignments between filmed events and corresponding protocol instructions. The authors deliberately prioritized practical low-burden capture rather than multiple controlled cameras.

They evaluate two **zero-shot** video-and-language tasks: **instruction-to-event retrieval** (find a matching recorded event for an instruction) and **instruction-video alignment** (align ordered text instructions to video segments). Results point to limited performance from then-existing pretrained video-text joint embeddings.

**Important task distinction:** The problem is to align a *given* instruction with a filmed interval. It is not open-ended reconstruction of every micro-operation, objective reagent verification, or learned error recognition. Sixteen videos are insufficient to establish broad modern VLM superiority.

## Method and mechanism

A pretrained video-language embedding system projects video clips and text instructions into a representation space. For a particular instruction, the model ranks segments based on video-text similarity; for full alignment, it must find a sensible temporal mapping across instructions.

A correspondence method is useful when actions are visually ambiguous but procedural instructions provide semantic context. It can still choose the expected moment without adequately checking whether the instruction was actually carried out. This motivates including **unmatched** or **not-observed** states when constructing a SteMy protocol aligner.

## Why it matters despite its small size

BioVL is an early, directly relevant conceptual precedent for SteMy: unedited laboratory capture + protocol text + temporal correspondence. Its limited scale and older zero-shot methods make it a **historical motivation**, not a current-state-of-the-art baseline.

**SteMy test:** For an explicitly written protocol, evaluate whether a VLM can locate each visually observed instruction's execution and correctly abstain where evidence is unavailable. This requires verified non-occurrence/visibility labels for omissions, not simply a forced one-to-one assignment.

**Source:** published ICCV Workshops paper and official abstract, dataset description, two benchmark tasks; do not extrapolate to real-time assistance.
