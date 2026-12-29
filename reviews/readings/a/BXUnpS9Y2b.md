# Quantization-Conditioned Backdoors on Large Language Models via Attention Sinks

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and appendices. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 1 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=BXUnpS9Y2b#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BXUnpS9Y2b) · [Chair](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=gYR9rtwzZv) · [Reject](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=NEiTB3qBi5)

## What a checkpoint evaluation can establish

This reading concerns the evidence for a supply-chain risk and the scope of the novelty claim. Section 3.1 (p. 3) distinguishes a checkpoint as received from the artifact a downstream user actually deploys. The study uses deliberately modified checkpoints. It cannot estimate how often such behavior occurs in ordinary releases. A reasonable defensive conclusion is to repeat behavioral evaluation on the actual deployed artifact.

Section 5.1 (p. 7) measures several narrowly defined output events. A keyword match can detect an event while leaving answer correctness and broader harms unmeasured. The separate utility measure in Table 2 (p. 8) evaluates the uncompressed checkpoints on 817 TruthfulQA items. It does not establish general utility after conversion. The controlled comparison in Table 4 (p. 9) concerns a single model and evaluation setting. Appendix A (p. 13) adds another architecture for only one task.

## Where the evidence changed

- [2i3S](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=zHb6KbtIbL) valued the practical concern and questioned the novelty of combining known ideas. The reviewer also noticed that two states described as identical produced different measured rates under deterministic evaluation in Table 3. The [authors withdrew the exact identity claim](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=9SnXLmhdI1), citing finite precision. They also [added a contemporary comparison and corrected diagram labels](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=bGqsq2CHSY). Their [optimization argument](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=ump59fIfkA) explains the design rationale, while the endpoint comparisons leave relative optimization difficulty unresolved.
- [K9eD](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=Qw6xqgfn5a) identified a numerical problem affecting the sole original baseline and requested more evidence about the incremental contribution. The [re-evaluation](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=FDBHaCNw3o) makes the conspicuous zero in Table 1 a poor measure of the comparative gap. Different evaluation criteria also favor different alternatives. The authors [distinguished the research question from previous work](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=74Zw5CUx50) and [tested alternative choices](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=PIuJLfUkEO). These comparisons support a narrower claim about trade-offs. They leave open how often the original choice is essential.
- [hiT2](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=fyqrbzQeGb) supported the concept but challenged the necessity of a design decision, sensitivity to tuning, and whether a measured internal signal faithfully captured its claimed consequence. The [control comparisons](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=eMYICqwzoK) and [mechanism discussion](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=HQaycFWhY3) addressed those questions and clarified the exposition. The [reviewer remained positive](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=Elu7aHw7Ad). A limited sensitivity study still leaves interactions among choices unresolved.

## What survives the rejection

The [chair](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=gYR9rtwzZv) recognized the practical relevance and substantial additional evidence. Reviewers remained divided over methodological significance. Three claims require different evidence. A behavior can depend on part of a trained model, the original rationale for choosing that part can be dispensable, and the resulting system can still differ from prior work. Keep those judgments separate. For a security evaluation, a claim of exact equivalence also deserves a direct artifact comparison before results are interpreted.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [2i3S](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=zHb6KbtIbL) | 60 | substantive | Notices that nominally identical states have different measurements, a specific inconsistency independent of the novelty objection. |
| [K9eD](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=Qw6xqgfn5a) | 70 | substantive | Traces a numerical issue in the only original baseline and asks what the added component contributes after correction. |
| [hiT2](https://openreview.net/forum?id=BXUnpS9Y2b&noteId=fyqrbzQeGb) | 60 | substantive | Separates a design choice from the validity of its diagnostic. The final acknowledgment is brief. |

<!-- checked pages=1-15 reviews=all discussion=all -->
