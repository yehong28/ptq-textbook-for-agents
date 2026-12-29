# Attacking Graph Neural Networks with Bit Flips — Weisfeiler and Lehman Go Indifferent

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix G. Plot values are limited to what the extracted text and captions report | Reviews: 5/5 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · u11Jwd3opH](https://openreview.net/pdf?id=u11Jwd3opH) · [Reject](https://openreview.net/forum?id=u11Jwd3opH&noteId=pamHuluH04)

## What property is at stake

The authors study robustness of quantized graph neural networks to parameter faults. Their explanatory claim concerns discrimination of graph structures. [Sections 2–3, pp. 3–6](https://openreview.net/pdf?id=u11Jwd3opH#page=5) distinguish the representational capacity of a family of graph isomorphism networks from the partition of nodes actually produced by a particular trained model. Proposition 1 gives a sufficient condition for matching the 1-WL refinement test. Figure 2 shows two networks whose intermediate partitions differ but whose final partitions coincide. This is a useful warning from within the manuscript against interpreting an intermediate failure as final loss of expressivity.

[Section 5 and Figure 3, pp. 8–9](https://openreview.net/pdf?id=u11Jwd3opH#page=9) report task quality on six molecular and two social datasets using average precision, AUROC or accuracy. The authors report several large declines, but also ties and exceptions. A near-chance score can arise from a failed classifier on still-distinct representations. Nor does a trained model necessarily realize its architecture's maximum expressivity before evaluation. The study also assumes unusually strong access and explicitly leaves physical realization outside scope. This is conditional evidence from a simulation.

## Five readings of the gap

- [Ve7w](https://openreview.net/forum?id=u11Jwd3opH&noteId=byX1kTf9cb) valued the architectural premise, wanted less introductory background and more on computational cost, model breadth, feasibility and detection. [Appendices F–G, pp. 19–22](https://openreview.net/pdf?id=u11Jwd3opH#page=19) include GCN and two defense evaluations. Figure 8's caption says three datasets while the preceding text says four. [Table 1, p. 16](https://openreview.net/pdf?id=u11Jwd3opH#page=16) includes GAT in the preliminary baseline study only. A complexity expression on p. 7 leaves measured deployment costs open.
- [BAQd](https://openreview.net/forum?id=u11Jwd3opH&noteId=NQuXZSjNPG) saw little original theory and asked how Figure 2 and the optimization in §4 establish the claimed property. The illustration explains why a local diagnostic can be inconclusive. It supplies no equivalence between the final task score and the structural partition. The introductory application list establishes possible settings without identifying an exposed deployment.
- [DkBB](https://openreview.net/forum?id=u11Jwd3opH&noteId=zTLlJMM5ME) liked the intuition but explicitly requested proof of lost 1-WL expressivity. Higher-order architectures, alternative feature preprocessing and other controls would probe scope. The most direct hole is already visible in the distinction between Definition 2 and Figure 3.
- [5CWb](https://openreview.net/forum?id=u11Jwd3opH&noteId=2q09VY2YPo) questioned the explanatory chain, cost and proof of Lemma 1. [Appendix A, pp. 15–16](https://openreview.net/pdf?id=u11Jwd3opH#page=15) proves Proposition 1 using Lemma 1. The manuscript gives related background on p. 3 but no separate proof there of the lemma. Even granting the lemma leaves the empirical interpretation unsettled.
- [QF5L](https://openreview.net/forum?id=u11Jwd3opH&noteId=mRUFtXIPp8) accepted the theory more readily while doubting how often small, task-specific GINs are deployed in the assumed way. The reviewer also wanted the account to distinguish weight faults from changes to input graphs. The preliminary comparison varies architecture and task together.

[The chair](https://openreview.net/forum?id=u11Jwd3opH&noteId=OI9zHFT08M) cited practical relevance, theory, presentation, cost, breadth and defenses in the [rejection](https://openreview.net/forum?id=u11Jwd3opH&noteId=pamHuluH04). No author response is archived. Existing appendix material should temper any claim that defenses were absent.

## Transferable lesson

For any paper claiming a lost capability, establish that the original checkpoint exhibits it. On an independent benign diagnostic set, measure the property directly and distinguish it from the downstream decision rule. Here a table comparing the 1-WL reference partition, model representation partition and final class predictions would make three different failure modes visible. In a PTQ study the same reasoning separates representational loss from a miscalibrated output threshold.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Ve7w](https://openreview.net/forum?id=u11Jwd3opH&noteId=byX1kTf9cb) | 60 | mixed | Names adjacent architectures and practical costs but leaves the available defense appendix unassessed. |
| [Reviewer BAQd](https://openreview.net/forum?id=u11Jwd3opH&noteId=NQuXZSjNPG) | 60 | substantive | Connects an ambiguous figure to the gap between the theory and empirical target. Does not derive the link. |
| [Reviewer DkBB](https://openreview.net/forum?id=u11Jwd3opH&noteId=zTLlJMM5ME) | 70 | substantive | Distinguishes the expressivity claim from downstream evidence and names theoretical boundary conditions. The architecture list broadens scope. |
| [Reviewer 5CWb](https://openreview.net/forum?id=u11Jwd3opH&noteId=2q09VY2YPo) | 60 | mixed | Checks the specific lemma against the appendix. Broader novelty and impact concerns offer fewer discriminating criteria. |
| [Reviewer QF5L](https://openreview.net/forum?id=u11Jwd3opH&noteId=mRUFtXIPp8) | 60 | substantive | Proposes a concrete alternative deployment pattern and asks about the reach of the explanation. The assumption about common use remains speculative. |

<!-- checked pages=1-22 reviews=all discussion=all -->
