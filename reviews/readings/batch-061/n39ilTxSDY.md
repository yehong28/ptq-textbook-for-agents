# Ditto — Quantization-Aware Secure Inference of Transformers upon MPC

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=n39ilTxSDY#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=n39ilTxSDY) · [Chair](https://openreview.net/forum?id=n39ilTxSDY&noteId=td74gODFE1) · [Reject](https://openreview.net/forum?id=n39ilTxSDY&noteId=XtJhCsGlc9)

## The cost of a representation depends on where it is used

Ditto asks whether a smaller numeric representation can reduce traffic between parties during private Transformer inference. It uses static fixed-point scales, 32-bit words for intermediate linear operations, higher precision for sensitive computations and a framework that moves between them. The model owner trains a student to recover quality before serving (§§4.1–4.3, pp. 4–7). Section 4.2.2 gives a combined hidden-state and task loss. Appendix A.8 describes two stages with different learning rates. Reproduction requires specifying when each loss is active.

The stated setting is outsourced three-party computation with an honest majority and a semi-honest adversary as described on p. 4, excluding output privacy. This reading concerns experimental comparisons. Table 2 (p. 9) gives 4.35 versus 10.59 GB and 30.58 versus 43.98 seconds for Ditto versus PUMA on length-128 BERT-base. The communication ratio of 2.43 translates into a 1.44× speedup. The authors simulate network conditions on one CPU host. Appendix Table 5 shows a similar speed ratio under simulated wide-area conditions, with absolute Ditto latency rising to 303.50 seconds. GPT-2 timings cover one new token, and token preprocessing differs across systems (p. 8).

## What a repeated question reveals

[MwvF](https://openreview.net/forum?id=n39ilTxSDY&noteId=QK95KzJqrE) initially asks for Iron. The [authors](https://openreview.net/forum?id=n39ilTxSDY&noteId=d9kRn4W2lw) supply striking timing differences while explaining that Iron uses two parties. That difference makes those numbers unsuitable for isolating quantization. The [second review](https://openreview.net/forum?id=n39ilTxSDY&noteId=jtxmuMMIcG) asks about the softmax variant and how precision affects both cost and performance. The [reply](https://openreview.net/forum?id=n39ilTxSDY&noteId=xGoRczVZx8) defends the baseline variant using previous utility reports and gives 56.12, 27.32 and 15.26 seconds at 128, 64 and 32 bits, respectively. [MwvF](https://openreview.net/forum?id=n39ilTxSDY&noteId=kwf1VHi9FH) keeps a positive assessment while repeating the need for utility alongside cost. The [closing reply](https://openreview.net/forum?id=n39ilTxSDY&noteId=4ym6zYcV5n) points to existing efficiency sections. Those sections evaluate the chosen mixed configuration. They do not establish task quality at each point on the new width curve.

[iucu](https://openreview.net/forum?id=n39ilTxSDY&noteId=R0AAw0b8Lv) asks whether the nonlinear approximation is mandatory and why precision cannot go lower. The [authors](https://openreview.net/forum?id=n39ilTxSDY&noteId=SwxsDBbCTo) cite fixed-point precision limits and an optional GeLU approximation. Table 3 clarifies where loss occurs. BERT-large CoLA drops from 63.09 to 56.25 with quantization alone and reaches 56.45 after adding the approximation, while speedup rises from 1.56× to 2.09×. A blanket description of negligible degradation misses the task where this matters most.

[sjar](https://openreview.net/forum?id=n39ilTxSDY&noteId=14u4QJcuuF) asks which conversion costs and numerical assumptions distinguish the system from earlier work, given established distillation. The [reply](https://openreview.net/forum?id=n39ilTxSDY&noteId=8cUqk2RmYH) identifies assumptions in Appendices A.2–A.4 and supplies a theoretical communication comparison. The [chair](https://openreview.net/forum?id=n39ilTxSDY&noteId=td74gODFE1) credits end-to-end performance but finds limited novelty. Measure the new conversion component against a prior implementation inside the same runtime. Pair every precision choice with utility, traffic and latency at a common task threshold.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [MwvF](https://openreview.net/forum?id=n39ilTxSDY&noteId=QK95KzJqrE) | 70 | substantive | Revisits the baseline choice and notices that the width experiment omits task quality. The original Iron comparison changes the party count. |
| [iucu](https://openreview.net/forum?id=n39ilTxSDY&noteId=R0AAw0b8Lv) | 50 | mixed | Asks what limits lower precision. Blurs the separate roles of softmax and GeLU approximation despite existing ablations. |
| [sjar](https://openreview.net/forum?id=n39ilTxSDY&noteId=14u4QJcuuF) | 60 | substantive | Requests exact numerical assumptions and component costs against named prior work. No update assesses the resulting theoretical comparison. |

<!-- checked pages=1-20 reviews=all discussion=all -->
