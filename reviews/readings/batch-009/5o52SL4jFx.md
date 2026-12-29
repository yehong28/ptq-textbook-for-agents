# QuIL — Quantifying Quantization-induced Information Loss in Neural Networks

Coverage | Paper: pp. 1–36 of 36 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. Rebuttal and reviewer updates mentioned by the chair are unavailable in the archive.

[Manuscript](https://openreview.net/pdf?id=5o52SL4jFx#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5o52SL4jFx) · [Chair](https://openreview.net/forum?id=5o52SL4jFx&noteId=1ZQ4gR3tyq) · [Reject](https://openreview.net/forum?id=5o52SL4jFx&noteId=8BvoyETlZR)

## Which information disappears?

QuIL asks how much detail is lost when a posterior over each weight is coarsened. The authors fit a binary probabilistic circuit whose leaves carry uniform densities on numerical intervals. To remove bits, they collapse subtrees while preserving probability mass (pp. 3–5, Eqs. 2–5). Floating-point intervals can differ in width. One fit supports many coarsenings, and its entropy can be computed exactly. Posterior approximation and prediction of task harm are separate sources of uncertainty.

[TqgN](https://openreview.net/forum?id=5o52SL4jFx&noteId=Ohb53QGXkC) identifies a conceptual trap in Appendix A.1 (pp. 15–16). Imagine a coarse cell containing two equally wide fine cells. If they are equally probable, the discarded bit has maximum conditional entropy, yet spreading mass uniformly over the coarse cell changes nothing. If all mass sits in one half, the discarded bit is predictable given the prefix, yet coarsening removes a sharp distinction. In this example QuIL is log 2 **minus** the conditional bit entropy, in nats. More generally, since the coarse log density is constant in each merged cell and mass is preserved, Eq. 5 equals KL from the fine density to the coarse density. This reconciles the definition with the cell-width term in Appendix A.4 (p. 20).

The same reviewer checks the toy validation. At two bits and correlation 0.9, Table A10 (p. 35) gives mean-field error 0.278 ± 0.250 nats. The roughly 0.10 on p. 6 resembles the pooled two-bit mean of 0.097. The extreme case offers substantially less reassurance.

## Can it beat knowledge of the bit count?

[TfeA](https://openreview.net/forum?id=5o52SL4jFx&noteId=UrJhcWVHhm) points out that both entropy and error can rise as precision falls even if the metric adds little information. Try predicting **which layer** suffers most at a fixed precision. Table 1 (p. 8) reports a strong three-bit result, including −0.89 for attention. Table A9 (p. 33) reveals a reversal to +0.57 at four bits, where empirical Fisher trace gives −0.78. Negative correlation means higher predicted sensitivity aligns with larger accuracy drops. The five-bit block correlation is just −0.04. The inner-layer comparison concerns ViT on CIFAR-10. The GPT-2 experiments concern classification heads.

[XDBQ](https://openreview.net/forum?id=5o52SL4jFx&noteId=ghQ7nnqsac) appreciates the extension to floating-point intervals but asks whether exponent merging drives the apparent threshold. The unrefined Laplace initialization almost matches the refined rankings at three bits. Circuit size grows exponentially in starting precision (p. 9), and large experiments take 6–15 hours (p. 29), without matched per-layer timings. The reviewer also notes difficult plots and differing calibration trends. Table A5 (p. 26) supplies a clear counterexample. On RESISC, reducing BitVI precision from ten to two bits worsens accuracy while improving predictive density and calibration error.

## A decision test

Fix a tolerated loss in one named metric. Learn the information threshold on one dataset, freeze it, then compare selected precisions on other datasets against a fixed bit-count rule and Fisher trace. Report missed violations and needless extra bits. Figure 8 (p. 9) leaves that threshold hypothetical. The [chair](https://openreview.net/forum?id=5o52SL4jFx&noteId=1ZQ4gR3tyq) reports unchanged ratings and recommends rejection. The cited rebuttal, reviewer follow-ups and a Llama experiment mentioned by the chair are absent from this archived material.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [TqgN](https://openreview.net/forum?id=5o52SL4jFx&noteId=Ohb53QGXkC) | 70 | substantive | Constructs a two-cell example that tests the interpretation of the discarded entropy. A concrete conceptual check. |
| [XDBQ](https://openreview.net/forum?id=5o52SL4jFx&noteId=ghQ7nnqsac) | 70 | substantive | Identifies exponent merging as a possible cause of the apparent threshold and inspects the simpler initialization. |
| [TfeA](https://openreview.net/forum?id=5o52SL4jFx&noteId=UrJhcWVHhm) | 70 | substantive | Identifies bit width as a common driver of entropy and error and proposes within-width prediction instead. |

<!-- checked pages=1-36 reviews=all discussion=all -->
