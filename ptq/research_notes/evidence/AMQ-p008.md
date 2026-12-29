# AMQ · Figure 11, six-seed search frontiers

Page 8 image (workspace file `ptq/inbox/figure-queue/AMQ-p008.png`) · [Source PDF](https://arxiv.org/pdf/2509.12019v1#page=8) · [arXiv 2509.12019v1](https://arxiv.org/abs/2509.12019v1) · [Original notes](../../papers/AMQ.md)

**Six search seeds are shown for Llama 2 7B.** The horizontal axis is average weight precision in bits. The vertical axis is C4 validation perplexity, lower is better. Each additional iteration budget extends the range for which all six seeds found a candidate. Markers are spaced approximately 0.2 bits apart.

| Iteration and color | Supported bits ≈ | Widest shaded band at ≈ bits | Full band height ≈ PPL |
|---|---|---|---|
| 10, coral | 2.4–3.6 | 3.4 | 0.74 |
| 20, blue | 2.4–3.8 | 3.8 | 0.45 |
| 50, teal | 2.4–4.0 | 2.8 | 0.35 |
| 200, burnt orange | 2.4–4.2 | 2.4 | 0.30 |

**How to read these estimates.** I measured vertical widths between paired vertices of the shaded PDF polygons using the labeled grid spacing of about 17.7 PDF points per PPL unit. The early band near 2.4 bits is also broad, about 0.67 PPL at iteration 10. Neither the caption nor §5.3 specifies the statistic used for the band. These heights should stay separate from estimates of variance or confidence intervals.

At the shared 3.4-bit point the shaded width falls from roughly 0.74 to 0.42, 0.08 and 0.04 PPL. The decline is uneven elsewhere. At 3.0 bits the width increases between iterations 10 and 20. At 2.8 bits the iteration-50 central curve is slightly lower than iteration 200. Empty high-bit positions early on indicate incomplete seed coverage. They tell us nothing about performance there.
