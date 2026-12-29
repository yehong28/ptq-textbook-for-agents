# Q-Palette · Figure 3, matched bit budgets

Page 6 image (workspace file `ptq/inbox/figure-queue/Q-Palette-p006.png`) · [Source PDF](https://arxiv.org/pdf/2509.20214v2#page=6) · [arXiv 2509.20214v2](https://arxiv.org/abs/2509.20214v2) · [Original notes](../../papers/Q-Palette.md)

**All 12 shared TCQ points favor TCQ-ALL.** Red circles denote the full trellis-coded pool, blue the restricted 2/3/4-bit TCQ pool and cyan the restricted 2/3/4-bit VQ pool. The x-axis is mixed-scheme weight bitwidth under a memory constraint. The y-axis is WikiText-2 perplexity for Llama 3.1 8B, lower is better. FP16 is the dashed horizontal reference labeled 5.61. The restricted TCQ pool is constructed by the authors, as explained on p. 7.

| Approximate bitwidth | TCQ-ALL ≈ | TCQ-2,3,4 ≈ | VQ-2,3,4 ≈ |
|---|---|---|---|
| 2.375 | 7.25 | 7.52 | absent |
| 2.500 | 7.00 | 7.17 | absent |
| 2.625 | 6.79 | 6.95 | 8.11 |
| 3.000 | 6.28 | 6.38 | 6.91 |
| 3.125 | 6.18 | 6.25 | 6.64 |
| 3.500 | 5.96 | 6.08 | 6.31 |
| 3.750 | 5.87 | 6.00 | 6.17 |

Projected onto the PDF grid, marker centers are spaced at 0.125-bit intervals. All 10 three-way comparisons from 2.625 through 3.750 have the same order. The narrowest gap between the two TCQ sets is about 0.07 PPL at 3.125 bits. No marker has a printed numerical score or uncertainty bar. The table selects representative points from [all recovered estimates](plot_estimates.csv). There is no measured comparison between markers. The bit coordinate alone cannot establish matching wall-clock latency or identical packed sizes.
