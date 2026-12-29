# AQLM · Figure 4, initialization at matched steps

Page 15 image (workspace file `ptq/inbox/figure-queue/AQLM-p015.png`) · [Source PDF](https://arxiv.org/pdf/2401.06118v4#page=15) · [arXiv 2401.06118v4](https://arxiv.org/abs/2401.06118v4) · [Original notes](../../papers/AQLM.md)

**The x-axis is labeled Steps.** Appendix E (pp. 14–15) calls these training iterations and does not specify that each equals a beam-search update. Compare matched plotted steps. The vertical axis is mean squared error on a logarithmic scale, lower is better. Orange-red is random code initialization and green is residual K-means.

The experiment quantizes the self-attention query projection in block 10 of Llama 2 70B. Two 12-bit code indices per group of eight consecutive weights give 3 bits per weight before overhead. This differs from the 7B fine-tuning experiment in Table 7.

| Plotted step | Random MSE ≈ | Residual K-means MSE ≈ |
|---|---|---|
| 250 | 0.0095 | 0.00082 |
| 500 | 0.0060 | 0.00073 |
| 1,000 | 0.0040 | 0.00067 |
| 1,500 | 0.0034 | 0.00066 |
| ≈2,000 | 0.0032 | 0.00065 |

These are visual estimates from the decade gridlines. The [PDF paths](plot_estimates.csv) end around step 1,996, a little short of the 2,000 tick. Residual K-means reaches below 0.001 around step 220. Random initialization stays above 0.003 throughout the displayed range. The final residual K-means loss is about one fifth of random. The plot does not count initialization wall time, specify uncertainty across seeds or measure end-to-end model perplexity.
