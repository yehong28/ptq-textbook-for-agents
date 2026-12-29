# RPTQ · Figures 4 and 7, clustering sensitivity

Page 9 image (workspace file `ptq/inbox/figure-queue/RPTQ-p009.png`) · [Source PDF](https://arxiv.org/pdf/2304.01089v4#page=9) · [arXiv 2304.01089v4](https://arxiv.org/abs/2304.01089v4) · [Original notes](../../papers/RPTQ.md)

**Both captions omit a plotted cluster count.** Figures 4 and 7 on p. 18 (workspace file `ptq/inbox/figure-queue/RPTQ-p018.png`) show six x positions, 1, 2, 4, 8, **16** and 32 clusters. The y-axis is perplexity, lower is better. Scales vary by panel. The authors vary one reorder location R1 through R5 at a time under W16A4, with other reorders fixed (§5.4). WIKI, PT and C4 denote WikiText-2, Penn Treebank and C4.

**Figure 4.** Stars in blue, orange and green denote OPT-1.3B on WIKI, PT and C4. Circles in red, purple and brown denote OPT-6.7B on those datasets. The large gains generally occur between one and two or four clusters, especially at R1 and R4 for the larger model. At R4 several one-cluster values run off the top. At R2 the purple OPT-6.7B PT series turns upward after about four clusters. The chosen settings are 32 for R1/R4/R5 and four for R2/R3, with per-head reordering cost motivating the latter. The plot itself does not label calibration size.

**Figure 7.** Rows (a,b) pair OPT-6.7B at 128 and 256 calibration samples. Rows (c,d) pair OPT-13B at the same sizes. Colors now mean WIKI (blue), PT (orange) and C4 (green). Approximate visual readings at 32 clusters follow.

| Model | Reorder | Dataset | 128 samples | 256 samples |
|---|---|---|---|---|
| OPT-6.7B | R2 | PT | 15.8 | 15.5 |
| OPT-13B | R2 | PT | 16.4 | 15.3 |
| OPT-13B | R2 | C4 | 14.7 | 15.0 |
| OPT-13B | R3 | PT | 18.2 | 15.3 |

For OPT-13B at 128 samples, R3 PT worsens from about 15 at four clusters to over 18 at 32. Doubling the sample count greatly reduces that rise. R2 C4 offers a counterexample to a universal improvement. No uncertainty bands or additional sample sizes establish convergence. Appendix A.5 treats limited calibration coverage as a hypothesis.
