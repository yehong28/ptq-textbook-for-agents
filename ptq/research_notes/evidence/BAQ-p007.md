# BAQ · Figure 1, the gap to three-bit GPTQ

Page 7 image (workspace file `ptq/inbox/figure-queue/BAQ-p007.png`) · [Source PDF](https://arxiv.org/pdf/2506.05664v1#page=7) · [arXiv 2506.05664v1](https://arxiv.org/abs/2506.05664v1) · [Original notes](../../papers/BAQ.md)

**BAQ at roughly two bits never catches GPTQ at three bits on either plot.** Both panels use OPT model size on the x-axis and weight-only quantization. On the logarithmic WikiText2 perplexity axis, lower is better. Blue, orange, green and red denote GPTQ-2, BAQ-2, GPTQ-3 and RTN-16. On the linear ARC-Easy accuracy axis, higher is better. The same colors now mean RTN-16, GPTQ-3, BAQ-2 and GPTQ-2.

| OPT size | BAQ average bits, Table 1 | BAQ PPL, Table 1 | GPTQ-3 PPL ≈ | BAQ ARC %, Table 1 | GPTQ-3 ARC % ≈ |
|---|---|---|---|---|---|
| 125M | 2.05 | 460.76 | 53.9 | 30.18 | 36.2 |
| 350M | 2.08 | 915.45 | 33.8 | 31.23 | 36.9 |
| 1.3B | 2.08 | 253.64 | 21.0 | 33.86 | 46.2 |
| 2.7B | 1.92 | 282.47 | 16.9 | 32.11* | 48.2 |
| 6.7B | 2.07 | 52.71 | 14.9 | 43.16 | 53.4 |
| 13B | 2.00 | 40.18 | 11.6 | 43.86 | 56.8 |
| 30B | 1.95 | 31.05 | 10.3 | 48.60 | 59.7 |

**Derived from the PDF paths.** GPTQ-3 values are rounded estimates from the gridline spacing and colored polylines. The smallest perplexity ratio is still about 3.0× at 30B, and the smallest accuracy gap is about 5.7 pp at 350M. At 6.7B, 13B and 30B the ARC gaps are about 10–13 pp. The figure supports a gain over GPTQ-2, with materially different absolute quality from GPTQ-3.

**Conflict at 2.7B.** The green point in (b) implies about 34.74%, while both Table 1 and the discussion on p. 8 give 32.11%. Preserve the discrepancy. The other six BAQ ARC points agree with the table to rounding. The p. 7 setup uses 128 C4 segments of 2,048 tokens on one A100 80 GB.
