# BAQ · Figure 2, bit allocation for OPT-2.7B

Page 8 image (workspace file `ptq/inbox/figure-queue/BAQ-p008.png`) · [Source PDF](https://arxiv.org/pdf/2506.05664v1#page=8) · [arXiv 2506.05664v1](https://arxiv.org/abs/2506.05664v1) · [Original notes](../../papers/BAQ.md)

**The mode is 2 bits, with visible neighbors at 1 and 3 bits.** The blue bars form a single histogram. The x-axis encodes assigned rate in bits per element. The y-axis is linear count with a 10⁸ multiplier and 0.5 × 10⁸ per grid interval. The prose calls 2 bits minimal, although the plot includes smaller widths.

| Bits | Estimated count from the PDF rectangles |
|---|---|
| 0 | 3.3 million |
| 1 | 22 million |
| 2 | 230 million |
| 3 | 25 million |
| 4 | 2.8 million |
| 5 | 0.45 million |
| 6 | 0.11 million |
| 7–8 | Two positive slivers, each below 0.02 million |

The 0- and 4-bit bars are small. Widths 5–8 are too short to resolve reliably on the saved PNG. The PDF has nine distinct blue rectangles. Their heights divided by the vertical grid interval of about 18.528 PDF points, then multiplied by 50 million, yield the estimates. The smallest heights are especially sensitive to coordinate rounding.

**Consistency check.** The bars imply about 283 million entries, 81% at two bits and a count-weighted mean near 2.01 bits. [Table 1 on p. 7](BAQ-p007.md) reports 1.92 for OPT-2.7B. A common multiplicative error in counts would leave that mean unchanged. The paper describes all weights and structured allocation per column. Ask which tensors and weighting scheme each summary includes before treating the histogram as model-wide. A pooled histogram alone cannot establish the layer-specific relation asserted in the caption.
