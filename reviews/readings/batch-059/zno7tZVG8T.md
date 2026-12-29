# Extreme composite compression of large language models through joint optimization
Coverage | Paper: archived extracted text pp. 1–13 of 13 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=zno7tZVG8T) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=zno7tZVG8T&noteId=ZtZGEuPvAM)

## When joint fitting depends on refreshing the support

[Equations 6–8](https://openreview.net/pdf?id=zno7tZVG8T#page=4) move a mask into the reconstruction objective while fitting an invertible transform across activations and quantized weights. For a static pruner the mask stays fixed. For learned row sparsity, [Section 3.3](https://openreview.net/pdf?id=zno7tZVG8T#page=6) reorders weights each iteration as the transform changes their importance. This distinction matters. Even a fixed mask changes the optimum for clipping. A learned mask adds a second problem of stale rankings.

[Table 1](https://openreview.net/pdf?id=zno7tZVG8T#page=7) shows Llama 2 13B at two bits, 75% sparsity and group size 128 moving from 31.77 to 37.69 average accuracy with joint Wanda, then to 40.80 with AffineQuant. The headline 9.03 points bundles both differences and leaves a large gap to 68.13. [Table 5](https://openreview.net/pdf?id=zno7tZVG8T#page=9) contains a reversal on OPT-6.7B with Wanda, from 49.98 to 48.90. [Table 6](https://openreview.net/pdf?id=zno7tZVG8T#page=10) gives a strong 70B perplexity recovery under DSnoT, from 102.67 to 23.26, still well above 4.42.

## Reading a useful objection with a wrong number

- [Ktof](https://openreview.net/forum?id=zno7tZVG8T&noteId=LJUd2IpCa3) identifies the strongest interaction. [Table 4](https://openreview.net/pdf?id=zno7tZVG8T#page=8) takes Llama 2 13B from 411.18 mean perplexity without reordering to 13.44 with it at two bits and 50% sparsity. The reviewer's sequential Wanda 13.56 is absent. Table 3 gives 12.26 and a different pruning rule. The within-Table 4 contrast survives. The between-table contrast cannot estimate the causal effect of joint fitting. The reviewer also asks exactly which inputs enter Equation 9, how ties and reordering work and what the reported sparsity parameter of five means.
- [DcjF](https://openreview.net/forum?id=zno7tZVG8T&noteId=W3fZB1gMOW) asks for evidence of error amplification and GPU throughput. [Figures 1–2](https://openreview.net/pdf?id=zno7tZVG8T#page=5) compare final feature errors. To identify amplification, decompose residuals before and after pruning on the same examples and measure the cross-term between them. The squared Frobenius norm sums elementwise squared deviations.
- [4cJU](https://openreview.net/forum?id=zno7tZVG8T&noteId=w06E0vxuHJ) asks about gentler 5–20% sparsity, other low-bit quantizers, single-method controls and latency. [kMbv](https://openreview.net/forum?id=zno7tZVG8T&noteId=Q44SGDeoEj) adds the missing mask cost and harder tasks. With a raw bitmap, half-density two-bit weights cost two bits per original element before scales or transforms. At that rate a dense two-bit competitor is indispensable.

There is no rebuttal. The [chair](https://openreview.net/forum?id=zno7tZVG8T&noteId=8pYgpwILuE) retains novelty, evaluation and gain concerns. One more check follows from [Equation 1](https://openreview.net/pdf?id=zno7tZVG8T#page=3) and [Figure 4](https://openreview.net/pdf?id=zno7tZVG8T#page=13). For an in-range integer zero point, dequantizing the code for zero yields zero. A dense transform can mix previously masked entries, and a nonzero integer code can still represent real zero. Log support after masking, transformation, integer encoding and dequantization separately before attributing lost sparsity to the zero point. Cross frozen versus refreshed rankings with joint versus sequential fitting under one transform, pruner, compute budget and packed format.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [DcjF](https://openreview.net/forum?id=zno7tZVG8T&noteId=W3fZB1gMOW) | 60 | mixed | Distinguishes the amplification claim from final quality and asks for throughput. The norm question contributes little. |
| [4cJU](https://openreview.net/forum?id=zno7tZVG8T&noteId=w06E0vxuHJ) | 60 | substantive | Proposes a lower-sparsity regime and single-method comparisons. Parameter counts need translation to bytes. |
| [Ktof](https://openreview.net/forum?id=zno7tZVG8T&noteId=LJUd2IpCa3) | 70 | substantive | Uses a specific ablation to challenge attribution and asks how the metric updates masks. The cross-table comparator is inaccurate. |
| [kMbv](https://openreview.net/forum?id=zno7tZVG8T&noteId=Q44SGDeoEj) | 60 | substantive | Connects mask overhead to a dense alternative and requests harder tasks. No concrete packing estimate. |

<!-- checked pages=1-13 reviews=all discussion=all -->
