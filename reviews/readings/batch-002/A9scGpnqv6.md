# HeteroQuant — Resolving Expert Heterogeneity in MoE Quantization via Targeted Calibration

Coverage | Paper: pp. 1–14, all extracted text including references and appendices. Some table checkmarks are disordered in extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · A9scGpnqv6](https://openreview.net/pdf?id=A9scGpnqv6) · [Reject](https://openreview.net/forum?id=A9scGpnqv6&noteId=BfHWkXGg0X)

## An expert worth preserving may already be well calibrated

[Figures 1–2, p. 2](https://openreview.net/pdf?id=A9scGpnqv6#page=2) offer two reasons to depart from uniform sampling. Some experts fire mainly on code, and pruning a tenth of the high-ranked Mixtral experts hurts ARC much more than removing the low-ranked tenth. The proposed optimization target is the **choice of calibration examples**. [§3.2, p. 5](https://openreview.net/pdf?id=A9scGpnqv6#page=5) uses DSPy and DeepSeek to make prompts, then the target model generates responses. [Equations 7–12, pp. 6–7](https://openreview.net/pdf?id=A9scGpnqv6#page=6) combine inverse powers of the experts’ mean AlphaQ indices with the normalized mass routed to each expert. [Equations 13–17, p. 7](https://openreview.net/pdf?id=A9scGpnqv6#page=7) greedily reject any sequence too similar to an already retained routing profile. The endpoint is 128 examples from a pool of 512 sequences of 4,096 tokens.

[Table 1, p. 8](https://openreview.net/pdf?id=A9scGpnqv6#page=8) supports a useful empirical observation. The complete W4A4R16 pipeline wins each of the three eight-task means. [Table 4, p. 14](https://openreview.net/pdf?id=A9scGpnqv6#page=14) supplies an R8 result only on OLMoE, 63.93 against EAQuant at 61.58. Neither result identifies which step produced the gains.

## Where each reviewer would intervene

- [hcdr](https://openreview.net/forum?id=A9scGpnqv6&noteId=Yg09xqjpnB) accepted that the problem matters and liked the training-free setup. The generic max-based calibration example in [§3.1, p. 4](https://openreview.net/pdf?id=A9scGpnqv6#page=4) gives little guidance on the actual dynamic per-token activation scales in [§4.1, p. 8](https://openreview.net/pdf?id=A9scGpnqv6#page=8). Which stored statistics change with calibration? Trace the values through expert smoothing and channelwise maximum scale merging. Freeze each in turn, rerun several quantizers and compare routing frequency, balanced sampling and diversity alone on the same candidates. A fixed final sample count omits generation, spectral analysis and routing passes. This reviewer also requested threshold, pool-size, precision, architecture and variance checks.
- [xw6D](https://openreview.net/forum?id=A9scGpnqv6&noteId=fBClsxpnAs) gave a useful algebra check. Dividing each nonzero layer vector by a positive constant leaves its cosine with another vector unchanged. The mean over layers gives equal weight. Equation 13 therefore needs a separate numerical justification. A fixed threshold may exhaust the pool before 128 acceptances. Record that frequency, the fallback, γ, τ, ε, generation configuration and seeds. Include EBSS and domain-balanced controls, costs by stage and direct sensitivity measurements. The reviewer also caught the abstract’s 5.09. Recomputing the eight Qwen cells gives 64.1375 versus 59.245 for EAQuant and 61.0325 for QuaRot. The printed means differ by 4.89 and 3.11. Some individual cells favor competitors, including Mixtral BoolQ and WikiText perplexity.
- [zTkM](https://openreview.net/forum?id=A9scGpnqv6&noteId=0vhhMJv4oH) valued the change in optimization target but wanted a clear distinction from bit allocation and routing balance, precise notation and evidence of actual routing coverage. Topic entropy in [Figure 4, p. 5](https://openreview.net/pdf?id=A9scGpnqv6#page=5) and examples in [Appendix A, p. 13](https://openreview.net/pdf?id=A9scGpnqv6#page=13) cannot show the lower tail of expert token counts. More damaging, [Table 2, p. 9](https://openreview.net/pdf?id=A9scGpnqv6#page=9) uses six OLMoE tasks. It drops both GSM8K and C-Eval. On Qwen these two alone supply 27.99 of the 39.14 summed points gained over EAQuant. The reviewer cites two different baselines for these cells. Against EAQuant throughout, the six-task gain averages only 1.86 points.

## What to test before claiming a mechanism

The [chair](https://openreview.net/forum?id=A9scGpnqv6&noteId=6VhijjArQh) emphasized the candidate pool, total cost and marginal value of expert exposure. There is no archived rebuttal. Table 2 does give conditional ablations. On its six-task subset removing scoring drops 69.17 to 68.12, removing filtering gives 68.69, and removing generation gives 68.68. Removing filtering also *improves* WikiText perplexity from 10.33 to 10.18. A fair next test would repeat those contrasts on the tasks responsible for the headline gain with matched pools and backends.

For a cheaper test, stratify experts by current token exposure and randomly add a fixed number of routed tokens within strata. Refit only the stored quantities identified above. Rank held-out loss reduction per token against AlphaQ, pruning damage and current reconstruction error separately. High damage with a flat response to more data is evidence for protecting an expert by some other means. It is poor evidence for spending the next calibration token on it.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hcdr](https://openreview.net/forum?id=A9scGpnqv6&noteId=Yg09xqjpnB) | 60 | substantive | Asks whether the expert proxy predicts marginal benefit from additional data. No measured correlation supplied by the reviewer. |
| [xw6D](https://openreview.net/forum?id=A9scGpnqv6&noteId=fBClsxpnAs) | 70 | substantive | Checks invariance of cosine to rescaling and counts the extra candidates omitted from the equal-budget argument. Two independently checkable criticisms. |
| [zTkM](https://openreview.net/forum?id=A9scGpnqv6&noteId=0vhhMJv4oH) | 60 | substantive | Distinguishes expert coverage from topic diversity and asks what differs from allocation or balancing. Direct routing verification remains open. |

<!-- checked pages=1-14 reviews=all discussion=all -->
