# SmoothGPTQ — Optimizing Diagonal Scaling for GPTQ Weight-Activation Quantization

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=1AFucgFgEv#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=1AFucgFgEv) · [Chair](https://openreview.net/forum?id=1AFucgFgEv&noteId=tXQKYzthzn) · [Reject](https://openreview.net/forum?id=1AFucgFgEv&noteId=a7b6tOQDN6)

## What part of the theory must change a decision?

Before multiplication one can shrink a feature in the activations and enlarge its corresponding weights by the same factor. This preserves the unquantized answer and changes rounding on both sides. If GPTQ compensates for predictable weight error, should a channel’s scale reflect its full activation energy or only what other features cannot predict?

Equations 8–10 (p. 5) model the weight contribution with squared Cholesky pivots of the activation second moment and the activation contribution with rescaled weight energy. Convexity in log-scales holds for the resulting high-resolution approximation. Uniqueness requires removing redundant common scales and satisfying the conditions of Proposition E.1 (p. 24). Neither result guarantees optimal four-bit model quality. Scale selection separates by group even though GPTQ feedback still crosses group boundaries (pp. 6, 13). The empirical procedure uses finite stochastic optimization and averages its final 200 steps (pp. 25–26).

On Llama-3.1-8B-Instruct, the six-bit layer-20 output projection nearly halves held-out error (§D.1, p. 17). At four bits and group size 32, full-model KL falls from 0.154212 for GPTQ to 0.111854 (Table 4, p. 9). With whole-vector scales at two and three bits, the optimized version loses to GPTQ (Table 3, p. 8). Appendix D.3 also changes the grid and arithmetic, complicating any direct attribution to grouping.

## The control that removed the new ingredient

- [6a6X](https://openreview.net/forum?id=1AFucgFgEv&noteId=gQasVNOg9g) asked for the same optimizer and calibration using ordinary marginal energies. In [Table C of the reply](https://openreview.net/forum?id=1AFucgFgEv&noteId=5I35tm59bQ), six of seven mean local errors agree to the displayed precision. Query error differs by only 4.3 versus 4.4 in units of 10⁻³. Both alternatives still use GPTQ to quantize. Thus the value of optimizing scales is much better supported than the incremental value of the new coefficients for this model. Table D shows energy of the dropped product of rounding errors at only 0.76–1.3% of grouped four-bit MSE. This does not measure the signed interactions with the other errors.
- [j15L](https://openreview.net/forum?id=1AFucgFgEv&noteId=Std5PVDhaf) questioned clipping, calibration, model diversity and cross-format claims. The whole-vector down projection’s measured error is only 0.5075 times its prediction (Table 1). [Clipping data](https://openreview.net/forum?id=1AFucgFgEv&noteId=Zs5pfy8QiI) show fewer than 0.001% of its weights clipped. The authors suggest that many activation values concentrate near zero inside the central bin. Testing their actual conditional error variance would strengthen this explanation. [Recalibration](https://openreview.net/forum?id=1AFucgFgEv&noteId=Cbk2Sp0aJg) improves several results but costs 1.51 points on 1B. The [follow-up](https://openreview.net/forum?id=1AFucgFgEv&noteId=KZ07qdcJeY) asks for [highlighted revisions](https://openreview.net/forum?id=1AFucgFgEv&noteId=L29CvsjDBe) without revising the scientific judgment.
- [5NVJ](https://openreview.net/forum?id=1AFucgFgEv&noteId=LUZFPkO4gz) challenged novelty relative to WaterSIC and OmniQuant and wanted larger and stronger comparisons. [The distinction](https://openreview.net/forum?id=1AFucgFgEv&noteId=fYmUsnJ1Si) is a joint bounded integer format with compensation on the weight side. The original 70B table does exist, but every competing quantizer there uses NVFP4 (p. 15). [New INT4-G32 evaluations](https://openreview.net/forum?id=1AFucgFgEv&noteId=tjkJW3fpoh) put SmoothGPTQ at 76.00 against OmniQuant+GPTQ at 72.93 and WUSH+GPTQ at 76.28. The reply references additional architectures and timing in a revision unavailable here.

## How to teach this rejection

The [chair](https://openreview.net/forum?id=1AFucgFgEv&noteId=tXQKYzthzn) emphasized a persistent low rating and exposition. The sharper scientific lesson comes from the ablation. A proxy can misestimate absolute loss yet choose useful scales. A theoretically better coefficient can predict loss more faithfully yet barely change those choices. Evaluate both prediction and the downstream cost of choosing the simpler rule, especially where the two rules produce substantially different scales.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [j15L](https://openreview.net/forum?id=1AFucgFgEv&noteId=Std5PVDhaf) | 60 | substantive | Presses on clipping and calibration under a different format. The request for revision highlighting adds little evidence of process. |
| [6a6X](https://openreview.net/forum?id=1AFucgFgEv&noteId=gQasVNOg9g) | 70 | substantive | Isolates the statistic by fixing the optimizer and calibration and substituting marginal energy. The reply makes the near-tie checkable. |
| [5NVJ](https://openreview.net/forum?id=1AFucgFgEv&noteId=LUZFPkO4gz) | 60 | substantive | Names competing compensation and learned quantization approaches. The broader requests for scale give less evidence about how the comparison was chosen. |

<!-- checked pages=1-29 reviews=all discussion=all -->
