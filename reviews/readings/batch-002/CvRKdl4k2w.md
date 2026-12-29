# OffQ — Taming Structured Outliers in LLM Quantization by Offsetting

Coverage | Paper: pp. 1–21, all extracted text including references | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CvRKdl4k2w](https://openreview.net/pdf?id=CvRKdl4k2w) · [Reject](https://openreview.net/forum?id=CvRKdl4k2w&noteId=lolcg16XZ9)

## Which part of the transform is special

[Sections 3–4, pp. 3–5](https://openreview.net/pdf?id=CvRKdl4k2w#page=3) assume a recurring high-norm direction plus smaller noise. After folding RMSNorm scaling, the largest absolute coordinate picks one spiky token per sequence even when token norms are similar. PCA of their uncentered second moment concentrates the direction. The method assigns one dominant coordinate per group. A Hadamard transform with constant first row then adds that coordinate divided by the square root of group size to every output in the group. Translation preserves the group's range. Whether an actual zero point preserves the translated values also depends on its representation, precision and clipping.

[Figure 2 and §4.3, pp. 5–6](https://openreview.net/pdf?id=CvRKdl4k2w#page=5) distinguish the shared residual-stream basis, post-RoPE key handling and down-projection inputs selected by absolute maxima. [Table 2, p. 7](https://openreview.net/pdf?id=CvRKdl4k2w#page=7) changes the token sample for PCA, worsening Llama-3-8B perplexity from 6.98 to 8.27 with all tokens. The alternate partially random rotation keeps the constant first row. It tests the remaining basis, leaving the presence of the offset untested. [Figure 3 and Table 3, p. 8](https://openreview.net/pdf?id=CvRKdl4k2w#page=8) also separate group size from rotation quality on two models. [Table 4, p. 9](https://openreview.net/pdf?id=CvRKdl4k2w#page=9) times real A100 vLLM kernels, whereas [p. 10](https://openreview.net/pdf?id=CvRKdl4k2w#page=10) attributes reported quality to fake quantization.

## Why the votes split

- [QpSr](https://openreview.net/forum?id=CvRKdl4k2w&noteId=0zHssvk7sl) liked the new objective but wanted an inexpensive detector, independent high-precision retention at matching cost, a hybrid and stress tests when one direction is inadequate. [Table 16 in the answer](https://openreview.net/forum?id=CvRKdl4k2w&noteId=quE19CtDol) reveals a better result than a single overall win. On Llama-3-70B per-channel maxima even edge PCA 3.86 to 3.88, whereas Qwen2.5-7B goes from 4,432.13 to 7.66 with PCA. Both calibrations reportedly took 76 seconds on Llama-3-8B. The authors fix G128 empirically and invoke common direction across competing tokens. Multiple outlying coordinates can still span one direction. Multiple independent directions remain a different stress test.
- [The same answer, Table 17](https://openreview.net/forum?id=CvRKdl4k2w&noteId=quE19CtDol) gives 7.92 with 32 BF16 activations and INT4 weights versus 6.98 for OffQ, then 6.96 retaining matched weight columns too. Changing rotation, group size and stored bits makes this poor evidence of the isolated sharing cost. The hybrid remains undefined. After an [early score note](https://openreview.net/forum?id=CvRKdl4k2w&noteId=SNJDUgIF6p) and [invitation to revisit](https://openreview.net/forum?id=CvRKdl4k2w&noteId=OqYdeIk3M6), [QpSr maintained the score](https://openreview.net/forum?id=CvRKdl4k2w&noteId=JLVOoPss4H) and raised low-rank alternatives. [The authors](https://openreview.net/forum?id=CvRKdl4k2w&noteId=xK3B3fckLZ) pointed to standard PCA and requested specifics.
- [4QpV](https://openreview.net/forum?id=CvRKdl4k2w&noteId=WkjUydZoFb) challenged unequal activation grouping in Table 1, transfer beyond older architectures, post-norm folding and microscaling prior art. [The answer](https://openreview.net/forum?id=CvRKdl4k2w&noteId=zGceJbMpHQ) supplied per-token and matched G128 tables. On Llama-3.2-1B grouped OSTQuant actually wins 11.91 to 12.32. The Gemma4 workaround replaces PCA with a permutation and fuses Hadamard into the quantization kernel. [4QpV announced an increase](https://openreview.net/forum?id=CvRKdl4k2w&noteId=rARD7IaJQP), especially crediting the expanded comparison, and [the authors](https://openreview.net/forum?id=CvRKdl4k2w&noteId=9s7YyBM2kf) acknowledged the kernel requirement. This is evidence of a changed judgment even without a visible score history.
- [XvaS](https://openreview.net/forum?id=CvRKdl4k2w&noteId=QcuB5Mdrm0) challenged permutation novelty, the visualization and Appendix C's activation accounting. [The authors](https://openreview.net/forum?id=CvRKdl4k2w&noteId=Ot8tKdtw7n) credited DuQuant, reported an added visualization and corrected the cache claim after inspecting implementations. Do not reuse [Appendix C, p. 19](https://openreview.net/pdf?id=CvRKdl4k2w#page=19) as evidence of extra KV constraints. The new MXFP4 comparison pays another 0.125 activation bits for offsets. NVFP4 remains open.

## What to carry forward

The [chair](https://openreview.net/forum?id=CvRKdl4k2w&noteId=PpyVNEMw57) rejected despite two favorable ratings, citing component attribution, novelty, corrected comparisons and unclear kernel costs. Keep the detector crossover. Measure directional rank and channel sparsity separately, then predict where magnitude selection suffices. To isolate offset value, fix PCA, assignment, group size and quantizer, vary only whether the dominant row is constant, and replay the deployed zero-point arithmetic. Equation 2 describes an integer zero point while the rebuttal invokes BF16 offsets. Log reconstruction and clipping under both conventions.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [QpSr](https://openreview.net/forum?id=CvRKdl4k2w&noteId=0zHssvk7sl) | 70 | substantive | Contrasts detection with direct protection at equal cost and asks when a single extreme direction defeats the objective. |
| [4QpV](https://openreview.net/forum?id=CvRKdl4k2w&noteId=WkjUydZoFb) | 70 | substantive | Checks inconsistent activation grouping, post-norm folding and relevant microscaling work. Returns to prior art in discussion. |
| [XvaS](https://openreview.net/forum?id=CvRKdl4k2w&noteId=QcuB5Mdrm0) | 60 | substantive | Questions permutation credit and traces activation accounting to the appendix. The novelty judgment alone would be weaker. |

<!-- checked pages=1-21 reviews=all discussion=all -->
