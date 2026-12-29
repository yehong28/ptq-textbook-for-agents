# RTAQ — Reasoning Termination-Aware Quantization for Mixture-of-Experts Architecture

Coverage | Paper: pp. 1–23, all extracted text including references and appendices. Equations and table columns are partly fragmented in extraction | Reviews: 3/3 | Discussion: 13/13 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · edcnWg2WAV](https://openreview.net/pdf?id=edcnWg2WAV) · [Accept](https://openreview.net/forum?id=edcnWg2WAV&noteId=YU1IwSVZwS)

## Detecting the small component behind a rare event

RTAQ asks whether preserving experts that often fire just before `</think>` helps compressed MoEs reach an answer. [Eqs. 6–11, pp. 4–6](https://openreview.net/pdf?id=edcnWg2WAV#page=4) select experts active at ≥80% of these positions on successful traces, pin them to eight levels and allocate three to six levels elsewhere. [Figure 5, p. 9](https://openreview.net/pdf?id=edcnWg2WAV#page=9) controls for the preceding token. About 83% of the chosen experts fire at closing positions, 41% at other newlines and 5–7% in ordinary reasoning. It establishes enrichment. Success-conditioned sampling still leaves the cause of failure open.

[Appendices C–F, pp. 15–23](https://openreview.net/pdf?id=edcnWg2WAV#page=15) describe histogram-based weighted scalar fitting, a special symmetric ternary case, assignment with GPTQ compensation, affine refitting and expert output gain. The ideal 2-bit budget on ordinary experts becomes 2.0218 logical bits with 223 of 10,240 pinned on Qwen3.6, approximately 2.053 including affine terms before packing. [Table 1](https://openreview.net/pdf?id=edcnWg2WAV#page=7) reports the strongest quantized averages on three models, yet the abstract's claim that most errors are failures to close needs a different denominator.

## What reviewers extracted from the authors

- [aPXz](https://openreview.net/forum?id=edcnWg2WAV&noteId=GkpPQAWJOu) asked for marker emission, EOS, truncation, cyclic loops and accuracy given closure, plus restoration against matched controls and physical storage. [The reply](https://openreview.net/forum?id=edcnWg2WAV&noteId=JdvolSuZQ7) reports 2.10 physical bits by default and beats GSQ 71.3 to 66.4 at 2.125 bits on Qwen3.6 LiveCodeBench. GPTQ closes 75.3% and reaches EOS 72.5%, contradicting the universal language on p. 1. Its accuracy on closures is 64.2 versus 79.8 BF16. On Nemotron most degradation survives closure. [Blocking the selected experts in BF16](https://openreview.net/forum?id=edcnWg2WAV&noteId=S6fIjV9iIu) cuts GPQA closure from 98% to 60%, whereas two frequency-matched random sets leave it near 98%. At 2.02 bits, protecting the set cuts loops from 14.0% to 9.4% on Qwen LiveCodeBench. This supports a functional role, with direct marker logits still unreported.
- [12fp](https://openreview.net/forum?id=edcnWg2WAV&noteId=YF1uwu0GPo) challenged selection bias, attribution to pinning versus final correction, equations, data separation and baseline claims. [Paired failures](https://openreview.net/forum?id=edcnWg2WAV&noteId=FSSXwVtYLV) give a sobering check. Of 113 BF16-correct responses lost by GPTQ on LiveCodeBench, 53 lacked closure. Forcing closure at BF16 length rescues 21 of 51 eligible failures. That 41% conditional rescue represents 21 of 113 original losses. The extra row labeled injected lacks a clear protocol.
- [The same reviewer's factorial test](https://openreview.net/forum?id=edcnWg2WAV&noteId=hyDBQN2GH2) gives 63.36 accuracy with neither component, 65.4 with pinning, 69.72 with correction and 70.2 with both. Against random, frequency or Fisher pinning, paired accuracy p-values are 0.49, 0.56 and 0.10. Closure comparisons reach significance against random and Fisher, with p=0.06 against frequency. [12fp held the score](https://openreview.net/forum?id=edcnWg2WAV&noteId=grnFeliPy3). [The final reply](https://openreview.net/forum?id=edcnWg2WAV&noteId=6f9yhUTrqf) highlighted the much stronger gain at 1.63 bits, 22.7 to 34.6. That establishes an important change of regime.
- The [equation correction](https://openreview.net/forum?id=edcnWg2WAV&noteId=hyDBQN2GH2) matters for reproduction. Sum squared coordinate products, replacing the squared inner product in Eqs. 10, 32 and 33. Penalize log₂ K, replacing K in Eq. 35. [Further clarification](https://openreview.net/forum?id=edcnWg2WAV&noteId=FzUlcQbWFP) reports seven disjoint transfer sets, concedes GPQA got shorter without pins and corrects the Qwen3-Next margin to 2.24 over TileQ. Precision of overlap with the original set does not show full recovery of that set.
- [vNzP](https://openreview.net/forum?id=edcnWg2WAV&noteId=MTaLtYXwJG) asked about threshold, pin width, seeds, lower budgets, kernels and training. [The sensitivity sweep](https://openreview.net/forum?id=edcnWg2WAV&noteId=KMo8mw0QQA) finds little gain from more or wider pins. [Additional results](https://openreview.net/forum?id=edcnWg2WAV&noteId=i4vMv7o7ZU) supply three-seed Qwen comparisons, a GPTQ straight-through training control and 2.09× decode speed at batch 48. This reply puts routed shares around 90–95%, below the manuscript's >97%. [The abstract correction](https://openreview.net/forum?id=edcnWg2WAV&noteId=GkMYhDCjFk) acknowledges 92.4% AIME25 retention on Nemotron.

## What survives

The [chair](https://openreview.net/forum?id=edcnWg2WAV&noteId=hi6CgTeM6z) supported acceptance while acknowledging uncertain matched-budget accuracy. Preserve the distinction between changing a behavior, rescuing a subset of failures and explaining most lost accuracy. Pair examples, count how many previously correct cases fail at each stage and repeat the rescue under the original operating budget. Here closure and shorter traces are persuasive outcomes even where a measurable accuracy advantage from expert choice alone remains unresolved.

Additional thread records · [Authors 12](https://openreview.net/forum?id=edcnWg2WAV&noteId=i9UC8FPPzY) · [Authors 13](https://openreview.net/forum?id=edcnWg2WAV&noteId=yW9KEcakQk) · [Authors 14](https://openreview.net/forum?id=edcnWg2WAV&noteId=T11aP7P3qz)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [aPXz](https://openreview.net/forum?id=edcnWg2WAV&noteId=GkpPQAWJOu) | 70 | substantive | Decomposes answer failure into closure, truncation, loops and conditional accuracy and specifies matched restoration tests. |
| [12fp](https://openreview.net/forum?id=edcnWg2WAV&noteId=YF1uwu0GPo) | 70 | substantive | Follows paired failure selection and the distinction between pinning and final correction through rebuttal. |
| [vNzP](https://openreview.net/forum?id=edcnWg2WAV&noteId=MTaLtYXwJG) | 60 | substantive | Identifies pin width and threshold as separate parameters and asks how seed variation affects the result. |

<!-- checked pages=1-23 reviews=all discussion=all -->
