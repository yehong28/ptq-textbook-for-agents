# Quantized Keys Steal Attention — Bias Correction for KV-Cache Compression in Video Diffusion

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=BDngj01uEj#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BDngj01uEj) · [Chair](https://openreview.net/forum?id=BDngj01uEj&noteId=Y1tnt2anSH) · [Accept](https://openreview.net/forum?id=BDngj01uEj&noteId=H9g1LHkYqd)

## Apply the same inequality twice

Cached keys are quantized while the current chunk remains full precision. Zero-mean logit noise increases the expected exponential of the noisy score. Subtracting the log moment generating function at one restores each expected exponential when that moment exists (Eqs. 4–7, p. 5). The practical rule uses half the predicted noise variance from squared query norms and quantizer steps (Eq. 10). Under rotated INT2, MAGI-1 key-only VBench increases from 70.41 to 77.98, close to 78.27 BF16, while values alone score 78.44 (Table 10, p. 21). Page 10 discloses author AI assistance including derivation discussion, ablation suggestions, code and analysis.

[pZ43](https://openreview.net/forum?id=BDngj01uEj&noteId=lGrytGiTX1) catches a second nonlinearity. Expected cached contributions sum correctly, but the cached mass divides by a denominator containing those same noisy contributions. The [authors derive](https://openreview.net/forum?id=BDngj01uEj&noteId=52B26NI8Pe) a useful sign prediction. With current sum fixed and positive, mapping a cached sum x to x divided by the total is concave. Even **perfect** correction of expected contributions leaves expected cached mass below the reference whenever the corrected sum fluctuates. For small independent noise the shortfall grows with the sum of squared attention probabilities weighted by noise variance. Concentrated attention is a boundary case. This supplies a distinct source of overcorrection alongside the approximate variance rule on p. 15.

The [new sweep](https://openreview.net/forum?id=BDngj01uEj&noteId=zSW9ORhn7D) tests scaling. For plain rounding on 11 prompts the measured bias ratio 0.772 hardly changes fidelity relative to full correction. Half correction scores 25.58 versus 24.95 dB, a suggestive difference on a small subset. Across 95 randomly selected unused prompts the original correction improves all five model–quantizer pairs. [pZ43 raises 2 to 3](https://openreview.net/forum?id=BDngj01uEj&noteId=mwNP9ONiBa) with the ten-example action-conditioned study still limited.

[sPWd](https://openreview.net/forum?id=BDngj01uEj&noteId=6zLWcSVOxT) asks about deployment. The [measured A100 cost](https://openreview.net/forum?id=BDngj01uEj&noteId=Add4LZggzm) is 702.9 to 708.8 seconds per ten seconds of MAGI-1 video, 0.84% against matched kernels versus 1.8% estimated on p. 18. The [30-second test](https://openreview.net/forum?id=BDngj01uEj&noteId=kvn9HhvVZC) improves imaging quality on 32 of 40 prompts. Subject consistency barely separates methods when damaged videos become static. The context window schedule stays fixed. Longer outputs and using saved bytes to extend memory remain separate experiments. [Confidence increases](https://openreview.net/forum?id=BDngj01uEj&noteId=otZB7SR6R1).

[kpdB](https://openreview.net/forum?id=BDngj01uEj&noteId=35m6fpcvuv) asks about need, stochastic rounding, exactness and cache construction. The [variance calculation](https://openreview.net/forum?id=BDngj01uEj&noteId=mchzrWgAap) predicts that zero-mean stochastic rounding can double leading bias under uniform fractional positions. [Implementation clarification](https://openreview.net/forum?id=BDngj01uEj&noteId=38MRf1cqXm) distinguishes causal variants from bidirectional generation and limits exactness. The [chair](https://openreview.net/forum?id=BDngj01uEj&noteId=Y1tnt2anSH) values discovery despite simplicity. [Accepted](https://openreview.net/forum?id=BDngj01uEj&noteId=H9g1LHkYqd). The [revised upload](https://openreview.net/forum?id=BDngj01uEj&noteId=OWd7a3DMpe) is distinct from the extraction here, which still gives the original 286 prompts.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [pZ43](https://openreview.net/forum?id=BDngj01uEj&noteId=lGrytGiTX1) | 70 | substantive | Separates the normalized quantity from the proven identity, prompts calibration and revises after new evidence. Does not derive the residual sign in the review. |
| [sPWd](https://openreview.net/forum?id=BDngj01uEj&noteId=6zLWcSVOxT) | 60 | substantive | Checks whether measured runtime and duration support the motivation. Longer context at fixed bytes remains open. |
| [kpdB](https://openreview.net/forum?id=BDngj01uEj&noteId=35m6fpcvuv) | 60 | mixed | Names a concrete rounding implementation and probes model applicability. Unbiased rounding is a weak alternative for this exponential moment. |

<!-- checked pages=1-30 reviews=all discussion=all -->
