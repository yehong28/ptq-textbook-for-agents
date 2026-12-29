# TEMPO — Temporal Error-Modulated Precision Overlays for Recursive Transformer Quantization

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. Rebuttal results are mentioned by the chair but no author notes are archived

[Manuscript](https://openreview.net/pdf?id=Bm4kHyVJWt#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Bm4kHyVJWt) · [Chair](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=oJ4o9xrxU0) · [Reject](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=kJhAupwhYM)

## Separate the value of a correction from the value of choosing where it goes

A recursive Transformer uses the same projection repeatedly. The authors ask how much a local error matters after later iterations process it. They backpropagate final task and sampled predictive probes, retain a scalar gradient coupling for each pair of iterations within an output tile, and optimize transformations, clipping, shared INT4 codes and loop-specific scales. A second shared INT2 code goes to tiles with the largest fitted reduction in the same objective (pp. 4–6).

The exact quantity before approximation is a squared linearized probe response. Squaring loses the sign of task-loss change. Replacing directional structure by an isotropic approximation and dropping cross-group products further separates the objective from the actual output (pp. 13–15). Top-K is optimal for fixed equal-cost candidates under this additive proxy (p. 19). Even exact optimization there leaves two empirical questions.

## Which parts of the trajectory matter?

[oYaz](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=9c2EYt9jZN) asks whether the ordering presented as ground truth in Figure 2 comes from a surrogate or held-out end-to-end interventions. Compare identity, diagonal-only and full coupling. Replacing the matrix by identity simultaneously discards unequal sensitivity across loops and interactions between loops. On Ouro-1.4B W4A4, full coupling improves WikiText-2 perplexity from 13.560 to 13.393 and ARC-Challenge by 1.11 points versus identity. Appendix C explicitly selects favorable outcomes and says another variant beats the full configuration on average accuracy (pp. 19–20). A complete comparison is missing. Implementation notes use a global trace-based factor (p. 22), whereas pp. 5 and 14 describe maximum normalization. Both rescale globally, though fixed numerical thresholds may respond differently.

The same reviewer notes that LoopQ already uses trajectory supervision and that Table 1 imports baselines. The reviewer reports different calibration corpora and group sizes. Appendix D.5 (p. 24) lacks complete settings for several tasks. Frame novelty around the specific probe approximation and representation.

## Where do additional bits pay?

[4Eev](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=AYOex4aEdA) requests matched placement strategies and mask stability across calibration samples, given much inherited machinery and only two Ouro models. On Ouro-2.6B W4A4, mean accuracy rises from the reported LoopQ 58.132% to 65.718% without residuals, then to 66.316% with them (pp. 7–8). Most of the reported difference precedes the overlay. Hold candidates and bytes fixed and compare terminal gain, local error, random and uniform placement. Changing the seed varies probes and reservoir sampling while reading the same ordered documents (p. 22). Independently resample documents too. If masks differ but outcomes agree, swap masks between runs to test whether many allocations are interchangeable.

[4DW2](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=nljR6TjidB) wants wall time, peak calibration memory and tests beyond Ouro. At 25% coverage, codes alone cost 4.5 bits per quantized weight. Each loop adds FP16 scales, and the released evaluation path caches loop-specific BF16 weights (pp. 21–25). Report packed storage, live memory and native throughput separately as loop count grows. The [chair](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=oJ4o9xrxU0) stresses this scaling cost, prior art and comparison confounds. The report mentions rebuttal timing and sensitivity experiments requiring further comparison, then recommends rejection.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [4DW2](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=nljR6TjidB) | 60 | substantive | Requests full calibration time and memory across backbones. The detailed bit calculation is supplemental analysis. |
| [oYaz](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=9c2EYt9jZN) | 70 | substantive | Checks whether the reference ranking comes from a surrogate or held-out intervention. Specifies simpler alternatives. |
| [4Eev](https://openreview.net/forum?id=Bm4kHyVJWt&noteId=AYOex4aEdA) | 60 | substantive | Asks for placement controls and stability across calibration draws. No direct mask comparison supplied by the reviewer. |

<!-- checked pages=1-25 reviews=all discussion=all -->
