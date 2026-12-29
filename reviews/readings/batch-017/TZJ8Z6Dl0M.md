# Quantar — Quantizing All-Reduce for Efficient Tensor-Parallel Serving

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=TZJ8Z6Dl0M#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=TZJ8Z6Dl0M) · [Chair](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=zKzk4ZLHlA) · [Accept](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=JiVbYy3Uf8)

## Which argument is specific to the proposed change?

Tensor-parallel ranks contribute partial outputs to one sum. If each rank uses a different scale, even knowing their scales and the sum of their codes leaves the physical sum ambiguous. Section 3 (pp. 3–4) gives two distinct inputs with the same code sum. Quantar shares one frozen E4M3 scale per site and channel across ranks and requests. The reduction can then work directly in common units with FP16 accumulation and a single final FP8 conversion. Each sender caps magnitude at 448 divided by the number of ranks to protect the returned sum (Appendix C, p. 15).

Pre-normalization bounds branch outputs for fixed weights (Eq. 2, p. 5). The deployed scale instead uses 32 times the observed maximum over partials and sums divided by 448 (p. 6). The difference matters. An existence proof gives little guidance on how much precision smaller ranks sacrifice.

## Three ways to push past feasibility

[B1EU](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=gaRgDNikcT) points out the bound would also hold for ordinary static quantization. The [first reply](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=Xr9CWsaOAu) cites 6.25% worst-case relative rounding error on normal values. [B1EU’s follow-up](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=avMCrZcdRA) targets precisely the values that bound excludes. Could one large rank push others into subnormal values and zeros? On DeepSeek at eight ranks, the [authors](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=RHewCnFcY5) find 3.2% of rank–channel pairs below 1% of the largest rank’s magnitude. Scale sharing increases zeros from 0.02% to 0.59%. Restoring subnormal and zero-rounded entries to their exact FP64 values changes median completed-sum error by just 0.04 percentage points. This intervention tests the harm directly, though rare cancellation cases could escape a median. [B1EU](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=HMoPN1JKWW) raises the score while still requiring serious revision. The [authors report reorganizing the theory](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=0czzHBkwWF), a change absent from this archived manuscript.

[pqis](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=2hesmUhuQr) asks about headroom, partition, calibration, competitors and decode. The [held-out sweep](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=LvkilLpaFZ) finds no Llama clamps from headroom 12 onward, yet subnormals rise from 2.92% at 32 to 11.30% at 128. [Recalibrating at virtual TP64](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=G9cPVeyTK3) with headroom 64 reduces one site’s error from 7.78% to 3.14%. Hardware stops at eight ranks. The [dispatch policy](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=hpbw9dm9WI) keeps small messages below 8 MiB on BF16. FlashInfer was tested at the communication boundary only. [pqis](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=7tdQiMB9TP) raises the score.

[GHWJ](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=djs21CQaXt) cross-checks Tables 7 and 10–12 (pp. 9, 18) using Amdahl’s law. The apparent time shares are inconsistent if all speedups describe the same operation. [Instrumented traces](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=2UpCaOH5XV) distinguish an isolated cast from one fused into the producer. [Llama’s 8k trace](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=r6xeSyNAkV) gives 45% communication share and 1.86× in-model speedup, predicting 1.26× overall versus 1.28× measured. The abstract’s 37% pertains to DeepSeek. The [quality response](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=mV6yaC8tfd) replaces one-arm standard-error screening with paired intervals on selected tasks and tests a BF16 switch control. Peak residual drift reaches 35% even there, close to Quantar’s 37.3% on WikiText (see [trajectory results](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=tjsWnkRUgr)). [GHWJ](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=t8yTIbwhBd) increases the score.

## What survives

The [chair](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=zKzk4ZLHlA) supports [acceptance](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=JiVbYy3Uf8) for direct quantized reduction. A good diagnostic finds out both whether a feared failure occurs and how costly it is. Here the reviewer correctly predicted extra zeros. Restoring them changed the estimate of their importance.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [B1EU](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=gaRgDNikcT) | 80 | substantive | Follows a bound through a rebuttal about normal values to a distinct, testable prediction about zeros and shared scales. |
| [pqis](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=2hesmUhuQr) | 70 | substantive | Distinguishes a finite bound from the specific headroom chosen for deployment and updates on a held-out sweep. |
| [GHWJ](https://openreview.net/forum?id=TZJ8Z6Dl0M&noteId=djs21CQaXt) | 80 | substantive | Independently cross-checks implied time shares across several tables using Amdahl’s law. The quantities need a common scope. |

<!-- checked pages=1-19 reviews=all discussion=all -->
