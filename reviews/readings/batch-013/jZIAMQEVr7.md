# ResQAdam — Residual-Preserving Adaptive Optimization for Memory-Efficient Quantization Aware Training

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=jZIAMQEVr7#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=jZIAMQEVr7) · [Chair](https://openreview.net/forum?id=jZIAMQEVr7&noteId=1V73LuqjQr) · [Reject](https://openreview.net/forum?id=jZIAMQEVr7&noteId=mSoDsKp4CL)

## Why would a quantized model want an update outside the dominant subspace?

One hypothesis is that compensating individual rounding errors requires many independent directions. ResQAdam stores a dense BF16 momentum, occasionally recomputes its singular vectors, and applies Adam to a small square array of gradient coordinates. It also takes the sign of the momentum left outside this subspace, matches its norm to the projected Adam step, and weights both updates by their respective momentum norm fractions (Eqs. 1–7, pp. 3–4). Momentum components are orthogonal. Taking signs breaks that property. Appendix A describes an approximate transport of Adam statistics on basis changes.

Figure 3 (p. 7) supports keeping the residual. Figure 5 (p. 9) tracks a norm ratio at refresh time. Neither identifies which part of the residual is useful. Even a best rank-r projection on one step gives no general lower bound on discarded energy on the next step because the matrix itself can change.

## Separating the source, direction and cost of the gain

[6Qfn](https://openreview.net/forum?id=jZIAMQEVr7&noteId=WHftvlzljP) asks for a norm-matched residual without the sign operation. In the [power sweep](https://openreview.net/forum?id=jZIAMQEVr7&noteId=Ue5hwgS2O4), W2A16 perplexity falls from 44.54 for the principal step alone to 20.45 with sign and 19.11 with the normalized raw residual. At W4A4 the latter spikes to 40.92 against 18.49 with sign. A power of one-half gets 19.40 and 18.34. Thus direction matters, and damping large entries may stabilize training. Every variant keeps the norm rule. The [observed principal step sizes](https://openreview.net/forum?id=jZIAMQEVr7&noteId=UpNJdHbt3p) address collapse in two runs without proving Adam prevents it. The [implementation reply](https://openreview.net/forum?id=jZIAMQEVr7&noteId=FVffpp1zcL) specifies randomized SVD, rounding, refresh suspension and which states still use AdamW.

[toGd](https://openreview.net/forum?id=jZIAMQEVr7&noteId=uiIjbynblW) requests matched full-precision training. The [rank-64 residual energy](https://openreview.net/forum?id=jZIAMQEVr7&noteId=JieZmnvnRm) rises from 34.0% at full precision to 41.8% at W2A16 on seven middle-layer matrices. Much of the tail exists already. A [1.2B pretraining extension](https://openreview.net/forum?id=jZIAMQEVr7&noteId=2VlJT5T1qF) reaches 20.66 versus AdamW’s 20.06 mean perplexity with QuEST, and 21.28 versus 20.35 with CAGE. The [reviewer](https://openreview.net/forum?id=jZIAMQEVr7&noteId=YqQ5vEOHme) stays positive.

[AZcL](https://openreview.net/forum?id=jZIAMQEVr7&noteId=NFsgbEI57K) asks what the new design adds over other residual optimizers. The [new comparison](https://openreview.net/forum?id=jZIAMQEVr7&noteId=LvkiRAVORC) gives 30.61 for GaLore, 20.25 for FRUGAL and 20.05 for ResQAdam from scratch at W2A16. In the accompanying scratch accounting, state grows from 0.136 GB for FRUGAL to 0.594 GB. The [Qwen W2 failure](https://openreview.net/forum?id=jZIAMQEVr7&noteId=EnAYKfcl8Q) remains. A [paired gradient test](https://openreview.net/forum?id=jZIAMQEVr7&noteId=KowgBwCWgD) puts 89% of the final W2A16 momentum difference from toggling weight quantization outside the chosen subspace. A [rounding test](https://openreview.net/forum?id=jZIAMQEVr7&noteId=B4BLUuIdKJ) reports similar numbers of level changes per unit norm for residual and random signs, with 64% versus 50% classed as helpful. How individual flips receive credit in a simultaneous update remains unclear. [AZcL](https://openreview.net/forum?id=jZIAMQEVr7&noteId=e6jTWJu6UP) maintains the score despite the additional experiments. The [authors](https://openreview.net/forum?id=jZIAMQEVr7&noteId=xLB93HBByd) point to faster convergence in a later revision.

## What survives

The [chair](https://openreview.net/forum?id=jZIAMQEVr7&noteId=1V73LuqjQr) cites marginal value over residual competitors and uneven two-bit performance in the [rejection](https://openreview.net/forum?id=jZIAMQEVr7&noteId=mSoDsKp4CL). Compare time to a target validation loss at matched peak memory. Table 3 (p. 7) gives 15.3–19.5% peak savings against AdamW, substantially below the 71–74% optimizer-state figure. A convincing mechanism for retaining a residual can coexist with little evidence for paying extra to store its full history.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [AZcL](https://openreview.net/forum?id=jZIAMQEVr7&noteId=NFsgbEI57K) | 70 | substantive | Reassesses the size of the FRUGAL gap once that specific competing explanation is tested. |
| [toGd](https://openreview.net/forum?id=jZIAMQEVr7&noteId=uiIjbynblW) | 70 | substantive | Proposes the full-precision residual comparison and weighs it alongside two new baselines in discussion. |
| [6Qfn](https://openreview.net/forum?id=jZIAMQEVr7&noteId=WHftvlzljP) | 70 | substantive | Designs a norm-matched experiment that separates residual information from sign scaling. No independent run. |

<!-- checked pages=1-15 reviews=all discussion=all -->
