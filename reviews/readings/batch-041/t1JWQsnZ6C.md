# Stable-LoRA+ — Regularizing Low-Rank Adaptation for Robust Scaling

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 19 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=t1JWQsnZ6C#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=t1JWQsnZ6C) · [Chair](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=f80VEusZhz) · [Reject](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=eSCLzaP00a)

## The comparison that broke a result the reviewer liked

The goal is to carry one adapter configuration across five Qwen scales. The authors ramp α from 32 to 48, apply rank-stabilized scaling, shrink the A factor and penalize the unscaled update BA in the leading left and right singular subspaces of pretrained weights (Eq. 2, pp. 3–4). The latter requires dequantization on NF4 layers. Reciprocal rescaling can change factor norms while preserving BA. That motivates tracking the realized update but leaves the best schedule open.

Table 1’s 70.14% macro average involves changes in protocol, data volume and seed selection (pp. 5–6, Table 7, p. 19). The fixed seed-42 result ties vanilla LoRA at 69.55%. [reun](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=hCtoC94QBj) finds the strongest evidence elsewhere. In Table 4 (p. 8) the anchor improves every paired 7B seed, averaging 82.89% versus 81.53%, with nearly zero effect at 14B. Yet a simpler recipe already gets 82.94% in Appendix C (p. 14). Which settings and seeds differ?

The [authors trace the runs](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=IXkjLOkuIM). All three arms used the same seeds and NF4 training. The simpler and full arms were scored in BF16, the anchor-off arm in NF4. Launch flags, evaluation times and replay of the same adapters agree. BF16 adds 1.30 ± 0.45 points at 7B. Another error saved the initial α. [Matching precision and restoring α](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=X2Gord23VD) leaves +0.08 points in NF4 and −0.05 in BF16. The authors withdraw both the 1.36-point effect and its scale interpretation. Their chronology also shows GSM8K **test** scores selected settings on the first three scales. Only 7B and 14B tested transfer across scales.

## What can still change?

[miSs](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=21EICvkZDf) asks which component is original, how stability is measured, which rank was used and whether newer models benefit. [The reply](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=QS3OYwIlqx) separates nonfinite steps, trajectory anomalies, endpoint collapse and sensitivity. No arm had nonfinite steps in 159 runs. [Matched learning rates](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=guDH6wuvfU) expose endpoint failures in both methods. [The gate](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=T012j7vtyR) never switches off at the default rate. [Rank 16](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=sPNgmTr2ob) underlies the main comparison. [Corrected rank sweeps](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=Gh2Ai9r5ku) favor vanilla at all four ranks, replacing an unsupported comparison. Code shrinks before AdamW as on p. 16, reversing Algorithm 1 on p. 5, and seeds change the training subset.

Implementing the penalty still leaves its [gradient negligible](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=vDGp9rjHlQ). To reach roughly 10% of the task gradient norm, the [new calibration](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=T1vXci9dmj) uses λ of 4,190 at 1.5B and 700 at 7B versus the submitted 0.0005. At 7B the top-64 share of update energy falls from 0.188% to 0.066%. The reported 70% reduction uses vanilla’s 0.218% as denominator. On held-out SVAMP, 1.5B gains 0.51 points over the inert recipe across nine seeds yet trails vanilla by 0.40. [Smaller drift at comparable magnitude](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=wrcEbPkwld) coexists with [no reliable accuracy gain on recent models](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=hbnoF5XAH8) and [added runtime](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=aIOiN4ODih).

[pipa](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=piGfboDXx0) asks for component logic and nonmath evidence. The [component ladder](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=FIBz7xAwYD), [gradient analysis](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=vKwZEIZQKb), [Alpaca transfer](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=KpfD6DGpxg) averaging +0.26 points versus vanilla and [negative results](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=zvOP9YCjCp) leave [pipa positive](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=V7HHRIj2AW). [reun maintains 1](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=wKep39cTfS), recognizing changed geometry while locating the projected penalty in prior work. The [authors defend calibration](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=SkWPfSlS7U). The [chair rejects](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=f80VEusZhz) after withdrawal of central claims. Page 10 discloses AI assistance including writing, mathematical checks and figure preparation.

**Transferable test.** Reconcile the nearest stronger appendix row against the headline ablation. Replay the same checkpoint under both evaluators before launching more training seeds. A shared evaluation error can reproduce on every seed.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [miSs](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=21EICvkZDf) | 60 | substantive | Separates the missing stability endpoint from inherited components and checks the rank across two tables. Initially takes the anchor effect at face value. |
| [reun](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=hCtoC94QBj) | 80 | substantive | Reconstructs seed-level contrasts, identifies a discordant appendix arm and an earlier projected penalty, then revises the evidential basis after the replay. Initially credits a rank sweep later withdrawn. |
| [pipa](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=piGfboDXx0) | 50 | mixed | Requests a component account and transfer beyond math. The positive follow-up does not explain how the numerical withdrawals change the judgment. |

<!-- checked pages=1-24 reviews=all discussion=all -->
