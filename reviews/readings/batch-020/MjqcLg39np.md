# Beyond a Single Deterministic Teacher — Invariant Synthesis for Data-Free Quantization of Vision Transformers

Coverage | Paper: pp. 1–24, all extracted text including references | Reviews: 3/3 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · MjqcLg39np](https://openreview.net/pdf?id=MjqcLg39np) · [Accept](https://openreview.net/forum?id=MjqcLg39np&noteId=nRyQhS2rY7)

## The cheapest version carries the case

A synthetic image can induce a high teacher margin by exploiting one path through a network. DropIS optimizes images that remain classifiable across teacher variants, masking whole attention heads and contiguous patches, resampling at each update, and regularizing attention similarity and entropy. [Equations 15–18](https://openreview.net/pdf?id=MjqcLg39np#page=6) and [Algorithm 1](https://openreview.net/pdf?id=MjqcLg39np#page=17) define this as a synthesis procedure. The downstream [protocol](https://openreview.net/pdf?id=MjqcLg39np#page=7) uses 10,000 images, 2,000 synthesis steps per batch, then 200 epochs of SGD calibration. Transfer its evidence to that setting before extrapolating to one-shot calibration.

[Table 5](https://openreview.net/pdf?id=MjqcLg39np#page=22) gives the most legible result. On Swin-T 3W3A, MimiQ gets 42.90 in 18 hours. One probe gets 46.98 in 18.16 hours, while four get 50.48 in 60.10 hours. The first 4.08 points are close to cost matched. The next 3.50 cost 41.94 hours. [Table 2a](https://openreview.net/pdf?id=MjqcLg39np#page=8) also distinguishes joint utility from synergy. With attention regularizers held on, neither mask, head alone, token alone and both get 44.48, 48.86, 49.00 and 50.48. Both win, yet the additive interaction is **−2.90 points**. Each mask can partly substitute for the other.

## What was actually settled

[4ruu](https://openreview.net/forum?id=MjqcLg39np&noteId=ZsBRo7occP) favored the single-probe result and challenged equal-compute attribution, seed uncertainty, measuring sensitivity under the training probe family, both theoretical propositions, and how hyperparameters were chosen without real data. Two replication questions matter even if the gain holds. The deterministic DeiT-S row in Table 2c is 31.32 versus reproduced MimiQ at 27.39. One 3×3 removal on a 14×14 grid erases 4.6% of tokens, so Eq. 17 needs a sampling rule relating block count to the stated 20% rate. Treatment of zeroed heads in SSIM is also unclear.

[jyQm](https://openreview.net/forum?id=MjqcLg39np&noteId=DF8VxttPqA) valued coverage through dense prediction [Table 6](https://openreview.net/pdf?id=MjqcLg39np#page=22), asked for a feature-channel dropout comparator and a finer grid, and noted citation formatting. The rates in Table 2b rise together. Independent sweeps would distinguish a preferred mask from a preferred perturbation strength. [8Hq2](https://openreview.net/forum?id=MjqcLg39np&noteId=aQgPE7a3Ry) compared input perturbation in DeepInversion with perturbing teacher internals, asked where masks stop and about sensitivity, and [kept a weak accept](https://openreview.net/forum?id=MjqcLg39np&noteId=inohpcXJeZ) for simplicity, theory and gains. The sensitivity criticism needs qualification given the [appendix sweeps](https://openreview.net/pdf?id=MjqcLg39np#page=20). The [authors' visible response](https://openreview.net/forum?id=MjqcLg39np&noteId=2ZbSaralxo) acknowledges the follow-up without experiment details. Only the [chair](https://openreview.net/forum?id=MjqcLg39np&noteId=xOaCtQL3fm) reports a feature-channel comparison favoring structured masking, five seeds and rates fixed before sensitivity tests. Those underlying replies are absent. The chair accepted the low-cost effect while leaving generic stochastic regularization and four-probe compute unresolved. [Page 10](https://openreview.net/pdf?id=MjqcLg39np#page=10) discloses author AI language assistance.

## A sharper mechanism test

[Appendix A.2](https://openreview.net/pdf?id=MjqcLg39np#page=14) bounds the statistic discrepancy by two sensitivity terms plus a discrepancy between probe-averaged means. That last term can move independently. The [margin bound](https://openreview.net/pdf?id=MjqcLg39np#page=15) concerns a Jensen gap, with a potentially tiny lower curvature at large margins. [A.2.7](https://openreview.net/pdf?id=MjqcLg39np#page=16) explicitly disclaims an implication for all calibration statistics. Test resampling against channel dropout, input perturbation and longer deterministic synthesis at matched wall time and matched clean margin. Evaluate on unseen perturbations and actual layerwise calibration discrepancies using real data only for auditing. If accuracy persists while those discrepancies fail to improve, keep the recipe and narrow the explanation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 4ruu](https://openreview.net/forum?id=MjqcLg39np&noteId=ZsBRo7occP) | 70 | substantive | Checks two inconsistent baselines, curvature and masking geometry. Does not establish which alternative explains the gain. |
| [Reviewer jyQm](https://openreview.net/forum?id=MjqcLg39np&noteId=DF8VxttPqA) | 60 | substantive | Specifies a rival perturbation and challenges the coupled grid. Leaves perturbation strength unmatched. |
| [Reviewer 8Hq2](https://openreview.net/forum?id=MjqcLg39np&noteId=aQgPE7a3Ry) | 60 | mixed | Distinguishes input from teacher perturbation and follows up. Misses some sensitivity evidence and explicitly limits the proof check. |

<!-- checked pages=1-24 reviews=all discussion=all -->
