# Investigating Sample-Level Sharpness as a Curriculum Scoring Function
Coverage | Paper: archived extracted text pp. 1–25 of 25 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=y6dMoHxLTD) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=y6dMoHxLTD&noteId=TETk0kta0n)

The forum year is 2027. The extracted PDF uses the preceding year's template. This is primarily a curriculum-learning study. Post-training quantization enters as a proposed independent test of a geometric explanation.

## What exactly gets ranked?

At a trained checkpoint, [Equations 2–5](https://openreview.net/pdf?id=y6dMoHxLTD#page=4) score each example by 100 times the increase in loss divided by one plus its baseline loss. Random directions are rescaled within each filter to the filter weight norm. Bias and normalization parameters are excluded. The authors **average losses over directions before choosing the larger of two endpoints**, omitting the center from that maximum. This score can be negative. Gradient-guided ascent instead takes up to 20 normalized example-specific steps with a global absolute path-length limit. Equal numerical radii have different physical meanings.

At relative radius .25 on one EfficientNet-B0 checkpoint, [§5.1](https://openreview.net/pdf?id=y6dMoHxLTD#page=6) reports mean rank correlation .513 across individual directions and .916 between disjoint sets of 25. Across ten trained checkpoints, even 50 directions give .550. The gradient-guided and random rankings agree at .625 within a checkpoint and .344 when the random rankings come from the other checkpoints. Stabilizing the measurement leaves substantial variation across fitted models. The sharpness versus loss association is .73 on EfficientNet and .29 on the [WideResNet curriculum reference](https://openreview.net/pdf?id=y6dMoHxLTD#page=23). Those coefficients need their model labels.

## Corrections from review

* [uJKc](https://openreview.net/forum?id=y6dMoHxLTD&noteId=6exkQwNC5U) separated aggregate stationarity from individual gradients, and questioned pace, optimizer, validation and quantization matching. [Authors](https://openreview.net/forum?id=y6dMoHxLTD&noteId=PIlIHr04kL) correct [Appendix B](https://openreview.net/pdf?id=y6dMoHxLTD#page=14). The pool reaches 100% of examples at 90% of iterations. Expected exposure still ranges from about 481 draws for easy examples to 20 for the hardest versus 200 under standard training. Random curriculum matches that schedule. [Table 1](https://openreview.net/pdf?id=y6dMoHxLTD#page=8) actually reports best epochs on the test set without a validation split. All curricula used SAM, leaving an optimizer interaction untested.
* [Paca](https://openreview.net/forum?id=y6dMoHxLTD&noteId=xbmL7PVdSp) questioned single-seed radius selection, limited scope, formatting and scoring cost. The [reply](https://openreview.net/forum?id=y6dMoHxLTD&noteId=kW5ZZ5tvhj) reports 77.88% averaged over six sharpness radii, best 78.40%, random curriculum 77.43%, loss ordering 78.36% and standard SAM 81.46%. The 12.3 and 12.6 hours refer to baseline and curriculum training. Random scoring adds 150 forward passes versus one for loss. Gradient scoring needs per-example copies, about .5 GB extra for weights and gradients at batch 16. No extra seeds.
* [15Qt](https://openreview.net/forum?id=y6dMoHxLTD&noteId=AWKmxF0mUC) asked about ESAM and SharpBalance, EL2N, GraNd, forgetting counts, earlier checkpoints and per-example PTQ damage. The [reply](https://openreview.net/forum?id=y6dMoHxLTD&noteId=wFqklLJQLo) distinguishes static difficulty from optimizer-time selection and acknowledges the missing comparisons. [Figure 20](https://openreview.net/pdf?id=y6dMoHxLTD#page=23) was a preliminary CIFAR-10 CNN-10 experiment with Adam. Its anti-curriculum finding cannot be assigned to the CIFAR-100 WideResNet comparison.
* [Nfv5](https://openreview.net/forum?id=y6dMoHxLTD&noteId=N2MUc04dd8) asked for gradient norms, evidence of chaos and a proof about noisy examples. [Authors](https://openreview.net/forum?id=y6dMoHxLTD&noteId=AYOF269gv6) concede there is no proof or gradient baseline. A cross-entropy Hessian decomposition motivates small curvature for confidently fit examples under bounded derivatives. The mean score increases from about 155 to 3.3 million between .25 and 1, far beyond quadratic scaling. That demonstrates failure of the local approximation. The stronger chaos interpretation was withdrawn.

The [chair](https://openreview.net/forum?id=y6dMoHxLTD&noteId=hBa4KGADLO) credited the corrections and judged both practical benefit and a general negative result unsupported without further experiments.

## Textbook correction and a better PTQ test

The reply's Taylor expansion applies to the signed profile. Taking the larger endpoint leaves a leading contribution **k times the absolute projection of the gradient on the mean direction** in addition to the averaged quadratic. A zero-mean signed projection can still matter at small k. Average both endpoints to cancel the linear term and report their difference separately.

[Figures 4–5](https://openreview.net/pdf?id=y6dMoHxLTD#page=9) place two-bit per-output-channel quantization near chance at relative weight error .85, close to a change in sample rankings somewhere between .25 and 1. Deterministic rounding can zero many weights. Comparing global norms cannot identify a shared failure mechanism. Predict held-out per-example loss changes and correct-to-wrong flips from both terms after controlling for margin and gradient norm. Compare actual quantization directions with randomized directions of matching **per-filter** norm across checkpoints. A successful prediction on individual examples would test the claim at its own scale.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [uJKc](https://openreview.net/forum?id=y6dMoHxLTD&noteId=6exkQwNC5U) | 70 | substantive | Distinguishes aggregate stationarity from individual gradients and checks when the curriculum reaches full coverage. |
| [Paca](https://openreview.net/forum?id=y6dMoHxLTD&noteId=xbmL7PVdSp) | 60 | substantive | Connects the selected radius to single-seed variability and scoring cost. |
| [15Qt](https://openreview.net/forum?id=y6dMoHxLTD&noteId=AWKmxF0mUC) | 60 | substantive | Specifies several cheaper sample scores and an earlier-checkpoint control. No direct comparison is shown by the reviewer. |
| [Nfv5](https://openreview.net/forum?id=y6dMoHxLTD&noteId=N2MUc04dd8) | 60 | substantive | Questions the noisy-example explanation and proposes gradient norms. The stronger proof request needs qualification. |

<!-- checked pages=1-25 reviews=all discussion=all -->
