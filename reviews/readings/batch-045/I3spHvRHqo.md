# A Non-vacuous Test Error Guarantee for Deep Learning without Altering the Model

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 11 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=I3spHvRHqo#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=I3spHvRHqo) · [Chair](https://openreview.net/forum?id=I3spHvRHqo&noteId=fGiNwAJFuH) · [Reject](https://openreview.net/forum?id=I3spHvRHqo&noteId=S5t0WGCDNR)

## Subtract the baseline before interpreting the correlation

The paper seeks a risk guarantee for a trained network in its deployed form. A guarantee for a compressed surrogate leaves open the change in risk induced by compression. Theorem 3.1 partitions the sample space and uses population losses within regions. Theorem 3.2 replaces them with worst-case loss bounds so the expression is computable from training data (pp. 4–7).

[x2iF](https://openreview.net/forum?id=I3spHvRHqo&noteId=x6IOdtDCRG) subtracts training error from each row of Table 2. ResNet18 gives 57.896 − 21.245 = 36.651 points. ViT-L/16 V1 gives 40.116 − 3.465 = 36.651. With fixed partition, counts, parameters and unit loss ceiling the increment is identical by construction. Both training error and the computable expression correlate 0.7899 with test error (Table 5, p. 23). No independent ordering information was added.

The [authors](https://openreview.net/forum?id=I3spHvRHqo&noteId=A5SJhhHTuK) add smaller problems. Logistic regression gets a bound of 0.81254 for test error 0.02467 (Table 7, p. 26). They [distinguish](https://openreview.net/forum?id=I3spHvRHqo&noteId=Z1zHJonSXG) certification from ranking and use validation-region losses for the latter. [x2iF’s follow-up](https://openreview.net/forum?id=I3spHvRHqo&noteId=4MrE7pVHQc) credits conceptual progress while asking how much of the new correlation follows from measuring the target itself. For equally populated cells, the proposed Align is just the average cell loss multiplied by the square root of the number of cells. The [last reply](https://openreview.net/forum?id=I3spHvRHqo&noteId=MTq1hLHssn) proposes sampling interventions without testing one.

## Which confidence statement was justified?

[kh9d](https://openreview.net/forum?id=I3spHvRHqo&noteId=v6oftXnSA2) asks whether optimizing over the grid costs confidence. [The reply](https://openreview.net/forum?id=I3spHvRHqo&noteId=ogUl8NEMzt) retains 95% for each fixed setting. This alone cannot guarantee coverage after selecting the smallest observed bound. The [added comparisons](https://openreview.net/forum?id=I3spHvRHqo&noteId=fZ9jmrFP5t) of localized errors address interpretation separately.

[oY2q](https://openreview.net/forum?id=I3spHvRHqo&noteId=d1lhgPwduD) questions dependence on training loss and asks about marginal likelihood. The [authors](https://openreview.net/forum?id=I3spHvRHqo&noteId=samx9fS3UW) distinguish risk of an individual predictor and [defend](https://openreview.net/forum?id=I3spHvRHqo&noteId=UA0aRZN0Sw) the looseness as a cost of retaining it. [JrsG](https://openreview.net/forum?id=I3spHvRHqo&noteId=KcdMgvZgKS) challenges definitions, novelty and the PAC-Bayes comparison. The [expository changes](https://openreview.net/forum?id=I3spHvRHqo&noteId=HZIpFb6Yml) and [citation updates](https://openreview.net/forum?id=I3spHvRHqo&noteId=DPi2Y2zW2Y) still leave deterministic variants relevant. [Ygiq](https://openreview.net/forum?id=I3spHvRHqo&noteId=n4iCimQwOY) asks what the first theorem adds and requests language models. [The response](https://openreview.net/forum?id=I3spHvRHqo&noteId=mV3KOp8HDm) reasonably questions independent sampling there. Its claim of strictly tighter comparisons overlooks Swin-B V2, 0.466 versus 0.421 in Table 4. The [chair](https://openreview.net/forum?id=I3spHvRHqo&noteId=fGiNwAJFuH) rejects over explanatory value and range of usefulness. The [reconsideration request](https://openreview.net/forum?id=I3spHvRHqo&noteId=Sva4uYYkzD) establishes no score change.

## A stronger problem outside the reviews

Theorem 3.1 permits the predictor to depend on the sample. Equations 19–20 (p. 15) nevertheless equate expected training loss conditional on that predictor and counts with the corresponding fresh population loss. Consider uniform continuous inputs, labels always zero and a predictor returning zero exactly on training inputs and one elsewhere. Training error is always zero and true error always one. Use 200 equal-probability regions and the fixed mild settings of p. 7. As sample size grows the count fractions converge to 1/200, the last term of (2) vanishes and the proposed bound tends to about 0.093. This contradicts the stated guarantee even without any grid search. A useful local diagnostic remains possible. The general certificate requires a fundamentally different argument and restrictions on how the predictor is selected.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [x2iF](https://openreview.net/forum?id=I3spHvRHqo&noteId=x6IOdtDCRG) | 80 | substantive | Independently subtracts the constant, returns to scrutinize the new small-model results and identifies target reuse. Initially accepts the proof. |
| [kh9d](https://openreview.net/forum?id=I3spHvRHqo&noteId=v6oftXnSA2) | 70 | substantive | Raises a precise post-selection coverage problem and asks for baseline correlations. Leaves the more basic training-sample dependence unchecked. |
| [oY2q](https://openreview.net/forum?id=I3spHvRHqo&noteId=d1lhgPwduD) | 60 | substantive | Spots collapse toward empirical error and asks for a particular alternative guarantee. Does not compute the offset. |
| [JrsG](https://openreview.net/forum?id=I3spHvRHqo&noteId=KcdMgvZgKS) | 60 | mixed | Distinguishes risk from test-set error and points to omitted comparisons. The novelty objection lacks a prior equivalent theorem. |
| [Ygiq](https://openreview.net/forum?id=I3spHvRHqo&noteId=n4iCimQwOY) | 60 | mixed | Separates the purpose of the two bounds and asks for numerical baselines. The language-model request would need a defensible sampling unit. |

<!-- checked pages=1-26 reviews=all discussion=all -->
