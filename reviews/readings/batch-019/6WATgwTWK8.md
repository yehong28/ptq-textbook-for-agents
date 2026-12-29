# Inverse Affine Rectification for Low-Bit Post-Training Quantized Vision Transformers

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 7 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=6WATgwTWK8#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6WATgwTWK8) · [Chair](https://openreview.net/forum?id=6WATgwTWK8&noteId=iAvLx9KYzI) · [Accept](https://openreview.net/forum?id=6WATgwTWK8&noteId=RFG2tyKd19)

## How often does the new theorem explain the win?

InvAR adjusts a frozen classifier using paired logits from the original model and its quantized copy. Fit the quantized logit as an affine distortion of the original for each class and invert that fit. Table 4, p. 8 holds checkpoints, data and deployment form constant. Across 84 settings the unshrunk inverse gains 1.33 Top-1 points while predicting the original directly loses 1.07. At 32 images, inversion loses 15.51 points (Fig. 3). Shrinking unreliable deviations toward a common ranking-preserving fit turns this into a gain of 0.17. At 1,024 images the unshrunk mean edges ahead. Appendix G discloses author AI language editing. New appendices cited below are discussion evidence.

[AY4f](https://openreview.net/forum?id=6WATgwTWK8&noteId=Zi1battO0A) asks which part survives existing calibration and regression techniques. The [answer](https://openreview.net/forum?id=6WATgwTWK8&noteId=Uty811QkUm) identifies the choice of estimation target, then shrinkage toward a positive pooled slope before taking reciprocals. The [reviewer holds positive](https://openreview.net/forum?id=6WATgwTWK8&noteId=pZviOGUeJX).

[Vo2K](https://openreview.net/forum?id=6WATgwTWK8&noteId=v9QBTSX4RI) presses the difference between an attenuated slope and a bad predictor. [Direct regression](https://openreview.net/forum?id=6WATgwTWK8&noteId=lnd3imdAH6) actually lowers logit MSE to 0.73 against 1.32 while losing on accuracy across the new 27 settings. At temperature one both KL fits lose accuracy. The reviewer shows how to fold a diagonal map into compatible output scales and biases and proposes a matrix comparison. [Full-matrix inversion](https://openreview.net/forum?id=6WATgwTWK8&noteId=62RpAoCixp) beats diagonal correction in high precision, +1.71 versus +1.37 points. Folding and re-quantizing the mixed rows cuts this to +1.10. [Positive held](https://openreview.net/forum?id=6WATgwTWK8&noteId=GjY9waDCvR).

[m6qy](https://openreview.net/forum?id=6WATgwTWK8&noteId=U3iera7sQV) elicits [simpler controls](https://openreview.net/forum?id=6WATgwTWK8&noteId=oiyUvsPBvk) and [four-bit limits](https://openreview.net/forum?id=6WATgwTWK8&noteId=IvDmdJK0Gk), then [asks about offset-only theory](https://openreview.net/forum?id=6WATgwTWK8&noteId=RFT1isv3FM). For ordinary unclipped fits with positive correlation r, direct regression contracts the inverse score toward its class mean by retaining r² of its deviation. Moment matching retains r. [Offset-only](https://openreview.net/forum?id=6WATgwTWK8&noteId=vNatRsbHQT) retains the estimated forward slope. Sharing that slope across classes cuts the gap from 1.12 to 0.13 points.

[yQhT](https://openreview.net/forum?id=6WATgwTWK8&noteId=Yx6vj81kU7) gets a [ranking argument](https://openreview.net/forum?id=6WATgwTWK8&noteId=W1vILfHnT1), [CAT and QwT comparisons](https://openreview.net/forum?id=6WATgwTWK8&noteId=6SGJXlX70W) and [segmentation and detection details](https://openreview.net/forum?id=6WATgwTWK8&noteId=HMH2gFpTiO). The crucial [second question](https://openreview.net/forum?id=6WATgwTWK8&noteId=k8mNG16mbu) asks how often the sufficient conditions hold. The [answer](https://openreview.net/forum?id=6WATgwTWK8&noteId=9cl9hr3RbF) is 1,625 of 536,885 disagreements, just 0.30%. Sharing r² instead cuts the gap from 2.41 to 0.29 points. Sharing class means leaves 2.03. This diagnostic changes both signal and error. It supports the importance of unequal contraction while the certificate explains only a narrow slice.

The [chair](https://openreview.net/forum?id=6WATgwTWK8&noteId=iAvLx9KYzI) foregrounds writing and records a weak rejection. yQhT’s [last visible comment](https://openreview.net/forum?id=6WATgwTWK8&noteId=cMHceHeoe9) announces a conditional raise to 3 over concerns about revision extent. The [authors](https://openreview.net/forum?id=6WATgwTWK8&noteId=ZXSpv1Ow2c) distinguish original results from additions. Preserve that chronology and m6qy’s substantive reservation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Vo2K](https://openreview.net/forum?id=6WATgwTWK8&noteId=v9QBTSX4RI) | 80 | substantive | Derives the exact folding rule and specifies a three-arm comparison separating expressiveness and requantization. Requires a compatible head. |
| [yQhT](https://openreview.net/forum?id=6WATgwTWK8&noteId=Yx6vj81kU7) | 80 | substantive | Revisits the new sufficient conditions to request coverage among observed disagreements. The initial demand for universal dominance was too strong. |
| [m6qy](https://openreview.net/forum?id=6WATgwTWK8&noteId=U3iera7sQV) | 70 | substantive | Returns to the one omitted comparator in the new theory. The four-bit objection varies by task. |
| [AY4f](https://openreview.net/forum?id=6WATgwTWK8&noteId=Zi1battO0A) | 60 | mixed | Identifies the ranking-preserving endpoint and pooled regression precedent. Offers no competing regularizer. |

<!-- checked pages=1-19 reviews=all discussion=all -->
