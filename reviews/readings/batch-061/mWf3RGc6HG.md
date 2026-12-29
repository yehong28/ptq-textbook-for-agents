# Revisiting Ternary Neural Networks towards Asymmetric Thresholds and Uniform Distribution

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=mWf3RGc6HG#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=mWf3RGc6HG) · [Chair](https://openreview.net/forum?id=mWf3RGc6HG&noteId=RylNGEzbX6) · [Reject](https://openreview.net/forum?id=mWf3RGc6HG&noteId=fZbW6tYGlN)

## Does the training rule use all three symbols?

The authors want competitive networks for prospective ternary circuits. They retain equal-magnitude nonzero outputs, separate the two decision thresholds, and seek equal bin occupancy using Gaussian normalization. ImageNet training first ternarizes activations under a teacher and then adds ternary weights and label supervision. The first and last layers are exempt. CIFAR uses one stage (§§3.2–4.2, pp. 4–6).

Table 3 (p. 9) offers a useful controlled result. With one-stage ResNet-18 training, normalization alone gives 66.2 and asymmetric thresholds alone give 66.3 from 65.2. Together they give 67.2 in the table, against 67.5 in the text. The tabulated gain looks nearly additive. The experiment does not tell us which codes the network used, or whether preserving more marginal entropy preserved more class information.

[Dqjz](https://openreview.net/forum?id=mWf3RGc6HG&noteId=pRM8PCSm3C) identifies the jump from stochastic probabilities in Eq. 7 to deterministic comparisons in Eq. 8. A probability cutoff of one half still leaves the two physical thresholds to specify. The reviewer also challenges Gaussian assumptions. [FfEp](https://openreview.net/forum?id=mWf3RGc6HG&noteId=kjGj0JN9mS) asks for both threshold gradients, the actual forward rule and the inference treatment of Eq. 9, including an apparent extra multiplication by the input. If that reading is literal, a centered layer with positive scale would map inputs to a multiple of their square. Negative codes would disappear for a negative lower threshold. Check the typesetting against code before drawing that conclusion. A continuous uniform density is unnecessary for equal discrete frequencies. Report the three counts per layer after training and test empirical tertiles against the Gaussian assumption, especially for one-sided activations. Track accuracy alongside those counts.

## Is the comparison about levels, training, or packing?

[8ZRJ](https://openreview.net/forum?id=mWf3RGc6HG&noteId=9Pss9QU59G) challenges the novelty of asymmetry, distillation and entropy regularization and questions the backward estimator, limited backbones and two-bit comparisons. Equation 6 already credits previous asymmetric thresholds. The distinct contribution would need to reside in the optimization. Table 2 (p. 8) places ResNet-50 at 73.6 without distillation and 74.5 with it, bracketing two-bit LSQ at 73.7 but below LCQ at 75.1. FfEp's requests to isolate RPReLU and disclose equal training cost become material when the ordering changes. The equal-epoch comparison within the authors' method (§4.4) addresses only part of that concern.

[TP94](https://openreview.net/forum?id=mWf3RGc6HG&noteId=Zcap7icDaN) supplies the most transferable test. A symmetric two-bit implementation can use exactly three values. Specify physical storage, accumulator width, conversion costs and actual arithmetic, then compare modern one-bit models as well. The introductory radix argument and Figure 2's bit-operation scale cannot determine system cost. Section 5 leaves circuit co-design for later. The [chair](https://openreview.net/forum?id=mWf3RGc6HG&noteId=RylNGEzbX6) records four unfavorable reviews and no rebuttal. The useful result is a training improvement under the tested recipe, with equal occupancy and hardware gains unresolved.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Dqjz](https://openreview.net/forum?id=mWf3RGc6HG&noteId=pRM8PCSm3C) | 60 | substantive | Links hard decisions and non-Gaussian layers to the mechanism. Does not isolate the missing backward rule. |
| [FfEp](https://openreview.net/forum?id=mWf3RGc6HG&noteId=kjGj0JN9mS) | 70 | substantive | Traces an extra factor through inference and asks for explicit gradients and training controls. A uniform continuous product is unnecessary. |
| [8ZRJ](https://openreview.net/forum?id=mWf3RGc6HG&noteId=9Pss9QU59G) | 60 | mixed | Questions the claimed estimator and cites overlap with prior thresholds. The broad two-bit performance criticism varies by baseline. |
| [TP94](https://openreview.net/forum?id=mWf3RGc6HG&noteId=Zcap7icDaN) | 70 | substantive | Separates the number of symbols from operand and accumulator storage. No implementation estimate resolves the comparison. |

<!-- checked pages=1-12 reviews=all discussion=all -->
