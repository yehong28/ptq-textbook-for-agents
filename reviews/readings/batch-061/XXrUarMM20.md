# Efficient and Quantization-Friendly Ternary Fourier Convolution Algorithms

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=XXrUarMM20#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=XXrUarMM20) · [Chair](https://openreview.net/forum?id=XXrUarMM20&noteId=iurv4xBkEe) · [Reject](https://openreview.net/forum?id=XXrUarMM20&noteId=bHoTIreHyb)

## Which part of this convolution is ternary?

The forum title uses Ternary Fourier Convolution. The revised PDF uses **Symbolic Fourier Convolution** after [tjrq](https://openreview.net/forum?id=XXrUarMM20&noteId=m1uttmsgQK) pointed out that only the input and weight transforms have coefficients in {−1, 0, 1}. The aims are to preserve accuracy with fixed-width arithmetic and to need fewer multiplications per output. Section 3 represents Fourier coefficients symbolically, reduces their powers using polynomial identities and recovers additional linear convolution outputs from the circular result with boundary corrections. Section 4 calibrates frequency-dependent scales and updates weights and scales against teacher features from about a hundred unlabeled images. Spatial inputs and weights remain eight bit when the transform precision is varied (§5.1).

Three checks anchor the claims.

- For a 6×6 output tile and 3×3 kernel, direct convolution uses 324 products per input/output channel pair. Appendix A.1 reports 100 or 88 depending on symmetry exploitation. The 3.68-fold reduction requires 88. Table 1 shows a normalized FP16 error of 2.2 versus 4.8 for a similarly priced Winograd option.
- In the scalar example on p. 5, replacing a6 times w1 by a0 times w1 requires adding (a0 − a6) times w1. The printed correction has the opposite sign. Verify each boundary independently against direct convolution before measuring quantization error. The example alone cannot diagnose the implementation.
- Table 2 (p. 9) reports 34.3 G bit operations with ResNet-18 SFC6 at eight bits versus 96.2 G for the reference. The per-network savings depend on how many layers qualify. The model accuracy displayed is 69.5 against 69.7. The precision of those rounded figures matters to any strict claim about a drop below 0.2 points.

## What the reviewers changed

[uiWW](https://openreview.net/forum?id=XXrUarMM20&noteId=7Sx8veraov) asks why this approach matters alongside pruning or lower precision, what it saves in practice and whether it extends to fully connected layers. The [motivation](https://openreview.net/forum?id=XXrUarMM20&noteId=NPnOVVOcWD) is compatibility with quantization. The [timing](https://openreview.net/forum?id=XXrUarMM20&noteId=JC8RA0F2bO) is 73 versus 128 microseconds for a single FP32 convolution on a laptop GTX 1650. The [scope answer](https://openreview.net/forum?id=XXrUarMM20&noteId=z3GyMAHJbT) excludes fully connected layers. A bit-operation ratio cannot establish model compression or INT8 latency.

Beyond [terminology and timing](https://openreview.net/forum?id=XXrUarMM20&noteId=tgSZdoFSrX), tjrq elicited [compact-model accuracy results](https://openreview.net/forum?id=XXrUarMM20&noteId=dV9pGiHAO2) on CIFAR-10 and a [critical qualification](https://openreview.net/forum?id=XXrUarMM20&noteId=T7yTL1aA3x). Pointwise convolutions receive no acceleration, and depthwise layers can remain limited by data movement. Under four-bit transform quantization, the added AdaQuant comparison gives 55.84 for the two-dimensional SFC example but 63.02 for a one-dimensional variant and 63.47 for standard convolution. The [revision](https://openreview.net/forum?id=XXrUarMM20&noteId=btg3U2a10N) recommends different transforms for different precisions.

[NNvf](https://openreview.net/forum?id=XXrUarMM20&noteId=qevOnsIybp) asked for evidence from intermediate features, scale optimization and parameter accounting. The [ablation](https://openreview.net/forum?id=XXrUarMM20&noteId=eXqznO4hes) reports 67.42 to 69.58 with scale fine-tuning. Tables 3–4 on p. 14 separately give 69.18 to 69.54 for frequency-specific activation scales and only 69.54 to 69.60 for additional filter granularity. The [follow-up](https://openreview.net/forum?id=XXrUarMM20&noteId=1mK5aum4oa) elicited [feature errors and timings](https://openreview.net/forum?id=XXrUarMM20&noteId=mA2t6RfCpf). Appendix A.2 reports that lower reconstruction error under one calibration method failed to improve accuracy. The [chair](https://openreview.net/forum?id=XXrUarMM20&noteId=iurv4xBkEe) credited substantial progress but sought stronger comparisons. Measure hardware cost for each scale choice first. The most detailed filter scheme buys very little here.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [uiWW](https://openreview.net/forum?id=XXrUarMM20&noteId=7Sx8veraov) | 60 | mixed | Asks where the operation applies and presses for latency. Calls a direct convolution reduction an advantage over other fast methods without a matched denominator. |
| [tjrq](https://openreview.net/forum?id=XXrUarMM20&noteId=m1uttmsgQK) | 70 | substantive | Distinguishes transform coefficients from operand precision and requests layer types that expose limitations in compact models. Low-bit alternatives still need matching calibration budgets. |
| [NNvf](https://openreview.net/forum?id=XXrUarMM20&noteId=qevOnsIybp) | 70 | substantive | Asks for scale and representation ablations and returns for training and inference time. Intermediate agreement alone leaves the task outcome unresolved. |

<!-- checked pages=1-14 reviews=all discussion=all -->
