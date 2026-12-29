# TRAQ · What can the router actually change?

[ICLR 2027 manuscript](https://openreview.net/pdf?id=mJmUiHJyf9#page=1) · [Decision](https://openreview.net/forum?id=mJmUiHJyf9&noteId=izDLaYh6Qn) · [Cheap tests](../../kill-tests.md)

## Why the unit of adaptation matters

A calibration loss can pay extra attention to one token while forcing it to use the same transform as all others. The authors want tokens to **choose a transform**. [Equations 7–13](https://openreview.net/pdf?id=mJmUiHJyf9#page=5) initialize two vectors from channel maxima for vision and text. For each token they score both by the negative mean absolute activation after division, use softmax to interpolate between the vectors, then undo that division after activation quantization and multiply by one shared quantized weight. [Equations 14–17](https://openreview.net/pdf?id=mJmUiHJyf9#page=6) also increase the calibration weight of the modality with the larger reconstruction error. The detached weights implement the gradient of a smooth maximum ([Appendix F](https://openreview.net/pdf?id=mJmUiHJyf9#page=20)). Each layer receives the previous quantized layer's outputs. This is a second mechanism.

[Table 2](https://openreview.net/pdf?id=mJmUiHJyf9#page=8) separates the two on W4A8 and W6A8. For Qwen2.5-VL-7B W4A8 OCRBench the scores are 66.4 unified, 68.6 with anchors, 77.5 adding routing alone, 76.9 adding calibration alone, and 80.2 with both. Routing adds 8.9 points without reweighting and 3.3 with it. Their conditional increments differ by 5.6 points. Both help in the table, but adding their standalone benefits overpredicts the combined gain. [Appendix A](https://openreview.net/pdf?id=mJmUiHJyf9#page=14) widens the scale range and shows exceptions such as 31.73 versus QuantExperts' 31.88 on 1B W4A8 MMMU.

[Appendices B–D](https://openreview.net/pdf?id=mJmUiHJyf9#page=16) explicitly distinguish ideal independent choices over a simplex from choices produced by this rule. A larger feasible set lowers the **optimal** loss or leaves it unchanged. The proposed rule minimizes an entropy-regularized surrogate. Agreement between activation size and the rule's output on one example (Spearman 0.96 in [Figure 3](https://openreview.net/pdf?id=mJmUiHJyf9#page=9)) checks implementation much more directly than quality. Measure agreement with post-restoration error on the same candidate anchors, regret at the chosen interpolation and improvement over a constant mixture. A scalar multiple of a single anchor can change its score without changing its individually decoded vector under dynamic per-token quantization. Mixing that anchor with another can still change the decoded vector.

## What the review exchange actually settled

* [hmTE](https://openreview.net/forum?id=mJmUiHJyf9&noteId=VuCDkfkLsm) appreciated the distinction between importance weighting and adaptation, the broad evaluation and component ablations. The reviewer requested simpler alternatives, an error-based rule and an explanation for A16. InternVL2-8B's dense OCRBench entry of 62.1 is below **all** four W4A16 baselines (71.5–75.1) and TRAQ (78.1). Matching checkpoint, preprocessing and scoring is a prior check before attributing that gap to quantization.
* [ZotP](https://openreview.net/forum?id=mJmUiHJyf9&noteId=O23Zb4cpOa) credited the compact design and a 75.4 to 80.2 W4A8 OCR improvement. The questions distinguish which parameters were fitted, which were held fixed at inference and which datatypes and timing boundaries actually produced [Table 3](https://openreview.net/pdf?id=mJmUiHJyf9#page=9). That table compares 14.2 and 14.4 ms prefill on one 354-token batch-one workload. Comparing complete systems leaves the incremental cost of adding this router unidentified.
* [YoJT](https://openreview.net/forum?id=mJmUiHJyf9&noteId=EGIdEVYYDt) identified the cancellation, the alternative score test and the need for numerical agreement between the timed and evaluated implementations. [Equation 2](https://openreview.net/pdf?id=mJmUiHJyf9#page=4) moves scale into the weights, whereas [Equation 13](https://openreview.net/pdf?id=mJmUiHJyf9#page=6) puts it back into the activation. If activations pass through exactly and the weights stay fixed, Equation 13 is independent of the router. This makes the paper's largest gain, 81.2 versus 73.5 on W4A16 Qwen OCR, especially diagnostic. Table 2 omits A16.

The [authors' reminder](https://openreview.net/forum?id=mJmUiHJyf9&noteId=guRVrrEyZM) and [two](https://openreview.net/forum?id=mJmUiHJyf9&noteId=CalDrwfpNb) [chair nudges](https://openreview.net/forum?id=mJmUiHJyf9&noteId=77JPqAJcCx) refer to a discussion that the supplied archive preserves only partly. [YoJT's follow-up](https://openreview.net/forum?id=mJmUiHJyf9&noteId=birrr8RSBg) accepted several explanations but kept the score pending matched storage and kernel details. The reviewer's acknowledgment cannot recover the earlier experimental tables. In the [surviving detailed reply](https://openreview.net/forum?id=mJmUiHJyf9&noteId=KzZrJGPl1u), the authors explain that A16 **mixes outputs from two modality-specific quantized weight grids**. Two four-bit grids use roughly the weight payload of one eight-bit grid before metadata and require two linear operations. The authors relinquish any efficiency advantage over W8A16. Compare once with a single eight-bit grid and once with the same two grids under constant mixing. The first tests practical value, the second the marginal contribution of routing.

A8 retains a single shared weight grid. The token-by-input-channel scale belongs inside the reduction. [Appendix I](https://openreview.net/pdf?id=mJmUiHJyf9#page=22) and the reply form a dequantized tile in registers before multiplication. Avoiding a full intermediate write is helpful. It leaves open what multiply instruction was timed and whether its outputs match the evaluation. The revised A16 description and the earlier OCR check are unavailable in the archived 23-page manuscript and ten notes.

The [chair](https://openreview.net/forum?id=mJmUiHJyf9&noteId=Mwsn55bdSI) valued routing, found many concerns addressed and emphasized recency of models. The cited Qwen-3.5 example does not match the archived paper's Qwen2.5-VL. [Reject](https://openreview.net/forum?id=mJmUiHJyf9&noteId=izDLaYh6Qn) therefore cannot be reduced to a vote against token adaptation or attributed solely to the dual weights.

## What transfers

Set the operator the method repairs to the identity. Derive what can still vary. If a reported gain survives where the formula predicts cancellation, first inventory parameters, stored copies and executed branches at **that setting**. A coherent alternative path can rescue the observation while changing which result the method is evidence for.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hmTE](https://openreview.net/forum?id=mJmUiHJyf9&noteId=VuCDkfkLsm) | 60 | substantive | Distinguishes importance from adaptation and asks for simpler alternatives that could explain the measured benefit. |
| [ZotP](https://openreview.net/forum?id=mJmUiHJyf9&noteId=O23Zb4cpOa) | 60 | substantive | Separates parameters fitted in calibration from those active at inference and checks which examples drive the change. |
| [YoJT](https://openreview.net/forum?id=mJmUiHJyf9&noteId=EGIdEVYYDt) | 80 | substantive | Identifies algebraic cancellation and asks whether the fast and evaluated implementations agree numerically. Follows up on the execution gap. |

<!-- checked pages=1-23 reviews=all discussion=all -->
