# OAR: Training Quantization-Friendly Object Detectors via Outlier-Aware Restriction
Coverage | Paper: archived extracted text pp. 1–11 of 11 through references. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=TtALfYr3Hp) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=TtALfYr3Hp&noteId=VxVggWZ1tS)

## Separate training the checkpoint from quantizing it

The authors want one detector checkpoint that retains useful properties across several downstream bit widths and quantizers. Their motivating observation is that classification and regression layers at matched depth have different activation spreads. [Figure 2](https://openreview.net/pdf?id=TtALfYr3Hp#page=4) examines pre-activation inputs on the first 100 COCO validation samples, one depth and pyramid level. [Equations 5–14](https://openreview.net/pdf?id=TtALfYr3Hp#page=4) penalize variation in sample standard deviation around a moving target and large peaks relative to that sample's spread. They add learned task output multipliers and weight a kurtosis penalty targeting 1.8 by the maximum weight magnitude. The losses affect backbone and neck as well as heads. Each branch gets a separate scale. There is no explicit constraint equating the two branches' quantization errors.

[Section 4.1](https://openreview.net/pdf?id=TtALfYr3Hp#page=7) uses per-channel weights, per-tensor activations, and eight-bit exceptions for first and last layers. With EMA-MSE activation calibration and min/max weights, [Table 1](https://openreview.net/pdf?id=TtALfYr3Hp#page=5) gives ATSS INT4 mAP 32.36 → 35.39, while FP32 shifts 39.45 → 39.30. Thus the within-checkpoint loss shrinks from 7.09 to 3.91. [Table 2](https://openreview.net/pdf?id=TtALfYr3Hp#page=6) shows a much smaller QDrop gain on the same task, 36.55 → 37.09. Naive INT4 YOLOX-tiny is near zero both ways. Any general statement about improvement needs the model, calibration method and bit width.

## Three readings of the comparison

- [7au4, 2](https://openreview.net/forum?id=TtALfYr3Hp&noteId=K535IZTqQa) argued that pretraining with these losses breaks the premise of PTQ, sought direct QAT use, alternative observers, BRECQ, AdaRound and transformer detectors. The distinction matters for someone handed an existing checkpoint. The paper explicitly proposes training from scratch followed by calibration, a legitimate separate workflow. [Table 3](https://openreview.net/pdf?id=TtALfYr3Hp#page=6) also shows a downstream LSQ route with and without HQOD. It leaves open whether adding these losses during QAT alone is cheaper or better.
- [5sTY, 2](https://openreview.net/forum?id=TtALfYr3Hp&noteId=AX1jjdLR9c) flagged the unresolved §3.3 cross-reference, asked how much extra training is required and proposed combining with smoother or rotated representations. The detector would need a valid function-preserving transformation across its nonlinearities and branch boundaries before that comparison. The reviewer calls out QDrop on ResNet-50 RetinaNet at INT2. The regularized checkpoint scores 16.70 versus 17.05 without OAR. That regression is real. Falling short of FP32 alone would tell us much less.
- [NkUe, 2](https://openreview.net/forum?id=TtALfYr3Hp&noteId=96t3szV6yn) questioned novelty, the link between regularizers and error, small heterogeneous gains and baseline age. [Table 6](https://openreview.net/pdf?id=TtALfYr3Hp#page=9) supports conditional gains in one removal order, 23.96 → 25.92 → 26.18 → 27.75. The 0.26 attributed to adding output adaptation is paired with a 0.54 FP32 gain. Its isolated effect on quantization robustness is therefore questionable. No author response is archived. The [chair](https://openreview.net/forum?id=TtALfYr3Hp&noteId=wVFub99KUa) summarizes these objections without resolving them.

## The experiment worth carrying forward

In [Table 5](https://openreview.net/pdf?id=TtALfYr3Hp#page=8) quantizing only classification activations to two bits gives 29.53 mAP, versus 30.83 when perturbing regression alone. After OAR those values become 31.46 and 31.56. Both improve as the gap closes, which matters because an equal gap is also possible with two damaged branches. This is an unusually useful intervention even for a frozen checkpoint. Cross classification-only, regression-only, both and neither at fixed calibration. Report the interaction on mAP as well as separate logit and localization errors. Repeat on each training ablation. A learned multiplier above one in [Figure 4](https://openreview.net/pdf?id=TtALfYr3Hp#page=7) expands a fixed logit by Eq. 11. Any beneficial contraction would have to appear upstream during learning. Measure that pre-multiplier range directly before claiming a mechanism.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [7au4](https://openreview.net/forum?id=TtALfYr3Hp&noteId=K535IZTqQa) | 60 | mixed | Highlights the cost of checkpoint training and proposes relevant calibration controls. Overstates the incompatibility with a distinct downstream PTQ stage. |
| [5sTY](https://openreview.net/forum?id=TtALfYr3Hp&noteId=AX1jjdLR9c) | 60 | mixed | Finds an unresolved section pointer and an informative INT2 corner case. Feasibility of rotating these detector branches goes unexamined. |
| [NkUe](https://openreview.net/forum?id=TtALfYr3Hp&noteId=96t3szV6yn) | 50 | mixed | Identifies the missing link from regularizer to sensitivity. Does not assess the single-branch perturbations in Table 5. |

<!-- checked pages=1-11 reviews=all discussion=all -->
