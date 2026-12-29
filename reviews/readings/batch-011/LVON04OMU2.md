# Task-Aware QUBO Allocation for Mixed-Precision Quantization
Coverage | Paper: archived extracted text pp. 1–36 of 36 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 7 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=LVON04OMU2) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=LVON04OMU2&noteId=pvZyjSJ9fJ)

## The choice between searching for bits and training the bits you have

The original method tries to solve two different approximations. First, choose weight and input-activation precisions per convolution with a cheap discrete objective. Second, let a probabilistic tensor-train optimizer, PROTES, repair the mismatch between this objective and actual validation PSNR. Then ask how much of this advantage survives LSQ+ fine-tuning. The review exchange changes the recommended pipeline.

In [§3](https://openreview.net/pdf?id=LVON04OMU2#page=2) and [Appendices A–C](https://openreview.net/pdf?id=LVON04OMU2#page=13), weights get 4–8 bits and activations 6–8. The weight score multiplies candidate MSE by normalized smoothed squared-gradient information. The activation score multiplies **input** reconstruction error by the final-network consequence of a four-bit probe on the convolution **output**. Its reference changes from ground truth in development to FP32 predictions in additional architectures. The binary energy includes MAC-weighted products of weight and activation bits, exclusions to discourage incompatible branch choices and pair penalties in module traversal order. Consecutive modules can be on different paths. Equal bit width does not ensure compatible scales at actual addition sites.

Classical annealing, repair and local improvement yield one assignment. [Equation 47](https://openreview.net/pdf?id=LVON04OMU2#page=19) penalizes extra computation above that seed more heavily during direct search, still permitting overshoot. The [38-layer protected HalfUNet study](https://openreview.net/pdf?id=LVON04OMU2#page=20) splits resized patches after extraction, allowing shared source images. Its all-40-layer diagnostic is a separate experiment. [Table 10](https://openreview.net/pdf?id=LVON04OMU2#page=25) scores three public denoisers on 35 evaluation images disjoint from five calibration images, before recovery only. Static activation scales depend on the batch. LSQ+ also changes the quantizer and updates convolution parameters after four quantizer-only epochs.

[Table 1](https://openreview.net/pdf?id=LVON04OMU2#page=6) shows a tempting reversal at the tightest target. Refinement gains 0.625 dB before recovery and loses 0.174 dB afterward. The later paired-seed reply places that reversal inside recovery noise. At another target [Table 15](https://openreview.net/pdf?id=LVON04OMU2#page=30) finds +0.046 dB before and +0.007 after with one fixed recovery seed. Across validation subsets [Table 17](https://openreview.net/pdf?id=LVON04OMU2#page=32) reports 36.712 ± 0.037 dB yet only 37–58% joint precision agreement. A reproducible score can coexist with many substantially different assignments.

## What changed under review

[2nLz](https://openreview.net/forum?id=LVON04OMU2&noteId=kwmNjPLMyU) asked which components mattered, requested exact and differentiable controls, and suggested spending the refinement budget on more recovery. The [authors' first tests](https://openreview.net/forum?id=LVON04OMU2&noteId=UqB8JwZeIZ) found a weight-error estimator that overstated 7–8-bit error, also affecting the Hessian comparator. A hard-budget mixed-integer linear program solved the surrogate in under two seconds even at 260 convolutions. Spending roughly 490–500 seconds on 47 additional LSQ+ epochs beat annealed-seed refinement on every paired seed at 2.93%, 3.42% and 4.10%, by means of 0.19, 0.05 and 0.02 dB. The smallest individual advantage was 0.001 dB. A recovery-aware search objective remains untested.

[2nLz accepted that answer but challenged baseline fairness](https://openreview.net/forum?id=LVON04OMU2&noteId=eLAdL8QDBx). The [follow-up](https://openreview.net/forum?id=LVON04OMU2&noteId=Yg78zoB4E1) reports at least 99.95% budget use by exact, tuned FIT and tuned Hessian routes. After fine-tuning the latter two are within 0.04 and 0.08 dB of exact, respectively. The ported EdMIPS searches failed the assignment-stability criterion and underspent. Optimality applies to surrogate damage only.

[M7Y9](https://openreview.net/forum?id=LVON04OMU2&noteId=ovVM6pzeBy) asked when the search cost is rational and whether low activations intrinsically destroy quality. The [reply](https://openreview.net/forum?id=LVON04OMU2&noteId=0NT8aKNxwK) reverses a natural reading of [Table 23](https://openreview.net/pdf?id=LVON04OMU2#page=34). Exact optimization on HalfUNet selects the same assignment for all three menus at budgets ≥2.93%. The authors attribute the earlier larger-menu collapse to annealing error. Five-bit activations helped two other denoisers near 2.9%. The module-order interaction changed one assignment by 0.0004 dB. Corrected public-checkpoint refinement gains shrink to 0.03–0.07 dB from the submitted 0.27–1.01. [M7Y9 maintained the score](https://openreview.net/forum?id=LVON04OMU2&noteId=PpOzcnPXGF), [acknowledged by the authors](https://openreview.net/forum?id=LVON04OMU2&noteId=e0dfnkBd2I).

[y5GF](https://openreview.net/forum?id=LVON04OMU2&noteId=7PyDcQY1eM) challenged terminology, missing definitions, the adapted HAWQ comparison and CNN scope. The [first response](https://openreview.net/forum?id=LVON04OMU2&noteId=LhpZ6o6A4l) explains the tied-bit baseline and poor transfer of the denoiser sensitivity balance to classification. The [second](https://openreview.net/forum?id=LVON04OMU2&noteId=CnC7PhkhcO) reports Restormer at 39.39 dB versus uniform 38.66, with attention products untouched. The 4.10% convolution budget becomes 12.86% counting attention products too. [Table 16](https://openreview.net/pdf?id=LVON04OMU2#page=31) times floating-point fake quantization at 6.735 ms versus 3.002 ms FP32 on HalfUNet, with unchanged serialization.

## What survives

Use the [revision summary](https://openreview.net/forum?id=LVON04OMU2&noteId=ctB4g075M2) for corrected claims. The revision itself is absent from this archived PDF. After three-seed recovery, exact beats the best eligible uniform on the primary split by 0.17 and 0.13 dB at the two tight budgets and under 0.01 dB at the next two. Source-disjoint gains differ. Refinement starts from annealing, leaving the exact seed untested. The [chair](https://openreview.net/forum?id=LVON04OMU2&noteId=3TQkzF0SYh) judged the narrowed advantage small. For PTQ research, run an exact small-instance control before treating a bad route as a physical precision limit. Then compare the next hour of assignment search with the next hour of recovery.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [y5GF](https://openreview.net/forum?id=LVON04OMU2&noteId=7PyDcQY1eM) | 60 | mixed | The adapted HAWQ comparator affects interpretation. Other concerns primarily address definitions. |
| [M7Y9](https://openreview.net/forum?id=LVON04OMU2&noteId=ovVM6pzeBy) | 70 | substantive | Challenges the inference of intrinsic low-activation damage and revisits the search trade-off after the reply. |
| [2nLz](https://openreview.net/forum?id=LVON04OMU2&noteId=kwmNjPLMyU) | 80 | substantive | Proposes spending the refinement budget on recovery and tracks which corrected exact solutions still lack fine-tuning results. |

<!-- checked pages=1-36 reviews=all discussion=all -->
