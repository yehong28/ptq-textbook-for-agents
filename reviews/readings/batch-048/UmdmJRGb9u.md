# DLLMQuant | Follow the changing decision through time

[Submission](https://openreview.net/pdf?id=UmdmJRGb9u#page=1) · [Rejected](https://openreview.net/forum?id=UmdmJRGb9u&noteId=T4vGSryzE1) · all 17 extracted pages and 13 archived notes. The PDF and reviews reflect different stages of editing.

A masked diffusion generator repeatedly evaluates the full sequence, committing a subset of positions. Quantization can change *which* positions commit before it changes their chosen words. The paper tries to cover early and late states during calibration, fit value precision to attention, and emphasize likely commitments during GPTQ. [Table 1](https://openreview.net/pdf?id=UmdmJRGb9u#page=8) has LLaDA GSM8K at 44.57 for QuaRot and 56.25 with the package, still below 67.48 full precision. This is a motivation to isolate the mechanism.

## Which component earned the result?

- [ZDdf](https://openreview.net/forum?id=UmdmJRGb9u&noteId=RJkCGyHGlJ) and [8GDD](https://openreview.net/forum?id=UmdmJRGb9u&noteId=tGVZcSxroR) ask what consumed the new Hessian. [Authors](https://openreview.net/forum?id=UmdmJRGb9u&noteId=CRZ7AFROK9) say QuaRot included GPTQ and they also adapted GPTQ for AWQ. Freeze rotation, smoothing, calibration trajectories and solver before swapping only the statistic. In [Eq. 10](https://openreview.net/pdf?id=UmdmJRGb9u#page=7) each token multiplier occurs **twice**. At confidence 0 the masked and unmasked costs have coefficients 1 and 0.49. At confidence 1 they have 4 and 2.89. Check these four values against the implementation because the [tuning reply](https://openreview.net/forum?id=UmdmJRGb9u&noteId=Puy7KgWSxj) reverses some mask terminology.
- [HiH2](https://openreview.net/forum?id=UmdmJRGb9u&noteId=2fiNGdYsyD) asks which operand the scaling fixes. For probabilities P and values V, total error is (P−P′)V + P′(V−V′). The [reply](https://openreview.net/forum?id=UmdmJRGb9u&noteId=aTMl1znPuW) motivates reducing the second term. The first can remain large and the two can cancel. [8GDD’s reply thread](https://openreview.net/forum?id=UmdmJRGb9u&noteId=3UppWmXEBS) cites lower cumulative error. Replay both precisions on identical teacher states, then let commitments diverge. Log the first change in committed indices, word errors conditional on the same index and final quality. A lower curve alone cannot identify the rate of amplification.
- [DkrN](https://openreview.net/forum?id=UmdmJRGb9u&noteId=dellLsf32x) asks what the added search costs and whether the proportions transfer. [Algorithm 1](https://openreview.net/pdf?id=UmdmJRGb9u#page=5) bins the **unmasked fraction** inside each block. Quotas need reachable bins and actual state snapshots. The pseudocode adds x, with no explicit state update. Log realized counts and distinct trajectories for each block and ratio. Sweep the same count under a different commitment schedule. [Appendix A.3](https://openreview.net/pdf?id=UmdmJRGb9u#page=14) shows 512 to 1,024 barely moves GSM8K (56.25 to 56.27) and lowers HumanEval (28.92 to 28.03). The reply’s OSTQuant average changes from 55.36 to 55.09 with the package, unlike the appendix’s 54.53 to 55.30. Which recipe ran is unresolved.

## Audit the referees and the totals

[Table 3](https://openreview.net/pdf?id=UmdmJRGb9u#page=9) does give throughput, and the reply explains the fixed response and lack of conventional prefill/decode split. Reciprocals alone would add little. Compute 50.14 / 34.59 ≈ **1.45**, against the printed 1.71. Together with 1.70 and 1.54 the mean of ratios is ≈1.56, below the claimed 1.6. Time the same number of *committed output tokens*, batch size and denoising steps. Also [Table 4](https://openreview.net/pdf?id=UmdmJRGb9u#page=13) lists 53.36 for QuaRot + TMAS + IA-AQ. Its nine displayed scores average 52.28. Recompute every contrast from cells before attributing the gain.

Two reviewers cite a placeholder the authors acknowledge. The extracted appendix does contain ablations. Preserve that version difference when interpreting the [follow-up](https://openreview.net/forum?id=UmdmJRGb9u&noteId=f3ReBZiRvQ). The [chair](https://openreview.net/forum?id=UmdmJRGb9u&noteId=a3AMeNLTFZ) explicitly values polish as well as timing and transfer. The projected score changes in that note are estimates.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZDdf](https://openreview.net/forum?id=UmdmJRGb9u&noteId=RJkCGyHGlJ) | 60 | mixed | Proposes a clean same-solver Hessian substitution. The timing question fails to specify what a reciprocal would add. |
| [DkrN](https://openreview.net/forum?id=UmdmJRGb9u&noteId=dellLsf32x) | 60 | substantive | Isolates offline search cost and two fitted constants. No later test of the conflicting comparison. |
| [HiH2](https://openreview.net/forum?id=UmdmJRGb9u&noteId=2fiNGdYsyD) | 70 | mixed | Checks the actual ARC order, separates the two attention operands and returns after revision. Considerable emphasis on cosmetic details and little adjudication of residual error. |
| [8GDD](https://openreview.net/forum?id=UmdmJRGb9u&noteId=tGVZcSxroR) | 70 | substantive | Separates reduced level from continuing accumulation and identifies a missing solver transition. The lack of a Hessian requirement alone does not rule out using one. |

<!-- checked pages=1-17 reviews=all discussion=all -->
