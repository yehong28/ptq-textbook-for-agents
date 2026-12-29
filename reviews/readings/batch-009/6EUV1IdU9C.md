# From Predictable Discrepancy to Residual Variance — Correcting Quantized DDIM Sampling

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. The chair reports no rebuttal.

[Manuscript](https://openreview.net/pdf?id=6EUV1IdU9C#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6EUV1IdU9C) · [Chair](https://openreview.net/forum?id=6EUV1IdU9C&noteId=E05mjQbLvl) · [Reject](https://openreview.net/forum?id=6EUV1IdU9C&noteId=nF2HDxV9TG)

## Train on the states your intervention creates

The authors leave a quantized diffusion denoiser frozen. At selected steps a learned scalar adjusts its time input to better imitate the full-precision prediction at the nominal time on the **same latent**. SPEC keeps the DDIM time grid and transition coefficients fixed. The authors rerun the sampler with that branch active, then train a second branch on the new states to predict the residual tensor (pp. 3–5, Eqs. 2–14). Using 500 trajectories by default and eight refresh steps, the method adds 13.6% theoretical bit operations on CIFAR-10 W4A8 (Tables B-2 and 4, pp. 18 and 8).

The held-out predictable error ratio measures the fraction of aggregate squared discrepancy removed. Both sides are evaluated on states visited by complete SPEC (p. 20). The reported 82.7–88.1% gives a precise local result. Appendix A.2 (pp. 12–14) makes a different comparison. Lower per-step RMS errors on each sampler’s own trajectories tighten an upper bound on final deviation under shared noise. Actual final deviations can have either ordering under two such bounds.

## A better image score can conceal worse imitation

[tvKD](https://openreview.net/forum?id=6EUV1IdU9C&noteId=KJTOyWBNQr) observes that the quantized CIFAR-10 baseline already beats FP32 on deterministic W8A8 FID, 3.80 versus 4.22 (p. 7). Another FID gain cannot tell us whether the corrector recovered the teacher. Pair final samples on identical noise and directly measure their discrepancy. Replicate both arms for modest gains and expand the 3,000-image LSUN comparisons. The reviewer also asks for the offset distribution within each timestep, a constant lookup control, the SmoothL1 threshold and an explanation of the Inception Score loss with MSE training (Table C-1, p. 20).

[gNde](https://openreview.net/forum?id=6EUV1IdU9C&noteId=DaUM13QEQt) asks why a learned corrector beats simpler schedule and variance calibrations such as StepbaQ and PTQD. Matched Q-Diffusion comparisons isolate adding the system but leave that choice unresolved. Other concerns include uneven baseline coverage, notation, text-to-image models and few-step samplers. A telling failure appears in Table C-4 (p. 21). Transferring the DDIM-trained corrector to third-order DPM-Solver++ worsens W4A8 FID from 7.01 to 12.16. As tvKD suggests, retraining on solver-specific stages would distinguish distribution mismatch from an architectural limit.

## Apply the same standard to the final intervention

[uj91](https://openreview.net/forum?id=6EUV1IdU9C&noteId=gXuKyVPlmG) credits the U-ViT and ImageNet gains but identifies an asymmetry. For stochastic sampling the authors fit a Student-t marginal on residuals from complete SPEC and reduce injected noise accordingly (pp. 5–6). This changes the visited states again. They freeze the variance estimates **before** this change.

Table 5 (p. 9) shows better FID with Student-t than empirical variance. To test the proposed explanation, compare both estimates against independent second moments before and after enabling the new schedule. Then recalibrate on the changed trajectories. Measure directional covariance and correlation with inherited noise as well. A small channel mean cannot verify the conditional assumptions of Appendix A.3 (pp. 15–16). The [chair](https://openreview.net/forum?id=6EUV1IdU9C&noteId=E05mjQbLvl) cites the absence of a rebuttal. These remain live hypotheses.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [tvKD](https://openreview.net/forum?id=6EUV1IdU9C&noteId=KJTOyWBNQr) | 70 | substantive | Notices the compressed baseline already beats the full-precision reference on FID. That undermines an inference of fidelity recovery. |
| [gNde](https://openreview.net/forum?id=6EUV1IdU9C&noteId=DaUM13QEQt) | 60 | substantive | Proposes simpler schedule and variance controls as alternatives to the learned correction. No independent measurement. |
| [uj91](https://openreview.net/forum?id=6EUV1IdU9C&noteId=gXuKyVPlmG) | 70 | substantive | Traces the stochastic residual fit to a different source trajectory. This can change which comparison identifies the correction. |

<!-- checked pages=1-21 reviews=all discussion=all -->
