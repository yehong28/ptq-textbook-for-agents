# Query Complexity of Forward-Only Hebbian Learning: Theory and a Native Fit for Diffusion Models
Coverage | Paper: archived extracted text pp. 1–27 of 27 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=NR8lYUNnka) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=NR8lYUNnka&noteId=4Kf9lLVEFR)

## Can a forward-only update be priced from the architecture?

The proposed use is memory-constrained adaptation across a hard decision. The executed studies train small networks from scratch. [Equation 1](https://openreview.net/pdf?id=NR8lYUNnka#page=3) evaluates a loss on opposite perturbations, divides the difference by twice the radius and multiplies by the random direction. The authors frame this familiar antithetic estimator as a local rule receiving one common scalar. Their proposed advance is predicting how many probes will produce useful feedback, particularly when denoising residuals separate in frequency.

[Appendices A–B](https://openreview.net/pdf?id=NR8lYUNnka#page=12) define a population ratio involving a squared mean projection and a second moment. In an isotropic Gaussian linearized problem, or for a quadratic objective with central differences, the ratio equals M/(M + D + 1) with M probes in D dimensions. This differs from averaging the realized squared cosines. Targeting a ratio of one quarter costs approximately (D + 1)/3 probes, two loss queries each. Moving from that identity to replacing parameter dimension with a number of coupled outputs and dividing by a count of independent channels is the central unverified step.

## What the reviewers challenged

- [eAzJ](https://openreview.net/forum?id=NR8lYUNnka&noteId=GPVPTZCN0o) asked how one scalar supplies several feedback channels and requested measured cross-channel parameter coupling in the actual CNNs and U-Nets. [Section 3.5](https://openreview.net/pdf?id=NR8lYUNnka#page=5) recognizes that separability of loss terms alone is insufficient, then [Section 5.1](https://openreview.net/pdf?id=NR8lYUNnka#page=6) infers unit coupling from a spectral decomposition. The reviewer also caught a smoothing issue. [Appendix C.1](https://openreview.net/pdf?id=NR8lYUNnka#page=13) restricts the exact smoothed-gradient identity to Gaussian probes despite Proposition 1's broader symmetry statement. The convex Lipschitz argument for Proposition 4 uses unbiasedness for the original gradient without controlling smoothing error. The resulting minimax comparison remains unsupported.
- [CTqU](https://openreview.net/forum?id=NR8lYUNnka&noteId=M4qNP6hDfb) appreciated the hard-code example but flagged the remaining DDPM gap, the missing replication, and two arithmetic inconsistencies. The printed additive update with positive learning rate follows the estimated loss gradient uphill. [Equation 13](https://openreview.net/pdf?id=NR8lYUNnka#page=14) drops the +1 from (D + 1)/M when subtracting the squared mean from the second moment. Shared parameters in a sparsely routed model also provide a revealing test. Different experts can receive separate examples while their training errors depend on one router. Count independent parameter signals before projecting savings from expert count.
- [DFBx](https://openreview.net/forum?id=NR8lYUNnka&noteId=XJJZtOCkCm) isolated the missing dependence on feedback bandwidth K. Substitution of D = S gives linear scaling in S. In [Appendix D.2](https://openreview.net/pdf?id=NR8lYUNnka#page=16), independent blocks each have size S and the total dimension grows as SK. Adding blocks while holding block width fixed changes the problem. At maximal score mixing the measured block loses its own signal altogether. Neither endpoint verifies a 1/K reduction at fixed problem size. The actual probe counts in [Tables 10–12](https://openreview.net/pdf?id=NR8lYUNnka#page=25) come from parameter count. Like the other reviewers, DFBx wanted a matched comparison to existing zeroth-order methods.

There was no archived author response. The [chair](https://openreview.net/forum?id=NR8lYUNnka&noteId=SUK6yp5XaR) rejected on limited novelty and missing equal-query controls.

## Evidence worth keeping

[Appendix F and Table 4](https://openreview.net/pdf?id=NR8lYUNnka#page=21) isolate the route into a roughly 45K-parameter encoder behind a hard codebook. Over 800 steps with a trainable decoder and moving-average codebook, pixel accuracy is 0.920 for a frozen encoder, 0.959 with probes and 0.970 with straight-through gradients. Equal steps conceal different numbers of forward evaluations. [Table 5](https://openreview.net/pdf?id=NR8lYUNnka#page=22) also shows sensitivity to perturbation scale. Separately, [Appendix J](https://openreview.net/pdf?id=NR8lYUNnka#page=25) reproduces denoiser scores across three seeds but fails to recover the headline autoencoder results under its assumed checkpoint protocol. Despite conflicting future-work language, [Appendix K](https://openreview.net/pdf?id=NR8lYUNnka#page=27) reports a real multistep DDPM experiment. The noisy budget reaches SSIM 0.274 against 0.762 with backpropagation.

For PTQ, test a frozen quantized layer with a small trainable correction. Measure how often opposite perturbations change code assignments and improve held-out loss per two forward calls. Even a large Euclidean probe norm may project weakly onto a particular cell normal. Compare global and genuinely separate feedback with equal model queries and memory accounting that includes probe and optimizer storage. That directly tests the missing mechanism.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [eAzJ](https://openreview.net/forum?id=NR8lYUNnka&noteId=GPVPTZCN0o) | 70 | substantive | Questions how scalar feedback supplies independent channels and distinguishes output separation from parameter coupling. |
| [CTqU](https://openreview.net/forum?id=NR8lYUNnka&noteId=M4qNP6hDfb) | 70 | substantive | Checks two numerical inconsistencies and distinguishes the illustrative example from the unreplicated diffusion result. |
| [DFBx](https://openreview.net/forum?id=NR8lYUNnka&noteId=XJJZtOCkCm) | 70 | substantive | Substitutes the special case into the bound and tracks the missing feedback-bandwidth dependence. |

<!-- checked pages=1-27 reviews=all discussion=all -->
