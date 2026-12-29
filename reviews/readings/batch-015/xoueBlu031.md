# SyRA-DiT: Synergistic Reconstruction-Aware Rotation for W4A4 Diffusion Transformers
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 2 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=xoueBlu031) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=xoueBlu031&noteId=LloLNZgdgv)

## Where the rotation must still run

The same DiT weights serve every denoising timestep while activation quantization ranges change with each token and step. [Section 4.2](https://openreview.net/pdf?id=xoueBlu031#page=5) rotates both operands by a common orthogonal matrix per linear layer. This preserves their unquantized product and changes which coordinates share a quantization group. A rotated static weight can be prepared once. [Algorithm 1, line 27](https://openreview.net/pdf?id=xoueBlu031#page=18) still applies scaling and the rotation to each incoming activation before it is quantized. This line decides the deployment claim.

After SmoothQuant scaling, a softmax over peak-to-RMS scores weights timesteps. The weighted within-step covariance eigenvectors and randomized Hadamard initialize the rotation. A Cayley update preserves orthogonality as a straight-through estimator optimizes joint layer output reconstruction with asymmetric group-128 fake quantizers. Finally GPTQ rounds the rotated weights using the weighted second moment.

**Three meanings of consistency.** [Equations 7–10](https://openreview.net/pdf?id=xoueBlu031#page=6) use common nominal weights, but relative reconstruction divides by each step's output energy plus ε. [Appendix A, Proposition 1](https://openreview.net/pdf?id=xoueBlu031#page=16) thus needs effective weights ωₜ/(‖Yₜ‖²+ε) even for the isolated weight-error quadratic. Algorithm 1 uses ωₜ. Even the normalized version would leave activation errors and their cross terms to be handled. And [p. 15](https://openreview.net/pdf?id=xoueBlu031#page=15) compares second moments of tokenwise averaged activations with averages of second moments. Properly weighted concatenation of token rows can reproduce the latter. The averaging objection has a narrower scope than a claim against pooling in general.

## Evidence and challenges

[Tables 1–3](https://openreview.net/pdf?id=xoueBlu031#page=8) report improved ImageNet FID over VETA-DiT at all four step and guidance settings. At 50 steps and guidance 1.5 the sequence is 249.98 for the W4A4 baseline, 7.80 with learned rotation, 6.28 with timestep weighting and 4.86 for FP16. VETA-DiT W4A4 gives 7.90. The untuned baseline collapse makes the latter comparison much more informative. The paper also reports PixArt relative FID 42.7 to 35.6 and mixed gains across video dimensions.

* [vGiv](https://openreview.net/forum?id=xoueBlu031&noteId=35H2H0iJyz) asked for newer comparators, calibration cost and the effect of using effective weights in GPTQ. The [second common reply](https://openreview.net/forum?id=xoueBlu031&noteId=3eaEv6PwZo) adds DiRotQ and LRQ-DiT for PixArt, DVD for video and training-based image comparisons. JustQuant has higher IS and slightly worse FID. Neither archived reply gives a normalized-weight GPTQ result.
* [p2BP](https://openreview.net/forum?id=xoueBlu031&noteId=vEKinA6Sjg) asked which stages change between ablation rows, how many samples and optimization steps are needed, and whether dense transforms are in the measured path. Table 3 bundles changes to initialization, reconstruction and rounding. Although replies and chair mention revisions, the archived responses do not supply separate effect sizes for those three changes or a calibration-time breakdown.
* [3NEQ](https://openreview.net/forum?id=xoueBlu031&noteId=izA76IPq7P) challenged novelty, untuned ViDiT-Q, weak collapsed baselines, theory and the actual kernel handling asymmetric groups. The [first reply](https://openreview.net/forum?id=xoueBlu031&noteId=TmNxiFRMvU) supplies a cost breakdown that changes the conclusion.

[Appendix B.4, Table 4](https://openreview.net/pdf?id=xoueBlu031#page=20) reports 347.6 versus 199.6 ms per image under CUDA graphs, a nominal 1.74× improvement. The response's revised A100 comparison is 341.3 ms and 1,671.7 MB for FP16 versus 193.3 ms and 1,065.2 MB for W4A4 GEMM alone. Restoring 112 dense FP16 rotations yields **370.4 ms and 4,086.2 MB**. The fc2 layers contribute about 84% of rotation cost. Even these numbers time a symmetric per-token prototype, distinct from the asymmetric group-128 quality pipeline. Replacing fc2 rotations with structured transforms gives reported FID 6.57 and **projected** 263.4 ms with **estimated** 2,984 MB.

The [chair requested follow-up](https://openreview.net/forum?id=xoueBlu031&noteId=T3BvcvA1kM). No reviewer follow-up appears. The [chair report](https://openreview.net/forum?id=xoueBlu031&noteId=5aJ1lQlCGB) recognizes the quality results, flags the timing discrepancy and remaining presentation errors and recommends rejection.

## Textbook correction

Keep the joint quality result separate from speed. Start the next experiment at fc2. Time dense and structured variants in the same asymmetric implementation that produces the samples. Compare against fixed rotations at matched memory, recording peak allocation, transform, dynamic range estimation and matrix multiplication separately. Then isolate the three temporal weighting choices.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vGiv](https://openreview.net/forum?id=xoueBlu031&noteId=35H2H0iJyz) | 60 | substantive | Separates the GPTQ input change from new comparators and asks for preparation cost. No follow-up establishes how the answer was weighed. |
| [p2BP](https://openreview.net/forum?id=xoueBlu031&noteId=vEKinA6Sjg) | 70 | substantive | Traces a required dense operation across sections and identifies bundled changes to the temporal ablation. Timing the full operation reverses the comparison. |
| [3NEQ](https://openreview.net/forum?id=xoueBlu031&noteId=izA76IPq7P) | 70 | substantive | Checks whether the measured path can implement the actual asymmetric groups, separately questioning collapsed controls. A strong test even without a follow-up. |

<!-- checked pages=1-23 reviews=all discussion=all -->
