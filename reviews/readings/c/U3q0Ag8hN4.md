# SoftWater · The Rate-Distortion Geometry of Softmax Quantization
Coverage | Paper: extracted text pp. 1–20 of 20, including appendices. Figure images and implementations excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=U3q0Ag8hN4) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=SbkbT7UMm5)

## What changes at the final layer?

A vocabulary projection in a small language model can be large enough to dominate storage after the body is compressed. For equal logit errors, changing the relative scores of plausible next tokens often matters more than shifting thousands of implausible alternatives. [§§3–4, pp. 4–6](https://openreview.net/pdf?id=U3q0Ag8hN4#page=4) start with expected forward KL from the original distribution p to the quantized distribution. For logit perturbation δ the second-order term is half the variance of δ under p. A constant shift to every logit has exactly zero cost. That simple check already shows why a diagonal approximation must be tested.

There are three steps between this observation and [Algorithm 1, p. 7](https://openreview.net/pdf?id=U3q0Ag8hN4#page=7). The Taylor approximation must survive finite errors. Independent subtractive dither cancels cross-row terms in expectation, though the final encoder omits dither. Separability then replaces each class-weighted feature second moment by one shared feature second moment times the class's average curvature. Equation 16 identifies the omitted covariance between class curvature and squared error along that row’s feature direction. A uniform prior with weight 0.1 limits coarsening for rare classes. The resulting grid spacing varies inversely with the square root of mean smoothed pₖ(1−pₖ) and with a feature Cholesky diagonal. A single rate control and column entropy coding make these spacings operational.

## The evidence for spending bits unequally

[Table 5, p. 12](https://openreview.net/pdf?id=U3q0Ag8hN4#page=12) keeps the body in FP16, retaining a separate FP16 input embedding for tied models. Across five models, three rates and four metrics the authors report 59 of 60 wins over released WaterSIC without fine-tuning. For Llama-3.2-1B at two bits, WikiText-2 KL falls from 0.06192 to 0.00957. [Table 14, p. 18](https://openreview.net/pdf?id=U3q0Ag8hN4#page=18) gives a better attribution test. A smoothed empirical unigram gives 0.02146, while the model's mean probability alone gives **0.00952**, slightly better here than the curvature version. Curvature wins all 15 C4 KL comparisons against the means. The first-order practical discovery is how much model probabilities already buy.

[Tables 3–4, p. 8](https://openreview.net/pdf?id=U3q0Ag8hN4#page=8) restore the input/output tie on Llama-3.2-1B-Instruct. With a two-bit body, replacing the FP16 head cuts stored size from 737.3 to 297.0 MiB. WikiText-2 perplexity rises 3.7% and C4 perplexity 10%. Both head quantizers have the same tabulated storage. The gain is the quality attainable at that size.

## Read the reviews against the actual controls

- [KGHV](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=0DIeyISxQe) valued the simple derivation, large multi-model effects and LAMBADA gains. The reviewer wanted a wider baseline set spanning grouped, lattice and loss-aware quantizers, calibration-seed variance, two-bit Taylor checks, fixed-rate comparisons, inference kernels, memory and latency, plus validation outside language modeling. [§5, p. 6](https://openreview.net/pdf?id=U3q0Ag8hN4#page=6) specifies a released WaterSIC baseline minus fine-tuning. SoftWater additionally omits shrinkage and rescaler optimization. Describing both as stripped of every refinement would misstate the comparison. The +34.9% KL illustration in this review belongs to **WaterSIC** in Table 3. SoftWater gives +7.9% there.
- [FsY2](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=oClNMdLMVT) liked the design and targeting evidence but questioned anisotropy, higher-order errors, the smoothing floor on unseen classes, transfer, large-vocabulary costs and compatibility with all refinements. Some objections are answerable directly. [Tables 11–13, pp. 16–17](https://openreview.net/pdf?id=U3q0Ag8hN4#page=16) do include seven zero-shot tasks, albeit on one model. Equations 13–14 describe a shared factorization and one global rate knob. [Table 10, p. 15](https://openreview.net/pdf?id=U3q0Ag8hN4#page=15) answers the Wikipedia-to-code question. Two-bit SoftWater code KL is 0.218 after WikiText calibration and 0.052 after code calibration. WaterSIC with WikiText gets 0.151. No universal optimum follows.
- [a4vC](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=Or3UnSpgt3) supplied the most discriminating tests. [Table 15, p. 19](https://openreview.net/pdf?id=U3q0Ag8hN4#page=19) compares a class-diagonal quadratic with a smoothed separable approximation on one model. Its 7–10% discrepancy cannot certify the omitted cross-row terms or the Taylor expansion. Also, Table 10 changes both calibration factors. Separately swap feature covariance and class weights to identify which carries domain information. The reviewer appropriately limited the deployment evidence to storage and distribution quality.

No author response is archived. The [chair](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=SATxa1CwjN) broke a borderline split in favor of novelty and reported improvements.

## Textbook correction

Keep class-dependent allocation. Withhold claims that the whole approximation is accurate to 10% or that storage savings imply fast inference. On identical two-bit perturbations report actual KL, the full quadratic, its class diagonal and the separable proxy per token. Sweep smoothing and stratify by calibration support. A large cross-class discrepancy with a small separability discrepancy would redirect effort toward correlated row errors even if every aggregate result above replicates.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [KGHV](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=0DIeyISxQe) | 50 | mixed | Identifies relevant competing families but gives relatively little evidence that one particular omission changes the claim. |
| [FsY2](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=oClNMdLMVT) | 60 | substantive | Asks what happens to unseen classes at the smoothing floor alongside approximation and scaling concerns. |
| [a4vC](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=Or3UnSpgt3) | 70 | substantive | Separates the diagonal approximation from its smoothed implementation and asks which change accounts for the result. |

<!-- checked pages=1-20 reviews=all discussion=all -->
