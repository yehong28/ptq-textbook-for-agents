# Why does Post-Training Quantization Work?

Coverage | Paper: pp. 1–46 of 46 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=8qOKRk4Hvt#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8qOKRk4Hvt) · [Chair](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=8iVznOoNTK) · [Accept](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=c4G4JwFuCK)

## Which errors counteract one another?

Qwen3-32B at random initialization and after pretraining has similar weight reconstruction cosine under NVFP4. The former shows 5.5 times the final absolute hidden error on C4 (Figure 1, p. 3). This comparison motivates a question about propagation. It cannot isolate the effects of training.

Proposition 1 (p. 4) expands squared hidden error into the previous error energy, update-error energy and twice their inner product. A negative interaction reduces the sum relative to orthogonal accumulation. Total error can still grow. Equation 22 (p. 36) is essential to interpretation. A block's update difference includes the effect of changing weights at a fixed input and the block's response to receiving an already perturbed input. The authors attribute virtually all the negative cumulative interaction in their Qwen3-32B example to the latter (§5.2, pp. 8–9). Fresh rounding noise need not predict and cancel the previous error.

At the output, the authors separate length mismatch from angular change (p. 5). Theorem 2 models rotation directions as uniform conditional on angle. Theorem 3 relates logit changes to log-probability changes independently of that assumption. Figure 4 (p. 6) still shows 8.3–12.7% top-token changes on shared prefixes.

## Which objections refined the explanation?

* [b3Yh](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=PrzB1iGm3b) asked for common activation inputs and independently injected perturbations. In the [shared-input controls](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=BNDPkdySPJ), relative matrix-product errors at random and pretrained Qwen3-4B almost coincide, yet final hidden errors differ by a factor of 2.18. In pretrained OLMo3-7B block 16, isotropic perturbations show at least as much cancellation as the measured error direction at matched norm. The [projection and sequence tests](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=betnGobFoz) support dimensional attenuation and stability with separate KV caches on shared tokens. Neither establishes full isotropy or stability after independently generated histories diverge. [b3Yh remained positive](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=ORErLJHyx3).
* [Ww8L](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=S24EI54JED) asked how training produces the effect and how to separate direct cancellation from later trajectory changes. The [symmetric Jacobian analysis](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=32tgXIy8Ox) identifies a local tendency. A negative trace favors counteraction for isotropic errors, leaving positive eigendirections possible. The [fixed-trajectory calculation](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=2TSZk2Uzt3) compares observed errors with an orthogonal sum. The actual intervention recomputes later updates, increasing the cumulative additional-error term 8.2 times (p. 38). For [rare trajectories](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=u64TPJ7JR7), Table 2 (p. 32) is decisive. Removing 0.28% of positions shifts mean final relative error only from 0.148 to 0.147 but raises estimated cancellation of the relative squared-error term from 30.4% to 50.4%. [Ww8L raised the score](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=DadcUbfJYr).
* [iDwj](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=tfpG0mA6QB) proposed a simpler curvature explanation. The [tokenwise Taylor test](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=akf2oiTZ79) finds large prediction errors on Qwen3-4B. That test bears on individual losses, leaving aggregate approximations a separate question. A [request for failure cases](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=PIbxcRILIq) produced [lower-bit tests](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=9WZFGMk0OU) and an [angular penalty](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=XQahnO7n0C). The [reviewer then noticed](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=pXVEwx6tK9) similar INT3 cancellation fractions with very different loss increases. In the [last reply](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=Jrh23HHub2), per-channel quantization enters block 16 with 1.64 times the groupwise error. The same fraction leaves more behind. The penalty raises the four-task mean from 60.55 to 61.98 on OLMo3-7B. Testing the penalty on equally many other blocks would isolate the value of selecting counteracting blocks.

## What acceptance supports

The [chair](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=8iVznOoNTK) recognized a mechanism with limits. Treat a cancellation fraction as one component of an error budget. Report the size of the disturbance, the reference used for comparison and the residual reaching the output. Otherwise the same fraction can be offered as an explanation of both success and failure.

## What the supplement changes

An alternate decomposition (§E.6, p. 37) checks whether the order of attribution determines the result. Swapping the order evaluates the effect of rounding at an already disturbed input and the input response through the original block. Their contributions to cumulative interaction are +0.0013 and −0.1118 respectively, totaling −0.1105. The direction survives the swap. The checkpoint series for both Pythias (§E.5, p. 35) show negative interaction developing during pretraining but cannot identify which training decision produced it. And even where the blockwise cosine curves correlate above 0.998 with RTN on NVFP4, GPTQ changes 8.6% of top tokens compared with 11.8% for RTN on Qwen3-4B (§E.9, pp. 41–42). The shared mechanism leaves room for substantial differences in quality.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [iDwj](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=tfpG0mA6QB) | 70 | substantive | Proposes curvature as an alternative explanation and explains why the answer remains preliminary. |
| [b3Yh](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=PrzB1iGm3b) | 70 | substantive | Requests shared inputs and independently injected errors to separate the model from the perturbation it receives. |
| [Ww8L](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=S24EI54JED) | 60 | substantive | Distinguishes immediate cancellation from subsequent trajectory changes. Partial resolution prompts an update with limited explanation. |

<!-- checked pages=1-46 reviews=all discussion=all -->
