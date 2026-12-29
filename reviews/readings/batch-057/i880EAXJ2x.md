# Robust Training of Neural Networks at Arbitrary Precision and Sparsity

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 6 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=i880EAXJ2x#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=i880EAXJ2x) · [Chair](https://openreview.net/forum?id=i880EAXJ2x&noteId=wL7yflz9Vl) · [Reject](https://openreview.net/forum?id=i880EAXJ2x&noteId=50pmnDNCag)

## Stabilizing a reconstruction is a different claim from guaranteeing training

The idea worth testing is deliberately accepting worse reconstruction if that stops training from diverging at very low precision. Quantize a block, fit an affine regression of its original values on its codes and penalize the slope. The reconstructed block preserves the original mean. Its deviations shrink with the ratio of covariance to code variance plus λ (Equation 7, p. 4). Apply the same reasoning to pruning by retaining deviations from the mean. The blockwise matrix product needs a scaled code product and two rank-one corrections (pp. 5–6, 16–17).

At infinite penalty this gives a mean-only network. Proposition 1 assumes that smaller network trains. This limiting construction supplies neither a performance floor nor a convergence guarantee for the chosen finite penalty. Table 8 is more instructive. At one bit for activations and weights on EN–DE, 25K steps give NaN with zero penalty, 20.08 BLEU at .0001, 21.42 at .01 and only 5.83 at 1. Stability and retained information both matter.

## The reviewers locate the missing comparison

[w4VP](https://openreview.net/forum?id=i880EAXJ2x&noteId=pFCTBcmPqy) asks where a gradient through rounding comes from, what the fallback guarantees, and whether the setting is post-training. [The authors identify quantization-aware training](https://openreview.net/forum?id=i880EAXJ2x&noteId=Bd8vjsYeoT). Figure 2 and Appendix A.4 explicitly implement a straight-through derivative by detaching rounding error. That qualifies Tables 2 and 4's claims about avoiding gradient estimation. The regression supplies an additional differentiable transformation. Channelwise controls and broader validation are deferred or internal.

[gmQa](https://openreview.net/forum?id=i880EAXJ2x&noteId=o97WeS2kn0) observes that adding the rounding residual is a forward identity. Is the achievement a new operating regime, a win against competitors there, or robustness to training choices? [The authors clarify scalar statistics](https://openreview.net/forum?id=i880EAXJ2x&noteId=kBD036EXAm) and emphasize [the regime](https://openreview.net/forum?id=i880EAXJ2x&noteId=sICJrzTGta). Table 5 offers just one external binary comparison. EN–DE reaches 23.64 versus 17.87 for that competitor but falls short of full precision's 29.8. Recipes and durations differ.

[dJ4u](https://openreview.net/forum?id=i880EAXJ2x&noteId=g6elqxzTJf) asks about zero penalty, small four-bit gains, latency and memory. [The reply](https://openreview.net/forum?id=i880EAXJ2x&noteId=yhb7OpmlmE) identifies potential division by zero and hypothesizes regularization. The 76.45 versus 76.41 ImageNet result lacks uncertainty. The 32 extra bits per 128-value block quantify metadata alone.

[HQZ7](https://openreview.net/forum?id=i880EAXJ2x&noteId=NkuUvCLMjE) wants evidence on dead weights, extreme sparsity, special layers and fine-tuning. [The authors describe continuing gradients](https://openreview.net/forum?id=i880EAXJ2x&noteId=4Ti7oaumeu). When [asked for wider validation](https://openreview.net/forum?id=i880EAXJ2x&noteId=jp3EH532RQ), they [defer it and flag MobileNet](https://openreview.net/forum?id=i880EAXJ2x&noteId=cjwz9y0Onq). No recovery trajectories appear. Despite the [discussion reminder](https://openreview.net/forum?id=i880EAXJ2x&noteId=nugbbuq3Lh), the [chair rejects](https://openreview.net/forum?id=i880EAXJ2x&noteId=wL7yflz9Vl) while explicitly valuing the idea.

## Follow the test into 2026

The [accepted version](https://openreview.net/pdf?id=e6nZrzSccj#page=23) moves much of this evidence to the appendix, adds language-model training curves and tests whether the advantage persists under symmetric quantization. It also improves the storage accounting. In 2025 Table 9 assigns two bits to a group of four with one signed nonzero. Position alone needs two bits. Including sign gives .75 bits per weight before scales, as in 2026 Table 5. The new evidence supports a useful training procedure while the gradient interpretation remains narrower than advertised.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [HQZ7](https://openreview.net/forum?id=i880EAXJ2x&noteId=NkuUvCLMjE) | 70 | substantive | Moves from endpoint BLEU to recovery of pruned weights and follows up on internal evidence. The authors give no new architecture results. |
| [w4VP](https://openreview.net/forum?id=i880EAXJ2x&noteId=pFCTBcmPqy) | 70 | substantive | Separates reconstruction scale from the gradient through rounding and presses for the actual guarantee. The channelwise extension is suggested without measurements. |
| [dJ4u](https://openreview.net/forum?id=i880EAXJ2x&noteId=g6elqxzTJf) | 60 | substantive | Uses the zero-penalty failure and small four-bit gain to ask distinct causal questions. Neither explanation is independently verified. |
| [gmQa](https://openreview.net/forum?id=i880EAXJ2x&noteId=o97WeS2kn0) | 70 | substantive | Counts the available binary comparisons and distinguishes feasibility from superiority, despite acknowledging limited field knowledge. No controlled run accompanies the review. |

<!-- checked pages=1-17 reviews=all discussion=all -->
