# LOTION — Smoothing the Optimization Landscape for Quantized Training

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 4 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=gpeXJ9UI07#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=gpeXJ9UI07) · [Chair](https://openreview.net/forum?id=gpeXJ9UI07&noteId=cIw5Gab8D8) · [Reject](https://openreview.net/forum?id=gpeXJ9UI07&noteId=2RjKr9poP7)

## Distinguish the exact expectation from the training recipe

The authors want a principled way to train for quantized deployment. Given the weights, round each independently to its two neighboring levels with probabilities chosen to preserve its mean. For quadratic loss the expected loss equals the original plus half the Hessian diagonal weighted by rounding variances (Equation 1). Training a network requires several further choices. Equations 2–3 substitute Gauss–Newton curvature and drop higher-order terms. Section 4.3 then uses an empirical Fisher estimate with its gradient stopped. Contrary to the parameter-free description on p. 1, Appendix A.5.3 searches four coefficients from 3,000 to 100,000 for language models.

Lemma 2 and Appendix A.2 preserve the **minimum value** when optimal codepoints round to themselves. They need not preserve each real-valued minimizer of the cast objective. Consider a nonmaximal coordinate on a unit grid with fixed block maximum elsewhere and loss equal to that coordinate squared. A value of .2 rounds deterministically to zero, achieving zero loss. Stochastic rounding gives expected loss .2. The expected loss has a corner at zero. The abstract’s convergence to a local minimum goes further than the stationary-point discussion on p. 9. Neither follows for the tuned empirical surrogate from Lemma 2.

## How much of the gain survives fixed evaluation?

[9zKi](https://openreview.net/forum?id=gpeXJ9UI07&noteId=9esTVdGflB) distinguishes two names for stochastic rounding, asks which curvature estimators are actually used and why gains narrow with increased width or precision. The [reply](https://openreview.net/forum?id=gpeXJ9UI07&noteId=6dvfOMpnIA) confirms standard stochastic rounding and suggests extra capacity can absorb noise. Lemma 4 supplies a construction using many independently rounded copies in a linear network. It does not establish what a trained transformer learns.

[hfWb’s original review](https://openreview.net/forum?id=gpeXJ9UI07&noteId=X0J1aQfGl6) gives zero without a scientific rationale. In [a rereading](https://openreview.net/forum?id=gpeXJ9UI07&noteId=FGEWhnQGg1) and [continued correction](https://openreview.net/forum?id=gpeXJ9UI07&noteId=Ohe1URnLGb), the reviewer apologizes, locates definition gaps and asks how much gain comes from the curvature penalty versus rounding. They also [address 9zKi](https://openreview.net/forum?id=gpeXJ9UI07&noteId=GdQp9iu1Jk) on the moving scale. The [authors](https://openreview.net/forum?id=gpeXJ9UI07&noteId=vlO7aO2cj3) distinguish untrained ground-truth copies from optimized baselines and decline a nearest-rounding training penalty. The **evaluation** question is already testable. Figure 2 chooses each method’s better rounding mode. In Figure 7, fixing nearest rounding gives .14419 LOTION versus .20566 PTQ and .79181 QAT on the synthetic regression. Table 2’s 300M C4 validation loss goes from 3.2230 with QAT to 3.1031 with LOTION at INT4 and from 2.9972 to 2.9905 at INT8 with the same deployment rule.

[YHM6](https://openreview.net/forum?id=gpeXJ9UI07&noteId=hpik9v5udf) asks about approximation quality, activation rounding, larger models and tuning. The [authors](https://openreview.net/forum?id=gpeXJ9UI07&noteId=HRHxRdN01n) offer experiments and hypothesize an exact Fisher would permit the default coefficient. No such result is recorded. [vART](https://openreview.net/forum?id=gpeXJ9UI07&noteId=ptpXeC7SHV) presses on boundary gradients and overhead. The [reply](https://openreview.net/forum?id=gpeXJ9UI07&noteId=BXYpBPaa0n) argues Adam state can be reused. Check wall time and compare the exact expected loss and practical gradient on the same small network near bin crossings.

The [chair](https://openreview.net/forum?id=gpeXJ9UI07&noteId=cIw5Gab8D8) explicitly discards the flagged zero and considers the revised comments. Limited scale and comparators remain. No archived comment attributes the initial review to AI.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [hfWb](https://openreview.net/forum?id=gpeXJ9UI07&noteId=X0J1aQfGl6) | 70 | superficial | The official text supplies almost no grounds. The score here reflects later detailed rereading, correction and dialogue. One proposed initialization experiment mistakes an untrained control for a trained model. |
| [9zKi](https://openreview.net/forum?id=gpeXJ9UI07&noteId=9esTVdGflB) | 70 | substantive | Connects loss curves at two precisions to the width experiment and asks how curvature is computed. Accepts a stronger convergence claim than shown. |
| [YHM6](https://openreview.net/forum?id=gpeXJ9UI07&noteId=hpik9v5udf) | 60 | substantive | Asks how dynamic activation scales affect the argument and whether smoothing strength needs tuning. Perplexity alone would largely reexpress cross-entropy. |
| [vART](https://openreview.net/forum?id=gpeXJ9UI07&noteId=ptpXeC7SHV) | 60 | mixed | Identifies the difference between almost-everywhere differentiation and stable boundary behavior. Conflates hundred-million and billion parameter sizes. |

<!-- checked pages=1-17 reviews=all discussion=all -->
