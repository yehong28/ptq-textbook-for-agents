# G²PTQ · How far does the guarantee travel from one update?

ICLR 2027 · [Submission](https://openreview.net/pdf?id=SHyLNNoz46#page=1)

## Why refresh at all?

The proposed change is easiest to see by distinguishing *three* clocks. Upstream blocks change the inputs. Projections within a block change one another’s targets. Columns within a projection receive compensating edits. A gradient can be fresh on one clock and stale on another.

[Sections 3–4](https://openreview.net/pdf?id=SHyLNNoz46#page=3) start with constrained quadratic compensation. After fixing one rounded coordinate, ordinary GPTQ adjusts the still-free ones. There is no training-convergence assumption needed to set the initial gradient of exact same-input layer reconstruction to zero. The unmodified teacher already reconstructs itself. [Appendix B.2](https://openreview.net/pdf?id=SHyLNNoz46#page=17) actually supplies the identity. A damaged prefix comparing against clean teacher outputs, a nonlinear block or a different task loss changes this analysis.

The authors backpropagate block-output MSE for intermediate blocks and output KL for the last. This is a larger supervision region than one projection. Only the final block has the direct output objective. The regular version refreshes before each block, the starred version before each of four groups of projections. The efficient Cholesky recurrence in [Algorithm 1](https://openreview.net/pdf?id=SHyLNNoz46#page=6) propagates a **given** gradient on shrinking free sets. It does not recompute the loss gradient after each column.

## Reading the proof next to the code path

* [Theorem 1 and its proof](https://openreview.net/pdf?id=SHyLNNoz46#page=14) use Gaussian noise of covariance dI and a detached noisy target to recover JᵀJ/d in expectation. Differentiating through both copies of the same output would cancel the signal. This is the generalized Gauss–Newton term. [Theorem 2](https://openreview.net/pdf?id=SHyLNNoz46#page=15) replaces a teacher distribution by the student to drop a term. In binary logistic regression with teacher probability .9 and student .1 the expected squared student score under teacher labels is .9×.9² + .1×.1² = .73, versus true logit curvature .09. Proximity matters.
* [Theorem 4](https://openreview.net/pdf?id=SHyLNNoz46#page=16) needs another step. Independent zero-mean probes can cancel cross terms between distinct losses, leaving every squared contribution from later tokens. A sparse attention matrix can have a single early position read by all later positions. Measure the sum of future squared sensitivities at each position, especially a widely read one. Average attention sparsity does not bound this sum.
* [Appendix B.3](https://openreview.net/pdf?id=SHyLNNoz46#page=18) scales the gradient loss and curvature probe separately. Its a²/b⁴ multiplier is for squared step norm when the probe gradient is scaled by b. Rescaling a consistent objective and its true Hessian by the same scalar would cancel. Log normalization, damping and reduction conventions separately.
* [Equations 46–53](https://openreview.net/pdf?id=SHyLNNoz46#page=19) bound the *predicted* reduction contributed by the first-order correction in one local quadratic. For a positive definite H, the GPTQ and free gradient steps are H-orthogonal. The latter's contribution is −cβ(1−β/2). This bounds neither the Taylor remainder nor the size of a step in a nearly flat direction. If c is zero, there is no improvement to constrain and the division needs a branch.
* [Equation 56](https://openreview.net/pdf?id=SHyLNNoz46#page=19) averages the allowed coefficients over a row. **Counterexample to inheriting the per-coordinate budget.** Let H = I, g = (.1, 1), the prospective rounding changes be (0, .1) and α = 1. The first coordinate gives zero budget and c = 1, hence β = 0. The second gives budget .105 and c = .01, hence β = 1. The average .5 spends .375 on the first update, exceeding zero. This tests the stated bound for the averaged rule, without predicting an empirical loss increase.

## Which result is doing the work?

On Qwen3-0.6B at three bits [Table 4](https://openreview.net/pdf?id=SHyLNNoz46#page=9) moves QA from 33.09 to 37.40 just with block alignment. Refresh adds 1.21, exact gradient adds .54 and last-block KL adds .68. On the exact-gradient step KL falls from .451 to .363 yet perplexity increases from 17.27 to 17.48. Removing the safeguard produces KL 25.3 and catastrophic perplexity. The need to limit a step is clearer than the need for this particular limit. Compare against one tuned scalar on the same weight-update implementation.

The starred version does not always improve matters. [Table 2](https://openreview.net/pdf?id=SHyLNNoz46#page=8) reports 72.94 versus 71.76 QA on Llama-3-70B W4A4 for regular and starred. The 8B timings in Table 5 are .43 hours for GPTQ, 1.49 regular and 2.24 starred. The latter two trade more backward passes against a smaller peak, 14.57 versus 12.54 GB. Matching asymptotic cost in input width does not yield matched calibration time.

## Counting wins for a method family and for a fixed recipe

[Pages 20–22](https://openreview.net/pdf?id=SHyLNNoz46#page=20) justify the cheap rank-one update and lazy accumulation. They also specify detached targets, making the Gaussian probe meaningful. With H = I, every still-free j sees another −βgⱼ at every preceding step under the fixed gradient. The accumulated term can scale with the number of preceding columns even though the per-update arithmetic is exact. [Algorithm 3](https://openreview.net/pdf?id=SHyLNNoz46#page=23) tests α from 0 in increments of .1 up to 3 on 64 samples and breaks at the first non-improvement. A tie can hide an improvement after a quantization boundary. Re-evaluate a few full curves, verifying that the block is restored between trials.

The paper reports the best result from either variant across 39 dense weight-only settings. Here is a recount from the displayed results, requiring strict improvement over the best of RTN, GPTQ, GuidedQuant and GPTAQ separately within each model. KL averages the three domain columns. QA uses the seven-task mean. Counts use the printed precision.

| Setting | KL regular / starred / either | QA regular / starred / either |
|---|---:|---:|
| [Two bits](https://openreview.net/pdf?id=SHyLNNoz46#page=28), 13 models | 10 / 12 / 12 | 10 / 12 / 12 |
| [Three bits](https://openreview.net/pdf?id=SHyLNNoz46#page=29), 13 models | 13 / 12 / 13 | 7 / 7 / 8 |
| [Four bits](https://openreview.net/pdf?id=SHyLNNoz46#page=30), 13 models | 10 / 11 / 13 | 6 / 9 / 10 |
| Total | 33 / 35 / 38 | 23 / 28 / 30 |

The advertised 38/39 is reproducible on KL. A reader choosing one recipe in advance cannot assume the envelope. Even the two W2 misses belong to different models. On Llama-3-70B the starred model wins QA at 66.90 despite KL .723 against GuidedQuant .551 and QA 58.64. On Qwen3.5-27B both lose QA to GPTQ's 70.93 while improving mean KL. [Table 15](https://openreview.net/pdf?id=SHyLNNoz46#page=31) adds a separate W4A4 result, 6/7 KL wins and 7/7 QA wins across the pair.

[Table 7](https://openreview.net/pdf?id=SHyLNNoz46#page=24) offers a useful internal control. From one Hessian group to sixteen, KL improves monotonically from .343 to .323 while QA starts at its highest value 40.77, dips to 39.81 and ends at 40.53 at twice the time. [Table 8](https://openreview.net/pdf?id=SHyLNNoz46#page=25) compares against a Taylor gradient proxy and improves QA by 2.09. That baseline differs from adding a gradient where there was none. [Tables 9–11](https://openreview.net/pdf?id=SHyLNNoz46#page=26) show transferable thresholds on related small checkpoints and a reversal in weighted clipping between Qwen3 and Qwen3.5. Inference efficiency and calibration cost are distinct. At 125B on eight accelerators, calibration takes 20.30 hours and 86.72 GB per device versus 7.98 and 19.48 for GPTQ. [Table 18](https://openreview.net/pdf?id=SHyLNNoz46#page=32) averages 75.40 versus 75.59 for full precision on three seeds, without a prespecified equivalence margin.

## Three different standards for a convincing answer

**Can I choose and run this?** [2Upn](https://openreview.net/forum?id=SHyLNNoz46&noteId=oUF9xv87rQ) valued practical breadth, asked how to select the refresh frequency and wanted the nearest first-order baseline. [The authors](https://openreview.net/forum?id=SHyLNNoz46&noteId=xeu1yMrHbg) recommend the star for accuracy, particularly at low bits. It beats regular on mean KL for 13, 12 and 11 of 13 cases at W2, W3 and W4. Their nine W3 QA wins include at least one case requiring more precision than printed. I find eight strict wins and a 70.55 tie on Qwen3.5-9B. The recommendation is usable even though retrospectively choosing whichever variant won gives a more favorable comparison.

The team had already reproduced FOEM and omitted it because it did poorly against GPTQ. [Read the omitted table](https://openreview.net/forum?id=SHyLNNoz46&noteId=5VXLDLV3YR) across metrics. FOEM's W2 KL is indeed poor. At W4 its QA beats GPTQ 44.19 to 41.57 on Qwen3-0.6B and 57.65 to 56.57 on Qwen3.5-2B. On the latter it also beats G²PTQ's 57.22 and trails the star's 57.97. Establish the exclusion criterion before seeing results. [The resource reply](https://openreview.net/forum?id=SHyLNNoz46&noteId=fpOJakexCg) projects six hours on 32 GPUs versus 17.51 hours on eight for 753B. Both extrapolate from **10 of 78 blocks**. Wall time drops while estimated device-hours rise from 140.08 to 192. [The reminder](https://openreview.net/forum?id=SHyLNNoz46&noteId=f6jdTwet4z) has no archived answer.

**How large a contribution remains?** [6e2f](https://openreview.net/forum?id=SHyLNNoz46&noteId=UdhhneO5bY) pointed to vanishing free-coordinate gradients after exact quadratic compensation. Moving to a nonlinear damaged block supplies a reason to try gradients. It leaves open the size of the benefit. [The new dense Qwen3-8B W2 generation scores](https://openreview.net/forum?id=SHyLNNoz46&noteId=ctUlGAMQea) are substantial. GPTAQ to starred rises 55.92 to 71.29 on GSM8K, 34.80 to 56.40 on MATH-500 and 12.68 to 15.58 on IFBench. [Changing the calibration domain](https://openreview.net/forum?id=SHyLNNoz46&noteId=CmjllNg1Aw) on Qwen3-0.6B W2 takes regular perplexity from 64.99 to 162.22 while QA rises from 31.72 to 32.76. Robustness depends on which outcome the deployment values.

[6e2f clarified the question](https://openreview.net/forum?id=SHyLNNoz46&noteId=ZMMglCO3oW). More seeds would narrow the uncertainty around a small gain. To answer a question about magnitude, try the case where the proposed mechanism should matter most. [The 8B W2 ablation](https://openreview.net/forum?id=SHyLNNoz46&noteId=TVHcya1RIv) is such a case. QA goes from GPTQ 48.60 to stale block alignment 29.15, then refresh 49.50, gradient 54.85 and final KL 55.92. At this operating point the last two steps add 6.42 points. After [a reminder](https://openreview.net/forum?id=SHyLNNoz46&noteId=7DE3dfhN6O), [6e2f acknowledged this result](https://openreview.net/forum?id=SHyLNNoz46&noteId=VzCEcQJq1j) while retaining concerns about novelty and cost.

### Recovering the interaction from the last reply

[The first](https://openreview.net/forum?id=SHyLNNoz46&noteId=iL5lgcPyxN) and [second follow-ups](https://openreview.net/forum?id=SHyLNNoz46&noteId=FGqJjZg80O) report two addition orders. The same tables appear in [WfFJ's thread](https://openreview.net/forum?id=SHyLNNoz46&noteId=xHY3vdUezj) and [its continuation](https://openreview.net/forum?id=SHyLNNoz46&noteId=l9N0PH2E5V). Count each experiment once. Hold refreshed block alignment fixed. Let G mean gradient compensation and K mean last-block KL. Subtract the K increment without G from the K increment with G.

| Model and precision | Base | G | K | Both | Interaction, QA points |
|---|---:|---:|---:|---:|---:|
| 0.6B W2 | 30.81 | 32.19 | 30.78 | 32.93 | +.77 |
| 0.6B W3 | 38.61 | 39.15 | 38.97 | 39.83 | +.32 |
| 0.6B W4 | 45.06 | 46.28 | 45.31 | 45.80 | −.73 |
| 0.8B W2 | 31.62 | 32.81 | 31.58 | 33.70 | +.93 |
| 0.8B W3 | 43.52 | 44.15 | 44.11 | 44.47 | −.27 |
| 0.8B W4 | 50.05 | 50.18 | 49.77 | 50.69 | +.79 |

The combined method improves over base in all six. The claim that KL consistently amplifies the gradient effect is stronger and fails twice at displayed precision. The reply's 3.39-point W2 mean includes **two larger models** absent at W3 and W4. Holding the small pair fixed yields 2.10, 1.085 and .69 points from displayed scores. The W2 benefit survives the comparison with a smaller gap. The two larger models lack the K-only cell, so their interaction remains unknown.

[Updated profiling](https://openreview.net/forum?id=SHyLNNoz46&noteId=DS0owxDFuN) and [the parallel cost answer](https://openreview.net/forum?id=SHyLNNoz46&noteId=0eIJXVqitm) report faster regular and starred 8B runs at 1.29 and 1.85 hours with peaks of 19.35 and 15.53 GiB. GPTAQ takes 1.25 hours and 6.10 GiB, GPTQ .49 hours and 4.69 GiB. Collection and tuning consume 64.88% and 24.34% of star time on 8B. Optimizing the compensation kernel alone can touch very little of that total.

**Which claim does the implementation inherit?** [WfFJ](https://openreview.net/forum?id=SHyLNNoz46&noteId=mGoyFw33vr) welcomed the scale and ablations but separated precedent for first-order updates and block objectives from proof of the actual scaling rule. [The authors](https://openreview.net/forum?id=SHyLNNoz46&noteId=hUqLEaAqlN) emphasized a new integration and [reported projected scaling](https://openreview.net/forum?id=SHyLNNoz46&noteId=9d5XM9rRPP). The [YAQA comparison](https://openreview.net/forum?id=SHyLNNoz46&noteId=w3SJrLfxqF) uses Sketch-B with GPTQ-2D substituted for the original solver, 64K versus 1K samples. At W3 on 0.6B, 6.75 versus .33 hours buys 39.21 versus 39.83 QA. That is a useful comparison of recipes with unequal budgets. It leaves the best attainable quality under a common cap unresolved.

In [A5](https://openreview.net/forum?id=SHyLNNoz46&noteId=791zL1Qw3m) the authors explicitly concede that averaging drops the per-coordinate guarantee. The [general summary](https://openreview.net/forum?id=SHyLNNoz46&noteId=a85nMXbdNR) still emphasizes stability. After [a reminder](https://openreview.net/forum?id=SHyLNNoz46&noteId=iiA6fA73oL), [WfFJ](https://openreview.net/forum?id=SHyLNNoz46&noteId=ikkR5Is4QQ) maintained the rating, questioned reproduction fidelity and baseline engineering parity, and asked for separate theoretical and empirical claims. The final replies cite official code for FOEM, shared optimizations, a code release and a promise to qualify the theorem. No subsequent reviewer confirmation is archived.

[The chair](https://openreview.net/forum?id=SHyLNNoz46&noteId=GCrxEQZZiQ) recorded unchanged 3/2/2 ratings and accepted evidence of accuracy gains while weighing cost and the proof gap against them. Its wording runs together two objections. FOEM reproduction and averaging the proposed method's scaling factors are separate issues in WfFJ's own text. [Reject](https://openreview.net/forum?id=SHyLNNoz46&noteId=pxonhDTTXM).

**Reusable test.** Start at the exact line of the deployed algorithm that changes the unit of a guarantee. Try two units with maximally unequal allowances. If sharing breaks the guarantee, compare separate, minimum and mean coefficients on the same calibration blocks. Report the fraction exceeding the predicted budget and the corresponding actual block loss. A heuristic can be useful even if its original proof does not travel with it.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [WfFJ](https://openreview.net/forum?id=SHyLNNoz46&noteId=mGoyFw33vr) | 70 | substantive | Separates prior first-order corrections from evidence for the proposed scaling and reiterates the gap after rebuttal. |
| [6e2f](https://openreview.net/forum?id=SHyLNNoz46&noteId=UdhhneO5bY) | 70 | substantive | Derives a zero-gradient concern under exact compensation and follows up on why moving to a damaged block may not settle it. |
| [2Upn](https://openreview.net/forum?id=SHyLNNoz46&noteId=oUF9xv87rQ) | 60 | substantive | Asks how to select refresh frequency against a nearby first-order alternative. The available support comes from the reply. |

<!-- checked pages=1-32 reviews=all discussion=all -->
