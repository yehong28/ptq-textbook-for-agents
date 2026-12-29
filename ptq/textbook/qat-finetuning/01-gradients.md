# Learning scales, clipping and rounding

## Core

- [Bengio, Léonard and Courville, Estimating or Propagating Gradients Through Stochastic Neurons (2013)](https://arxiv.org/abs/1308.3432) — Distinguishes estimators for stochastic decisions from the heuristic of copying an incoming gradient through a hard operation. This is the starting point for asking which objective a straight-through estimator actually follows. · [Paper only](../../repository-walkthroughs/core/1308.3432.md)

- [PACT (2018)](https://arxiv.org/abs/1805.06085) — Learns an activation clipping ceiling during training. A single parameter exposes the tension between retaining large values and resolving common ones. The rule chiefly addresses one-sided activations. · [Independent implementation](../../repository-walkthroughs/core/1805.06085.md)

- [Learned Step Size Quantization (2019)](https://arxiv.org/abs/1902.08153) — Learns the step through a surrogate derivative and rescales its update relative to the many values sharing it. It gives the practical baseline for joint grid and weight training. The update still depends on the surrogate. · [Independent implementation](../../repository-walkthroughs/core/1902.08153.md)

- [QuEST (2025)](https://arxiv.org/abs/2502.05003) — Pairs transformed distribution fitting with a trust mask on gradients in low-bit language models. This extends the question from learning a scalar step to deciding which backward signals a model should use. · [Repository walkthrough](../../repository-walkthroughs/core/2502.05003.md)

## Methods

### What the backward pass estimates

- [Binarized Neural Networks (2016)](https://arxiv.org/abs/1602.02830) — Uses a clipped surrogate for sign decisions during binary training. Restricting backward support limits large updates but can leave saturated coordinates with no direct signal.

- [Relaxed Quantization (2018)](https://arxiv.org/abs/1810.01875) — Assigns probabilities to grid values and relaxes the categorical choice to train assignments and levels. Its training distribution can differ from the final deterministic projection.

- [Yin et al., Understanding Straight-Through Estimators (2019)](https://arxiv.org/abs/1903.05662) — Analyzes when the expected coarse gradient aligns with population descent in a restricted activation-quantized network. This gives a testable criterion with assumptions far from a full transformer.

- [Differentiable Soft Quantization (2019)](https://arxiv.org/abs/1908.05033) — Evolves a smooth approximation toward hard quantization. The slope and timing of the transition determine which near-threshold decisions receive a gradient.

- [Element-Wise Gradient Scaling (2021)](https://arxiv.org/abs/2104.00903) — Modulates individual gradients using discretization error and gradient sign, with curvature-informed scaling. The extra sensitivity estimate can itself be noisy.

- [Additive Noise Annealing (2022)](https://arxiv.org/abs/2203.11323) — Interprets families of surrogate derivatives through stochastic smoothing of a staircase. The choice of noise distribution and annealing rate becomes part of the objective.

### Learning the grid and the rounding choice

- [LQ-Nets (2018)](https://arxiv.org/abs/1807.10029) — Learns a basis defining nonuniform levels. The basis shape can follow the training distribution, though several parameters can move the same effective level.

- [Trained Quantization Thresholds (2019)](https://arxiv.org/abs/1903.08066) — Optimizes thresholds in the log domain for symmetric quantization with constrained scaling. The latent threshold can move across many updates before the deployed scale changes.

- [LSQ+ (2020)](https://arxiv.org/abs/2004.09576) — Adds an offset and error-based initialization to learned steps. The grid can follow skewed activations, but the offset and step now interact when the same observation saturates.

- [AdaRound (2020)](https://arxiv.org/abs/2004.10568v2) — Learns a soft choice between neighboring codes in a post-training objective and pushes it toward a hard decision. It isolates assignment learning while keeping the underlying weights fixed.

- [KDLSQ-BERT (2021)](https://arxiv.org/abs/2101.05938) — Couples learned step sizes to distillation when training a quantized language encoder. Teacher signals now shape both weights and scales, making it important to separate gains from supervision and gains from the learned grid.

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137v3) — Fits two clipping strengths alongside equivalent transformations by block-level calibration. It provides a constrained comparison with end-to-end training because many weights respond to a few learned variables.

- [SignRound (2023)](https://arxiv.org/abs/2309.05516v5) — Applies signed gradients to rounding and clipping during short calibration runs. Removing gradient magnitude changes sensitivity to outliers as well as how much each coordinate moves.

- [TesseraQ (2024)](https://arxiv.org/abs/2410.19103v1) — Hardens subsets of rounding variables progressively during block reconstruction while refining scales. Later updates see some of the final discrete errors, but early commitments can constrain which corrections remain possible.

- [PV-Tuning (2024)](https://arxiv.org/abs/2405.14852v2) — Separates continuous optimization from discrete reassignment during fine-tuning. This tests how much an explicitly evaluated code decision can improve on gradients copied through a projection.

### Stability and the geometry of updates

- [Overcoming Oscillations in Quantization-Aware Training (2022)](https://arxiv.org/abs/2203.11086) — Studies weight switching, batch-normalization mismatch and training noise, then damps or freezes oscillating weights. Its mechanisms need separate tests in transformers without batch normalization.

- [Oscillations Make Neural Networks Robust to Quantization (2025)](https://arxiv.org/abs/2502.00490) — Studies beneficial effects of switching and introduces a regularizer encouraging it. Together with earlier dampening results it raises the question of when a switch provides useful exploration.

- [StableQAT (2026)](https://arxiv.org/abs/2601.19320) — Derives a bounded family of surrogate gradients from Fourier analysis of rounding. The ordinary straight-through rule is a special case. The best frequency response can depend on the distribution of within-cell positions.

- [JacQuant (2026)](https://arxiv.org/abs/2605.25469) — Learns local sensitivity to parameter changes for use with variance-reduced optimization. Guarantees on code-preserving phases leave the behavior at transitions especially important.

- [WinQ (2026)](https://arxiv.org/abs/2605.17471) — Studies low-bit plateaus using Hessian spectra and combines periodic movement toward the grid with noisy gradient evaluation. The two interventions change both exploration and distance to a code switch.

- [QUASAR (2026)](https://arxiv.org/abs/2608.13966) — Searches clipping ranges and fits scales with squared-gradient history inside training. This updates the forward reconstruction as the weights evolve, introducing feedback between gradient estimates and the next grid.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t1)

[any4](../../../output/main-conference.html#paper-Q103)

### Manuscript studies

#### II.1.1 · any4: Learned 4-bit Numeric Representation for LLMs

**ICML 2025 · #103** · Mostafa Elhoushi, Jeff Johnson

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/elhoushi25a.html) · [OpenReview](https://openreview.net/forum?id=tJmhOPkWCj)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=4)

ANY4 treats a four-bit weight as an index into a table of sixteen numbers. After scaling the weights in groups, it fits a separate table for each row of a weight matrix. Calibration inputs guide the choice of representatives by measuring the error in the resulting output activation.

The fitting procedure alternates between assigning each scaled weight to a table entry and updating the values in the table. The group offsets cancel when taking the difference between the original and reconstructed weights. Each centroid update averages its assigned values with weights proportional to the group scale times the mean absolute activation of the corresponding input channel. The updates continue until the table values converge.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=4)

The authors compare this representation against fixed alternatives including NF4 on Llama 3.2 1B using asymmetric quantization in groups of 128. They measure perplexity on four corpora and run the generated programs against HumanEval and MBPP tests.

The activation estimates come from a single hand-assembled sample containing several kinds of text, including fiction, news and code. Table 1 reports perplexity on WikiText-2, C4, Penn Treebank and CodeParrot. The two code benchmarks use pass@1. The same table includes FP16, INT4 and FP4 references alongside the two nonuniform representations.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=6)

On Llama 3.2 1B with asymmetric groups of 128, ANY4 beats NF4 on all four perplexity measures in Table 1, including 10.63 versus 10.99 on WikiText-2. HumanEval pass@1 moves the other way, 11.0% versus 13.4%, while MBPP favors ANY4, 18.6% versus 13.8%.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/elhoushi25a/elhoushi25a.pdf#page=8)

> “We use group-wise scaling with group size 128, and asymmetric scaling for all models, except for Llama3 70B”

##### Our interpretation of the idea

A better fit to the distribution of weights can improve average token probabilities across several corpora. For a generated program, a single change to a comparison operator may determine whether every test passes. Opposite movements on the two coding benchmarks make paired outcomes for each problem and variation across samples particularly useful before inferring a general coding penalty.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### QUASAR · Was it the weighting or the search?

[QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction](https://openreview.net/pdf?id=Dhg6TEC1WG)

A group of 128 weights contains just two outliers, −1.2 and 1.2. The others crowd much closer to zero. If we have two bits per weight, we get four numbers with which to represent the entire group. Do we spend two of those four numbers getting the outliers exactly right? The answer depends on how much a mistake on either outlier will hurt the model. QUASAR tries to infer that from information the optimizer already collects.

Here is a small calculation you can do by hand. Give 64 of the weights magnitude 0.12 and the other 62 ordinary weights magnitude 0.36, with equal numbers of positive and negative signs. Put the four levels at −1.2, −0.4, 0.4 and 1.2. The extremes land exactly on the grid. Every weight of magnitude 0.12 misses by 0.28 and every one of magnitude 0.36 misses by 0.04. The total squared error is 64 × 0.28² + 62 × 0.04², or about 5.12.

Now shrink the range to 30% of its original width, keeping the midpoint fixed. The levels become −0.36, −0.12, 0.12 and 0.36. All 126 ordinary weights are exact. Each outlier misses by 0.84, so the total cost is just 2 × 0.84², or about 1.41. The narrow grid wins easily. But give an error on either outlier four times the importance of an ordinary error and its cost rises to 5.64. The wide grid wins. Both ranges are candidates in the paper’s integer search. These invented weights let us see the tradeoff before the algorithm does its final fitting.

**Two decisions hidden inside a scale**

During quantization-aware training, a high-precision copy of the weights keeps changing. To run the model, the training code turns each group into low-bit integers and then reconstructs the numbers those integers stand for. One decision is which weights get the same integer. The second is what value each integer represents. On the wide grid, 0.12 and 0.36 both received the code for 0.4. Moving the level down to 0.36 helps both. Moving it any farther toward 0.12 makes the fit to 0.36 worse. There is no adjustment of the level that can give those two weights different values again. We have to change the assignment.

QUASAR tries 15 clipping ranges, from 30% to 100% in steps of five percentage points. For each assignment it fits the spacing and offset of the four reconstructed values. With the integers already chosen, this is a straight-line fit. The integer is the horizontal coordinate, the original weight is the vertical coordinate, and the line tells us what value to reconstruct. QUASAR scores the fits and uses the best candidate. It repeats the procedure as training moves the weights.

We can finish the fit for our 128 weights. Symmetry keeps the center at zero. Call the smaller positive level **a**. The other positive level must be 3a because the four levels are equally spaced. With the wide assignment, fitting the grid means minimizing 64(0.12 − a)² + 62(0.36 − a)² + 2(1.2 − 3a)². Setting the derivative to zero gives a = (64 × 0.12 + 62 × 0.36 + 6 × 1.2) ÷ (64 + 62 + 18), about 0.258. The outer level moves in to 0.775. The outliers still have their own codes, but even the wide assignment no longer represents them exactly.

For the narrow assignment, the 62 weights of magnitude 0.36 share a code with the outliers of the same sign. Replace a by 3a in the middle term. To give the two outliers four times the importance, multiply the last term by four before solving for a again. Here are the resulting costs after allowing each assignment its own best fit.

| Assignment in the worked example | Equal importance | Outlier errors count four times |
| --- | ---: | ---: |
| Wide range, preserve separate outlier codes | 2.23 | 3.01 |
| Narrow range, separate the small weights | 1.37 | 5.06 |

The winning assignment still changes. This time we know why. The line was free to move in both fits. What mattered was which pair of magnitudes had to share a code.

**What Adam remembers about each weight**

How could we tell in advance that the errors on those outliers should count four times as much? During training, each component of the gradient estimates the rate at which the loss changes as one weight moves. Adam keeps a moving average of the squares of those gradients. QUASAR gives a weight with a large running average more influence over the fitted line and the choice of candidate.

The distinction between a gradient and curvature matters here. Think of two possible loss curves for an error of size x, one equal to x² and the other to 100x². At zero, both have slope zero. The same small rounding error costs a hundred times as much on the second curve. Curvature describes that difference. Gradients measured on different batches can fluctuate even when their mean is near zero, so their squares can carry useful information. The running average still gives us no guarantee of recovering the curvature of either curve, and one number per weight cannot describe interactions between weights.

This is the sense in which the method borrows a second-order idea. Adam still decides how to update the high-precision weights. QUASAR uses a statistic Adam keeps to decide how to represent those weights in the low-precision forward pass. To judge that idea, the reviewer singled out the experiment in which the authors changed what the fit knew about individual weights.

> “The ablation study in Table 8 indicates that **most improvements originate from clipping-range search**.”
>
> [Reviewer x6Zb · Official review](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=wzh9R5h7Kz) · On Table 8

**What would we keep if we could implement only part of QUASAR?**

The reviewer is asking about the value of that extra information. To answer, give the simpler method the same opportunity to change code assignments and refit the line at every step. Let every weight count equally. Comparing this version with the full method tells us what we gain by knowing which weights Adam considers important. Comparing the full method with ordinary training changes several things at once.

**Primary benchmark** · Output fidelity · Reduce training and evaluation loss. The student learns to imitate the original model. Held-out KL divergence measures how far their next-token probabilities differ on fresh text. Lower is better.

**Secondary checks** · Check whether the change helps MATH-500, SuperGPQA, LiveCodeBench v6, LongBench-v2 and RULER, which tests long-context retrieval.

**Model and memory** · Qwen3-4B-Thinking-2507. Two-bit linear weights in groups of 128 use about 0.25 GB of codes per billion compressed weights. Activations stay in BF16. Training still keeps higher-precision weights.

| Original Table 8 | Held-out KL ↓ |
| --- | ---: |
| Standard quantization-aware training | 0.175 |
| Adam weighting alone | 0.164 |
| Search only at initialization, equal weights | 0.172 |
| Search every step, equal weights | 0.114 |
| Search plus Adam weighting | 0.112 |

Start with the row that searches only at initialization. It reaches 0.172, very close to the ordinary run at 0.175. Repeat the uniform search throughout training and the loss falls to 0.114. This distinction matters if your first instinct is to spend more time calibrating the initial model. A good assignment for the first update can become a poor one as the high-precision weights move. The table gives us a reason to revisit the assignment, although it leaves open how often that needs to happen.

Using the rounded entries, the full method reduces held-out KL by 0.175 − 0.112 = 0.063. Repeated uniform search, including the refit, recovers 0.175 − 0.114 = 0.061. That is where **about 97%** comes from. The remaining 0.002 measures the advantage of adding Adam weighting to an already strong procedure in this run.

The order in which we add the changes matters. Start with the Adam fit instead and it saves 0.011, about 17% of the total improvement. Now search gets credit for the remaining 0.052. Both calculations use the same table. They disagree because some of the improvement each change achieves on its own disappears once the other is present. For someone who already runs the search, 0.002 is the relevant increment. For someone deciding whether to build a search at all, the 97% figure alone is a poor guide.

**The reviewer’s question led to a different result at four bits**

The authors repeated the comparison at three precisions during distillation on OpenPerfectBlend. These are new runs. Each number below is the percentage reduction in held-out KL relative to standard training at that precision. A larger reduction is better. For instance, the two-bit comparison below measures a fresh run of the full method. Its 35.3% reduction and the numbers in Table 8 need not agree exactly.

| Change to standard training | Two bits | Three bits | Four bits |
| --- | ---: | ---: | ---: |
| Adam weighting alone | 7.7% | 8.3% | 11.3% |
| Repeated uniform search | 34.7% | 20.2% | 8.1% |
| Both | 35.3% | 22.1% | 13.8% |

At four bits we have sixteen codes. Go back to the wide grid from the example. Its spacing drops from 0.8 to 0.16. The two positive weights 0.12 and 0.36, previously forced together, now round to 0.08 and 0.40. We can distinguish them without sacrificing the extremes. This offers a plausible explanation for why the advantage of searching falls so sharply. We would have to track which weights change codes in the actual model to test it.

There is a second reason to be careful about dismissing the weighting. In the authors’ two-bit task comparison, adding it to search raises the five-task average from 42.4 to 43.4. On RULER alone the gain is six points, from 56.7 to 62.7. Since RULER is one of the five tasks, its gain contributes 1.2 points to the average. The other four changes together contribute about −0.2. We cannot tell from the mean which of those four tasks gained or lost. We can tell that a reader interested in retrieving information from long documents has a reason to care about the supposedly marginal change.

**What would a better estimate of sensitivity buy?**

The authors also tried a more expensive sensitivity estimate at four bits. They used the original model to estimate how its predictions respond to pairs of weight changes within a layer. In this separate 4,096-step run, uniform fitting reached a held-out KL of 0.0167, Adam weighting reached 0.0157, and the richer curvature estimate reached 0.0146. Collecting that estimate took 1.9 GPU-hours and storing it took 52 GB. The extra accuracy of the estimate has a price that a running average already kept by Adam largely avoids.

One experiment I would still like to see is a shuffle. Take the same 128 importance scores and randomly reassign them within each group. Preserve the candidates, the update frequency and the training data. If the real scores beat the shuffled ones consistently, the association between a particular weight and its past gradients carries information. If the two behave alike, an uneven fit may be doing useful work even when it has little to do with identifying the sensitive weights. The existing comparison with equal weighting leaves those possibilities entangled.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=Dhg6TEC1WG) · [Original Table 8](https://openreview.net/pdf?id=Dhg6TEC1WG) · [Additional runs](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=mTJUennwwf) · [Curvature comparison](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=gpusSKtYZl)

### A larger model trained for more tokens can learn less

Treat rounding as the identity during backpropagation and expect scale to compensate for coarse arithmetic. In [QuEST, ICML 2025, Tables 1 and 4](https://proceedings.mlr.press/v267/panferov25a.html), moving from 30M to 50M non-embedding parameters and 3B to 5B training tokens worsens C4 validation loss for the plain straight-through baseline at all four tested precisions. W4A4 goes from 3.792 to 4.040. W1A1 goes from 5.256 to 6.867. With learned step sizes W1A1 instead improves from 3.991 to 3.862.

**Control.** Compare the slope under multiple scale estimators before extrapolating a training curve. This is a two-size reversal with a specific baseline. Several stronger methods also use straight-through gradients.

## Future work

### Which objective should a surrogate approximate at a threshold?

Bengio’s estimators distinguish stochastic expectations from deterministic decisions. For a continuous activation density, differentiate the expected hard-quantized loss with respect to a moving threshold. The missing term depends on the probability density at the boundary and the downstream loss jump across it. Estimate that jump using paired forward passes near selected boundaries. Compare with LSQ gradients and finite differences of the population objective. Squared nearest-level distortion provides a control with equal midpoint costs.

### Can an estimator be accurate in expectation yet make the wrong code changes?

Yin and colleagues analyze alignment with a population gradient. A positive cosine need not imply that the next update crosses useful boundaries. Construct small networks where all one-step hard outcomes can be enumerated and measure the loss reduction of the particular codes changed. Match the total number of changes across estimators. If gradient alignment fails to predict this ranking, test a criterion weighted by distance to the next boundary and the cost of crossing it.

### Does the best surrogate depend on the distribution inside a quantization cell?

StableQAT provides a family of smooth backward rules. Measure the phase of each latent weight within its cell and fit a low-order periodic derivative to predict beneficial nearby decisions. Compare a common derivative with one conditioned on the observed phase distribution. Randomize phases while preserving the current hard model, then measure subsequent steps. An advantage surviving this randomization would suggest ordinary preconditioning explains more of the gain than detailed threshold geometry.

### How should a trust mask treat rare but valuable large errors?

QuEST rejects unreliable gradient components using their quantization error. Separate the probability that a derivative has the wrong sign from the cost of suppressing a useful derivative. Occasionally evaluate both neighboring codes on a held-out microbatch to estimate those quantities for masked coordinates. Compare with random masks of equal density and a clipped straight-through rule. If the counterfactual gain clusters in rare channels, allow a small exploration probability for persistent exclusions.

### What is the effective group size for a learned step?

LSQ rescales step updates using the number of entries sharing a quantizer. Correlated channels or repeated tokens can make thousands of contributions behave like a handful. Derive a normalizer from the covariance of per-example scale gradients and estimate it using random projections. Test duplicated examples, decorrelated examples and groups with identical marginal ranges. A useful rule should make learning rates transfer between these settings without also suppressing a coherent task signal.

### Are clipping and offset gradients separately identifiable?

PACT learns a ceiling and LSQ+ learns an offset alongside its step. On highly skewed inputs, several parameter changes can move nearly the same active boundary. Analyze the local sensitivity matrix for the decoded outputs and identify directions where parameters are nearly redundant. Train in coordinates aligned with independently observable endpoints. Compare with a learning-rate sweep over the original variables. If the improvement disappears with a better initialization, conditioning alone was an incomplete explanation.

### When is an oscillating weight useful?

The contrasting findings of Overcoming Oscillations and Oscillations Make Neural Networks Robust to Quantization warrant a common causal test. Record code histories and replay matched switching schedules, varying whether flips agree with individual minibatch gradients. Compare frozen, random and gradient-aligned flips at the same frequency. Separate changes in normalization statistics from the quality of the decoded weights. Repeat with a normalization that has no running statistics to test whether the effect survives in language models.

### Can a learned backward rule handle the first step after reassignment?

JacQuant studies local behavior during code-preserving phases. Collect the first several steps after a code changes and compare the learned sensitivity with derivatives estimated from actual neighboring model outputs. Test whether resetting the estimator, transporting it to the adjacent cell or carrying it unchanged best predicts a second beneficial move. Match the same forced transitions before releasing the learner. Any advantage confined to long stationary phases may disappear in extreme low-bit training.

### Should a quantizer fit the present weights or their expected next values?

QUASAR uses gradient history to score current reconstruction. Instead fit scales to a short predictive distribution over latent weights implied by recent updates. Derive how the candidate ranking changes when predicted movement is aligned across a group. Compare with a moving average of past weights and an equal-cost current fit. Reversing the estimated update direction while preserving its variance tests whether the gain comes from prediction or simply smoothing a noisy grid.

### Can a soft-to-hard schedule follow the measured projection gap?

Differentiable Soft Quantization and AdaRound soften discrete choices during optimization. Estimate the difference between relaxed and hard validation loss per group while holding every other group fixed. Harden groups whose projected loss is stable and leave ambiguous groups free. Compare with a global schedule, random ordering and progressive hardening as in TesseraQ. If independently safe groups fail when hardened together, use paired projection errors to identify dependencies that should be resolved jointly.

### When should the optimizer spend a step on assignments instead of weights?

PV-Tuning explicitly revisits codes, while WinQ moves latent weights toward the grid. Define a common progress measure using the best sampled discrete edit and the expected hard-model change from another latent step. Allocate a fixed number of forward evaluations between the two. Compare with strictly alternating and purely surrogate-based optimization. A controller that selects discrete edits only near plateaus should also beat a simple plateau detector on unseen training schedules.
