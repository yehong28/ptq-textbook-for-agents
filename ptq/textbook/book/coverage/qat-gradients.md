# Learning clipping, grids and rounding gradients

## Core

- [Bengio, Léonard and Courville, Estimating or Propagating Gradients Through Stochastic Neurons (2013)](https://arxiv.org/abs/1308.3432) — Distinguishes estimators for stochastic decisions from the heuristic of copying an incoming gradient through a hard operation. This is the starting point for asking which objective a straight-through estimator actually follows.
- [PACT (2018)](https://arxiv.org/abs/1805.06085) — Learns an activation clipping ceiling during training. A single parameter exposes the tension between retaining large values and resolving common ones. The rule chiefly addresses one-sided activations.
- [Learned Step Size Quantization (2019)](https://arxiv.org/abs/1902.08153) — Learns the step through a surrogate derivative and rescales its update relative to the many values sharing it. It gives the practical baseline for joint grid and weight training. The update still depends on the surrogate.
- [QuEST (2025)](https://arxiv.org/abs/2502.05003) — Pairs transformed distribution fitting with a trust mask on gradients in low-bit language models. This extends the question from learning a scalar step to deciding which backward signals a model should use.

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
