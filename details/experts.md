# Mixture of experts | sparse coverage, gates and route replay

Use when a routed model degrades more than its local weight reconstruction predicts, a protected router still changes selections, or mixed precision appears sensitive to the calibration mix. Start from one layer at fixed token IDs. Separate expert quality, routing coefficients and membership before moving bits.

## Capture the actual mixture

- Key each event by `(sample, absolute position, layer, expert, slot)`. Preserve valid-token masks, pre-selection logits, top-k IDs, final effective coefficients, any capacity drops and the expert outputs before scatter-add. Record the shared branch separately. Never align two experts by local batch order.
- Per token let `g[e]` be the actual multiplier, zero for unselected experts. Check sums against the architecture. Selected-softmax, selection after softmax, sigmoid gates and extra routing multipliers have different normalizations. Reconstruct `y = sum(g[e] * f[e])` and verify parity before enabling quantization. Include any separate shared branch and residual at their correct boundaries.
- For a routed MLP, the router is distinct from each expert's gate projection. Capture input columns `X[d,visits]` for each projection `W[m,d]`. The down projection sees the gated hidden product. Reusing the block input there can silently optimize a different objective.
- Report visits, unique sequences, sum of coefficients, sum of squared coefficients, pairwise coactivation counts and missing experts. Balance a separate fit stream if needed. Estimate usage and allocate bits on representative traffic. Do not infer zero importance from zero visits.

## Diagnose with frozen and free routes

**Derived replay protocol.** Run the following in order on the same tokens, with dropout disabled. Evaluate dormant experts when replay requires them. Keep a separate downstream loss for each pass.

| Pass | Expert inputs and weights | Routing |
| --- | --- | --- |
| Reference | Original | Original |
| Pinned | Same inputs, quantized experts | Original indices and coefficients |
| Reweighted | Same as pinned | Original indices, perturbed scores and actual normalization |
| Reselected | Same as pinned | Perturbed indices and coefficients |
| Full | Perturbed inputs, quantized experts | Natural routing |

Capture perturbed scores on an actual quantized forward pass. At a single boundary, compare signed output differences between adjacent passes. This order of interventions fixes one attribution convention. If upstream changes alter the current input, keeping router weights intact does not guarantee identical routing.

With fixed routing define `d_e = g_e * (f_e - fq_e)`. The correct token loss is `norm(sum_e d_e)^2`. Summing isolated losses omits `2 * dot(d_e,d_j)` for every coactivated pair. Log their signed sum and the actual joint loss. A large negative interaction means an isolated repair can worsen the mixture. Validate proposed upgrades together under free routing before accepting them.

**Source distinctions.** [What to Measure When Allocating Precision §3, Eq. 3](https://arxiv.org/abs/2612.20436v1) holds membership fixed and recomputes coefficients. [Detecting a Route Flip §§3–5](https://arxiv.org/abs/2608.11212v1) pins both under a KV perturbation and tests the reverse transplant. These estimate different effects. A margin or flip count measures selection sensitivity. Use a paired loss contrast to measure benefit from restoring routes.

## Choose a repair

- **Weak coverage.** [MoEQuant §§4.2–4.3, Eq. 18](https://arxiv.org/abs/2505.03804v1) combines balanced self-sampling with a linear affinity weight. For nonnegative gates, scale input columns by `sqrt(g)` before forming the second moment. Using `g` instead squares the affinity. Squared weighting is exact for one changed expert's contribution to fixed-route output MSE, given unchanged other contributions. Linear weighting bounds joint output error by convexity for normalized nonnegative gates. Inside nonlinear projections it is a surrogate.
- **Large pinned loss.** Compare equal precision, a usage-ranked allocation and random permutations of the same inventory among equal-size eligible experts. [MC-MoE §3.2, Eqs. 3–4](https://arxiv.org/abs/2410.06270v2) combines visits, mean coefficients and isolated candidate distortions. Preserve the total cost and per-layer constraints. Evaluate the actual joint allocation.
- **Large free-route loss only.** Replay original routing in the quantized model and measure how much held-out loss returns. If pinning fails to improve loss, route agreement alone is a poor tuning objective. Inspect inputs, shared experts and downstream amplification.

Run [experts.py](../checks/experts.py) with Python and NumPy. The synthetic isolated loss sum is 2.88, the true mixture loss is zero and the wrong token join reports 6.5 despite identical local error histograms. Exit after verifying scatter parity and the selected repair on fresh sequences, including low-traffic expert slices.

[Core ideas](../core/experts.md) · [Probe](../checks/experts.py) · [Paper index](../papers/experts.md)
