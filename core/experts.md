# Mixture-of-experts PTQ

With fixed routes and gates, a token’s output error is `Σ gₑ δₑ`. Squaring the sum includes cross-expert terms. A visit count omits gate size. A sum of independent squared errors omits cancellation and reinforcement.

**First check.** Keep token IDs aligned. Replay with original IDs and gates, then the same IDs and new gates, then free routing. A changed top-k set measures a selection change. Its effect on the output depends on the replacement and renormalization.

**In the code.** [MC-MoE’s nine plans](../implementations/traces/MC-MoE.md) meet each block budget, yet 36 widths decrease across consecutive budgets. The [routing example](../implementations/allocation.md#allocate-the-bit-to-a-decision) separates storage from the precision seen by a particular workload.

## Evidence

- [MoEQuant, §4.2, Eq. 10](https://arxiv.org/abs/2505.03804v1) — Sampling balances mean negative log probability against unequal expert visits.
- [MoEQuant, §4.3, Eq. 18](https://arxiv.org/abs/2505.03804v1) — The squared error on each token is weighted by its gate coefficient to the first power.
- [MC-MoE, §3.2, Eqs. 3–4](https://arxiv.org/abs/2410.06270v2) — A blockwise integer program combines access frequency, mean routing weight and isolated expert distortion under an average-bit constraint.
- [QMoE, §4.1](https://arxiv.org/abs/2310.16795v1) — The ternary grid uses each row’s minimum, zero and maximum. Weight sparsity differs from routing sparsity.
- [QuantMoE-Bench, §5.1, Eq. 6](https://arxiv.org/abs/2406.08155v2) — Score each matrix by the largest column ratio of peak to mean absolute weight.
- [Fixed-selection distortion, Eq. 3 and Appendix A](https://arxiv.org/abs/2612.20436v1) — Fix the top-k mask but recompute hidden states, expert outputs and normalized gates.
- [Route-flip interventions, §3, Four-run causal apparatus](https://arxiv.org/abs/2608.11212v1) — Test original expert IDs and weights under perturbed computation, then the reverse transplant.

[Implementation](../details/experts.md) · [Numerical test](../checks/experts.py) · [More papers](../papers/experts.md)

Related · [missing visits and unbalanced coverage](calibration.md)
