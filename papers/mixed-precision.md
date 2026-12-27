# Mixed precision and sparse exceptions · paper index

[Core ideas](../core/mixed-precision.md) · [Implementation and tests](../details/mixed-precision.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [HAWQ-V2](https://arxiv.org/abs/1911.03852) · 2019 — Trace and perturbation
- [OWQ](https://arxiv.org/abs/2306.02272v4) · 2023 — Sensitive input columns
- [SpQR](https://arxiv.org/abs/2306.03078v1) · 2023 — Individual weight exceptions and metadata
- [SqueezeLLM](https://arxiv.org/abs/2306.07629v4) · 2023 — Sparse exceptions with learned scalar centroids

## Refine the sensitivity estimate

- [Augmenting Hessians with Inter-Layer Dependencies](https://arxiv.org/abs/2306.04879) · 2023 — Cross-layer sensitivity
- [APTQ](https://arxiv.org/abs/2402.14866v2) · 2024 — Attention-output curvature
- [CPTQuant](https://arxiv.org/abs/2412.03599v1) · 2024 — Compare layer-selection heuristics
- [GuidedQuant](https://arxiv.org/abs/2505.07004v4) · 2025 — Downstream-gradient-weighted second moments
- [MixQuant](https://arxiv.org/abs/2607.23047v2) · 2026 — Average over upstream precision choices

## Change the granularity of protection

- [AdaDim](https://arxiv.org/abs/2309.15531v4) · 2023 — Group along the other axis
- [SliM-LLM](https://arxiv.org/abs/2405.14917v2) · 2024 — Per-group bit widths and weighted fitting
- [CMPQ](https://arxiv.org/abs/2410.13056v4) · 2024 — Activation-based channel choices
- [ResQ](https://arxiv.org/abs/2412.14363v2) · 2024 — Protect a projected subspace

## Optimize a model-wide allocation

- [CVXQ](https://arxiv.org/abs/2409.02026v2) · 2024 — Model-size-constrained optimization
- [BAQ](https://arxiv.org/abs/2506.05664v1) · 2025 — Hessian-based distortion model
- [Q-Palette](https://arxiv.org/abs/2509.20214v2) · 2025 — Multiple-choice knapsack with fractional rates
- [EvoPress](https://arxiv.org/abs/2410.14649) · 2024 — Evolutionary search over complete assignments
- [AMQ](https://arxiv.org/abs/2509.12019v1) · 2025 — Reduce and update the candidate space

## Allocate with recovery in view

- [RampQ, ICLR submission](https://openreview.net/pdf?id=IQIVM8DEHx) · 2027 — Score bits after low-rank fitting
- [AutoQRA](https://arxiv.org/abs/2602.22268) · 2026 — Allocate bits and rank together
