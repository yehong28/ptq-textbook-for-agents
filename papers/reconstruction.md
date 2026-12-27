# Block reconstruction · paper index

[Core ideas](../core/reconstruction.md) · [Implementation and tests](../details/reconstruction.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [AdaRound](https://arxiv.org/abs/2004.10568v2) · 2020 — Asymmetric post-activation target
- [BRECQ](https://arxiv.org/abs/2102.05426v2) · 2021 — Gradient-weighted block reconstruction
- [ZeroQuant](https://arxiv.org/abs/2206.01861v1) · 2022 — Same-input layer distillation

## Estimating which deviations matter

- [HAWQ](https://arxiv.org/abs/1905.03696) · 2019 — Largest Hessian eigenvalue
- [HAWQ-V2](https://arxiv.org/abs/1911.03852) · 2019 — Trace-based average curvature
- [OWQ](https://arxiv.org/abs/2306.02272v4) · 2023 — Trial errors weighted by input energy
- [What Makes Quantization for Large Language Models Hard?](https://arxiv.org/abs/2403.06408v1) · 2024 · PerturbationStudy — Controlled operand perturbations
- [GuidedQuant](https://arxiv.org/abs/2505.07004v4) · 2025 — Output-row-specific gradient weighting
- [G²PTQ](https://arxiv.org/abs/2609.31009) · 2026 — Gradient compensation and trust region

## Fitting nonlinear units and changing the target

- [QDrop](https://arxiv.org/abs/2203.05740) · 2022 — Random bypass of activation rounding
- [OmniQuant](https://arxiv.org/abs/2308.13137v3) · 2023 — Fit clipping and equivalent transforms
- [SignRound](https://arxiv.org/abs/2309.05516v5) · 2023 · AutoRound / Auto-Round — Signed gradient refinement
- [TesseraQ](https://arxiv.org/abs/2410.19103v1) · 2024 — Progressive hardening and scale fitting
- [Sliced-Wasserstein Distribution Alignment](https://arxiv.org/abs/2601.07878v1) · 2026 · Sliced Wasserstein — Projected activation distributions
- [Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching](https://arxiv.org/abs/2607.14630v1) · 2026 · CrossLayerCompensation — Propagated residual and feature statistics
- [ReCast](https://arxiv.org/abs/2612.19368) · 2026 — Adjust weights before a downstream quantizer
- [SARQC](https://arxiv.org/abs/2605.05693) · 2026 — Saliency penalty on weight movement

## Accounting for a changed prefix during sequential rounding

- [GPTAQ](https://arxiv.org/abs/2504.02692v3) · 2025 — Carry the input mismatch through rounding
- [Quantization Error Propagation](https://arxiv.org/abs/2504.09629v3) · 2025 · QEP — Partial least-squares recentering
- [Qronos](https://arxiv.org/abs/2505.11695v3) · 2025 — Choose a code then refit free weights
- [First-Order Error Matters](https://arxiv.org/abs/2507.11017v2) · 2025 · FirstOrderError — Gradient from displaced weights
- [CoreQ](https://arxiv.org/abs/2602.05902v3) · 2026 — Select correction strength from mismatch
- [ResComp](https://arxiv.org/abs/2604.07955) · 2026 — Track within-layer weight drift
- [Why Does Post-Training Quantization Work?](https://arxiv.org/abs/2609.11716v1) · 2026 · WhyPTQWorks — Inherited and local error cancellation

## Spending a separate rank budget

- [ZeroQuant-V2](https://arxiv.org/abs/2303.08302v3) · 2023 — Residual low-rank approximation
- [LQER](https://arxiv.org/abs/2402.02446v3) · 2024 — Activation shaping before factorization
- [QERA](https://arxiv.org/abs/2410.06040v2) · 2024 — Weighted SVD for fixed decoded weights
- [EoRA](https://arxiv.org/abs/2410.21271v6) · 2024 — Input eigenbasis for low-rank correction
