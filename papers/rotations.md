# Rotations and equivalent maps · paper index

[Core ideas](../core/rotations.md) · [Implementation and tests](../details/rotations.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [QuIP](https://arxiv.org/abs/2307.13304) · 2023 · Quantization with incoherence processing — Incoherence of weights and curvature
- [SliceGPT](https://arxiv.org/abs/2401.15024) · 2024 — Invariant rewrite before dimension removal
- [QuaRot](https://arxiv.org/abs/2404.00456v2) · 2024 — Residual stream, heads and gated MLP
- [SpinQuant](https://arxiv.org/abs/2405.16406v4) · 2024 — Learn orthogonal transforms under quantization

## Generalize the transformation family

- [AffineQuant](https://arxiv.org/abs/2403.12544v1) · 2024 — Off-diagonal freedom and conditioning
- [FlatQuant](https://arxiv.org/abs/2410.09426v4) · 2024 — Kronecker-factored affine maps
- [SmoothRot](https://arxiv.org/abs/2506.05413v2) · 2025 — Scaling followed by Hadamard mixing
- [Adaptive Layer-Wise Transformations](https://arxiv.org/abs/2511.17809v2) · 2025 — Choose the transform family by module

## Control where mixing happens

- [DuQuant](https://arxiv.org/abs/2406.01721v3) · 2024 — Zigzag permutation between local rotations
- [PeRQ](https://arxiv.org/abs/2601.22347v2) · 2026 — Balance mass across rotation blocks
- [ButterflyQuant](https://arxiv.org/abs/2509.09679v3) · 2025 — Staged pairwise connectivity
- [ParoQuant](https://arxiv.org/abs/2511.10645v2) · 2025 — Pairwise angles within weight groups
- [MirrorQuant](https://arxiv.org/abs/2612.32221) · 2026 — Short Householder products
- [RoPE-Aligned Q/K Rotations](https://arxiv.org/abs/2608.13365) · 2026 — Commuting maps for distinct RoPE frequencies

## Choose a basis or a protected subspace

- [ResQ](https://arxiv.org/abs/2412.14363v2) · 2024 — Rotate within precision subspaces
- [ROSAQ](https://arxiv.org/abs/2506.13472v2) · 2025 — Retain high-variance projected coordinates
- [Activation-Guided Compensation and Orthogonal Residuals](https://arxiv.org/abs/2609.21450v1) · 2026 — Separate linearly correctable error

## Lower the cost of fitting

- [DartQuant](https://arxiv.org/abs/2511.04063) · 2025 — Activation distribution and QR fitting
- [ThinQuant](https://arxiv.org/abs/2609.36120) · 2026 — Geometric sample selection
- [CafeQ](https://arxiv.org/abs/2511.19705) · 2025 — Joint fitting with rounding
