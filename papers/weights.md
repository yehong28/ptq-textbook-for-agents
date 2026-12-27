# Weight-only PTQ · paper index

[Core ideas](../core/weights.md) · [Implementation and tests](../details/weights.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [AdaRound](https://arxiv.org/abs/2004.10568v2) · 2020 — Relaxed up/down rounding
- [Optimal Brain Compression](https://arxiv.org/abs/2208.11580v2) · 2022 · OBC / OBQ — Inverse-Hessian commitment cost
- [GPTQ](https://arxiv.org/abs/2210.17323v2) · 2022 · OPTQ — Shared elimination order and batched feedback
- [AWQ](https://arxiv.org/abs/2306.00978v6) · 2023 — Activation-guided column scaling

## Improving the starting representation

- [QuIP](https://arxiv.org/abs/2307.13304) · 2023 · Quantization with incoherence processing — Incoherence of weights and curvature
- [QuIP#](https://arxiv.org/abs/2402.04396v2) · 2024 · QuIP-sharp — Hadamard mixing and eight-dimensional lattice codes
- [OWQ](https://arxiv.org/abs/2306.02272v4) · 2023 — Leave sensitive columns free
- [SpQR](https://arxiv.org/abs/2306.03078v1) · 2023 — Sparse weight exceptions and quantized group metadata
- [SqueezeLLM](https://arxiv.org/abs/2306.07629v4) · 2023 — Sensitivity-weighted centroids plus sparse exceptions
- [MagR](https://arxiv.org/abs/2406.00800v2) · 2024 — Peak penalty before rounding
- [Q2N](https://arxiv.org/abs/2506.11044v3) · 2025 — Weakly constrained input directions
- [SINQ](https://arxiv.org/abs/2509.22944v4) · 2025 — Two-axis normalization without calibration
- [HQQ, author report](https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models) · 2023 — Robust affine fitting by half-quadratic splitting

## Revisiting integer assignments

- [QuantEase](https://arxiv.org/abs/2309.01885v2) · 2023 — Discrete coordinate sweeps
- [CDQuant](https://arxiv.org/abs/2406.17542v3) · 2024 — Greedy coordinate selection
- [DiscQuant](https://arxiv.org/abs/2501.06417v1) · 2025 — Gradient discrepancy across rounding decisions
- [ADMM-Q](https://arxiv.org/abs/2605.11222v2) · 2026 — Separate reconstruction and grid feasibility
- [ReQuant](https://arxiv.org/abs/2608.07019) · 2026 — Frozen-grid code refinement
- [Distributionally Robust Quantization](https://arxiv.org/abs/2610.11226v1) · 2026 · DRQ — Uncertainty in the input distribution

## Joint scale and code optimization

- [LeanQuant](https://arxiv.org/abs/2407.10032) · 2024 — Inverse-curvature-weighted grid fitting
- [JointQ](https://arxiv.org/abs/2611.20384) · 2026 — Refit scales during discrete moves
- [Micro-Rotated GPTQ](https://arxiv.org/abs/2509.23202v3) · 2025 · MicroscalingFP4 — Microscaling and local rotations
- [Four Over Six](https://arxiv.org/abs/2512.02010v5) · 2025 — NVFP4 peak at four versus six
- [H-Scale](https://arxiv.org/abs/2608.28113v1) · 2026 — Input-weighted E4M3 scale search
- [Schur Replay](https://arxiv.org/abs/2609.36654v1) · 2026 — Block scoring after compensation
- [FOCUS](https://arxiv.org/abs/2608.01847v1) · 2026 — Different scales for FP4 assignment and decoding
