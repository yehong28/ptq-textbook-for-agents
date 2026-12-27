# Binary and ternary PTQ · paper index

[Core ideas](../core/binary.md) · [Implementation and tests](../details/binary.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [PB-LLM](https://arxiv.org/abs/2310.00034v2) · 2023 — Protect a salient subset during binarization
- [BiLLM](https://arxiv.org/abs/2402.04291v2) · 2024 — Additional binary residual on selected weights
- [PT²-LLM](https://arxiv.org/abs/2510.03267) · 2025 — Asymmetric ternary fitting

## Fit the signs and their magnitudes

- [ARB-LLM](https://arxiv.org/abs/2410.03129v3) · 2024 — Alternating binary parameter updates
- [Geometry-Preserving Output Alignment](https://arxiv.org/abs/2512.21651v4) · 2025 — Preserve token relationships
- [UniQuanF](https://arxiv.org/abs/2506.03781v2) · 2025 — Fit both rounding and levels
- [Achieving Binary Weight and Activation for LLMs Using Post-Training Quantization](https://arxiv.org/abs/2504.05352v3) · 2025 · Binary planes — Extra grouping bit alongside the sign

## Give ternary weights different forms of capacity

- [PTQTP](https://arxiv.org/abs/2509.16989v3) · 2025 — Two scaled ternary planes
- [QTEA](https://arxiv.org/abs/2609.00224) · 2026 — Sparse residuals in selected columns
- [ExTernD](https://arxiv.org/abs/2607.13511) · 2026 — Product of ternary factors
- [RoleQ](https://arxiv.org/abs/2610.21808) · 2026 — Read versus write directions
- [ScaleQ-1.58](https://arxiv.org/abs/2608.01078v1) · 2026 · ScaleQ-1.58 and AYOT / ReasoningPTQ / AYOT — Domain-specific teacher solutions

## Compare conversion with conversion plus recovery

- [OneBit](https://arxiv.org/abs/2402.11295) · 2024 — Matrix-factorized scale initialization
- [TernaryLLM](https://arxiv.org/abs/2406.07177) · 2024 — Shifts and scales for asymmetric weights

## Learning the final thresholds

- [CAT-Q](https://arxiv.org/abs/2606.26650) · 2026 — Modulation and learnable thresholds
