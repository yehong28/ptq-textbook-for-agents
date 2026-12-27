# Mixture-of-experts PTQ · paper index

[Core ideas](../core/experts.md) · [Implementation and tests](../details/experts.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [QMoE](https://arxiv.org/abs/2310.16795) · 2023 — Switch Transformer ternary weight sparsity
- [QuantMoE-Bench](https://arxiv.org/abs/2406.08155) · 2024 — Shared versus routed expert upgrades
- [MC-MoE](https://arxiv.org/abs/2410.06270) · 2024 — Budgeted precision by expert importance
- [MoEQuant](https://arxiv.org/abs/2505.03804) · 2025 — Balance expert visits and weight by affinity

## Precision allocation and its objective

- [MoPEQ](https://arxiv.org/abs/2509.02512) · 2025 — Vision-language expert sensitivity
- [Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees](https://arxiv.org/abs/2604.06515) · 2026 · MoE generalization — Changes in routing behavior
- [GEMQ](https://arxiv.org/abs/2605.23078) · 2026 — Global allocation with updated importance
- [AlphaQ](https://arxiv.org/abs/2606.04980) · 2026 — Calibration-free spectral score
- [Colla-Q](https://arxiv.org/abs/2609.18131) · 2026 — Minimax allocation using activation entropy
- [Beyond Expert Rankings](https://arxiv.org/abs/2610.20353) · 2026 — Score contrast at fixed ranking
- [Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for Quantization Sensitivity](https://arxiv.org/abs/2610.20826) · 2026 — Phase-based choices versus random reassignment
- [What to Measure When Allocating Precision in MoE Models](https://arxiv.org/abs/2612.20436) · 2026 — Fixed-selection distortion and route contribution

## Router preservation and expert coverage

- [EAQuant](https://arxiv.org/abs/2506.13329) · 2025 — Smoothing and router consistency
- [Value-and-Structure Alignment for Routing-Consistent Quantization](https://arxiv.org/abs/2606.05688) · 2026 · VSRAQ — Score alignment near the top-k boundary
- [Detecting a Route Flip Is Easier Than Knowing Whether to Fix It](https://arxiv.org/abs/2608.11212) · 2026 — Route flips versus useful interventions
- [What to Protect When You Quantize a Mixture of Experts](https://arxiv.org/abs/2612.13752) · 2026 — Cost of protecting the router
- [No Expert Left Behind](https://arxiv.org/abs/2612.29854) · 2026 — Generate directions near routing boundaries

## Sharing representations, correcting errors and pruning

- [MiLo](https://arxiv.org/abs/2504.02658) · 2025 — Adaptive residual rank
- [TileQ](https://arxiv.org/abs/2605.09281) · 2026 — Share factors through tiling
- [BitsMoE](https://arxiv.org/abs/2606.00079) · 2026 — Shared spectral basis across experts
- [ProQuant](https://arxiv.org/abs/2610.30779) · 2026 — Joint pruning and bit allocation
- [DartMoQP](https://arxiv.org/abs/2612.18252) · 2026 — Zero-bit micro-experts
- [MC#](https://arxiv.org/abs/2510.10962) · 2025 — Multimodal allocation and dynamic masks
