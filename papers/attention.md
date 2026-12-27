# Quantized attention · paper index

[Core ideas](../core/attention.md) · [Implementation and tests](../details/attention.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [PTQ4ViT](https://arxiv.org/abs/2111.12293) · 2021 — Twin post-softmax ranges in vision
- [FQ-ViT](https://arxiv.org/abs/2111.13824) · 2021 — Logarithmic softmax in vision
- [Softmax Bias Correction for Quantized Generative Models](https://arxiv.org/abs/2309.01729) · 2023 — Systematic probability mass error
- [SageAttention](https://arxiv.org/abs/2410.02367) · 2024 — Key centering and constant logit shifts

## Changes of grid and basis

- [RepQ-ViT](https://arxiv.org/abs/2212.08254) · 2022 — Reparameterize post-softmax grids
- [AdaLog](https://arxiv.org/abs/2407.12951) · 2024 — Adapt the logarithmic base
- [FlashAttention-3](https://arxiv.org/abs/2407.08608) · 2024 — FP8 blocks with incoherent preprocessing
- [INT-FlashAttention](https://arxiv.org/abs/2409.16997) · 2024 — Token-level integer attention

## Four-bit products and their accumulation

- [SageAttention2](https://arxiv.org/abs/2411.10958) · 2024 — Restore the query-centering term
- [SageAttention2++](https://arxiv.org/abs/2505.21136) · 2025 — Range restriction and partial accumulation
- [SageAttention3](https://arxiv.org/abs/2505.11594) · 2025 — Microscaled FP4 and outer row scales
- [ThriftAttention](https://arxiv.org/abs/2605.23081) · 2026 — Promote selected score blocks
- [MpFA](https://arxiv.org/abs/2609.33135) · 2026 — Different formats for QK and PV
- [ZenAttention](https://arxiv.org/abs/2611.35314) · 2026 — Video diffusion with persistent cache

## Probability generation and normalization

- [HiFA4](https://arxiv.org/abs/2607.04302) · 2026 — Rescale channels after RoPE
- [VC-Attention](https://arxiv.org/abs/2609.15810) · 2026 — Cluster similar value vectors
- [EFQ-Softmax](https://arxiv.org/abs/2609.09721) · 2026 — Local exponent scaling for E2M1

## Learned alternatives to calibration

- [Attn-QAT](https://arxiv.org/abs/2603.00040) · 2026 — Match low-precision recomputation
- [Pretraining Transformers with Quantized Softmax in Attention](https://arxiv.org/abs/2609.33591) · 2026 — Discretize the exponential during training
