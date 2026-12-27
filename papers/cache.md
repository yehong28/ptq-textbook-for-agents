# KV-cache quantization · paper index

[Core ideas](../core/cache.md) · [Implementation and tests](../details/cache.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [KVQuant](https://arxiv.org/abs/2401.18079) · 2024 — Per-channel keys before RoPE
- [KIVI](https://arxiv.org/abs/2402.02750) · 2024 — Asymmetric key and value grouping
- [GEAR](https://arxiv.org/abs/2403.05527) · 2024 — Sparse entries and a low-rank residual
- [QJL](https://arxiv.org/abs/2406.03482) · 2024 — Projected signs with asymmetric inner products

## Grids, transforms and the timing of a cache write

- [LLM-QAT](https://arxiv.org/abs/2305.17888) · 2023 — Training-time tokenwise K and V
- [WKVQuant](https://arxiv.org/abs/2402.12065) · 2024 — Two-dimensional cache grouping
- [QuaRot](https://arxiv.org/abs/2404.00456) · 2024 — Rotation before cache quantization
- [SKVQ](https://arxiv.org/abs/2405.06219) · 2024 — Channel rearrangement and exact sliding window
- [Output-Aware Rotation for INT2 KV-Cache Quantization](https://arxiv.org/abs/2608.02691) · 2026 — Rotation after accounting for output projection
- [PRO-KV](https://arxiv.org/abs/2612.19709) · 2026 — Request-specific pre-RoPE key offset
- [Locating the Errors That Matter in a Quantized KV Cache](https://arxiv.org/abs/2612.38796) · 2026 — Matched-energy error interventions

## Choosing positions and precision

- [IntactKV](https://arxiv.org/abs/2403.01241) · 2024 — Original pivot-token entries
- [ZipCache](https://arxiv.org/abs/2405.14256) · 2024 — Token sensitivity from normalized attention
- [KVTuner](https://arxiv.org/abs/2502.04420) · 2025 — Layerwise key and value bit pairs
- [KVSink](https://arxiv.org/abs/2508.04257) · 2025 — Predict which sink tokens to protect
- [AnTKV](https://arxiv.org/abs/2506.19505) · 2025 — Anchor-based token selection
- [MoQAE](https://arxiv.org/abs/2506.07533) · 2025 — Learn chunk-level precision policies

## Encoding vectors and products

- [Coupled Quantization](https://arxiv.org/abs/2405.03917) · 2024 — Joint channel encoding
- [PolarQuant by Wu and colleagues](https://arxiv.org/abs/2502.00527) · 2025 · PolarQuant (Wu) — Polar coordinates for rotary pairs
- [PolarQuant by Han and colleagues](https://arxiv.org/abs/2502.02617) · 2025 · PolarQuant (Han) — Polar coding after random preconditioning
- [TurboQuant](https://arxiv.org/abs/2504.19874) · 2025 — Rotation and scalar vector reconstruction
- [CommVQ](https://arxiv.org/abs/2506.18879) · 2025 — Rotation-compatible additive codebooks
- [VecInfer](https://arxiv.org/abs/2510.06175) · 2025 — Smoothed and mixed keys

## Changing what the model stores or learns

- [RAQ-MLA](https://arxiv.org/abs/2610.33625) · 2026 — Compressed latent attention state
- [ReQAT](https://arxiv.org/abs/2606.15682) · 2026 — Pre-rotation scaling and post-rotation shifts

## When the model also has recurrent memory

- [STEPQuant](https://arxiv.org/abs/2609.38169) · 2026 — Lifetime of delta-rule state
- [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) · 2026 — Updates below the state quantizer step
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) · 2026 — Separate KV and recurrent-state errors
