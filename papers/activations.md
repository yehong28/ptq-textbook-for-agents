# Activation outliers · paper index

[Core ideas](../core/activations.md) · [Implementation and tests](../details/activations.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [ZeroQuant](https://arxiv.org/abs/2206.01861v1) · 2022 — Token ranges and grouped weights
- [LLM.int8()](https://arxiv.org/abs/2208.07339v2) · 2022 — High-precision outlier product
- [SmoothQuant](https://arxiv.org/abs/2211.10438v7) · 2022 — Transfer range from activations to weights

## Locating the outlier and determining its function

- [Outlier Suppression](https://arxiv.org/abs/2209.13325v3) · 2022 — Migrate norm gains and clip tokens
- [Quantizable Transformers](https://arxiv.org/abs/2306.12929) · 2023 — Attention heads seeking negligible updates
- [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) · 2024 — Bias-like effects of rare spikes
- [The Spike, the Sparse and the Sink](https://arxiv.org/abs/2603.05498) · 2026 — Attention sinks versus activation spikes

## Shifting, rescaling and reorganizing channels

- [Outlier Suppression+](https://arxiv.org/abs/2304.09145v3) · 2023 — Channel centering before scaling
- [AWQ](https://arxiv.org/abs/2306.00978v6) · 2023 — Scale columns to protect weights
- [RPTQ](https://arxiv.org/abs/2304.01089v4) · 2023 — Cluster channels with similar ranges
- [AdaDim](https://arxiv.org/abs/2309.15531v4) · 2023 — Change the weight grouping axis
- [QLLM](https://arxiv.org/abs/2310.08041v3) · 2023 — Split and reassemble channels
- [OmniQuant](https://arxiv.org/abs/2308.13137v3) · 2023 — Fit transforms together with clipping
- [FPTQ](https://arxiv.org/abs/2308.15987v1) · 2023 — Layer-specific logarithmic equalization
- [OutlierTune](https://arxiv.org/abs/2406.18832v1) · 2024 — Per-channel activation ranges

## What to preserve and what to transform

- [QUIK](https://arxiv.org/abs/2310.09259v2) · 2023 — High-precision features in low-bit projections
- [PrefixQuant](https://arxiv.org/abs/2410.05265v2) · 2024 — Isolate outliers in a fixed prefix
- [DuQuant](https://arxiv.org/abs/2406.01721v3) · 2024 — Rotate blocks and redistribute peaks
- [FlatQuant](https://arxiv.org/abs/2410.09426v4) · 2024 — Structured affine transforms of both operands
- [InfoQuant](https://arxiv.org/abs/2605.26175v2) · 2026 — Dispersion versus peak suppression
- [OffQ](https://arxiv.org/abs/2606.07116v1) · 2026 — Concentrate an outlier direction
- [DualQuant](https://arxiv.org/abs/2610.13767v1) · 2026 — Scale both operands jointly

## Quantizing both operands at different precisions

- [LLM-FP4](https://arxiv.org/abs/2310.16836) · 2023 — FP4 format and activation scale migration
- [QQQ](https://arxiv.org/abs/2406.09904) · 2024 — W4A8 smoothing plus compensation
- [QServe](https://arxiv.org/abs/2405.04532v3) · 2024 · DeepCompressor / OmniServe / QoQ — Convert grouped four-bit codes to eight-bit operands for serving and verify the offset convention across both repositories
