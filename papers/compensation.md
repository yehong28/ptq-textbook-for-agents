# Low-rank compensation · paper index

[Core ideas](../core/compensation.md) · [Implementation and tests](../details/compensation.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [ZeroQuant-V2](https://arxiv.org/abs/2303.08302) · 2023 — Truncate the weight residual
- [LoftQ](https://arxiv.org/abs/2310.08659) · 2023 — Alternate base quantization and adapter fit
- [QERA](https://arxiv.org/abs/2410.06040) · 2024 — Expected output error at fixed base

## Change the metric used to fit the correction

- [LQ-LoRA](https://arxiv.org/abs/2311.12023) · 2023 — Fisher-weighted decomposition
- [LQER](https://arxiv.org/abs/2402.02446) · 2024 — Rescale the residual spectrum
- [EoRA](https://arxiv.org/abs/2410.21271) · 2024 — Fit in the input eigenbasis
- [Align, Then Correct](https://arxiv.org/abs/2610.08164) · 2026 — Fisher-weighted asymmetric alignment

## Decide which signal to protect before rounding

- [QLLM](https://arxiv.org/abs/2310.08041) · 2023 — Channel reassembly with a learned correction
- [ResQ](https://arxiv.org/abs/2412.14363) · 2024 — Protect principal activation directions
- [ODLRI](https://arxiv.org/abs/2506.02077) · 2025 — Activation-sensitive factor initialization
- [Preserve-Then-Quantize](https://arxiv.org/abs/2602.02001) · 2026 — Reserve rank before rounding

## Correct errors that arise at the input

- [QEP](https://arxiv.org/abs/2504.09629) · 2025 — Repair input mismatch from the prefix
- [ResCom](https://arxiv.org/abs/2610.35955) · 2026 — Correct activation rounding residuals
