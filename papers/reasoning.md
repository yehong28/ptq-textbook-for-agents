# Reasoning and stopping · paper index

[Core ideas](../core/reasoning.md) · [Implementation and tests](../details/reasoning.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823) · 2025 — Isolate weights, activations and KV
- [Quantization Meets Reasoning](https://arxiv.org/abs/2505.11574) · 2025 — Step-aligned error categories
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/abs/2606.00206) · 2026 — Correct intermediate answers later abandoned

## Where a solution changes course

- [When Reasoning Meets Compression](https://arxiv.org/abs/2504.02010) · 2025 — Attribution patching across compression methods
- [QuantLRM](https://arxiv.org/abs/2602.02581) · 2026 — Changes from base to reasoning checkpoint
- [Extreme Low-Bit Inference in Reasoning Models](https://arxiv.org/abs/2606.02011) · 2026 — Path finding versus commitment
- [Quantization Inflates Reasoning](https://arxiv.org/abs/2606.25519) · 2026 · Token inflation — Length and correctness together

## Learning from histories and decisions

- [RECAP](https://arxiv.org/abs/2610.15259) · 2026 — Rebuild history during calibration
- [OnPTQ](https://arxiv.org/abs/2609.36828) · 2026 — Short counterfactual branches
- [FisherQuant](https://arxiv.org/abs/2612.33476) · 2026 — Fisher information across competing trajectories

## Stopping, reflection and expert allocation

- [RATIO](https://arxiv.org/abs/2609.39801) · 2026 — Identify reflection-inducing tokens
- [RTAQ](https://arxiv.org/abs/2611.37751) · 2026 — Termination-sensitive routed experts
- [ConciseQuant](https://arxiv.org/abs/2612.24291) · 2026 — One-sided penalty for excess reflection

## What changes if some learning is allowed?

- [The Impact of Quantization on Large Reasoning Model Reinforcement Learning](https://arxiv.org/abs/2511.15694) · 2025 — Conversion, adapters and learning comparisons
- [What Makes Low-Bit Quantization-Aware Training Work for Reasoning LLMs?](https://arxiv.org/abs/2601.14888) · 2026 — Distillation and initialization quality
- [LAQuant](https://arxiv.org/abs/2605.08755) · 2026 — One-layer lookahead
- [ReQAT](https://arxiv.org/abs/2606.15682) · 2026 — Revisited traces and entropy minimization
- [Train Where the Quantized Model Goes](https://arxiv.org/abs/2609.26708) · 2026 — Teacher labels on student trajectories

## Calibrating on the model’s own reasoning

- [Attend to Your Own Thoughts](https://arxiv.org/abs/2608.01078) · 2026 · ScaleQ-1.58 and AYOT / ScaleQ-1.58 / ReasoningPTQ / AYOT — Calibrate with teacher solutions
