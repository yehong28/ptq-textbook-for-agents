# Evaluation and reliability · paper index

[Core ideas](../core/evaluation.md) · [Implementation and tests](../details/evaluation.md)

The phrases below are search cues. Verify claims in the indicated source.

## Core papers

- [Evaluating Quantized Large Language Models](https://arxiv.org/abs/2402.18158) · 2024 · EvaluatingQuantizedLLMs — Operand-specific sweeps across model sizes
- [A Comprehensive Evaluation of Quantization Strategies for Large Language Models](https://arxiv.org/abs/2402.16775) · 2024 · StrategyEvaluation — Capability versus alignment
- [Accuracy Is Not All You Need](https://arxiv.org/abs/2407.09141) · 2024 — Losses and gains hidden by accuracy
- [How Does Quantization Affect Multilingual LLMs?](https://arxiv.org/abs/2407.03211) · 2024 · Multilingual evaluation — Multilingual judgments and automatic graders

## Generalization across prompts, models and tasks

- [Evaluating the Generalization Ability of Quantized LLMs](https://arxiv.org/abs/2406.12928) · 2024 — Test outside the calibration distribution
- [Exploring the Trade-Offs](https://arxiv.org/abs/2409.11055) · 2024 — Model size and instruction difficulty
- [The Uneven Impact of Post-Training Quantization in Machine Translation](https://arxiv.org/abs/2508.20893) · 2025 · TranslationEvaluation — Translation, decoding and calibration
- [Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models](https://arxiv.org/abs/2508.18609) · 2025 · TaskStratifiedScaling — Memorization versus application
- [What Single-Prompt Accuracy Misses](https://arxiv.org/abs/2605.02038) · 2026 — Variants of a single prompt
- [When Calibration Data Matter in Sub-4-Bit Language Model Quantization](https://arxiv.org/abs/2611.11079) · 2026 · FragCal-DC — Target fragile task families

## Attribution from decisions to distributions

- [When Quantization Affects Confidence of Large Language Models?](https://arxiv.org/abs/2405.00632) · 2024 — Confidence in the true label
- [The Illusion of Equivalency](https://arxiv.org/abs/2607.08734) · 2026 — Overlap of correct predictions
- [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/abs/2608.06564) · 2026 — Changes in first-token margins
- [Accuracy Is Not Enough](https://arxiv.org/abs/2609.07664) · 2026 — Jensen–Shannon and total variation distances
- [Broken on Arrival](https://arxiv.org/abs/2609.05881) · 2026 — Cheap functional tests versus full suites

## Reliability, truthfulness and group effects

- [Investigating the Impact of Quantization Methods on the Safety and Reliability of Large Language Models](https://arxiv.org/abs/2502.15799) · 2025 — Safety comparisons across compression methods
- [Quantized but Deceptive?](https://arxiv.org/abs/2508.19432) · 2025 — Different sources of untruthful answers
- [Investigating Social Bias Changes in Quantized Language Models](https://arxiv.org/abs/2602.06181) · 2026 — Two-way changes in bias outcomes
- [Reliability Scaling Laws for Quantized Large Language Models](https://arxiv.org/abs/2607.10855) · 2026 — Uncertainty, calibration and robustness
- [Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models](https://arxiv.org/abs/2608.21019) · 2026 · DPQ — Calibrate on close option probabilities
- [Measurement Artifacts in Trustworthiness Evaluations of Quantized Small Language Models](https://arxiv.org/abs/2611.32848) · 2026 — Behavior versus grading artifacts
- [The Compression Tax](https://arxiv.org/abs/2612.24159) · 2026 — Paired comparisons and multiplicity

## Statistical designs for comparing two checkpoints

- [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) · 2024 — Paired and clustered uncertainty
- [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/abs/2503.01747) · 2025 — Small-sample normal interval coverage
- [Higher-Order Confidence Intervals for Large Language Model Evaluation](https://arxiv.org/abs/2612.40927) · 2026 — Additional runs on selected problems
