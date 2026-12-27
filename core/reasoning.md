# Reasoning and stopping

A failed answer can reflect changed reasoning, a changed stop decision, a token cap or a grader. Teacher-forced comparisons isolate decisions on shared prefixes. Once continuations diverge, equal token indices need not describe the same decision.

**First check.** Pair problems and decoding settings. Log finish reason, length, extraction success and grade. Rescore both models at two caps using the same denominator. Inspect completed reversals separately from truncations. Counting words like ‘wait’ cannot identify a reversal.

## Evidence

- [Quantization Hurts Reasoning?, §3.1, Table 1](https://arxiv.org/abs/2504.04823v2) — Separate weight-only, KV-only and weight–activation configurations are compared on distilled Qwen reasoning models across math, science and code tasks.
- [Quantization Meets Reasoning, §§3.1.2–3.1.3](https://arxiv.org/abs/2505.11574v4) — The aligned mathematical trace analysis distinguishes conceptual, method, execution and logical reasoning errors.
- [Overthinking study, §4.2, Fig. 3](https://arxiv.org/abs/2606.00206v1) — The overthinking category requires reaching a correct solution and then failing to commit to it as the final answer.
- [Overthinking study, §5.1 and Appendix C](https://arxiv.org/abs/2606.00206v1) — The marker intervention subtracts a fixed logit penalty from a curated set of 50 reconsideration markers at each decoding step.

[Implementation](../details/reasoning.md) · [Numerical test](../checks/reasoning.py) · [More papers](../papers/reasoning.md)

Related · [uncertainty over problems](evaluation.md)
