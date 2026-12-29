# Quantization Meets Reasoning: Exploring and Mitigating Degradation of Low-Bit LLMs in Mathematical Reasoning

[arXiv:2505.11574v4](https://arxiv.org/pdf/2505.11574v4#page=9) · Table 2, adjoining error discussion and §§4.3–4.4, p. 9

**Step-aligned recovery has a much larger effect on math than on general knowledge.**

Table 2 compares recovery training on the same error set with first-error supervision versus no step alignment. For Llama-3.2-3B-Instruct with GPTQ W4A16, MATH500 moves from 15.0 to 33.0 while MMLU moves from 59.94 to 59.90. Across the 12 displayed model, quantizer and task cells, the printed mean moves from 51.83 to 57.42. The size-matched random unaligned row already gives 55.73.

**Limit.** This is additional training. The authors use a first-error taxonomy in which earlier failures can hide later reasoning mistakes. A lower frequency of a later error class does not establish its disappearance.

**Comparison to run.** Cross error-set selection with step alignment at fixed supervised-token count. Compare both final correctness and position of first failure, and charge generated reasoning tokens as in [the reasoning-cost audit](../discovery/reasoning-cost.md).

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
