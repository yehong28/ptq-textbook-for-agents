# DiscQuant: A Quantization Method for Neural Networks Inspired by Discrepancy Theory

[arXiv:2501.06417v1](https://arxiv.org/pdf/2501.06417v1#page=8) · Eq. 3 and §§5–5.1, pp. 7–9, Tables 2–3

**At 3.25 bits per weight, the GSM8K gain over GPTQ is 9.9 points on Phi-3 and 2.0 on Llama 3.1.**

DiscQuant optimizes rounding on a fixed grid with a teacher KL term and a linear penalty. For 64 weights sharing one 16-bit scale, 3 + 16/64 = 3.25. Phi-3-mini-4k-instruct scores 31.0% RTN, 54.3% GPTQ and 64.2% DiscQ on eight-shot GSM8K with chain of thought. WikiText perplexity moves from 13.8 for GPTQ to 12.6. On Llama-3.1-8B-Instruct GSM8K moves from 56.3 to 58.3, while five-shot MMLU moves from 60.5 to 60.2.

**Limit.** The reported task standard errors do not measure variability across calibration draws. The optimizer needs two copies of the model and the authors report no inference timings here.

**Comparison to run.** Compare against [PV-Tuning](../calibration_followup/PV-Tuning.md) under matched effective bytes, teacher tokens and optimization time. Include one-shot GPTQ as the low-cost operating point.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
