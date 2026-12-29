# Language-Conditional Dequantization: Recovering What Quantization Steals from Non-English Languages

[arXiv:2608.11786v1](https://arxiv.org/pdf/2608.11786v1#page=4) · §§3.2 and 4, pp. 2–3, Table 3, p. 4 and §5.6, p. 5

**Per-language adapters gain substantially in Arabic but lose to mixed training in French.**

The base models use W3A16 GPTQ G128 on 128 English C4 samples. Correction learns only adapter parameters on 256 target-language texts. At fixed rank two on Qwen2.5-3B, Arabic perplexity-gap recovery is 78.8% by language and 69.9% for the mixed baseline. French reverses to 38.2% versus 54.0%. The four-row mean comparison is only 65.4% versus 64.6%.

**Limit.** Recovery percentages describe a fraction of an FP16 gap. Section 5.6 reports mean GlobalMMLU gap recovery of 28% for Qwen and 17% for Llama-3.2-3B over eight non-English languages. A bank of adapters increases total stored parameters with language count.

**Comparison to run.** Compare a multilingual calibration set before GPTQ, a shared correction afterward and per-language corrections. Match training tokens and total stored correction bytes separately. See [Calibrating Beyond English](Calibrating-Beyond-English.md).

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
