# Calibrating Beyond English: Language Diversity for Better Quantized Multilingual LLM

[arXiv:2601.18306v1](https://arxiv.org/pdf/2601.18306v1#page=7) · §§3.2–3.4, pp. 4–5 and Table 2, p. 7, interpretation p. 8

**The GPTQ multilingual gain is much larger than the AWQ gain in the same Wikipedia panel.**

On Llama 3.1 8B, GPTQ W4G128 mean perplexity across ten languages drops from 21.624 with English to 18.104 with equal-language multi10. AWQ W4G128 moves from 14.879 to 14.707. Calculated drops are 3.520 and 0.172. Uniform sampling across 112 languages gives 19.321 and 14.639 respectively, reversing which multilingual mix is favored.

**Limit.** Section 3.3 specifies GPTQ 1,024 × 1,042 tokens as printed and AWQ 512 × 512. Their English sources also differ, C4 and Pile. Equalizing content budgets within each method cannot isolate a cross-method effect.

**Comparison to run.** Use the same English pool and processed token count in both quantizers. Compare per-language perplexity and exact task accuracy on disjoint languages. Report the influence of high-perplexity Xhosa separately.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
