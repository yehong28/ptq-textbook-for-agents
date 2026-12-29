# Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization

[arXiv:2505.11695v3](https://arxiv.org/pdf/2505.11695v3#page=7) · Tables 2 and 3, p. 7 and implementation and baselines, p. 8

**Better perplexity after correcting previous-layer error need not improve the zero-shot mean.**

Table 2 holds the HIP preprocessing stage fixed on 2-bit Qwen3 instruction models. For 8B, GPTAQ to Qronos changes WikiText-2 perplexity from 13.6 to 12.9 and zero-shot accuracy from 42.5 to 44.7. Untransformed Llama3 8B W3 in Table 3 moves from 10.3 to 9.3 but from 57.1 to 56.7 accuracy.

**Limit.** Default calibration is 128 × 2,048 WikiText-2 tokens. OPTQ damping uses 1% of the mean diagonal, while Qronos uses a top-singular-value rule. The comparison to OPTQ changes regularization and compensation together.

**Comparison to run.** Cross the previous-layer correction with both damping rules, recording condition numbers and block resets. Keep the same transform, descending column order, input examples and quantization grid.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
