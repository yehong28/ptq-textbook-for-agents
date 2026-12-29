# LQER: Low-Rank Quantization Error Reconstruction for LLMs

[arXiv:2402.02446v3](https://arxiv.org/pdf/2402.02446v3#page=6) · Table 2 and §4.1, p. 6, Table 3, p. 7

**The extra gain from activation scaling varies across two W4A8 models.**

Reading the W4A8 rows in order of plain MXINT, unscaled LQER, activation-scaled L²QER and reference FP16, OPT-1.3B perplexities are 16.42, 15.28, 15.02 and 14.63. LLaMA-7B gives 6.17, 6.06, 5.89 and 5.67. The incremental reduction from scaling the residual approximation is 0.26 and 0.17 respectively. Section 4.1 specifies rank 32 for the W4A8 comparison in §4.3.

**Limit.** Table 2 alone does not show sensitivity to rank or activation source. The printed OPT baseline delta of 1.78 differs from the displayed subtraction by 0.01, consistent with rounding.

**Comparison to run.** Fit unscaled, diagonally scaled and [QERA](QERA.md) factors to the same residual at fixed rank and factor precision. Compare layer error on fresh text with perplexity after propagation through the full model.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
