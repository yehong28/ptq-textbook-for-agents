# Sliced-Wasserstein Distribution Alignment Loss Improves the Ultra-Low-Bit Quantization of Large Language Models

[arXiv:2601.07878v1](https://arxiv.org/pdf/2601.07878v1#page=9) · §§4.1–4.2, pp. 7–8, Tables 1 and 4, pp. 9–10

**The sliced-Wasserstein loss gain varies with both the optimizer and the group size.**

For LLaMA-2-7B OmniQuant with mixed calibration, 128 projections and loss weight 0.2, W2A16 G128 moves from 48.67 to 51.07 mean task accuracy. At G64 the move is 51.35 to 51.83. The calculated differences are +2.40 and +0.48 points. The separate TesseraQ G128 W2 comparison at loss weight 0.10 gives 55.23 to 55.54.

**Limit.** These variants change baseline quality and sometimes loss weight. The LLaMA-3.1-8B TesseraQ mean omits BoolQ and is not comparable directly to the six-task LLaMA-2 mean.

**Comparison to run.** Fix the mixed corpus and reconstruction budget. Cross group size with loss weight, and compare with an equal-time baseline using additional reconstruction steps. Lock the hardening order from [the TesseraQ audit](../discovery/TesseraQ.md).

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
