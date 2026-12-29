# Rethinking Post-Training Quantization: Introducing a Statistical Pre-Calibration Approach

[arXiv:2501.09107v1](https://arxiv.org/pdf/2501.09107v1#page=7) · §4.2 and experimental comparison, Tables 2–3, pp. 6–7

**The timing and perplexity results overlap substantially with AdpQ.**

On LLaMA-7B, pre-calibration and AWQ both give 5.78 WikiText-2 perplexity at 2,048 context. Their average rates differ, 4.81 vs 4.25 bits. The pre-calibration results at nominal 4/3 bits are 5.78/6.07 for 7B and 5.15/5.32 for 13B. All four values and the 7B/13B/30B conversion times of 57/116/470 seconds match the [AdpQ tables](../../papers/AdpQ.md). The same five authors appear in a different order.

**Limit.** Treat the shared cells as overlapping evidence. The distinct preprint IDs alone cannot establish either an independent replication or a literal version replacement. Conversion time is separate from decode speed.

**Comparison to run.** Match effective bytes, including outlier indices and scales. Compare soft thresholding alone against subsequent activation calibration, documenting the incremental cost and accuracy using the same checkpoints.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
