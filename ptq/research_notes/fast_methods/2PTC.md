# 2PTC · v1

[arXiv:2612.37417 v1](https://arxiv.org/pdf/2612.37417v1#page=8) · §4 Proposition 1, §4.2 and Table 3

**Mechanism.** Save the columns actually presented to the first rounding pass, fit the codebook to those values, then rerun. The frozen-trajectory improvement guarantee need not survive the second pass. The implementation uses the curvature diagonal as a proxy for conditional pivots. The decision rule in §4.2 keeps the first pass unless the second has lower layer loss.

**Reported result.** With GPTQ at two bits per-channel, mean WikiText-2 perplexity over six models and three seeds is 21.646 for a grid fitted on original weights, 17.462 at the QEP-adjusted start and 14.645 on the trajectory. At four bits the latter contrast is 5.627 to 5.607.

**Test to run.** Compare against the same QEP start and a grouped grid refreshed within each block. If refresh absorbs the benefit, the extra pass may only matter for slower grid updates.

**Unchecked.** Exact per-seed dispersion, throughput cost and independent execution.
