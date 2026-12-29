# CDQuant: Greedy Coordinate Descent for Accurate LLM Quantization

[arXiv:2406.17542v3](https://arxiv.org/pdf/2406.17542v3#page=8) · §4.1, pp. 6–7, Table 2, p. 8 and Table 7, p. 9

**A small extra gain from block coordinate descent can cost much more on FFN2.**

Gemma-2 27B at W3A16 has C4 validation perplexities 9.681 for GPTQ, 9.551 for CD and 9.526 for two-coordinate BCD. Table 7 gives FFN2 times on eight H100s of 7.37, 14.1 and 54.94 minutes respectively. Moving from CD to BCD therefore saves 0.025 perplexity at about 3.90 times the listed FFN2 runtime.

**Limit.** The low-bit comparison targets FFN weights with attention set to INT8 MinMax. BCD initializes from CD. FFN2 timings are only one component and do not establish whole-model conversion or inference speed.

**Comparison to run.** Start from the same clipped weights. Stop both variants at the GPTQ wall-time budget and again at their default iteration counts. Include initialization and tune damping on a separate checkpoint.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
