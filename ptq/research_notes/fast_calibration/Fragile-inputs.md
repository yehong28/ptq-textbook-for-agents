# Why Do Some Inputs Break Low-Bit LLM Quantization?

[arXiv:2506.12044v2](https://arxiv.org/pdf/2506.12044v2#page=7) · §5.2, p. 4, Table 2 and §6.2, p. 7, Table 4

**Full-precision gate patching recovers most of the perplexity loss on selected high-error inputs.**

On 10,000 FineWeb examples the final residual magnitude correlates negatively with 3-bit error, including −0.76 for Llama3-8B AWQ. On the high-error subset, that model has perplexity 5.62 at 16 bits and 10.68 at 3 bits. Patching upper-half gate outputs from a full-precision pass gives 6.42. Patching the up branch gives 9.97 and replacing the entire MLP output gives 5.95.

**Limit.** These are oracle interventions on selected difficult cases. A cached full-precision activation can compensate other errors. The result does not measure the accuracy or cost of deploying only the gate weights at higher precision.

**Comparison to run.** Rank a fresh calibration pool using the full-precision residual score before observing errors. Compare protecting gates with protecting up projections at equal bytes, and report held-out QA and a second corpus.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
