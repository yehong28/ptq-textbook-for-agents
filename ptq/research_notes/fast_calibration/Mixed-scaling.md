# Scaling Laws For Mixed Quantization

[arXiv:2410.06722v3](https://arxiv.org/pdf/2410.06722v3#page=6) · §§3.1–3.2, pp. 5–6 and Appendix A, Table 1, p. 15

**A fit to best-of-100 configurations answers a different search question from an average random draw.**

The authors pretrain 60M through 1.1B CLMs and sample 1,000 SlimPajama entries for evaluation. They try 100 random configurations per setting, primarily MXINT4 weights and activations mixed with BF16. For CLM and Qwen3 layer-wise selection the reported R² values are 0.98 for best degradation and 0.99 for its expectation. For CLM matmul-wise selection across block sizes 16–256 they report 0.95 and 0.98 respectively.

**Limit.** The quantization ratio counts layers or matmuls. These need not have equal byte costs. A high fitted R² gives no guarantee that a selected mask transfers to held-out tasks.

**Comparison to run.** Select at equal packed bytes after 1, 10 and 100 trials. Evaluate every winner on a separate corpus and log search time as well as its task score.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
