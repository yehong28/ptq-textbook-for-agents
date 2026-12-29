# ADMM-Q: An Improved Hessian-based Weight Quantizer for Post-Training Quantization of Large Language Models

[arXiv:2605.11222v2](https://arxiv.org/pdf/2605.11222v2#page=9) · §4.2, pp. 7–9, especially Tables 3–4, p. 9

**The gain at two bits and the measured serving speedup come from different configurations.**

On Qwen3-8B-Base SmoothQuant W2A8, changing GPTQ to ADMM-Q takes WikiText-2 perplexity from 130.04 to 18.89 and zero-shot accuracy from 41.38 to 46.13. At W3A8 perplexity improves from 16.00 to 12.21 but accuracy slips from 54.91 to 54.64. The separate SpinQuant W8A8 vLLM benchmark on 32B gives 1.5158× for GPTQ and 1.5220× for ADMM-Q relative to BF16.

**Limit.** The measured W8A8 comparison uses 2,000 sequences in batches of 100. It does not establish W2A8 deployment speed. The solvers differ offline while sharing the output format there.

**Comparison to run.** Compare solvers at fixed W2 and W3 under the same activation scales, then benchmark each packed output against a same-format kernel. Measure conversion time separately from prefill and decode.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
