# AffineQuant · v1

[arXiv:2403.12544 v1](https://arxiv.org/html/2403.12544v1) · Method pp.3–5 and Table 3

**Mechanism.** A learned matrix on one operand is compensated by its inverse on the other. Gradual activation of off-diagonal parameters gives more flexibility than channel scales alone. Near-singular transforms can amplify numerical errors.

**Reported result.** LLaMA-2-7B W4A4 WikiText-2 perplexity is 12.69 versus 14.26 for OmniQuant and 5.47 for FP16. The improvement leaves a sizable quality gap.

**Test to run.** Compare with diagonal-only optimization at equal training cost. Check the pre-quantization output discrepancy after folding at deployment precision. Large merge error would confound an accuracy comparison.

**Unchecked.** Exact conditioning through optimization, reported runtime and independent execution.
