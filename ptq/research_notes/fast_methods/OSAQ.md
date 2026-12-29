# OSAQ · v2

[arXiv:2605.04738 v2](https://arxiv.org/html/2605.04738v2) · HTML §5 Eqs. 7–8 and Tables 5–6 discussion

**Mechanism.** Learn an additive weight correction in a low-curvature subspace selected by cumulative eigenvalue mass. Small eigenvalues need not be zero. The procedure therefore permits some dense-model drift.

**Reported result.** LLaMA2-7B WikiText-2. The additive transform changes FP16 perplexity from 5.47 to 5.52 while W3A16 GPTQ improves from 8.37 to 6.75. This comparison separates representation drift from quantization benefit.

**Test to run.** Recompute the subspace on unrelated activations. Measure the full spectrum of overlaps between orthonormal bases. A high maximum alignment can coexist with poor overlap elsewhere.

**Unchecked.** Cross-corpus stability, spectral diagnostics beyond the reported summary and execution.
