# Adaptive transformations · v2

[arXiv:2511.17809 v2](https://arxiv.org/pdf/2511.17809v2#page=4) · §3, Table 1 and pp.5–6

**Mechanism.** The authors explore differentiable selection between affine and orthogonal transforms and derive a cheaper weight-kurtosis rule. Attention and feed-forward modules exhibit different associations.

**Reported result.** LLaMA-2-7B W3A3KV3. The fixed affine WikiText-2 perplexity is 7.54. Twenty random half-and-half assignments average 7.61 ± 0.36, with best reported 7.26. This is a search diagnostic, not a score for the proposed heuristic.

**Test to run.** Select a configuration on validation data. Compare its held-out score to equal-budget random search and fixed affine. A best-of-20 score alone leaves selection bias unresolved.

**Unchecked.** Final recipe table, threshold portability, hardware cost and independent runs.
