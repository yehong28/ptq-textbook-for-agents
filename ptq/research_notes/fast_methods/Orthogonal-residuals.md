# Orthogonal residuals · v1

[arXiv:2609.21450 v1](https://arxiv.org/pdf/2609.21450v1#page=9) · §4 and Table 2 ablation

**Mechanism.** The local error decomposition separates the component that a weight adjustment can address from an orthogonal residual. Rotation, seed selection and scaling are studied as ways to reduce terms in a residual bound.

**Reported result.** Llama3-8B W4A4KV4 with GPTAQ. Starting at 7.45 WikiText-2 perplexity with QuaRot, SOR including QK rotation gives 7.30, SS gives 7.40, L2S gives 7.32 and all three give 7.20.

**Test to run.** Test all eight combinations on held-out inputs with equal seed-search budgets. Single additions plus the full stack cannot identify pairwise interactions.

**Unchecked.** Full bound proof, training cost and independent execution.
