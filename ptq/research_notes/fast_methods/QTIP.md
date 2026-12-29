# QTIP · v4

[arXiv:2406.11235 v4](https://arxiv.org/pdf/2406.11235v4#page=8) · §3, Tables 2–3

**Mechanism.** Transform weights toward Gaussian statistics. A bitshift trellis and computed reconstruction values reduce dependence on a large lookup table. The distributional assumption matters for transfer.

**Reported result.** Llama-2-7B, context 4096, two-bit WikiText-2 perplexity. Without fine-tuning 3INST gives 6.82 versus 7.05 for 1MAD and 8.22 for QuIP#. The approximate two-bit tuned AQLM result is 6.14.

**Test to run.** Match tuning budget and actual bytes. Stratify by transformed weight tails and test if the reported advantage persists outside the Gaussian-like layers.

**Unchecked.** Operator dispatch, exact packed budgets and independent execution.
