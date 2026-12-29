# LRQ · v2

[arXiv:2407.11534 v2](https://arxiv.org/pdf/2407.11534v2#page=6) · Eq. 2 on p.4 and Table 3

**Mechanism.** Factorize a learned log-scale matrix and add row and column terms. This shares parameters during block-output fitting. It is the scale parameterization that is low rank.

**Reported result.** Llama-7B five-shot MMLU under eight-bit weight, activation and cache quantization gives 34.39% for LRQ versus 29.43% for FlexRound and 35.12% for the dense row. Activation scales are static per tensor, cache scales per token.

**Test to run.** Vary rank and calibration count while recording train and held-out reconstruction errors. A gain confined to the fitted samples would weaken the regularization account.

**Unchecked.** Low-bit transfer, rank-selection budget and independent runs.
