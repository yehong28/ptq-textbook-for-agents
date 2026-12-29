# Binary planes · v3

[arXiv:2504.05352 v3](https://arxiv.org/pdf/2504.05352v3#page=7) · Method pp.4–5, Eq. 3, Table 2

**Mechanism.** The activation is first rounded to INT4 and decomposed for binary arithmetic. The weight side likewise uses multiple contributions. The number of binary operations matters for systems comparisons.

**Reported result.** Vicuna-v1.5-7B. W(1+1)A(1×4) reports 9.51 WikiText-2 perplexity and 57.10% average accuracy. W2A4 Atom reports 15.96 and 47.31%. FP16 reports 6.78 and 64.72%.

**Test to run.** Measure packing, partial sums and repeated binary products against an optimized W2A4 kernel. Faster individual binary instructions need not yield faster decoding.

**Unchecked.** End-to-end packed speed, complete model exceptions and execution.
