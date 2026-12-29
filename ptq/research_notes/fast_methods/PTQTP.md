# PTQTP · v3

[arXiv:2509.16989 v3](https://arxiv.org/html/2509.16989v3) · Method pp.2–3, Table 2 and Eq. 16

**Mechanism.** Approximate a group with two ternary planes, using the second to represent detail. The dual-plane label is essential when interpreting precision.

**Reported result.** On LLaMA2-7B the seven-task zero-shot average is 60.45% for the dual 1.58-labeled variant, 58.77% for GPTQ-b3 and 62.25% for FP16. Rows missing tasks lack comparable averages.

**Test to run.** Two ternary choices have nine ordered combinations. Eq. 16 charges two two-bit symbols plus two FP16 scales per group. At G128 this is 4.25 bits per weight. Compare with GPTQ at the same physical budget. See the [local storage test](../../research_opportunities/storage/README.md).

**Unchecked.** Actual checkpoint layout, compression of the two streams, benchmark replication.
