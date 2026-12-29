# Geometry-preserving alignment · v4

[arXiv:2512.21651 v4](https://arxiv.org/pdf/2512.21651v4#page=9) · §§3–4 selections and Table 4

**Mechanism.** Use token similarity to constrain output alignment during binary quantization. The paper studies a geometry constraint and a mask-selection rule separately.

**Reported result.** LLaMA-2-7B WikiText-2 perplexity at one fixed seed worsens from 16.36 to 26.24 with true-target reconstruction alone. Adding the geometry constraint gives 15.20 and adding the mask gives 14.62. On Qwen2.5-1.5B the target alone already helps.

**Test to run.** Compare against a random mask of equal density across seeds. A tie would weaken attribution to geometry-guided selection.

**Unchecked.** Seed stability, cost of candidate selection and execution.
