# UniQuanF · v2

[arXiv:2506.03781 v2](https://arxiv.org/pdf/2506.03781v2#page=6) · Algorithm 1 discussion, Eqs. 3–4 and Table 2

**Mechanism.** Combine FlexRound parameterization with binary-code assignment, fitting sequential blocks to dense outputs. Joint initialization precedes optimization.

**Reported result.** Table 2 reports 99.97% of indices unchanged in an individual step and 89.30% over 2,560 steps. A relatively small instantaneous change can hide substantial cumulative movement.

**Test to run.** Freeze assignments halfway through at the same optimizer budget. If held-out accuracy holds, late index changes may be dispensable. The table alone does not measure accuracy.

**Unchecked.** Representativeness of index statistics across layers, end-to-end accuracy and execution.
