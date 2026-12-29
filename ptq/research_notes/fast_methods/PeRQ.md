# PeRQ · v2

[arXiv:2601.22347 v2](https://arxiv.org/pdf/2601.22347v2#page=8) · Fig. 2, Table 1 and corresponding block-size study

**Mechanism.** MassDiff permutes channels so that activation mass is balanced across blocks before local rotations. Such a permutation needs consistent propagation into neighboring layers.

**Reported result.** Llama3-8B INT4 with Qronos correction. At block size 16, WikiText-2 perplexity is 32.0 without permutation and 9.5 with PeRQ*. At size 128 it is 8.8 versus 8.0. Both full-vector rows give 7.9.

**Test to run.** Use random permutations and equal-size blocks with the same rounding stage. If they match MassDiff, the evidence would support mixing channels but leave calibration-based balancing unresolved.

**Unchecked.** Other rounding schedules, kernel cost and independent runs.
