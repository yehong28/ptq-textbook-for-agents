# Energy Efficient Language Models through Dynamic Sparsity

Coverage | Paper: pp. 1–15, all extracted text including references, through Appendix B. Additional response plots are outside the manuscript | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · 0apbqOrxV8](https://openreview.net/pdf?id=0apbqOrxV8) · [Reject](https://openreview.net/forum?id=0apbqOrxV8&noteId=KBDWMPiiio)

## Where would one hardware measurement change the verdict?

This is continued training of an already ternary, eight-bit activation recurrent language model. The sensitivity probe on [pp. 4–5](https://openreview.net/pdf?id=0apbqOrxV8#page=4) suggests different tolerances in gates, feed-forward projections and the language head. [Equations 1–3](https://openreview.net/pdf?id=0apbqOrxV8#page=5) introduce a trainable two-sided threshold that also shrinks surviving values, a surrogate gradient and a sparsity incentive weighted by operations saved. [Section 5.1](https://openreview.net/pdf?id=0apbqOrxV8#page=7) appropriately continues dense training for the same steps. At 370M parameters, [Tables 1–2](https://openreview.net/pdf?id=0apbqOrxV8#page=8) show 118M effective MACs and 39.90 mean score at penalty 1 against 263M and 39.10 for dReLU. At penalty 2 the score drops to 39.03 and the count to 95M. The larger model drops from 46.69 to 45.53. These are useful algorithmic results with substantial recovery training.

[Equations 4–8](https://openreview.net/pdf?id=0apbqOrxV8#page=7) scale earlier dense Loihi 2 measurements by inverse MAC density and a communication factor. Prefill uses the busiest block, generation the mean. Constant power translates higher throughput into lower energy per token. [Table 3](https://openreview.net/pdf?id=0apbqOrxV8#page=9) gives 224.1 versus 41.5 tokens/s and 75 versus 405 mJ/token. Both imply about 16.8 W. A power saving cannot be inferred from this same-device projection. Keep the [abstract's cross-device power claim](https://openreview.net/pdf?id=0apbqOrxV8#page=1) distinct from [the introduction's energy language](https://openreview.net/pdf?id=0apbqOrxV8#page=2).

## The four reviews

- [JPiG](https://openreview.net/forum?id=0apbqOrxV8&noteId=phtTMJxUel) asks for even a single sparse layer measurement and incremental training cost. [The response](https://openreview.net/forum?id=0apbqOrxV8&noteId=srepzEUVgm) cites another workload with 4.5× throughput against a 4.7× prediction. This gives a reason to test the model. It leaves a genuine sparse language layer unmeasured. Its 2B additional tokens for 2.7B conflict with 4B in §5.1. Token counts also leave wall time unresolved.
- [R6HG](https://openreview.net/forum?id=0apbqOrxV8&noteId=YDizCWXUkA) values projection-specific sensitivity and asks about initialization, collapse, structured masks, competing compression, hardware and training overhead. [The authors](https://openreview.net/forum?id=0apbqOrxV8&noteId=IuhUbpNmwK) describe similar final thresholds from zero and probe initialization, worse loss and gradients beyond penalty 2, and future structured kernels. The reported additional training plots are outside this PDF. [The continuation](https://openreview.net/forum?id=0apbqOrxV8&noteId=QnsUVqFOFD) repeats the hardware analogy and cost estimates. [The reviewer](https://openreview.net/forum?id=0apbqOrxV8&noteId=FCFeNnR9JZ) keeps a favorable 6. A favorable vote accommodates residual uncertainty.
- [TZy8](https://openreview.net/forum?id=0apbqOrxV8&noteId=pQJT0cpyrg) wants the threshold update, rationale for the smooth objective, steepness choice and stronger competitors. [The reply](https://openreview.net/forum?id=0apbqOrxV8&noteId=lsT0jaNgil) explains joint backpropagation and empirical instability at high steepness. Transformer transfer is conjectural. Excluding all mask selection competitors because exact top-k can require synchronization leaves approximate methods untested.
- [GaZW](https://openreview.net/forum?id=0apbqOrxV8&noteId=RTrYiTVCvX) asks what changes beyond TurboSparse or Q-Sparse, the parameter count and whether the sparse run happened. [The reply](https://openreview.net/forum?id=0apbqOrxV8&noteId=sA5Oszufpm) gives a few scalars per block and a plausible all-projection advantage over down-projection-only gating. [The hardware answer](https://openreview.net/forum?id=0apbqOrxV8&noteId=a14Cxmr3DW) again offers analogical evidence. Compare local approximate thresholding at matched score, training data and device restrictions.

## How to check the performance model

The [chair](https://openreview.net/forum?id=0apbqOrxV8&noteId=AnKSoFHIwY) leaves two routes open. Test the device model or distinguish the algorithm more convincingly from prior broad and approximate gating. First audit units. [Appendix A](https://openreview.net/pdf?id=0apbqOrxV8#page=14) defines ρ as a zero fraction then multiplies dense work by it as if it were density. [Table 4](https://openreview.net/pdf?id=0apbqOrxV8#page=15) labels its model λ=1.5 while Figure 5 and the projection use 2. Clarify checkpoint and whether the language head is on device. Replay traces of the average and slowest blocks across a chip boundary, including thresholding and nonlinear work. Measure joules and time together. A sizeable fixed cost would invalidate the extrapolated multiplier while leaving the reduction in candidate multiplications intact.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer JPiG](https://openreview.net/forum?id=0apbqOrxV8&noteId=phtTMJxUel) | 60 | substantive | Proposes a minimal on-device experiment tied to two table cells. No independent timing or communication analysis. |
| [Reviewer R6HG](https://openreview.net/forum?id=0apbqOrxV8&noteId=YDizCWXUkA) | 70 | substantive | Connects probe initialization to training stability and follows up explicitly on the rating. Gives no new test of the extrapolation. |
| [Reviewer TZy8](https://openreview.net/forum?id=0apbqOrxV8&noteId=pQJT0cpyrg) | 60 | substantive | Separates the update rule from the surrogate steepness and asks what simpler alternatives buy. No specific feasible comparator is worked through. |
| [Reviewer GaZW](https://openreview.net/forum?id=0apbqOrxV8&noteId=RTrYiTVCvX) | 60 | mixed | Names two relevant competing mechanisms and catches the projected device result. Parameter count alone would give little information about run time. |

<!-- checked pages=1-15 reviews=all discussion=all -->
