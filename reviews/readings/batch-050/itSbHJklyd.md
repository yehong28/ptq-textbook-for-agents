# Quantization bounds for Wasserstein metrics

Coverage | Paper: pp. 1–27, all extracted text including references, through Appendix E, including the added tightness analysis | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · itSbHJklyd](https://openreview.net/pdf?id=itSbHJklyd) · [Reject](https://openreview.net/forum?id=itSbHJklyd&noteId=cbbWYz1fHO)

## A valid bound can be useless

The application motivating [p. 1](https://openreview.net/pdf?id=itSbHJklyd#page=1) is pruning search. Approximating a distance accurately on average can still discard the optimum if the error points the wrong way once. The paper quantizes spatial grids. [Sections 3.2–3.5](https://openreview.net/pdf?id=itSbHJklyd#page=5) pool masses, then solve a smaller transport problem. Conditional independent transport inside each cell pair gives an upper bound. Replacing each cell-pair cost by its minimum gives a lower bound. Alternatively one lifts a coarse plan, repairs marginal errors and charges the residual, or interpolates a dual potential and restores feasibility with a c-transform. [Appendix C](https://openreview.net/pdf?id=itSbHJklyd#page=22) explains the triangle inequality and the coupling construction. The chair's description of both lower bounds as nearest-neighbor mappings loses the dual argument.

[Tables 3 and 4](https://openreview.net/pdf?id=itSbHJklyd#page=17) matter together. On classic images for W₁ at coarsening four, dual upscaling uses 0.2% of exact-solver time with 0.7% mean relative error. The minimum-cost method uses 0.3% with 27% error. [Table 4](https://openreview.net/pdf?id=itSbHJklyd#page=20) also shows the entropic upper bound can win on accuracy. [Page 8](https://openreview.net/pdf?id=itSbHJklyd#page=8) gives an average 31.37% relative interval width for one 3D W₁ comparison. Width divided by the upper bound differs from error divided by the exact value.

## What survived review

- [rPMX](https://openreview.net/forum?id=itSbHJklyd&noteId=Rn5Vm6EBqe) valued deterministic bounds but found an invisible baseline in Figure 2, ambiguous pooling and kernel definitions and missing search literature. [The authors](https://openreview.net/forum?id=itSbHJklyd&noteId=3URu4z42Cc) explain the raw entropic lower estimates were negative. [Appendix B](https://openreview.net/pdf?id=itSbHJklyd#page=16) clips them to zero, which disappears on a logarithmic axis. This is a real failure to prune. Report the mass at zero and whether clipping precedes the fractional root. Definitions and citations improved. Additional benchmark comparisons remain absent.
- [39aw](https://openreview.net/forum?id=itSbHJklyd&noteId=RANGHEMsB3) asked for relative error, resolution sensitivity and conditions beyond grids. [The response](https://openreview.net/forum?id=itSbHJklyd&noteId=wf78Q6qzMK) offers an additive O(κ√d) argument. [Appendix D](https://openreview.net/pdf?id=itSbHJklyd#page=25) contains a diameter factor D raised to p−1 and invokes cost at least one in a root conversion. An additive statement alone establishes neither independence from resolution in grid units nor reliable ranking near zero.
- [g7Zw](https://openreview.net/forum?id=itSbHJklyd&noteId=MchAY6HHJC) distinguished correctness from tightness and proposed hierarchical W₁ and nearest-neighbor comparisons. [Authors](https://openreview.net/forum?id=itSbHJklyd&noteId=qsAotBB0rV) cite domain and exponent differences. Compare where assumptions overlap. A multiplicative guarantee and an additive guarantee cannot be ranked without the distance scale. A simple support-based bound can also be vacuous when both measures have full support.
- [b4Ra](https://openreview.net/forum?id=itSbHJklyd&noteId=MN9poU00EH) asked about continuous and high-dimensional extension, sample convergence and independent couplings. [The response](https://openreview.net/forum?id=itSbHJklyd&noteId=TjWfOQKRib) correctly distinguishes deterministic grids from sampled measures and concedes exponential growth. The coarse grid has (N/κ)^d sites, with a dense coupling quadratic in that count. Independence within occupied block pairs is a restriction. It can lose to an unrestricted plan. The [chair](https://openreview.net/forum?id=itSbHJklyd&noteId=6p2jHpN8Vo) still wanted grid dependence and relative control.

## Recheck the revision before importing the theorem

[Appendix D.3](https://openreview.net/pdf?id=itSbHJklyd#page=26) equates the lifted cost with the center cost. Take one cell with two equally weighted sites and identical source and target. The coarse cost and exact distance are zero. Uniform lifting in [Algorithm 4](https://openreview.net/pdf?id=itSbHJklyd#page=15) already satisfies both marginals but transports half the mass across the sites. This refutes that equality, while leaving a valid upper bound. Likewise, interpolating an independently optimized coarse potential needs justification beyond interpolating samples of the fine optimum.

For PTQ search, measure the fraction of candidate lower bounds exceeding the incumbent upper bound, exact evaluations saved and any wrongly discarded winners. Stratify by the actual gap between finalists. A certified estimate that never resolves close calls can be a poor use of calibration time.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer rPMX](https://openreview.net/forum?id=itSbHJklyd&noteId=Rn5Vm6EBqe) | 70 | substantive | Checks an absent series against the legend, points to a particular table of alternative bounds and audits definitions. Does not establish a stronger baseline result. |
| [Reviewer 39aw](https://openreview.net/forum?id=itSbHJklyd&noteId=RANGHEMsB3) | 60 | substantive | Distinguishes interval width from one-sided relative error and asks for resolution sensitivity. No analysis of the near-zero denominator. |
| [Reviewer g7Zw](https://openreview.net/forum?id=itSbHJklyd&noteId=MchAY6HHJC) | 60 | substantive | Names competing guarantees and isolates missing tightness. Nearest-neighbor language obscures the dual construction. |
| [Reviewer b4Ra](https://openreview.net/forum?id=itSbHJklyd&noteId=MN9poU00EH) | 50 | mixed | Raises the relevant exponential grid limitation but conflates signal resolution with sample count. The requested very high dimensions change the domain. |

<!-- checked pages=1-27 reviews=all discussion=all -->
