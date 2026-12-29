# Q-MINO — A Minimal-Norm Method for Quantization-Aware Training

Coverage | Paper: pp. 1–16, all extracted text including references and proofs. Equation layout is partly scrambled | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · XPAC09cMfg](https://openreview.net/pdf?id=XPAC09cMfg) · [Reject](https://openreview.net/forum?id=XPAC09cMfg&noteId=TuXNF8I2sg)

## What the fallback actually buys

The goal is to prevent straight-through updates from driving weights back and forth across quantizer thresholds during training. [Eqs. 5–10 and Algorithm 1, pp. 3–4](https://openreview.net/pdf?id=XPAC09cMfg#page=3) cache recent exponential moving averages of surrogate gradients and corresponding quantized weights. A convex combination minimizes a squared direction norm plus a penalty for relying on states far from the current quantized weights. Its inner product with the current filtered gradient must reach a fraction of that gradient’s squared norm. Putting all mass on the current entry meets the constraint, including at equality. The paper's stronger term *strictly feasible* fails at alignment fraction one. The update takes a finite number of Frank–Wolfe steps and then a proximal step.

The target changes from a quantized objective in [Eq. 3, p. 2](https://openreview.net/pdf?id=XPAC09cMfg#page=2) to a smooth loss plus convex regularizer in [§3.1, p. 5](https://openreview.net/pdf?id=XPAC09cMfg#page=5). Theorem 5 claims a finite sum of expected squared step lengths and convergence in expected distance to a compact neighborhood. Neither a certificate of quantized loss reduction nor direct evidence of fewer threshold crossings follows from that statement.

## Three different ways to audit a stabilization claim

- [EnMj](https://openreview.net/forum?id=XPAC09cMfg&noteId=RpaO539txt) credited feasibility, then tested the norm inequality used in the [proof, p. 12](https://openreview.net/pdf?id=XPAC09cMfg#page=12). Take current gradient (1, 0), history (0.1, 10), alignment fraction 0.1 and no drift penalty. Both vertices qualify. Starting at the current vertex, the first step gives all mass to history. The next four select the current vertex, leaving historical weights 1/3, 1/6, 1/10 and 1/15. The resulting direction (0.94, 2/3) has squared norm about 1.328 against a feasible 1. The finite solver can violate the exact-solution bound. Rejecting a candidate that loses to the fallback on the objective would guard this particular inequality. Other proof gaps remain. EnMj also sought positioning against proximal and gradient-sampling methods, direct oscillation controls, and measured scaling with the two full-length vectors cached per history slot [p. 9](https://openreview.net/pdf?id=XPAC09cMfg#page=9).
- [NM3Z](https://openreview.net/forum?id=XPAC09cMfg&noteId=9diShUP84h) removed every moving part except noise. On a constant objective with history size one and independent gradient noise of second moment v, the tracking residual is the squared EMA norm. Its expected limit is v times (1−β)/(1+β), positive for fixed decay. The claimed contraction on [p. 14](https://openreview.net/pdf?id=XPAC09cMfg#page=14) would drive it to zero. Both reviewers locate another fatal substitution. Eq. 22 charges η times the squared persistent bias bound. [Page 16](https://openreview.net/pdf?id=XPAC09cMfg#page=16) invokes summability as if η were squared, although the step sizes must sum to infinity. Boundedness below does not give compact sublevels. Nor do vanishing increments and a zero lower limit force convergence, as the reviewer illustrates with 1 + sin(log(k+1)).
- [s8ey](https://openreview.net/forum?id=XPAC09cMfg&noteId=UtvSACRZbh) connected the finite-step issue to the surrogate gap, training detail, baseline tuning, cost, seeds and missing component controls. All three reviewers objected to treating a flatter accuracy curve as stability. In [Table 1, p. 8](https://openreview.net/pdf?id=XPAC09cMfg#page=8) Q-MINO falls just 2.08 points from INT8 to INT2, yet finishes at 74.55 versus Adam+STE at 76.09 and trails by more at four and eight bits. The 100 randomized trajectories belong to synthetic experiments. The [chair](https://openreview.net/forum?id=XPAC09cMfg&noteId=5R4OxbSuIP) emphasized the proof failures. No response is archived.

## The next inexpensive comparison

Run EMA alone, add history, then toggle drift and alignment independently on identical minibatch orders. Log immediate reverse bin crossings per parameter, accuracy at fixed wall time and the fraction of approximate solves worse than fallback. Match update norms with a smaller-step control. If reversal rates fall equally by simply shrinking updates, the special role of state history remains unsupported. A failed proof leaves the heuristic testable.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [EnMj](https://openreview.net/forum?id=XPAC09cMfg&noteId=RpaO539txt) | 80 | substantive | Tests a proof inequality with explicit vectors and identifies persistent noise missing from the tracking recurrence. |
| [NM3Z](https://openreview.net/forum?id=XPAC09cMfg&noteId=9diShUP84h) | 80 | substantive | Reduces the claimed recursion to a constant objective and a one-step noisy history. Tests the limiting behavior directly. |
| [s8ey](https://openreview.net/forum?id=XPAC09cMfg&noteId=UtvSACRZbh) | 70 | substantive | Identifies uncounted finite optimization error and checks the underlying accuracy against the Adam comparator across bit widths. |

<!-- checked pages=1-16 reviews=all discussion=all -->
