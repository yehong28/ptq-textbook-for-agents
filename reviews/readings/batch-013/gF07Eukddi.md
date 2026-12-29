# BlockFAMQ — Realized-Residual Curvature for Complete-Checkpoint Mamba Quantization

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=gF07Eukddi#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=gF07Eukddi) · [Chair](https://openreview.net/forum?id=gF07Eukddi&noteId=rctkgEh34w) · [Reject](https://openreview.net/forum?id=gF07Eukddi&noteId=BSlkLJx3ge)

## When is preserving a residual’s direction worth the cost?

Consider two coordinates whose likelihood gradients have the same sign and size. Equal residuals of opposite sign can cancel in the first-order change. Squaring the contributions separately makes this look as costly as reinforcement. BlockFAMQ sums each tile’s gradient–residual products before squaring, separately per token (Eqs. 5–6, p. 3). It keeps a fixed bank of reconstructed candidates and solves a multiple-choice knapsack with serialized byte costs. Exactness applies to that additive score. Cross-tile interactions, the fixed embedding’s interaction with other errors, and nonlinear effects remain outside it (Eq. 17 and Appendix B).

The control in Table 19 (p. 22) is particularly informative. With subtractive dither the ratio of summed block to diagonal costs falls from 1.92 to 1.04, and the NLL advantage becomes unresolved. Dither also changes the errors’ energy. This supports the proposed mechanism while leaving its causal contribution open. The full budget sweep also changes embedding precision. Holding the 130M embedding at four bits in Table 20 still increases the block advantage from 0.022 to 0.185 nats as the overall cap tightens from four to 3.5 bits.

## The reviews turn one sweep into two

[roAG](https://openreview.net/forum?id=gF07Eukddi&noteId=kEtHpcrVLA) asks when to use this approximation given the stronger direct candidate KL result, and whether it transfers. The [expanded grid](https://openreview.net/forum?id=gF07Eukddi&noteId=liC6LBxxqY) finds direct KL ahead by 0.020 to 0.105 nats across four Mamba-1 sizes at 2.5 bits, with differences no larger than 0.003 in either direction at four and 4.5 bits. At three bits on 1.4B, keeping the feasible block choice plus each tile’s two lowest block-cost options captures 0.035 of the 0.041-nat gain at 1.58× scoring time versus 2.51× for exhaustive KL (Table 4, p. 9). The [second reply](https://openreview.net/forum?id=gF07Eukddi&noteId=EAyae4BPqQ) explains why empirical NLL has a first-order term absent from predictive KL and why recurrence remains confounded with model structure.

[4sGx](https://openreview.net/forum?id=gF07Eukddi&noteId=x3rnFNHEOV) maintains a negative assessment of novelty, competitors and cost. The [timing comparison](https://openreview.net/forum?id=gF07Eukddi&noteId=elLpUsY7cK) gives 1,108 minutes per draw for scoring versus 180 for diagonal Fisher and 55 for activation-weighted reconstruction, plus 272 common minutes on 1.4B. Table 21 includes a FAMPWQ adaptation, leaving native aggressive-bit comparisons open. Contrary to the review, Table 12 has absolute W4A8 decode rates of 162.0 versus 158.2 tokens/s for uniform versus block on 1.4B. The [authors](https://openreview.net/forum?id=gF07Eukddi&noteId=6PyqxqFtzi) also correct all 14 class means in Table 3 downward by 0.07 bits, preserving the shifts.

[jXg8](https://openreview.net/forum?id=gF07Eukddi&noteId=QEYXafZYo2) asks whether reducing sample size makes larger hybrids practical. At 512 scored positions, [Mamba-1 1.4B](https://openreview.net/forum?id=gF07Eukddi&noteId=XVuOmyFAt1) keeps 0.127 of a 0.133-nat advantage at 3.5 bits. On [Falcon-H1-7B](https://openreview.net/forum?id=gF07Eukddi&noteId=evTIsAIQHF) at 2.5 bits, the [same shortcut](https://openreview.net/forum?id=gF07Eukddi&noteId=Kb7tvW1zmZ) keeps 0.046 of 0.189. It costs 114 GPU-hours and loses to the 88-hour reconstruction baseline. The new hybrid evidence uses [one draw](https://openreview.net/forum?id=gF07Eukddi&noteId=hTDnJGLKDo).

## What survives

The [chair](https://openreview.net/forum?id=gF07Eukddi&noteId=rctkgEh34w) cites calibration cost, limited standard-bit gains and competition from KL in the [rejection](https://openreview.net/forum?id=gF07Eukddi&noteId=BSlkLJx3ge). Sweep calibration effort alongside storage. A weak proxy can win at a fixed compute budget simply because it gets to see more examples. Compare feasible checkpoints at matched bytes and matched total preparation time before prescribing a scoring rule.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [roAG](https://openreview.net/forum?id=gF07Eukddi&noteId=kEtHpcrVLA) | 70 | substantive | Identifies direct KL as a stronger candidate and asks under what conditions the approximation is worth its cost. |
| [4sGx](https://openreview.net/forum?id=gF07Eukddi&noteId=x3rnFNHEOV) | 60 | substantive | Questions the price and incremental value relative to competitors. Actual timing evidence comes from the authors. |
| [jXg8](https://openreview.net/forum?id=gF07Eukddi&noteId=QEYXafZYo2) | 60 | substantive | Proposes cutting the scored sample to test whether the method becomes practical on larger hybrids. |

<!-- checked pages=1-26 reviews=all discussion=all -->
