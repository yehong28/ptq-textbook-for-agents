# Low-precision LoRA convergence | Can the extra coordinates wake up?

[Submission](https://openreview.net/pdf?id=F00jJY7VNn#page=1) · [Rejected](https://openreview.net/forum?id=F00jJY7VNn&noteId=DS39O3WY3b) · 48 extracted pages, three reviews, chair and decision. No author response in this archive. Some equations in the extracted appendix lose typesetting. The argument below checks the update rule directly and does not certify each inequality in the proof.

## What the paper tries to separate

A full-precision gradient gives the initial singular vectors. Quantizers then act at seven sites including both intermediate products in [the training graph](https://openreview.net/pdf?id=F00jJY7VNn#page=4). In noiseless linear regression [theorems 4.2–4.3](https://openreview.net/pdf?id=F00jJY7VNn#page=6) give a common geometric term and a rounding contribution on the scale of maximum relative error times √d. The wider factorization admits an extra squared term involving horizon and step size. [Figure 2](https://openreview.net/pdf?id=F00jJY7VNn#page=8) interprets a widening gap as evidence for accumulation in spare directions.

Look at where the proof loses information. [The exact-rank argument](https://openreview.net/pdf?id=F00jJY7VNn#page=31) uses invertibility in the signal subspace to contract perpendicular components. [The wide argument](https://openreview.net/pdf?id=F00jJY7VNn#page=41) bounds a corresponding operator norm by one, then [accumulates perturbation bounds](https://openreview.net/pdf?id=F00jJY7VNn#page=46). A larger upper bound alone cannot establish a need for more bits. Even the exact-rank result requires [horizon times relative error times √d to stay small](https://openreview.net/pdf?id=F00jJY7VNn#page=38). A horizon-independent term in the formula does not mean fixed precision is covered forever.

## A direct test of the disputed mechanism

[t7ve](https://openreview.net/forum?id=F00jJY7VNn&noteId=PpuOQI6ZZj) links three facts from different parts of the paper. In [Lemma B.3](https://openreview.net/pdf?id=F00jJY7VNn#page=28) the initial gradient is the empirical covariance times Δ, hence rank at most the target rank. The balanced spectral factors assign the square root of each extra singular value, zero, to both sides. [Assumption 3.2](https://openreview.net/pdf?id=F00jJY7VNn#page=5) forces each coordinate quantizer to map zero to zero.

Take an extra column j of A and matching row of B. A zero column gives a zero hidden column, so the update of row j of B vanishes. A zero row gives a zero backward column, so the update of column j of A vanishes. Both remain zero by induction even when the residual is large. Perpendicular errors in the **active** factors remain possible. The extra paired coordinates cannot explain differences under these assumptions. With identical coordinate maps, coupled rounding and shared active initialization, the active trajectory is the same too.

[Our controlled calculation](../zero_directions.py) uses an orthogonal sign design, an analytically initialized rank-two update, seven rounding sites and a fixed summation order. In 200 updates the final recovery error is 0.007617, yet the maximum product difference between widths two and five is exactly zero. Set just one spare left entry to 0.125 while leaving its mate zero. The starting product is unchanged but the maximum gap becomes 0.002488. This control changes an assumption deliberately. It establishes sensitivity to initialization. It cannot tell us what the authors ran.

Ask for the full singular spectrum **before** square roots, norms of the spare pairs before and after one step, the actual rounding rule, and a run with explicit zero padding and coupled randomness. Tiny nonzero singular values from numerical decomposition, changed reduction order and different quantizers are distinguishable hypotheses.

[8pXp](https://openreview.net/forum?id=F00jJY7VNn&noteId=jS7mCs9JpG) accepts the rank explanation while seeking concrete formats. [j5tQ](https://openreview.net/forum?id=F00jJY7VNn&noteId=L04eTSGtQo) also favors rank matching and asks about the cost of full-gradient initialization, separate adapter and weight error tolerances and an under-ranked control. [Lemma B.1](https://openreview.net/pdf?id=F00jJY7VNn#page=24) preserves some of the distinctions that the maximum-error simplification removes. The [chair](https://openreview.net/forum?id=F00jJY7VNn&noteId=VreGDrYobX) leaves the over-rank interpretation open. Three requests for realistic evidence coexist with one much sharper objection that requires no large-model run.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [t7ve](https://openreview.net/forum?id=F00jJY7VNn&noteId=PpuOQI6ZZj) | 80 | substantive | Reconstructs the invariant across the data model, quantizer and initial gradient and confronts Figure 2. The check is independently reproducible. There is no follow-up on the actual implementation. |
| [8pXp](https://openreview.net/forum?id=F00jJY7VNn&noteId=jS7mCs9JpG) | 50 | mixed | Correctly identifies missing formats and costs but accepts a disputed explanation from the paper without an independent check. No dialogue establishes authorship. |
| [j5tQ](https://openreview.net/forum?id=F00jJY7VNn&noteId=L04eTSGtQo) | 70 | substantive | Connects full-gradient initialization to the claimed saving and separates quantizers hidden by a maximum. Also endorses a practical rank rule the proof does not establish. |

<!-- checked pages=1-48 reviews=all discussion=all -->
