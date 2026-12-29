# LRSR · Hardware-Friendly Approximation of Per-Element Quantization via Low-Rank Scale Reconstruction
Coverage | Paper: extracted text pp. 1–23 of 23, including appendices. Figure images and claimed revision outside the local manuscript were not inspected | Reviews: 3/3 | Discussion: all archived notes including 5 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RLrEeIx53i) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=RLrEeIx53i&noteId=BqWETePZy2)

## What would a fixed matrix engine buy us?

On a chip that accepts one ordinary matrix multiplication per projection, scale factors indexed by reduction groups are awkward. They must enter inside the dot product. The authors want some of the benefit of smaller groups while keeping scaling outside the reduction. In [§§2.2–3.1, pp. 2–4](https://openreview.net/pdf?id=RLrEeIx53i#page=2) the target is the matrix of per-weight scales S, essentially |W| divided by the largest positive code. Set u to its row maxima and v to the column maxima after dividing each row by u. Multiplying inputs by v and outputs by u implements a rank-one scale matrix on integer weights. All of this can be computed from weights alone.

[Algorithm 1 and Proposition 1, p. 5](https://openreview.net/pdf?id=RLrEeIx53i#page=5) offer a useful precise guarantee. With u fixed, the smallest feasible v gives Sᵢₖ ≤ uᵢvₖ ≤ uᵢ. The no-clipping constraint and the upper bound on half-step error survive. Individual errors can still increase. As a check of my own, take rows (7, 2) and (7, 5) with largest code 7. Both row scales equal one, v is (1, 5/7), and the second weight of row one reconstructs as 15/7 instead of exactly 2. The theorem alone cannot rank inference quality.

[Appendix C.1–3, pp. 18–20](https://openreview.net/pdf?id=RLrEeIx53i#page=18) gives three different rankings. Grouping similar rows into three balanced clusters recovers about 62% of the median layer output error gap, versus 28% for one factorization. Yet for Qwen3-4B INT4 on 64 WikiText-2 chunks of 512 tokens the simpler two-cluster outlier split beats balanced clustering on KL (0.3336 versus 0.3918) and perplexity (17.91 versus 21.32). Single-factor KL of 0.4420 lies between per-channel 0.6135 and group-128 0.2282. Each extra cluster introduces another GEMM. The clustered accuracy and single-call execution belong to different implementations.

## How the reviews narrowed the contribution

- [igi6](https://openreview.net/forum?id=RLrEeIx53i&noteId=oUrfqrLrdZ) recognized bilateral diagonal scaling, pointed out that a single row maximum pins a column of v to one, and wanted comparisons to existing methods, actual same-type integer operation and an account of norm fusion. [The authors](https://openreview.net/forum?id=RLrEeIx53i&noteId=QkwfFiPqxd) conceded the algebraic equivalence and explained the poor gate-projection gains. Clustering can mitigate pinning. A shared maximum of sibling input scales could fold into the preceding normalization for Q/K/V and gate/up. This keeps the upper bound but can lose the per-projection minimality of v. Output and down projections still require scaling. The expanded comparison covers several preprocessing choices, leaving the requested broader runtime comparison incomplete.
- [VkNZ](https://openreview.net/forum?id=RLrEeIx53i&noteId=QaaDQUKb5w) connected rank-one magnitude scaling to OneBit, then challenged the small model set, no-cache timing, memory denominator and lack of hardware evidence. [The reply](https://openreview.net/forum?id=RLrEeIx53i&noteId=XpBgsmGtok) distinguished training initialization from a final calibration-free quantizer. Substituting plain rank-one SVD at INT4 sends Qwen3-4B KL to 13.5414 versus 0.4431 with the proposed bound. This tests unconstrained SVD in PTQ. It does not measure trained OneBit or exclude a better clipping-aware alternative.
- [SY4q](https://openreview.net/forum?id=RLrEeIx53i&noteId=xokhtCwyfC) asked where a roughly 2% memory difference could matter, why one would prefer LRSR to optimized group kernels, and what happens with larger models, downstream tasks and integer activations. [The authors](https://openreview.net/forum?id=RLrEeIx53i&noteId=aM91182kTT) preferred group kernels where available and reframed the benefit around operator availability. Their [physical NPU table](https://openreview.net/forum?id=RLrEeIx53i&noteId=4hPFblIRxZ) supports that narrower case. On RK3576 W4A16 Qwen3-4B perplexity improves from 20.33 to 16.65. On RK3588 W4A4 both unrotated approaches collapse. With QuaRot the same model's top-1 agreement improves from 72.72% to 73.70% while perplexity worsens from 15.04 to 19.31. LFM also worsens and Gemma improves. W4A8 remains untested here. [SY4q maintained the rating](https://openreview.net/forum?id=RLrEeIx53i&noteId=zaZhHpZNRl) because two of three perplexities worsened and the quoted 4–5× speedup changed CPU to NPU.

## What to amend in the textbook

The [general response](https://openreview.net/forum?id=RLrEeIx53i&noteId=6sYpIpMftK) withdraws the 29× framing. [Table 4, p. 20](https://openreview.net/pdf?id=RLrEeIx53i#page=20) compares 52.1 versus 1.8 **additional** MB over 2563.5 MB. Its 4096-token prefill and uncached decoding also differ from the reported revision's 2048-token static-cache protocol. The latter reports roughly equal GPU times, five models and improved prediction agreement on 14/15 task-model pairs. Agreement and task accuracy must stay separate. The [chair](https://openreview.net/forum?id=RLrEeIx53i&noteId=gZkXmPvJiV) still found novelty and deployment value inadequate.

Keep the constrained factorization as a hypothesis about **which operators exist**. [Appendix D, pp. 21–23](https://openreview.net/pdf?id=RLrEeIx53i#page=21) reports a roughly 3.2× shift of the modal max/min activation ratio in one projection. That ratio can grow when tiny values shrink. Measure the actual output loss from activation rounding at each bit width. On one NPU, cross shared versus independent scaling with rotation and directly time each against per-channel, holding cache, runtime and prompt fixed. That would isolate the price of making this transformation executable.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [igi6](https://openreview.net/forum?id=RLrEeIx53i&noteId=oUrfqrLrdZ) | 70 | substantive | Derives a pinned scaling component from the row maximum and relates the approach to prior diagonal scaling. |
| [SY4q](https://openreview.net/forum?id=RLrEeIx53i&noteId=xokhtCwyfC) | 70 | substantive | Asks where the small memory difference matters and revisits how much of a measured improvement belongs to this method. |
| [VkNZ](https://openreview.net/forum?id=RLrEeIx53i&noteId=QaaDQUKb5w) | 60 | substantive | Connects a specific prior scaling method to the proposal and checks the cache setting and memory denominator. |

<!-- checked pages=1-23 reviews=all discussion=all -->
