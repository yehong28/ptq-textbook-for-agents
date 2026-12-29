# Joint Fidelity and Perceptual Modulation via Adaptive Corrections for Implicit-Motion Neural Video Compression
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 5 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=UA1HqDcG9H) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=UA1HqDcG9H&noteId=3gLfUrIKck)

## A current rounding choice changes a future reference

The decoder and coding syntax are frozen. The encoder can spend more time on a latent that will affect later reconstructions. [Sections 3.1–3.2](https://openreview.net/pdf?id=UA1HqDcG9H#page=3) refine the I-frame and then the eight-frame P chunks sequentially, with an annealed gradient surrogate and a hard-rounded search over nine multiples of the latest Adam increment. [Section 3.3](https://openreview.net/pdf?id=UA1HqDcG9H#page=5) previews the next chunk, differentiates through its dependence on the current one, and restores decoder state. A fixed mask puts more weight on future squared errors that coincide with warped anchor errors under reliable motion. [Equation 15](https://openreview.net/pdf?id=UA1HqDcG9H#page=7) preserves unit mean weight. [Appendix F](https://openreview.net/pdf?id=UA1HqDcG9H#page=14) matters because the base loss already emphasizes the last reference frame.

Actual bitstreams from the first 96 frames of eight HEVC C/D videos yield mean BD-rate savings of 13.27%, 18.06% and 28.94% against the base codec for PSNR, LPIPS and DISTS respectively. [Table 6](https://openreview.net/pdf?id=UA1HqDcG9H#page=12) gives sequence-level results. The interesting decomposition is in [Table 4](https://openreview.net/pdf?id=UA1HqDcG9H#page=7). Class D PSNR BD-rate goes from −11.53% for local optimization to −14.72% with uniform preview and −15.00% with the corrected region. Most of this increment is attributable to looking ahead. [Page 9](https://openreview.net/pdf?id=UA1HqDcG9H#page=9) acknowledges a DISTS regression from adding the mask on BQSquare. Table 4's Class D PSNR differs from Table 1's −12.19%, so do not silently combine them as one matched sequence of ablations.

## What did equal iterations buy?

[xn4z](https://openreview.net/forum?id=UA1HqDcG9H&noteId=FdU70VZvrH) accepts the lookahead rationale and asks whether nine candidate evaluations beat ordinary Adam at equal compute. The [timing response](https://openreview.net/forum?id=UA1HqDcG9H&noteId=pEsUkVeHT8) labels a comparison as matched wall time, but reports these Class D A800 ablations.

| Optimizer | Time | PSNR BD-rate | LPIPS BD-rate | DISTS BD-rate |
| --- | --- | --- | --- | --- |
| Adam, 1,000 steps | 1.90 h | −13.18% | −16.12% | −29.10% |
| Search, 500 steps | 4.74 h | −11.11% | −16.68% | −28.00% |

Search saves 0.56 points on LPIPS while taking about 2.5 times as long and trailing on both other metrics. The authors speculate about 2,500 Adam steps. No such measurement appears. The submitted [convergence discussion](https://openreview.net/pdf?id=UA1HqDcG9H#page=9) says trajectories meet by 1,000 steps, and Table 2 even favors Adam on DISTS at 50 steps despite a claim of uniform wins.

The same reviewer requests longer, higher-resolution benchmarks and independent perception tests. The [answer](https://openreview.net/forum?id=UA1HqDcG9H&noteId=FZnVBeFYKT) adds one 96-frame 1080p example with 8.24% PSNR BD-rate savings. VMAF, an unseen LPIPS variant, and direct fidelity-only versus joint visual comparisons remain promises. The [baseline reply](https://openreview.net/forum?id=UA1HqDcG9H&noteId=Wp1Lc6zQ3i) reports roughly 5% for filtering without a reproducible matched comparison, defends a transferred domain-adaptation optimizer, accepts two figure corrections and limits the eight-frame delay argument to offline encoding.

[vg9v](https://openreview.net/forum?id=UA1HqDcG9H&noteId=00HWcgEf3v) questions loss novelty, evaluation on trained objectives and latency. The [authors](https://openreview.net/forum?id=UA1HqDcG9H&noteId=FK0OOeulO8) correctly defend fitting the transmitted representation to a source the encoder observes. The [timing reply](https://openreview.net/forum?id=UA1HqDcG9H&noteId=hJfEZCmWjk) gives 25.6 minutes even for 50 search iterations. The [reviewer](https://openreview.net/forum?id=UA1HqDcG9H&noteId=TUfzQtdG1r) accepts the fitting rationale and moves to weak reject. Legitimate fitting still leaves perceptual validity unresolved.

[xtjc](https://openreview.net/forum?id=UA1HqDcG9H&noteId=dBI17VVbfq) requests competing optimizers, relative runtime and larger resolutions and catches notation problems including FlowNet in the figure versus SPyNet in the text, missing definitions and unclear objective ordering. No direct reply survives. One criticism goes too far. Table 1 also improves PSNR over the transferred optimizer. The [chair](https://openreview.net/forum?id=UA1HqDcG9H&noteId=9LRcno4tqZ) emphasizes scope, independent perception and compute matching. [Appendix A](https://openreview.net/pdf?id=UA1HqDcG9H#page=12) discloses author AI editing only.

## Transfer to calibration

For a sequential quantizer compare local reconstruction, uniform one-step lookahead and a selective propagated-error mask under equal elapsed time. Measure next-block loss separately from the final task and include a mask shuffled at fixed mean weight. This separates the value of exposing a future dependency from the value of deciding where to concentrate effort.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [xn4z](https://openreview.net/forum?id=UA1HqDcG9H&noteId=FdU70VZvrH) | 70 | substantive | Identifies the extra forward evaluations behind step counts and proposes independent metrics. The requested equal-time run remains absent. |
| [vg9v](https://openreview.net/forum?id=UA1HqDcG9H&noteId=00HWcgEf3v) | 60 | mixed | Raises the metric-dependence and latency issues, then updates on source-specific fitting. Those are distinct questions. |
| [xtjc](https://openreview.net/forum?id=UA1HqDcG9H&noteId=dBI17VVbfq) | 60 | mixed | Reconciles notation and implementation issues including the conflicting flow labels. The claim about lack of PSNR gain misses Table 1. |

<!-- checked pages=1-14 reviews=all discussion=all -->
