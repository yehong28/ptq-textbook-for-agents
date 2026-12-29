# SCAPE | Infer the network from the speedup

[Submission](https://openreview.net/pdf?id=FIS8CBDssc#page=1) · [Rejected](https://openreview.net/forum?id=FIS8CBDssc&noteId=GxoXRM9NMO) · 29 extracted pages, three official reviews and all 14 other notes.

[Algorithm 2](https://openreview.net/pdf?id=FIS8CBDssc#page=18) gives each optimizer shard a disjoint part of the selection problem. Workers share a common mask delayed by a step, communicate only selected contributions and update the remaining parameters by deterministic local decay. Disjoint ownership avoids a union of independent sparse masks filling up. [The reconstruction identity](https://openreview.net/pdf?id=FIS8CBDssc#page=19) recovers the selected gradient **plus scaled residual**. The execution advantage comes from shrinking both gradient and weight traffic.

## Three measurements hiding in the description

[EDPS](https://openreview.net/forum?id=FIS8CBDssc&noteId=8ZS6wCOijr) reconstructs the experiment twice. For 64 workers the rough dense per-GPU payload is 1.8 billion × (4 + 2) bytes × 63/64 = 10.63 GB. Dividing by the estimated 3.1 seconds of communication gives 3.43 GB/s, or 27.4 Gbit/s. [Page 6](https://openreview.net/pdf?id=FIS8CBDssc#page=6) lists 400 Gbit/s InfiniBand. [The authors confirm](https://openreview.net/forum?id=FIS8CBDssc&noteId=Hf49YP1O3R) the profile used TCP sockets at about 27 Gbit/s per GPU. Their new GB200 profile achieves 37–47 Gbit/s **per node**, a different unit, machine and implementation. It still favors SCAPE over overlapped dense training on that transport. Performance at full fabric bandwidth remains open.

[Page 25](https://openreview.net/pdf?id=FIS8CBDssc#page=25) gives 100,000 × 1,024 × 4,096 = 419.43 billion tokens for a nominal 6B subset. The authors confirm about 70 passes. [New no-reuse runs](https://openreview.net/forum?id=FIS8CBDssc&noteId=cHvubD3C21) change data and budget together. At 1.8B, validation loss relative to dense AdamS is +0.013 at 10% density and +0.066 at 1%. The latter loses 3.51 points on LAMBADA. The former BoolQ drop on 500M disappears. [Question-level errors](https://openreview.net/forum?id=FIS8CBDssc&noteId=Rd8ZCNDYRX) leave training variability unknown with one run per configuration.

Third, separate the two implementations. With balanced masks and the dense 4+2 byte convention, [Eq. 27](https://openreview.net/pdf?id=FIS8CBDssc#page=29) implies a traffic fraction of (16d + 0.125)/6 for two sparse FP32 all-reduces plus a packed mask. At d = 0.1 this gives 28.75%. The [new accounting](https://openreview.net/forum?id=FIS8CBDssc&noteId=ruF4yeMq3q) instead charges 3.1 + 1.55 + 1.12 bits per parameter against 46.5 at 32 GPUs, or 12.4%. The latter uses a different exchange and periodic refresh. Including warmup takes that to 20.7% over training. Require the implemented collectives and dtypes beside every volume claim. The SDP4Bit step is also a constructed sum of measured exchange and the authors' dense compute.

## Where to stop compressing

[u4w2](https://openreview.net/forum?id=FIS8CBDssc&noteId=Qpuwa6UCWv) asks for matched quality. [The authors' estimates](https://openreview.net/forum?id=FIS8CBDssc&noteId=u0Ymdm6emu) for 1.8B on 32 GPUs put 10% density at 11.1 hours versus 15.4 for dense to reach the same validation loss. At 1% density dense needs about half the steps, so the more aggressive compressor takes **14% longer**. It wins again on 64 and 128 GPUs. These comparisons use different quality targets for each density, derived from the corresponding sparse endpoint. Predeclare a common target to rank the two sparse choices against each other. [DUO](https://openreview.net/forum?id=FIS8CBDssc&noteId=0aiS2lwtFo) is an indirect comparison. The [gradient-only argument](https://openreview.net/forum?id=FIS8CBDssc&noteId=X0gLZYUFOO) establishes a traffic floor but cannot isolate two competing mask selectors.

[U8YQ](https://openreview.net/forum?id=FIS8CBDssc&noteId=6R1dEjD54w) requests error-feedback and delay ablations. [The response](https://openreview.net/forum?id=FIS8CBDssc&noteId=pVn0WU7ZvJ) gives a validation loss penalty of 0.77 without feedback at 10% density. Delaying the mask costs about 0.008 there and 0.055 at 1% on GPT-345M. [U8YQ stays positive](https://openreview.net/forum?id=FIS8CBDssc&noteId=g8DW9dZVLy). A one-step-old mask still permits repeated omissions of a coordinate. Log time since last service and the energy in changed coordinates. [Remark E.12](https://openreview.net/pdf?id=FIS8CBDssc#page=24) explains why overlap alone cannot establish contraction. [Lemma E.5](https://openreview.net/pdf?id=FIS8CBDssc#page=20) even gives a fresh-mask failure when the largest coordinate cancels across workers.

The [chair](https://openreview.net/forum?id=FIS8CBDssc&noteId=uxwQOoPasM) mentions limited comparisons and isolation without addressing the added profiles individually. The [authors' summary](https://openreview.net/forum?id=FIS8CBDssc&noteId=DmVv7j6XVw) moves the default from a claim about 99% sparsity to 90%. The most portable finding is how to determine the crossover from two costs, steps to target and exposed time per step.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [U8YQ](https://openreview.net/forum?id=FIS8CBDssc&noteId=6R1dEjD54w) | 60 | substantive | Requests a specific higher-sparsity delay comparison, which exposes the cost. The positive follow-up leaves the theoretical qualification unresolved. |
| [EDPS](https://openreview.net/forum?id=FIS8CBDssc&noteId=8ZS6wCOijr) | 80 | substantive | Reconstructs bandwidth, passes and the rank-16 communication ratio. Authors confirm all three. No subsequent assessment of the replacement setup appears. |
| [u4w2](https://openreview.net/forum?id=FIS8CBDssc&noteId=Qpuwa6UCWv) | 70 | substantive | Ties the missing quality run to the exact scale and sparsity behind the speed claim and distinguishes sharded alternatives. There is no direct DUO run or follow-up. |

<!-- checked pages=1-29 reviews=all discussion=all -->
