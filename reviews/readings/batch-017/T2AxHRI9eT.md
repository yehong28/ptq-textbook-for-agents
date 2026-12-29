# Q3.6 — Metadata‑Conditioned Lossless Compression for Quantized LLMs

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=T2AxHRI9eT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=T2AxHRI9eT) · [Chair](https://openreview.net/forum?id=T2AxHRI9eT&noteId=EiMV2dKxKJ) · [Accept](https://openreview.net/forum?id=T2AxHRI9eT&noteId=aa2raQLrX1)

## How much of a speedup survives a fairer memory policy?

The object to preserve is an already quantized model. Quantization scale codes are available to both storage encoder and runtime. Algorithm 1 (p. 5) and Appendix A (pp. 13–16) group codes by projection family and scale interval. Each group of weights can be routed to the appropriate entropy model without a separate list of positions. The ideal payload saving over one table is the empirical mutual information between symbol and bucket. The real saving must cover routing, coding tables and finite-precision costs.

Tables 1 and 7 (pp. 6, 18) report roughly 10% reductions against uncompressed MLP and attention tensors. Table 12 (p. 20) separates switching from zstd to a single FSE table from using separate contexts. Only the latter improves all 21 MLP rows, by 0.009–0.067 bits per weight. Shuffled routes in Table 2 are diagnostic controls. Their assignments need no storage because those tests never require a working decoder (p. 20).

Table 5 (p. 9) shows 2.09× throughput at an emulated 8 GB limit. Both methods stream weights every pass, but native vLLM retains a 3.24 GB quantized buffer. Removing it makes room for more requests (pp. 23–24). FlexGen already streams layers, and the corresponding gains shrink to 1.12–1.23× (Table 20, p. 25).

## Which question each control answers

[6suz](https://openreview.net/forum?id=T2AxHRI9eT&noteId=OldEWvmMsZ) sees modest novelty in conditioned coding and asks for comparisons against Tan et al. and a single model under identical streaming. On 252 Qwen3-8B-AWQ projections, the [authors’ Tan-style implementation](https://openreview.net/forum?id=T2AxHRI9eT&noteId=RidUXTcfc0) costs 3.7348 bits per weight against 3.7226. That comparison still changes spatial tiling and pooling. With [fixed buckets](https://openreview.net/forum?id=T2AxHRI9eT&noteId=AsPdcc3RdO), changing probability tables reduces deployment size from 5,512.513 to 5,489.548 MiB and increases the throughput gain over raw from 6.92% to 8.56%. Even the unbucketed control, slightly smaller than shared-table bucketed ANS, runs slower. Bytes alone poorly predict these small differences.

[sv6n](https://openreview.net/forum?id=T2AxHRI9eT&noteId=yElOnwFjZA) asks whether raw streaming can reclaim the same memory. In the [new vLLM control](https://openreview.net/forum?id=T2AxHRI9eT&noteId=7DMW6O6Flr), raw and compressed Qwen each serve 32 requests within 8 GiB using reusable module buffers. The separate batch-16 throughput comparison uses two layer buffers, native Marlin, 12 GiB and 1.5 GB/s storage. This changes model and execution path from the original headline. The [reply on exactness](https://openreview.net/forum?id=T2AxHRI9eT&noteId=BGmRndhGnn) separates guaranteed weight recovery from empirically equal tokens despite differing logits, and reports whole-checkpoint gains on three larger models. [Consumer cards](https://openreview.net/forum?id=T2AxHRI9eT&noteId=bRKGDKVlh4) reproduce fixed-batch gains under the storage cap.

[bLif](https://openreview.net/forum?id=T2AxHRI9eT&noteId=eenBaFBHeb) presses for matched granularity, runtime table costs and the transition out of transfer-limited operation. [Offline ablations](https://openreview.net/forum?id=T2AxHRI9eT&noteId=OPUMLZCMs0) save 0.0262 bits per weight at fixed FSE streams. [Serving means](https://openreview.net/forum?id=T2AxHRI9eT&noteId=0Nq3Q4qD27) use three paired runs. [Layer timing](https://openreview.net/forum?id=T2AxHRI9eT&noteId=GxUyNQWi8C) implies a host-buffer crossover near 11–16 GB/s under full overlap. Resident Marlin already wins 0.17 versus 0.84 ms (Table 16, p. 23). [Storage-optimal and deployment variants](https://openreview.net/forum?id=T2AxHRI9eT&noteId=zBaDKKHSs4) still use different inputs and timing methods.

## What survives correction

The [chair](https://openreview.net/forum?id=T2AxHRI9eT&noteId=EiMV2dKxKJ) favors deterministic storage evidence and recommends [acceptance](https://openreview.net/forum?id=T2AxHRI9eT&noteId=aa2raQLrX1) with corrected capacity claims. The archive contains the [chair’s invitation](https://openreview.net/forum?id=T2AxHRI9eT&noteId=qIWg0wdk2e) but no individual reviewer follow-ups documenting the reported shifts in support. Give the baseline every independent engineering improvement. Then report capacity, throughput at fixed batch and uncertainty in the remaining increment separately.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [6suz](https://openreview.net/forum?id=T2AxHRI9eT&noteId=OldEWvmMsZ) | 60 | substantive | Proposes a particular coding competitor and identical streaming for the single-model control. |
| [sv6n](https://openreview.net/forum?id=T2AxHRI9eT&noteId=yElOnwFjZA) | 70 | substantive | Identifies the simpler buffer reuse strategy that could yield the same capacity without compression. |
| [bLif](https://openreview.net/forum?id=T2AxHRI9eT&noteId=eenBaFBHeb) | 70 | substantive | Separates the gain at fixed stream granularity from runtime tables and the shift in the limiting resource. |

<!-- checked pages=1-26 reviews=all discussion=all -->
