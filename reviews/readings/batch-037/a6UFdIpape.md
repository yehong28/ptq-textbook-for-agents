# SONU — Communication-Efficient Orthonormalized Updates via Sketching

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=a6UFdIpape#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=a6UFdIpape) · [Chair](https://openreview.net/forum?id=a6UFdIpape&noteId=bQ3pVf2EnO) · [Reject](https://openreview.net/forum?id=a6UFdIpape&noteId=sG2QbrZXHt)

## What remains when a competitor changes synchronization mode?

Muon uses the paired left and right singular directions of momentum. SONU asks whether two small gradient projections can preserve enough of that pairing to train over slow links. A worker obtains the projections from LoRA factor gradients in one backward pass. A central coordinator builds a generalized Nyström approximation, decomposes its small core and broadcasts paired factors. Changing the sketch basis lets later steps observe previously missed directions. Transporting projected momentum across basis changes is approximate, with dense residuals on the coordinator (pp. 3–6). Compensation in Appendix C (pp. 13–17) ensures that moving the factors preserves the intended effective weight update. The base weights change too.

With rank 16 on attention projections, each direction transmits 16 times the sum of the matrix dimensions in scalars. On Llama-3.2-1B and 3B the paper quotes 2.03% and 1.30% of dense gradient volume. The authors report competitive validation perplexity on three fine-tuning datasets with 64 workers, and faster divergence of the unnormalized variant at a large sketch update (Figs. 1–4, pp. 7–9). The ablation supports keeping the basis well conditioned. It does not directly show recovery of dense momentum geometry.

## What the three reviews add

[s5he](https://openreview.net/forum?id=a6UFdIpape&noteId=00SbN12ZDg) asks for task outcomes, timing, memory, compressed Dion, scale and rank, then poses a sharper mathematical question. Do independently transported buffers still describe one momentum matrix? For exact sketches, projecting the left buffer from the left must equal the transposed right buffer projected from the right. Tracking the discrepancy after each basis change and comparing the resulting update to dense Muon would separate a useful approximation from a demonstrated geometric explanation.

[FqyQ](https://openreview.net/forum?id=a6UFdIpape&noteId=knJtUSI3z4) notices that Dion appears on step plots while the headline comparison is about bytes. Appendix D.1 (pp. 18–19) explicitly selects dense uplink to avoid keeping full momentum on workers. Compressed Dion can instead trade worker memory for communication. The review also checks that the reported three seeds cover SONU alone in one setting (pp. 20–21), its grid includes three extra knobs, and the learning-rate table omits Dion. Small plotted gaps need repeated comparisons.

[ToJU](https://openreview.net/forum?id=a6UFdIpape&noteId=682nDQjwmq) questions whether the result extends to pretraining. Local-update methods such as MuLoCo reduce synchronization frequency, a different way to obtain cheap orthonormalized training. The reviewer requests those comparisons and a Dion rank sweep.

## Distinguish the resource that changed

The [chair](https://openreview.net/forum?id=a6UFdIpape&noteId=bQ3pVf2EnO) reports additional local-update comparisons, smaller rank, worker costs, seed checks and reasoning and function-calling results. Neither archived notes file includes the rebuttal or follow-ups. The revised measurements are unavailable here. The chair still rejects, citing comparable bytes and optimization for compressed Dion, incomplete instruction-following evidence, tuning and scope. The surviving hypothesis concerns worker memory and synchronization rounds at similar bytes. Compare time to a fixed task score across multiple bandwidths while recording peak memory separately for workers and coordinator.

Page 10 discloses AI assistance with prose, literature retrieval and partial implementation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [s5he](https://openreview.net/forum?id=a6UFdIpape&noteId=00SbN12ZDg) | 70 | substantive | Separates consistency between the two projected buffers from agreement with dense updates. The review gives no measured discrepancy. |
| [FqyQ](https://openreview.net/forum?id=a6UFdIpape&noteId=knJtUSI3z4) | 70 | substantive | Checks compensation, the missing compressed Dion point, search grids and seed coverage. The asserted equivalence of Dion trajectories is conditional on its implementation. |
| [ToJU](https://openreview.net/forum?id=a6UFdIpape&noteId=682nDQjwmq) | 60 | mixed | Names two alternative synchronization strategies and asks about pretraining. Referring to the method as LoRA fine-tuning understates its dense weight changes. |

<!-- checked pages=1-21 reviews=all discussion=all -->
