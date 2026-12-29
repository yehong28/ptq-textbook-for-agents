# Rethinking Memory-Efficient Optimizers for LLM Pre-Training

Coverage | Paper: pp. 1–47, all extracted text including references | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · N6KiGSOYfX](https://openreview.net/pdf?id=N6KiGSOYfX) · [Accept](https://openreview.net/forum?id=N6KiGSOYfX&noteId=2cAsc69hoU)

## Two kinds of scaling give different answers

Do projected or shared statistics buy anything once a strong optimizer can also store its state in eight bits? This pretraining study varies state representation and computation separately. [Appendix A.1](https://openreview.net/pdf?id=N6KiGSOYfX#page=15) specifies groups of 128 E4M3 values reconstructed for updates, FP32 master weights and persistent gradient accumulation even for W8A8G8. [Appendix D.2](https://openreview.net/pdf?id=N6KiGSOYfX#page=40) fixes effective batch at 128 sequences. Varying the number processed at once changes activation memory while leaving that batch intact.

[Table 21](https://openreview.net/pdf?id=N6KiGSOYfX#page=28) pairs quality at a common token budget with separately measured peak allocation at microbatch 32. Under BF16, FP8-state Muon gets 2.764 loss and 65.21 GB against 2.819 and 67.91 GB for FP32-state SlimAdam. Quantizing FRUGAL instead buys 0.23 GB over Muon at 2.895 loss. [Table 1](https://openreview.net/pdf?id=N6KiGSOYfX#page=7) qualifies the abstract's memory ranking. At microbatch one, even FP32-state FRUGAL saves 1.11 GB relative to quantized Muon. Equal nominal bytes for two projected FP32 moments and two dense FP8 moments also fail to match Muon's single matrix momentum or either implementation's workspace. A useful negative control is [AdEMAMix](https://openreview.net/pdf?id=N6KiGSOYfX#page=20), whose three BF16-compute runs with quantized states fail late despite several attempted remedies.

## What made a benchmark publishable

[yVAT](https://openreview.net/forum?id=N6KiGSOYfX&noteId=V7JejsGHQB) isolated the critical near-tie, challenged extrapolation from larger timing runs, asked about corpus dependence, tuning and a fixed cap. [Tables 11–15](https://openreview.net/pdf?id=N6KiGSOYfX#page=25) show the 257M eight-budget losses of 2.824 and 2.827, with seed checks only on two other configurations. The [authors](https://openreview.net/forum?id=N6KiGSOYfX&noteId=SQivnkayAw) added 500M data-order replicas including structural methods, reported microbatch 30 for quantized Muon versus 29–31 for quantized structural methods under 24 GB with checkpointing, and conceded a practical tie on the long 257M run. That tie is cautious interpretation. The new replica results do not directly estimate long-horizon uncertainty. [yVAT](https://openreview.net/forum?id=N6KiGSOYfX&noteId=UKrmiSbZv6) retained the scale question. The [follow-up](https://openreview.net/forum?id=N6KiGSOYfX&noteId=TjtBUZ412a) argues for proxy utility and explains cost. Evidence remains confined to one training corpus.

[7HcM](https://openreview.net/forum?id=N6KiGSOYfX&noteId=tr8KGZgzkx) questioned novelty over 8-bit Adam, the thousandfold decay difference in [Table 24](https://openreview.net/pdf?id=N6KiGSOYfX#page=41) and checkpointing. The [reply](https://openreview.net/forum?id=N6KiGSOYfX&noteId=ARL1S0DEoP) gives common-decay checks in both directions and a better reason for measuring peak memory. At microbatch 32, FP8 AdamW state savings rise from 4.2% to 10.2% with full checkpointing and 12.8% with added offload, while absolute offsets from Muon barely move. Changing the denominator matters even when rankings hold.

[St7P](https://openreview.net/forum?id=N6KiGSOYfX&noteId=vOdegwmrRb) valued matched time and transparent failures, queried tuning, scaling and allocator artifacts. The [reply](https://openreview.net/forum?id=N6KiGSOYfX&noteId=Phy7PSXyB7) separates clipping and second-moment sensitivity and traces a failed 6.59 GB allocation despite 8.19 GB free because the largest contiguous block was 5.79 GB. Expandable segments fix that failure. [St7P retained 3](https://openreview.net/forum?id=N6KiGSOYfX&noteId=88J5AodLJB) and [authors acknowledged](https://openreview.net/forum?id=N6KiGSOYfX&noteId=oG0pbAZTZn).

The [general rebuttal](https://openreview.net/forum?id=N6KiGSOYfX&noteId=XDfohJyoN8) reports a four-value decay sweep improving APOLLO from 2.908 to 2.854 and SlimAdam from 2.819 to 2.796. The new 1B dense comparison gives FP8-state Muon 2.577, SlimAdam 2.611 and AdamW 2.632. These additions belong to the response, separate from the extracted submission. [Page 10](https://openreview.net/pdf?id=N6KiGSOYfX#page=10) discloses author AI assistance in literature discovery and writing.

## What transfers

The [chair](https://openreview.net/forum?id=N6KiGSOYfX&noteId=ALb6k8Fqc6) leaned toward acceptance despite two initial 2s. Identify the closest rival and split an expensive scaling objection into **more parameters at fixed tokens per parameter** and **more tokens at fixed parameters**. The former preserved the ranking through 1B. The latter erased a convincing margin at 257M. Neither establishes the large-and-long corner. For speed claims, [Tables 29–30](https://openreview.net/pdf?id=N6KiGSOYfX#page=47) offer a parallel check. Local communication falls from 39.4 to 22.1 ms while complete steps rise from 1137.2 to 1141.6 ms. Only the deliberately slow cross-node setup shows material end-to-end improvement in that pair.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer yVAT](https://openreview.net/forum?id=N6KiGSOYfX&noteId=V7JejsGHQB) | 70 | substantive | Pins uncertainty to a 0.003 near-tie and reassesses scale after rebuttal. No direct long-run repeats. |
| [Reviewer 7HcM](https://openreview.net/forum?id=N6KiGSOYfX&noteId=tr8KGZgzkx) | 60 | substantive | Connects the decay imbalance and checkpointing to the ranking. Extends noise estimates beyond the sampled optimizers. |
| [Reviewer St7P](https://openreview.net/forum?id=N6KiGSOYfX&noteId=vOdegwmrRb) | 70 | substantive | Separates allocation behavior from algorithmic state and tracks clipping and scale. Accepts the reply without retesting larger models. |

Additional thread records · [Area Chair 8Xy1 8](https://openreview.net/forum?id=N6KiGSOYfX&noteId=xVhAIxnA0Y)

<!-- checked pages=1-47 reviews=all discussion=all -->
