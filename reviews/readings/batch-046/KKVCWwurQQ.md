# Why Should the Server Do It All? — A Scalable, Versatile, and Model-Agnostic Framework for Server-Light DNN Inference over Massively Distributed Clients via Training-Free Intermediate Feature Compression

Coverage | Paper: pp. 1–13, all extracted text including references. The local PDF ends after references. Referenced appendices A–G including submitted implementation details and extra revision tables are absent from this extraction. Additional results below are from discussion | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · KKVCWwurQQ](https://openreview.net/pdf?id=KKVCWwurQQ) · [Reject](https://openreview.net/forum?id=KKVCWwurQQ&noteId=dV3AOhxnjY)

## How much of the packet is still compressible?

SLICER moves computation toward clients subject to memory and latency limits. [Equations 1–6](https://openreview.net/pdf?id=KKVCWwurQQ#page=3) optimize over split depth and, for generation, how many local steps precede offload. The latency expression directly prices front-end work and transmission. Server state enters through the assigned deadline. The [codec](https://openreview.net/pdf?id=KKVCWwurQQ#page=5) applies asymmetric cutoffs, sorts retained values by sign and magnitude, stores equal-count blocks with sparse indices and chooses bit widths via an integer discrepancy threshold. The [policy](https://openreview.net/pdf?id=KKVCWwurQQ#page=7) adjusts block counts, increases sparsity, then retreats to a shallower split. This combines two causes of lower server time, a cheaper message and more computation elsewhere.

## The evidence elicited

- [Q13w](https://openreview.net/forum?id=KKVCWwurQQ&noteId=eT4mMGZ7KC) asks about long generation, device-side cost, randomness, changing networks and grouping. [The length and hardware reply](https://openreview.net/forum?id=KKVCWwurQQ&noteId=tDCsLBS1pe) extends prompts, leaving generated length ambiguous. At the longest setting DeepSeek-Math loses 10.69 points on GSM8K. This is a consequential exception to the [abstract's 0–3 point range](https://openreview.net/pdf?id=KKVCWwurQQ#page=1). The 49 ms, 267 mJ TX1 example compares measured encoding with assumed radio energy. [Thirty tie-breaking seeds](https://openreview.net/forum?id=KKVCWwurQQ&noteId=4Z6NDdEKUE) give up to 1.99 points of standard deviation, enough to question small wins. [The granularity reply](https://openreview.net/forum?id=KKVCWwurQQ&noteId=2oiQajxO6H) clarifies layer-wide sorting and shows three static bandwidths. Measure recovery lag under actual transitions to test stability.
- [FSvt](https://openreview.net/forum?id=KKVCWwurQQ&noteId=atLtZbuRqs) asks for other partition systems, heterogeneous clients, tuning, synchronization and multiple splits. [The comparison](https://openreview.net/forum?id=KKVCWwurQQ&noteId=FbcTMjMBnP) now appears in [Table 2](https://openreview.net/pdf?id=KKVCWwurQQ#page=9). Its dominant setting moves 99.97% of FLOPs to the edge versus 0.97% for BottleFit. At that point local execution itself is the essential control. The response also reports 1.60× on four dissimilar clients. [The tuning reply](https://openreview.net/forum?id=KKVCWwurQQ&noteId=SdyYFbbNNQ) distinguishes task-selected thresholds from adaptive sparsity and gives one versus four split HumanEval accuracy of 54.27 versus 51.22 at half sparsity. [The search explanation](https://openreview.net/forum?id=KKVCWwurQQ&noteId=YjKQ4St3os) clarifies asynchronous jobs and slow deadline updates. Multiple clients can avoid synchronizing with one another and still interact through the server queue.
- [TyTH](https://openreview.net/forum?id=KKVCWwurQQ&noteId=AQykyUuOnl) asks for metadata, actual hardware, queues, network conditions and LLM baselines. [The packet breakdown](https://openreview.net/forum?id=KKVCWwurQQ&noteId=1fl3QsDlb0) on a Jetson-oriented implementation reports 280,092 bytes including 235,200 column-index bytes and just 43,076 bytes of coded values. The reported overall reduction of 82.2% can coexist with 84.6% metadata. [The continuation](https://openreview.net/forum?id=KKVCWwurQQ&noteId=8ZdPd5bmJE) leaves real radio traces for future work. [Additional models](https://openreview.net/forum?id=KKVCWwurQQ&noteId=XRsTruZ6Oc) broaden task coverage. [The reviewer](https://openreview.net/forum?id=KKVCWwurQQ&noteId=7EwJ9IydYD) intends to raise the score. The [chair](https://openreview.net/forum?id=KKVCWwurQQ&noteId=QmucSbUoG6) describes a raise while relying on a flat set of fours. The archived rating is 4 and the size of any change is unresolved.

## Two cheap checks before further tuning

Even deleting every value byte now saves only 15.4% of this packet. Compare alternative support encodings first, then cross codec on/off with fixed versus adaptive split on identical request traces. Include queue tails and edge energy. [Table 1](https://openreview.net/pdf?id=KKVCWwurQQ#page=8) labels 1,032 ms as communication latency and shows PIQA dropping from 77.09 to 71.71 there, making the accompanying two-percent narrative unsafe.

Check exact count before using it as a payload bound. In Equation 7 take −10, −9, −8, −7 with two to keep and λ=0.5. The negative cutoff −4.5 retains all four. The printed rule only fills shortages. The response also uses negative λ outside the printed domain. A count repair and worst-case serialized byte test are prerequisites to trusting that bound.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Q13w](https://openreview.net/forum?id=KKVCWwurQQ&noteId=eT4mMGZ7KC) | 60 | substantive | Identifies random tie-breaking as a source of variation and asks how errors propagate through generation. Does not separate long prompts from long outputs. |
| [Reviewer FSvt](https://openreview.net/forum?id=KKVCWwurQQ&noteId=atLtZbuRqs) | 60 | substantive | Names direct split-system competitors and separates hardware diversity from synchronization. Leaves the near-all-local control implicit. |
| [Reviewer TyTH](https://openreview.net/forum?id=KKVCWwurQQ&noteId=AQykyUuOnl) | 70 | substantive | Requests individual sparse index and signaling costs and returns explicitly after the experiments. Gives no revised number or analysis of remaining queue assumptions. |

Additional thread records · [Authors 14](https://openreview.net/forum?id=KKVCWwurQQ&noteId=csmlBzPgHL)

<!-- checked pages=1-13 reviews=all discussion=all -->
