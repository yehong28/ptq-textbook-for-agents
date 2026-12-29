# RAPID — Extreme KV Cache Compression At Near-Full Quality from the Context Alone

Coverage | Paper: pp. 1–41 of 41 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=RiqkjlPZhc#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=RiqkjlPZhc) · [Chair](https://openreview.net/forum?id=RiqkjlPZhc&noteId=ja1sZ3YDYj) · [Accept](https://openreview.net/forum?id=RiqkjlPZhc&noteId=5TdOsjxinf)

## Can a document supply its own calibration questions?

A precomputed KV cache may serve many questions nobody has seen when the document arrives. RAPID minimizes relative attention-output error on the document’s own queries. RAPID++ replays the document so its queries can attend across the preceding copy. The initial joint key/value decomposition across heads supports a different rank prefix per token and precision per coordinate. Alternating allocations share a price per bit. The optimizer then refines each layer against reference inputs, with 50 Adam steps in the original recipe (pp. 1–7, 18–20). The serialized budget includes representation metadata and projections. Frozen model weights still allow substantial per-document optimization.

Table 4 (p. 26) shows why the last step matters. At 50×, Qwen3-4B on LongHealth climbs from 37.5 before refinement to 74.4 afterward, versus 77.5 uncompressed. The original four medical contexts also support new questions with similar distractors and absent evidence (pp. 22–25). Table 6 (p. 29) gives a limit on the headline 20× result. Llama-3.1-8B on answerable extension questions falls from 50.3 to 42.7, reaching 62.5 versus 85 on near misses. RAPID++ even trails RAPID’s 44.8 despite lower aggregate attention error on the broader extension in Table 7.

## How the rebuttal changes the evidence

[NVwC](https://openreview.net/forum?id=RiqkjlPZhc&noteId=cYwu59Dex5) questions the minimum prefix, sensitivity probes, cost and attention-matching coverage. The [authors](https://openreview.net/forum?id=RiqkjlPZhc&noteId=629bxAqoxK) compare attention matching on other models and explain a [revised procedure](https://openreview.net/forum?id=RiqkjlPZhc&noteId=DKjbWvOcgx) with second-order sensitivities and no minimum prefix. Keep its measurements distinct from the archived recipe. [NVwC](https://openreview.net/forum?id=RiqkjlPZhc&noteId=jzIf1q11N4) stays positive.

[4oF4](https://openreview.net/forum?id=RiqkjlPZhc&noteId=zENnsTPlHI) asks about the contribution, setup cost, amortized competitors, transfer from proxy queries and striking gains from subsequent self-study. [H200 measurements](https://openreview.net/forum?id=RiqkjlPZhc&noteId=uHIxwDDSQq) put revised GPT-OSS-120B compression at 64K and 20× at 153 seconds against 4.4 for prefill, about 35 prefills. [RestoreKV and LCLM](https://openreview.net/forum?id=RiqkjlPZhc&noteId=YfuSfUu1Ur) offer cheaper preparation after training but trail on retrieval. [Proxy checks](https://openreview.net/forum?id=RiqkjlPZhc&noteId=HK5ImDEyMn) find Spearman 0.79 across 178 caches between attention error and downstream loss. The authors also demonstrate lower attention error alongside worse raw KV reconstruction. A pooled correlation can coexist with the ranking reversal above. [4oF4](https://openreview.net/forum?id=RiqkjlPZhc&noteId=OCiA3Jyoah) maintains weak acceptance.

[ukjV](https://openreview.net/forum?id=RiqkjlPZhc&noteId=ZURSwuNJYO) doubts novelty and irregular decode efficiency. The [extra controls](https://openreview.net/forum?id=RiqkjlPZhc&noteId=Oq0yVNbPhs) support quality, while the [kernel experiment](https://openreview.net/forum?id=RiqkjlPZhc&noteId=fU1yJM3uLO) needs layout constraints to get speed. On H100, GPT-OSS-120B at 20× moves from 126.9 to 127.4 tokens/s for one context. Serving 64 compressed contexts versus six original ones gives the reported 5.4× aggregate throughput. [ukjV](https://openreview.net/forum?id=RiqkjlPZhc&noteId=yQLYkIMmp2) raises 1 to 2, retaining the novelty concern. The [chair](https://openreview.net/forum?id=RiqkjlPZhc&noteId=ja1sZ3YDYj) values the common objective and revised evidence in a borderline positive [acceptance](https://openreview.net/forum?id=RiqkjlPZhc&noteId=5TdOsjxinf).

## Always give the original representation the same lesson

The self-study results on pp. 36–41 invite a strong interpretation that a bottleneck improves memory. The [matched control](https://openreview.net/forum?id=RiqkjlPZhc&noteId=YfuSfUu1Ur) brings Llama-3.2-3B full KV from 51.8 to 60 after 16 steps. The 53× cache goes from 54.8 to the same 60. The practical finding survives. A heavily compressed cache can benefit from further study. The proposed special advantage of compression has lost its evidence.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NVwC](https://openreview.net/forum?id=RiqkjlPZhc&noteId=cYwu59Dex5) | 60 | substantive | Connects minimum context size and probe cost to the attention-matching comparison. Limited follow-up detail. |
| [4oF4](https://openreview.net/forum?id=RiqkjlPZhc&noteId=zENnsTPlHI) | 60 | substantive | Identifies amortization and transfer from proxy queries as separate conditions on the utility of compression. |
| [ukjV](https://openreview.net/forum?id=RiqkjlPZhc&noteId=ZURSwuNJYO) | 70 | substantive | Reconsiders the irregular decode concern after kernel evidence and preserves a narrower novelty reservation. |

<!-- checked pages=1-41 reviews=all discussion=all -->
