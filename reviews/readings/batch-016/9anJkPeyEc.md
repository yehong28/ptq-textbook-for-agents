# PiCoKV — Dequantization-Free KV Cache Quantization via Binary Principal-Component Coding

Coverage | Paper: pp. 1–19, all extracted text including references and appendices. Some table columns and heatmap axes are interleaved in extraction | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 9anJkPeyEc](https://openreview.net/pdf?id=9anJkPeyEc) · [Accept](https://openreview.net/forum?id=9anJkPeyEc&noteId=oWdNYjkJQN)

## Can both attention operations use packed data?

PiCoKV moves a key decoder onto the query and a value decoder after the sum over tokens. [Eqs. 1–4, pp. 3–4](https://openreview.net/pdf?id=9anJkPeyEc#page=3) show why reconstruction of all historical keys and values can be skipped. Quantized queries and weights still require conversion into bit planes. XOR, AND and population counts operate on packed codes for both contractions. Dense sink, recent and selected difficult tokens share one normalization with the compressed branch. [Section 3.2, pp. 5–6](https://openreview.net/pdf?id=9anJkPeyEc#page=5) fits successive groups of 32 sign projections to the residual, then fits decoders by ridge regression. It removes 20 high-frequency rotary pairs from global keys. [Figure 6](https://openreview.net/pdf?id=9anJkPeyEc#page=7) tests masking even on uncoded keys, a useful check for damage independent of coding difficulty.

The default 320 bits per vector mean 2.5 payload bits per coordinate. [Tables 1–2](https://openreview.net/pdf?id=9anJkPeyEc#page=7) put mean RULER within 0.6 points of full attention, but Llama InfiniteBench key-value retrieval drops from 46 to 28. [Table 9](https://openreview.net/pdf?id=9anJkPeyEc#page=19) shows Llama 128K N-MK3 at 69 full, 56 online, 38 fixed. Averaging across tasks can hide the precise ability a long-context customer wants.

## What each reviewer isolated

- [1ufE](https://openreview.net/forum?id=9anJkPeyEc&noteId=oEh9gsG0Ve) asked what packing itself buys, plus online prefill and missing parameters. [The authors](https://openreview.net/forum?id=9anJkPeyEc&noteId=F8eAGPfatC) held the compressed representation fixed on H800, Llama-3.1-8B, batch one at 128K. Unpacking and reconstructing yields 17.68 tokens/s, unpacking into BF16 signs while keeping the computation in code space gives 36.99, and packed execution gives 51.30. Ordinary FlashAttention-2 gives 21.49. Merely storing compressed data can lose to dense execution. The incremental packed-path comparison is 1.39×. The reply also specifies signed 8-bit queries, unsigned 4-bit weights, up to 8,192 sampled rows and ridge penalty 0.001. [1ufE maintained support](https://openreview.net/forum?id=9anJkPeyEc&noteId=Ho88pWrXDW).
- [G7g6](https://openreview.net/forum?id=9anJkPeyEc&noteId=YckoGevEV8) wanted joint quality, physical storage and throughput within the same context, plus prefill. [The response](https://openreview.net/forum?id=9anJkPeyEc&noteId=cJUXFSYUcY) reports 74.24 RULER, 2.87 GiB and 51.30 tokens/s online against OScaR's 71.75, 3.03 GiB and 45.48. More incisively, at identical 2.62 GiB, allocating 320 bits to keys and 256 to values yields 73.92 versus 71.46 reversed. The original 256K throughput test uses synthetic cache [§4.3](https://openreview.net/pdf?id=9anJkPeyEc#page=8). The new 256K quality test uses a different model, Qwen with shared YaRN scaling, reaching 59.01 online versus 60.66 dense. [G7g6 maintained support](https://openreview.net/forum?id=9anJkPeyEc&noteId=iszOGBhZ9u).
- [5PYj](https://openreview.net/forum?id=9anJkPeyEc&noteId=i9afCwYaTx) asked for direct competitors, distinction from BinaryPC, other architectures, timing, cache growth and storage. [The first reply](https://openreview.net/forum?id=9anJkPeyEc&noteId=9r4OlEn8UL) adds BitDecoding, preliminary GLM latent attention and a same-length BinaryPC coding swap, 71.87 versus 74.24. Grouping and masking change together. HACK and TurboAttention comparisons remain unavailable. [The second reply](https://openreview.net/forum?id=9anJkPeyEc&noteId=VAFg2wT0X2) assigns 6.3× specifically to Fixed, 32.01/5.10 GiB at 256K. Online takes 5.64 GiB. Fixed omits error-aware retention in these comparisons despite the more general layout description on p. 6. Peak memory includes workspace separately. Periodic eviction for long outputs extends the submitted dense-append behavior and was absent from the anonymous release. [5PYj maintained support](https://openreview.net/forum?id=9anJkPeyEc&noteId=KBnvR3fvgW).

The [chair](https://openreview.net/forum?id=9anJkPeyEc&noteId=tTT5ZG5LRh) credited the experiments and practical value of Fixed. All three follow-ups express continued support.

## Turn an improvement into a decision

[Figure 8](https://openreview.net/pdf?id=9anJkPeyEc#page=15) times Fixed prefill. With the [128K online timings](https://openreview.net/forum?id=9anJkPeyEc&noteId=F8eAGPfatC), extra setup costs 18,947 − 16,840 = 2,107 ms. Saving roughly 27 ms per token against dense execution puts break-even around 78 decode steps assuming stable rates. Fixed crosses around 14. These are estimates. A short answer after a long prompt can reverse the ranking. Report this threshold alongside the matched execution ablation, and attach every headline number to its exact variant.

Additional thread records · [Authors 9](https://openreview.net/forum?id=9anJkPeyEc&noteId=mst8iuBQSI) · [Authors 10](https://openreview.net/forum?id=9anJkPeyEc&noteId=WymevS2a1y) · [Authors 11](https://openreview.net/forum?id=9anJkPeyEc&noteId=DEIQlbg2cU) · [Authors 13](https://openreview.net/forum?id=9anJkPeyEc&noteId=cMhsAhWv4i)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5PYj](https://openreview.net/forum?id=9anJkPeyEc&noteId=i9afCwYaTx) | 60 | substantive | Names a close binary competitor and asks for storage and cache growth. The follow-up gives little detail. |
| [G7g6](https://openreview.net/forum?id=9anJkPeyEc&noteId=YckoGevEV8) | 60 | substantive | Requires one shared operating point for quality, storage and throughput but offers little subsequent evaluation. |
| [1ufE](https://openreview.net/forum?id=9anJkPeyEc&noteId=oEh9gsG0Ve) | 70 | substantive | Isolates packing from the representation under a fixed online workload. The follow-up is brief. |

<!-- checked pages=1-19 reviews=all discussion=all -->
