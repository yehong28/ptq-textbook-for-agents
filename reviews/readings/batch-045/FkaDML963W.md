# KVLinC — KV Cache Quantization with Hadamard Rotation and Linear Correction

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=FkaDML963W#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=FkaDML963W) · [Chair](https://openreview.net/forum?id=FkaDML963W&noteId=YZC3ilaqX5) · [Reject](https://openreview.net/forum?id=FkaDML963W&noteId=CA5lNbnic1)

## Which errors merit a learned correction?

KVLinC keeps keys in their original coordinates and quantizes each channel across tokens. For values it rotates channels before per-token quantization. The novel candidate is a recurrent accumulation of key errors, projected by learned features. A query reads this fixed-size state to correct both numerator and denominator of softmax attention (Eqs. 4–6, pp. 4–5). Calling it a bias understates the dependence on the sequence and query. Table 5 (p. 9) separates the contributions on Llama-3.1-8B. GSM8K rises from 34.1 for KIVI to 36.9 with value rotation alone, 38.4 with correction alone and 40.9 together. Appendix A.5 discloses author ChatGPT polishing.

## The rebuttal supplies the strongest counterexample

[636Y](https://openreview.net/forum?id=FkaDML963W&noteId=tMHjJ2JBcS) recognizes earlier axis studies and AquaKV, points to a half-bit spread among nominal two-bit methods, and asks about harder compression. The [new table](https://openreview.net/forum?id=FkaDML963W&noteId=sTngMgKgU1) contradicts its surrounding text. KVQuant beats KVLinC on Qwen2.5-1.5B perplexity (11.4 versus 13). AquaKV wins three of six rows including Llama-3.2-3B (8.1 versus 9.4), but fails badly on three. Stability across models is the promising hypothesis, subject to checking those failed runs. QJL remains absent. At nominal one bit, even the winning Llama-3.1-8B perplexity is 60.8 against FP16’s 6.2 (Tables 1, 3).

[8jyt](https://openreview.net/forum?id=FkaDML963W&noteId=mn6peKYfsL) connects layer error to retrieval and asks about rank, SpinQuant, scale and rotation order. [The authors](https://openreview.net/forum?id=FkaDML963W&noteId=SEWqzVA0MU) argue KV-only equivalence to QuaRot, point to Fig. 6, and add output error and RULER. Correction alone lifts Qwen2.5-3B at 8K from 41.1 to 48.2 but Qwen3-4B from 79.9 to only 80.5. [nuEP](https://openreview.net/forum?id=FkaDML963W&noteId=jjiBxJsI8h) requests the component comparison and compatibility with pruning. [The response](https://openreview.net/forum?id=FkaDML963W&noteId=emZh4Le4Vl) locates the ablation and reports persistent small gains over KIVI with H₂O (Tables 4–5 after [revision](https://openreview.net/forum?id=FkaDML963W&noteId=fpTAAbmsnw)).

[WeNX](https://openreview.net/forum?id=FkaDML963W&noteId=MaRv1q6Amh) questions training cost, novelty and kernel integration. [Calibration across three corpora](https://openreview.net/forum?id=FkaDML963W&noteId=T9BJGBSAcs) shows modest changes. Training remains necessary, while LeanAttention and vLLM integration are prospective. The [chair](https://openreview.net/forum?id=FkaDML963W&noteId=YZC3ilaqX5) rejects on novelty, deployment assumptions and evaluation breadth.

## Reconcile the implementation and the accounting

With two FP16 metadata values per group of 128 and a 128-token FP16 tail, the KIVI average is 2.25 + 13.75 × 128 / length. Table 1’s 2.46 fits 8K, while at the stated 2K perplexity length it is about 3.11 before any correction state. Report bytes at each tested length, including the adapter state, and benchmark against an equally optimized compressed baseline. The 2.55× gain compares with FP16 on Llama-2-7B, falling to 1.2× at the cited grouped-query setting (pp. 9–10).

Algorithm 1 shifts exponentials by a common maximum. To preserve Eq. 5, both additive corrections need that same exponential rescaling. Line 14 appears to add them directly. Verify numerical equivalence before attributing deployed gains to the trained formula.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8jyt](https://openreview.net/forum?id=FkaDML963W&noteId=mn6peKYfsL) | 60 | mixed | Successfully pushes a proxy error into a retrieval test. Misses the existing rank plot and assumes learned KV rotations in the requested baseline. |
| [WeNX](https://openreview.net/forum?id=FkaDML963W&noteId=MaRv1q6Amh) | 60 | substantive | Connects data dependence to deployment and asks a concrete kernel compatibility question. Cross-architecture transfer remains unresolved. |
| [nuEP](https://openreview.net/forum?id=FkaDML963W&noteId=jjiBxJsI8h) | 50 | mixed | Raises a useful pruning interaction but overlooks an existing component comparison and leaves the prior-art claim unspecified. |
| [636Y](https://openreview.net/forum?id=FkaDML963W&noteId=tMHjJ2JBcS) | 70 | substantive | Checks effective precision, names close alternatives and elicits comparisons that materially qualify the result. Prediction across layers differs from recurrent correction within one head. |

<!-- checked pages=1-15 reviews=all discussion=all -->
