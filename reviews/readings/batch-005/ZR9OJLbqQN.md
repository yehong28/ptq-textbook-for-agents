# QSLR — A Quantized + Sparse + Low-Rank Decomposition of LLM Weights

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZR9OJLbqQN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ZR9OJLbqQN) · [Chair](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=CcNswuv1zt) · [Reject](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=zqrTVXSSow)

## A better solver, a better format, or a faster implementation?

QSLR uses three ways of storing a layer. A low-bit matrix covers the whole layer, a few full-precision entries can absorb isolated errors, and low-rank factors can capture shared structure. Increasing rank by one costs roughly as much as storing (m + n)/2 sparse entries in an m by n layer under Eq. 7’s accounting, which excludes embeddings and output heads (p. 5).

The algorithm initializes a low-rank fit, fixes a scalar quantization grid, then revisits all three components. A smooth auxiliary matrix handles the activation second moment. The constrained step rounds each entry and cancels the largest residuals with sparse entries. That projection is exact for fixed independent scalar grids. A weighted singular-value decomposition proposes a low-rank update, accepted only if its change is bounded relative to the smooth update. Theorem 3.2 gives convergence to a feasible decomposition under the stated conditions, with optimality and vector codebooks outside the result (pp. 4–6, 13–15).

## The questions require different controls

[5Bje](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=FmQhn5iRIP) asked how to assign credit. In Table 8 (p. 18), at 2.81 bits per weight on Qwen3-4B, changing the solver while retaining quantized plus sparse storage takes perplexity from 12.65 to 11.43. Dividing that budget between sparse and low-rank corrections takes it to 10.47. The [authors’ 56% and 44% split](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=P9QlCaBz1s) applies to this path. Starting with the low-rank endpoint at 10.88 leaves only 0.41 for mixing. With rotated E8 codebooks the best two-bit endpoint wins outright on both tested models, a different endpoint on each (Table 13, p. 22).

The same reviewer questioned KL gains when perplexity worsens, missing task baselines and speed claims. Table 7 (p. 18) illustrates the concern on Qwen3.8-27B at rank 16 and two bits. The [authors distinguish full-distribution and target-token scores](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=SsqENkPAsq) and add [low-rank recovery and alternating baselines](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=V2TiI9GvGp). In the symmetric two-bit setting QSLR leads the joint alternating baseline by 0.77 points on eight tasks and 1.19 on MMLU. The [solver rationale](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=kJyFA0iG18) emphasizes full curvature. The comparison also changes the curvature approximation and iteration budget.

[LtZx](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=icaCkzgS97) [kept weak acceptance](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=wYb4stVZhW) after [additional comparisons](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=ssEvsDrkBq) and [initialization and speed clarification](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=0UYf7ZHOLW). The latter confirms identical starting factors and grids for the **low-rank-first** baseline, which scored 21.25 against 15.41 on Llama-1B (Table 1, p. 7). The [chair](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=CcNswuv1zt) pairs that control with 18.98, the stronger **low-rank-last** baseline. Matching initialization for that ordering is unestablished.

## Where the advantage ends

[CcRR](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=Z0CQy6bjzL) requested the missing sparse-plus-low-rank endpoint and a kernel breakdown. The [reply](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=4IN5Gkw4En) reports much worse perplexity without a quantized backbone at similar storage, and explains how reading fewer bytes can outweigh correction costs. The original 1.74× speedup uses four blocks (p. 9). The [full-model test](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=bmSIM0p10P) times a single decode step on Llama-7B, A6000, at about 4.4 bits per transformer weight. At context 128 the mixed format gives 2.08× at batch one, 0.98× at 16 and 0.63× at 32. Simpler quantized formats are close. Rejection left a credible optimization result. Demonstrating a deployment advantage still requires measuring quality and latency together at the same operating point.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [CcRR](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=Z0CQy6bjzL) | 60 | substantive | Requests the omitted sparse-plus-low-rank endpoint and asks where kernel time goes. No independent timing. |
| [LtZx](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=icaCkzgS97) | 60 | substantive | Revisits initialization, speed and remaining limits after the added comparisons. Little detail about independent checks. |
| [5Bje](https://openreview.net/forum?id=ZR9OJLbqQN&noteId=FmQhn5iRIP) | 70 | substantive | Locates a matched-storage solver change in Table 8 that separates algorithmic credit from representation. |

<!-- checked pages=1-25 reviews=all discussion=all -->
