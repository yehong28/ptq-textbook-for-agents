# SLiM — One-shot Quantized Sparse Plus Low-rank Approximation of LLMs

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Usa4pF1e5I#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=Usa4pF1e5I) · [Chair](https://openreview.net/forum?id=Usa4pF1e5I&noteId=D9WyrJcXXI) · [Reject](https://openreview.net/forum?id=Usa4pF1e5I&noteId=s5GInxVrsF)

## What does the extra rank recover?

SLiM selects one symmetric quantization scale per weight matrix by numerical search on a histogram. It prunes with Wanda, fits low-rank factors to an activation-weighted residual and optionally fine-tunes and quantizes those factors (§3, pp. 4–6). Table 1 compares four-bit weights and grouped eight-bit inputs. On LLaMA-2-7B with two weights retained per four, the reported 5.4-point gain compares 50.8 to 45.4 for SparseGPT with grouped OPTQ. Wanda with ordinary SVD and the same SLiM quantizer scores 48.3. Changing the baseline changes how much can be attributed to saliency.

[6F8M](https://openreview.net/forum?id=Usa4pF1e5I&noteId=qHg1W7bgX1) questions Eq. 8, the choice of importance metric, prior art, missing JSQ, cost and the explanation of LQ-LoRA. The [authors](https://openreview.net/forum?id=Usa4pF1e5I&noteId=EXfptShbFq) narrow their importance claim to adapter initialization, [add JSQ](https://openreview.net/forum?id=Usa4pF1e5I&noteId=U3Aw8pAfzB), [count adapter costs](https://openreview.net/forum?id=Usa4pF1e5I&noteId=sPkswZJFL8) and [acknowledge that adding pruning can increase error](https://openreview.net/forum?id=Usa4pF1e5I&noteId=v4D7eH5tl4). The [reviewer remains skeptical](https://openreview.net/forum?id=Usa4pF1e5I&noteId=eZ19Ylue29). Additivity of multiplication by a fixed diagonal matrix justifies weighting a residual. It does not make maximizing the magnitude of the reconstructed matrix equivalent to minimizing distance from a target in Eq. 8. The former can be unbounded.

[i42N](https://openreview.net/forum?id=Usa4pF1e5I&noteId=kp4dq7YC3O) asks how the scale is chosen and how errors combine. The [search details](https://openreview.net/forum?id=Usa4pF1e5I&noteId=4SksdcJpKJ) and [extra baselines](https://openreview.net/forum?id=Usa4pF1e5I&noteId=krZa3XRykO) leave [concerns about unstable runs](https://openreview.net/forum?id=Usa4pF1e5I&noteId=N3G9S6jxJk). The [error reply](https://openreview.net/forum?id=Usa4pF1e5I&noteId=9J1RlQHm28) still has a sign inconsistency. With the definitions on p. 4, the compressed matrix is W − E_Q + E_S. The adapter target is E_Q − E_S. This identity requires no independence assumption. The residual norm does depend on alignment. Algorithm 2 uses compressed minus original, so verify that the sign is reversed before adding the correction.

## Keeping the mask means running the other branch

[7uwS](https://openreview.net/forum?id=Usa4pF1e5I&noteId=QyIhjnLAxc) suspects merging adapters will fill pruned positions. The [comparison](https://openreview.net/forum?id=Usa4pF1e5I&noteId=QZfuxDMnzm) and [clarification](https://openreview.net/forum?id=Usa4pF1e5I&noteId=4UVAZPnCSp) explain the Wanda-SVD control, zero mapping, task average and separate execution. The [reviewer pivots to actual speed](https://openreview.net/forum?id=Usa4pF1e5I&noteId=E3cWGOyon0). The [follow-up](https://openreview.net/forum?id=Usa4pF1e5I&noteId=fZlJRvHkYs) and [general speed test](https://openreview.net/forum?id=Usa4pF1e5I&noteId=fCqA96jVsS) provide eight-bit layer timings. Table 10 separately times sparse layers without quantization. Neither bounds latency of the combined four-bit path. Table 7 estimates LLaMA-2-7B memory fractions of 0.15 without adapters, 0.31 with them and 0.19 with quantized factors.

The [revision summary](https://openreview.net/forum?id=Usa4pF1e5I&noteId=Y3AqdfFd91) emphasizes added comparisons. The [chair](https://openreview.net/forum?id=Usa4pF1e5I&noteId=D9WyrJcXXI) retains practical and technical concerns. At equal packed bytes vary rank, adapter precision and base weight precision. Time both branches and their sum at the intended batch size. This would identify when spending memory on recovery beats keeping more of the original model.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [6F8M](https://openreview.net/forum?id=Usa4pF1e5I&noteId=qHg1W7bgX1) | 70 | substantive | Traces the saliency objective, relevant precedents and rank cost. Does not isolate the optimization equivalence error. |
| [i42N](https://openreview.net/forum?id=Usa4pF1e5I&noteId=kp4dq7YC3O) | 70 | substantive | Revisits missing hardware evidence and failed baseline runs. Its own additive-error example overlooks the sequential nature of pruning. |
| [7uwS](https://openreview.net/forum?id=Usa4pF1e5I&noteId=QyIhjnLAxc) | 70 | substantive | Switches from mask destruction to extra execution cost when merging is ruled out. The initial merger assumption was mistaken. |

<!-- checked pages=1-19 reviews=all discussion=all -->
