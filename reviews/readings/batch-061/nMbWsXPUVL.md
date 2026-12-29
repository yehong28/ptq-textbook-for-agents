# LLM-Codebook for Extreme Compression of Large Language Models

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 6 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=nMbWsXPUVL#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=nMbWsXPUVL) · [Chair](https://openreview.net/forum?id=nMbWsXPUVL&noteId=LPqOBwp0vJ) · [Reject](https://openreview.net/forum?id=nMbWsXPUVL&noteId=otJlCPHsvQ)

## Which part of a compression recipe pays for itself?

LLM-Codebook clusters contiguous weight subvectors. A gradient and approximate curvature score from 15 BookCorpus examples seeds the codebook and weights centroid updates. Assignment still uses Euclidean distance. After a randomly chosen layer is compressed, low-rank adapters on remaining layers absorb error and are merged before those layers freeze (§3, pp. 3–5 and implementation, p. 7). The motivation is preserving language capabilities at extreme storage limits.

At a reported 87.1% reduction, LLaMA-7B retains 58.8 of 66.1 average accuracy points and WikiText2 perplexity rises from 12.6 to 20.2 (Table 1, p. 6). The abstract's near-99% retention concerns a different budget. Table 2 gives 2.35 GB at 81% reduction and 1.60 GB at 87.07%. Both exclude the embedding and output layers. In the worked example on p. 7, 15 bits per eight weights plus a 512 KiB dictionary totals 4.25 MiB per 4096-square matrix if packed exactly. The index accounts for 3.75 MiB of that total.

## The rebuttal changes the algorithm

[1Uyx](https://openreview.net/forum?id=nMbWsXPUVL&noteId=eZx7XVQCIO) identifies prior vector quantization and Hessian-aware clustering and requests larger models and stronger competitors. The [authors](https://openreview.net/forum?id=nMbWsXPUVL&noteId=kqkwYf1dtU) concede the precedent and describe a revision retaining the highest-scoring 0.66% of weights separately, with salience smoothing. Its [ablation](https://openreview.net/forum?id=nMbWsXPUVL&noteId=wGQpoSuGof) reveals a small incremental effect of the term in the method's name. Without recovery at 86.1% compression, WikiText2 perplexity is 24.42 with curvature alone, 23.57 with gradient alone and 23.48 with both. Gains from adding curvature at the other two budgets are only 0.03 and 0.02. A gradient-only control merits replication before paying for additional estimation.

[kbsm](https://openreview.net/forum?id=nMbWsXPUVL&noteId=LZM0alE6f9) asks whether extra recovery can rescue plain clustering and whether calibration data determine the result. The [new tables](https://openreview.net/forum?id=nMbWsXPUVL&noteId=1iDgG3Ze2E) show plain clustering improving only from 15.14 to 15.10 as adapter rank rises from 64 to 256, well behind weighted clustering at rank 64 with 13.55. Yet at 86.1%, recovery changes 7B perplexity from 23.48 to 19.92, crossing OmniQuant's 22.73 at 85.8%. Its value depends on the budget. The [reply](https://openreview.net/forum?id=nMbWsXPUVL&noteId=ipD1KPirQW) leaves equally tuned competitors open and invokes collapse at 95% to explain the reviewer's reversal in Table 3. The queried eight-dimensional, 4096-codeword condition corresponds to 90% in Table 2.

[5akx](https://openreview.net/forum?id=nMbWsXPUVL&noteId=kicYU6llE6) asks about future tuning, random order, memory, nearly identical heatmaps and layering lower precision onto clustering. The [reply](https://openreview.net/forum?id=nMbWsXPUVL&noteId=97nw9jw4sH) explains the color range and freezing schedule but leaves order and post-compression adaptation open. The [tests](https://openreview.net/forum?id=nMbWsXPUVL&noteId=F3FL5jnezM) add 13B and codebook quantization, with severe three-bit losses in some cases. [LrZH](https://openreview.net/forum?id=nMbWsXPUVL&noteId=kzj7clroAG) also asks for decompression latency, still absent. The [chair](https://openreview.net/forum?id=nMbWsXPUVL&noteId=LPqOBwp0vJ) credits the results but rejects the novelty framing and unequal recovery comparison. Cross gradient weighting, separate outlier storage and recovery under equal total bytes and training time to identify the contribution.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [1Uyx](https://openreview.net/forum?id=nMbWsXPUVL&noteId=eZx7XVQCIO) | 60 | substantive | Names specific precedents that the authors acknowledge and prompts larger-model comparisons. Does not isolate the effect of recovery. |
| [kbsm](https://openreview.net/forum?id=nMbWsXPUVL&noteId=LZM0alE6f9) | 70 | substantive | Connects Eq. 5 to calibration size and asks whether adapter rank substitutes for salience. The comparison against equally tuned alternatives remains open. |
| [5akx](https://openreview.net/forum?id=nMbWsXPUVL&noteId=kicYU6llE6) | 70 | substantive | Distinguishes tuning after compression from tuning during it, questions random order and proposes a compositional test. Visual similarity is inconclusive. |
| [LrZH](https://openreview.net/forum?id=nMbWsXPUVL&noteId=kzj7clroAG) | 50 | mixed | Asks about decoding latency and scale but gives little detail on the specific prior clustering methods. |

<!-- checked pages=1-11 reviews=all discussion=all -->
