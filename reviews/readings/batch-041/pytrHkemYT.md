# RBS-ATTENTION — Radius-Bounded Sparse Prefill for Long-Context Large Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=pytrHkemYT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=pytrHkemYT) · [Chair](https://openreview.net/forum?id=pytrHkemYT&noteId=nFH94KFJgC) · [Reject](https://openreview.net/forum?id=pytrHkemYT&noteId=KARXLaqdfT)

## When a correction helps only alongside a protected baseline

In long-context prefill a single highly relevant key can disappear into a block average. RBS computes the block centroid and maximum distance from it. It adds a radius bonus scaled from zero to one between the median and 90th percentile of radii per prompt, layer and KV head. Each branch applies a threshold relative to its own maximum. A larger maximum can evict a good block even as every score increases. Taking the union with an independently selected centroid mask prevents that loss at fixed base threshold (pp. 3–5). The full radius bounds the largest token logit. Attenuation breaks the bound, as the authors demonstrate with opposite unit keys on p. 20.

## Test a rescue by holding the rescued set’s alternative fixed

[gJTe](https://openreview.net/forum?id=pytrHkemYT&noteId=61elLdzPpl) notes that equally distant deviations can align with or oppose a query. The [response](https://openreview.net/forum?id=pytrHkemYT&noteId=tyryb6qsVt) concedes the selection tie. The actual token scores distinguish directions only after retention. The authors add blocks to an identical base mask, comparing two extensions of identical size. Dense attention mass rises from 75.1509% to 75.7701% with more centroid picks and to 79.8069% with rescue. This traces a useful average effect without resolving a particular tie. Improved coverage across quintiles versus the smaller base alone is expected from a union.

The same reviewer asks how small accuracy gains can yield large speedups. The H100 5.97× gain in time to first token at 128K compares method-specific configurations to dense (p. 6). In the new two-A100 test the centroid method needs 14.047% retention for 78.51% RULER accuracy versus 4.950% for RBS at 78.16%. The corresponding times are 7.585 and 3.273 seconds.

[jH9w](https://openreview.net/forum?id=pytrHkemYT&noteId=vHQCaCvyHi) asks about nearby quantiles, Quest and SpargeAttention, and speed on dense models. The [reply](https://openreview.net/forum?id=pytrHkemYT&noteId=AXK3it8unJ) reports 81.01% mass retained at default versus 80.98% for the higher quantiles at comparable density. The new LongBench speed comparison still uses an MoE model. Dense-model accuracy cannot establish dense-model latency.

## Which component matters?

[VxUF](https://openreview.net/forum?id=pytrHkemYT&noteId=nwierBd0vX) requests the missing two cells in the ablation and a larger sample than the 130 prompts on p. 15. The [full-set reply](https://openreview.net/forum?id=pytrHkemYT&noteId=0UzZNs8HsR) reports that replacing full-radius with adaptive scoring changes accuracy from 71.33 to 70.49 alone but from 73.44 to 78.16 with the base mask. This suggests an interaction. VxUF also catches the 0.228-point XAttn density mismatch and unreconciled LongBench subgroup totals on p. 7. Only the former gets a correction.

After [VxUF maintains the score](https://openreview.net/forum?id=pytrHkemYT&noteId=Tgre2CkopH), the [paired intervals](https://openreview.net/forum?id=pytrHkemYT&noteId=kWl4aAyZ8D) warrant another check. Three point estimates exceed their reported upper endpoints, including +3.67 versus centroid with interval [−1.74, 3.06]. Ask for the aggregation and resampling procedure before using these as quantitative uncertainty estimates. The [chair](https://openreview.net/forum?id=pytrHkemYT&noteId=nFH94KFJgC) notes intervals spanning zero against centroid and full-radius plus base, and rejects. Table 14 (p. 18) shows RBS losing to centroid at both 64 and 256 tokens per block. Keep the 128-token result conditional. Page 10 discloses AI help with interpretation, translation and writing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gJTe](https://openreview.net/forum?id=pytrHkemYT&noteId=61elLdzPpl) | 70 | substantive | Identifies opposite directions with identical radius and requests cost at comparable quality. Directional ambiguity matters at selection, since retained tiles still use token logits. |
| [VxUF](https://openreview.net/forum?id=pytrHkemYT&noteId=nwierBd0vX) | 80 | substantive | Independently checks subgroup arithmetic, catches the density-caption error and specifies a factorial control. The follow-up predates the final intervals. |
| [jH9w](https://openreview.net/forum?id=pytrHkemYT&noteId=vHQCaCvyHi) | 60 | substantive | Distinguishes hardware transfer from quality transfer and probes the percentile rule. Nearby settings support a local choice without establishing optimality. |

<!-- checked pages=1-20 reviews=all discussion=all -->
