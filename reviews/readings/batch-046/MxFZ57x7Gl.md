# Scaling Overhead Matters — Saliency-Aware Graph-Based Efficient Post-Training Quantization for LLMs

Coverage | Paper: pp. 1–19, all extracted text including references, through Appendix D. Some figure labels and table cells are damaged in extraction | Reviews: 4/4 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · MxFZ57x7Gl](https://openreview.net/pdf?id=MxFZ57x7Gl) · [Reject](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=88pSaIzjuR)

## What is being compressed

The authors want many magnitude levels without a scale vector in every positional block. They isolate tails by magnitude. The graph influences an integer, the number of inlier groups. Spectral clustering on a sample and a silhouette score pick that number, then distributional quantiles partition the actual weights [§3.2, p. 4](https://openreview.net/pdf?id=MxFZ57x7Gl#page=4), [Algorithm 1, p. 13](https://openreview.net/pdf?id=MxFZ57x7Gl#page=13). Inliers receive signs and a scalar per group. Outliers receive multibit values and channel scales [§3.3, p. 5](https://openreview.net/pdf?id=MxFZ57x7Gl#page=5), [Algorithm 2, p. 14](https://openreview.net/pdf?id=MxFZ57x7Gl#page=14). Brent search selects the outlier fraction. Convex reconstruction loss in the reconstructed values gives no guarantee that the changing discrete memberships in [Eq. 11, p. 6](https://openreview.net/pdf?id=MxFZ57x7Gl#page=6) yield a unimodal search.

The striking result is LLaMA-2 7B WikiText-2 perplexity 5.87 versus BiLLM 32.48 [Table 2, p. 7](https://openreview.net/pdf?id=MxFZ57x7Gl#page=7). Yet the decoder also needs the group of every sign. With the stated four-bit fixed-width routing entries, the 1.03 weight bits and 0.004 scale bits imply approximately **5.034 bits per weight across tiers** before packing overhead. The [6.46% figure in Table 5](https://openreview.net/pdf?id=MxFZ57x7Gl#page=18) matches the resident payload divided by 16. Host storage and peak staging are separate quantities. The same table gives 4.67 for LLaMA-2 70B where Table 2 and the response give 7.51. Resolve that discrepancy before pooling.

## What the split reviews identified

- [9W2K, 2](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=kXCqZ34j0D) sees irregular locations, wants a uniform timing baseline and questions weight error and GPTQ fairness. [The runtime answer](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=aCo9PX6HYa) explains deterministic assignment, packed indices and dense GEMM. Determinism still permits arbitrarily interleaved groups. [The saliency reply](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=tp4Ukn3AHC) points to a task comparison of two rankings and gives reasonable reasons to include GPTQ. Different grids can compete given the same storage and device constraints. Those controls remain open.
- [s8v3, 6](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=6ud5dGQc6m) values graph selection and deployment, asks how neighbor count and sample size move the selected count, and raises replication, Figure 1, SliM-LLM and newer architectures. The claimed restriction to OPT and LLaMA overlooks Figure 2. [The reply](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=kDW88v1HuK) reports 0.03% sampling, stability from 10 neighbors on OPT and five elsewhere, variation by one group and a SliM comparison with losses on LLaMA-2 13B and 70B. Qwen and Gemma remain prospective.
- [odiy, 6](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=YstkKrVFJA) asks why magnitude wins here, whether binary precision matters, why sparse neighbors, and what operators and ablations isolate the stages. [The response](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=d719SV4871) attributes the ranking reversal to scale granularity, reports unstable k-means and cites [Figure 5, p. 9](https://openreview.net/pdf?id=MxFZ57x7Gl#page=9) and [Appendix C](https://openreview.net/pdf?id=MxFZ57x7Gl#page=17). Cross ranking rule with scale granularity and precision under the same total budget to separate these explanations.
- [i5HS, 4](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=LK1v1QvZtp) doubts conceptual novelty and asks about graph expense, threshold search, simpler clustering, sensitivity, mobile deployment and higher-bit alternatives. [The design account](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=3kostANOJg) clarifies per-matrix search. [Parallelization and k-means observations](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=yHDuvLHnB8) supplement total times in Table 4 without component measurements. [The deployment response](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=KgKnp0jqSm) retreats to GPU use and adds three-bit comparisons. AWQ wins on OPT 6.7B through 66B in that table. The claim of saturation above three lookup bits also needs reconciling with [Appendix D](https://openreview.net/pdf?id=MxFZ57x7Gl#page=18).

The [chair](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=uJDWxz1U4N) credits engineering while retaining concerns about novelty, sensitivity, timing detail and alternatives. The requests for follow-up elicited no archived reviewer reassessment.

## Test the representation as a whole

[Table 3, p. 8](https://openreview.net/pdf?id=MxFZ57x7Gl#page=8) times a **three-bit lookup** on an L40 at 646.3 ms/token against 972.1 for offloaded FP16. The main accuracy setting uses four. For 70 billion routed entries, even three bits imply 26.25 GB of metadata per full pass if streamed afresh. Record actual retained entries, bytes transferred, overlap, band workspace and quality in the very run being timed. Compare a resident four-bit baseline and directly search the few feasible group counts. Both scientific questions then become testable independently. Does the graph earn its search time, and does the memory placement earn its latency?

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 9W2K](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=kXCqZ34j0D) | 60 | substantive | Distinguishes irregular positions and irregular scale sharing. Different bit assignments alone do not invalidate GPTQ. |
| [Reviewer s8v3](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=6ud5dGQc6m) | 60 | mixed | Names a precise sensitivity target in the silhouette selection. The model coverage objection conflicts with the review’s own summary. |
| [Reviewer odiy](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=YstkKrVFJA) | 60 | substantive | Proposes binary precision as a moderator of the saliency result. Misses some existing ablations. |
| [Reviewer i5HS](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=LK1v1QvZtp) | 60 | substantive | Connects mobile claims to the missing hardware and suggests a simple clustering control. Total conversion time was already available. |

Additional thread records · [Area Chair Ma4g 12](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=VweC63qrQk) · [Authors 13](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=T3GQ31gGyS) · [Authors 14](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=8yHt2Vvbro) · [Authors 15](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=xvDk7qAVIb) · [Authors 16](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=cYpqFFbLDu)

<!-- checked pages=1-19 reviews=all discussion=all -->
