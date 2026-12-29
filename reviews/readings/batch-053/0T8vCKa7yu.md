# LLM Compression with Convex Optimization—Part 1 — Weight Quantization

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 8 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0T8vCKa7yu#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=0T8vCKa7yu) · [Chair](https://openreview.net/forum?id=0T8vCKa7yu&noteId=bOugxUcepR) · [Reject](https://openreview.net/forum?id=0T8vCKa7yu&noteId=PYlS1HGT9s)

## Which part of quantization becomes convex?

CVXQ asks how to spend the next bit when prediction error matters more than weight error. Equation 3 (p. 3) is the original constrained problem. Equation 5 (p. 4) and Appendix B (pp. 16–17) linearize the model and approximate distortion under centered, uncorrelated errors. Holding sensitivity, distribution and scale fixed makes each group’s distortion proportional to two raised to minus twice its continuous bit depth. Minimizing the sum equalizes marginal gains per bit for interior groups. Algorithm 1 updates gradient estimates on a changing network. Sections 3.2–3.3 add grouping and companding. Page 6 compensates for biases that the ideal error model discounts.

[7R2x](https://openreview.net/forum?id=0T8vCKa7yu&noteId=8gQQXQEEJk) objects to the nonconvex network and familiar group quantization. The [authors](https://openreview.net/forum?id=0T8vCKa7yu&noteId=pw3HGz4bXy) can defend the convex approximation without claiming global optimality after clipping, rounding or changing coefficients. Asked [what this buys](https://openreview.net/forum?id=0T8vCKa7yu&noteId=c9dkRGcN48), the [authors](https://openreview.net/forum?id=0T8vCKa7yu&noteId=66ugfrgcAJ) emphasize fast execution **after** assignment and prospective activation use. Page 9 and the [timing reply](https://openreview.net/forum?id=0T8vCKa7yu&noteId=XvFYbNkRh9) give 47 minutes for Llama 2 7B and 12 hours for 70B to quantize.

## The cost of one more degree of freedom

[z2t1](https://openreview.net/forum?id=0T8vCKa7yu&noteId=oIxbJhBXdc) separates the step-size rule from allocation. The [new ablation](https://openreview.net/forum?id=0T8vCKa7yu&noteId=XvD7sAPfD2), Table 2d, takes three-bit OPT-1.3B C4 perplexity from about 4,200 with RTN to 21.64 with MSE fitting, 18.48 with mixed precision and 16.86 with companding. The last step at four bits moves 16.29 to 16.22. This establishes incremental gains in one order. The [remaining objection](https://openreview.net/forum?id=0T8vCKa7yu&noteId=CNTRH7FqaW) needs a competing allocator using an equally strong quantizer. The [Slim-LLM discussion](https://openreview.net/forum?id=0T8vCKa7yu&noteId=R2IQK9YGUO) gives no such match.

[Pd64](https://openreview.net/forum?id=0T8vCKa7yu&noteId=swWdo4NeNI) assumes arbitrary per-weight widths. The [grouping reply](https://openreview.net/forum?id=0T8vCKa7yu&noteId=WD0PgzTyzg) resolves that premise, though smaller groups actually improve three-bit OPT-1.3B perplexity from 16.86 at 512 to 16.62 at 64. Metadata rises from 1.73% to 13.73% (Tables 2c and 4b). After a [dequantization challenge](https://openreview.net/forum?id=0T8vCKa7yu&noteId=rqCK5aA5aZ), the [kernel response](https://openreview.net/forum?id=0T8vCKa7yu&noteId=RuxpBnZGRC) and Appendix A support a real implementation. Page 10 reports 3.8× over FP16 cuBLAS for one 12288 × 49152 matrix-vector product on A6000. The [batch-size question](https://openreview.net/forum?id=0T8vCKa7yu&noteId=f4WBwEdbP4) survives the [scope defense](https://openreview.net/forum?id=0T8vCKa7yu&noteId=AYVesni1Bi).

[EzZu](https://openreview.net/forum?id=0T8vCKa7yu&noteId=GvdyTRQUX4) asks for realized rates and better comparisons. The [reply](https://openreview.net/forum?id=0T8vCKa7yu&noteId=XvFYbNkRh9) claims agreement within a millionth of a bit. Separate this from packed size after rounding and metadata. The [quality challenge](https://openreview.net/forum?id=0T8vCKa7yu&noteId=AQMGoC19Ry), [expanded metrics](https://openreview.net/forum?id=0T8vCKa7yu&noteId=2BX5NNYhpc), [request for matched tasks](https://openreview.net/forum?id=0T8vCKa7yu&noteId=BlyQmunaZF) and [clarification](https://openreview.net/forum?id=0T8vCKa7yu&noteId=ykAVRtZgl8) narrow QuIP coverage to only ARC Easy and PIQA on 70B in Table 5c. A [citation](https://openreview.net/forum?id=0T8vCKa7yu&noteId=ot3jOpWku0) is [incorporated](https://openreview.net/forum?id=0T8vCKa7yu&noteId=uZP2tQnaoU). The [score stands](https://openreview.net/forum?id=0T8vCKa7yu&noteId=049fQPMfCJ) despite [code availability issues](https://openreview.net/forum?id=0T8vCKa7yu&noteId=C9ckKk9k5i).

Check Table 5b before reuse. The five 70B FP16 QA scores average 72.36, apparently transposed with GSM8K’s 53.90 in the extraction. CVXQ’s 49.81 also differs from 48.60 on p. 20. The [authors’ summary](https://openreview.net/forum?id=0T8vCKa7yu&noteId=gHZFGdg1Gs) and [chair](https://openreview.net/forum?id=0T8vCKa7yu&noteId=bOugxUcepR) differ on sufficiency. The strongest next comparison would hold total bytes, quantizer and inference workload fixed while varying allocation alone.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [EzZu](https://openreview.net/forum?id=0T8vCKa7yu&noteId=GvdyTRQUX4) | 70 | substantive | Follows actual baseline coverage through revisions and supplies a requested citation. The initial inference of exponential runtime from a perplexity plot lacks support. |
| [Pd64](https://openreview.net/forum?id=0T8vCKa7yu&noteId=swWdo4NeNI) | 70 | mixed | Presses the distinction between stored bits and dequantization throughput through two follow-ups. Initially mistakes group widths for arbitrary per-weight widths. |
| [z2t1](https://openreview.net/forum?id=0T8vCKa7yu&noteId=oIxbJhBXdc) | 60 | substantive | Requests a component ablation and retains the independent mixed-baseline objection. Gives no matched allocator experiment. |
| [7R2x](https://openreview.net/forum?id=0T8vCKa7yu&noteId=8gQQXQEEJk) | 60 | mixed | Probes the incremental value of convexity after clarification. The objection about the original network misses the relaxed objective. |

<!-- checked pages=1-21 reviews=all discussion=all -->
