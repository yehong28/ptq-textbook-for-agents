# RateQuant: Attention-Aware Rate–Distortion Allocation for KV Cache Quantization
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 6 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=iMKJmbumOJ) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=iMKJmbumOJ&noteId=JC7GaQH73N)

## The useful unit is a move

RateQuant asks what happens when a particular key or value head gains or loses one bit **against the current allocation**. [Equations 2–8](https://openreview.net/pdf?id=iMKJmbumOJ#page=3) measure projected attention error on a common quantized prefix, normalized by residual scale. For current residual r and candidate change δ the score is twice their inner product plus squared change. A unit move of a unit residual improves distortion only beyond 120 degrees. Equally large moves can have opposite value.

[Algorithm 1](https://openreview.net/pdf?id=iMKJmbumOJ#page=5) allows at most 32 balanced transfers per round for up to four rounds. Search follows each proposal, even one that loses on selection loss. Eight WikiText windows initialize the pools, sixteen measure curves and a disjoint 64 choose the best complete table. [Appendix A](https://openreview.net/pdf?id=iMKJmbumOJ#page=13) proves dynamic programming exact for the additive local objective. Its connection to coupled distortion needs a uniform remainder bound. The separate loss bound assumes bounded suffix sensitivity. [Table 3](https://openreview.net/pdf?id=iMKJmbumOJ#page=8) shows gaps below 0.49% to the best of sixteen measured alternatives. Nine come from the same additive objective and all use the curve windows. This tests a proposal among close neighbors.

[Tables 1–2](https://openreview.net/pdf?id=iMKJmbumOJ#page=6) favor the method in eighteen perplexity cells and thirty three-model LongBench means. At two bits the Qwen3-4B QuaRot comparison against KVTuner is 32.39 versus 585.05 perplexity. [Table 8](https://openreview.net/pdf?id=iMKJmbumOJ#page=19) gives KVTuner 1.9444 actual data bits there. At three bits with Qwen3-8B TQ the fully spent baseline reaches 9.72 versus 9.70. Compare the size of each win before generalizing.

## What the reviews changed

[M68u](https://openreview.net/forum?id=iMKJmbumOJ&noteId=z96oqBHIst) asks whether residual alignment, refreshing the curves or merely protecting the first layer earns the result. The latter receives every positive increment for Qwen3-4B QuaRot at 2.5 bits. The reviewer also requests stronger baselines, larger-model reasoning, executable code, FP16 and packed hardware measurements. After the [revision notice](https://openreview.net/forum?id=iMKJmbumOJ&noteId=rk6LYQq8xM), [M68u raises 2 to 3](https://openreview.net/forum?id=iMKJmbumOJ&noteId=CSY0FHm3n2), [acknowledged by the authors](https://openreview.net/forum?id=iMKJmbumOJ&noteId=EOxF0ABSD3).

[bg21](https://openreview.net/forum?id=iMKJmbumOJ&noteId=3nm0R5Qih1) independently requests fixed curves, greedy balanced transfers, layer versus head granularity, early protection and actual storage against related methods. The [reply](https://openreview.net/forum?id=iMKJmbumOJ&noteId=yxGkzQ8ev1) points to RDKV and matched KVTuner tests. The [discussion summary](https://openreview.net/forum?id=iMKJmbumOJ&noteId=M1LUKksUPe) reports losses of 1.76–4.99 points without refreshing and 1.13–3.13 with greedy transfers on averaged LongBench results. It reports an upgrade by bg21 without a separate archived follow-up. AATC remains outside those comparisons.

[tupm](https://openreview.net/forum?id=iMKJmbumOJ&noteId=mJIrnzU5IC) favors acceptance while asking about budget extremes, workload dependence and wall time. The [answer](https://openreview.net/forum?id=iMKJmbumOJ&noteId=2AWPNQeW5D) and [experiment list](https://openreview.net/forum?id=iMKJmbumOJ&noteId=PFh96SxTbG) describe 32B transfer and vLLM. Transfer of a frozen table leaves workload-specific optimality open. The [chair](https://openreview.net/forum?id=iMKJmbumOJ&noteId=tp5hKJp5yY) repeats the original eager-only limitation despite the reported packed result. The stronger concern survives. A reported 2–3× throughput versus FP16 cannot isolate this allocator against simpler ones in the same stack. Appendix F and Tables 9–21 refer to a separate revision. Page 10 discloses author AI assistance with writing and polishing.

## One control to audit even after acceptance

The summary reports a 2.16–7.27 point penalty for removing the cross term in one round. Simply deleting it in Eq. 8 makes every cost nonnegative. Equation 11 permits **zero transfers**, which then achieves the minimum. Check the actual ablation rule. Repeat at fixed positive transfer count, comparing against signs from isolated component distortion changes. Otherwise a comparison against an inert allocator may masquerade as evidence for direction.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [M68u](https://openreview.net/forum?id=iMKJmbumOJ&noteId=z96oqBHIst) | 70 | substantive | Connects first-layer concentration to a matched protection control and acknowledges the additions. The follow-up does not specify which issues remain. |
| [bg21](https://openreview.net/forum?id=iMKJmbumOJ&noteId=3nm0R5Qih1) | 70 | substantive | Separates solver, remeasurement, granularity and actual budget with targeted replacements. No archived follow-up evaluates the numerical responses. |
| [tupm](https://openreview.net/forum?id=iMKJmbumOJ&noteId=mJIrnzU5IC) | 50 | mixed | Raises meaningful workload and hardware questions while overlooking the layer patterns in §4.4 and acknowledging limited prior knowledge. |

<!-- checked pages=1-19 reviews=all discussion=all -->
