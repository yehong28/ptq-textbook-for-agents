# ONE VOCABULARY PASS, MANY REQUESTS — A STREAM-ONCE OUTPUT-HEAD KERNEL FOR CONCURRENT LLM DECODING

Coverage | Paper: pp. 1–13, all extracted text including references and appendix. Some formulas and table columns are fragmented in extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · zvUKaj1qLw](https://openreview.net/pdf?id=zvUKaj1qLw) · [Reject](https://openreview.net/forum?id=zvUKaj1qLw&noteId=uPvRMDfzhC)

## What must the 8-bit copy preserve?

The authors want one pass over a large vocabulary for several simultaneous CPU requests, preserving the greedy decision of a specified FP32 dot product, including tie order. This is a speed experiment. The FP32 head stays in memory alongside the 8-bit copy, metadata and index. [Section 3, pp. 3–5](https://openreview.net/pdf?id=zvUKaj1qLw#page=3) uses eight HNSW proposals and common tokens to set an exact incumbent for each request. An affine code dot product, reconstruction radius times input norm and arithmetic allowances bound each score from above. Even a possible tie survives if the row ID wins the tie. The kernel scores the union of survivors in FP32 and masks irrelevant pairs. Weak initial retrieval should cost time alone, whereas an underestimated upper bound could cost correctness.

[Sections 4.1–4.3, pp. 5–7](https://openreview.net/pdf?id=zvUKaj1qLw#page=5) test 288 decisions from 24 WikiText-2 prompts on a Qwen2.5-0.5B checkpoint given 120 additional training steps, eight EPYC cores and batches of 8, 12 and 24. Two rows survive per request at the median, 101 across a batch. Every checked decision agrees, even though approximate HNSW alone misses two. The most informative check compares individual bounds with exact scores. Despite the wording on [p. 4](https://openreview.net/pdf?id=zvUKaj1qLw#page=4), [§4.3](https://openreview.net/pdf?id=zvUKaj1qLw#page=7) explicitly describes one replayed 24-request batch from the main trace, minimum slack 0.407, and all 36 held-out states, minimum 0.419. Two groupings reuse those states. [Section 6](https://openreview.net/pdf?id=zvUKaj1qLw#page=9) specifies output checks for one of the 28 timed repetitions.

## Three different objections to a promising result

- [jKo1](https://openreview.net/forum?id=zvUKaj1qLw&noteId=4av1SJX8c3) liked the threshold, filter and rescore sequence. They wanted candidate count and search effort varied against survivor count, the relative contributions of code width and rounding to slack, a remedy for the stored radius and realistic workloads on other checkpoints. GPU and stochastic top-k or nucleus sampling would extend the target. The immediate test for this CPU claim is a sweep of warm starts and bit widths at fixed reference decisions.
- [XEoh](https://openreview.net/forum?id=zvUKaj1qLw&noteId=l6QpuHpNa1) especially valued the arithmetic tests and candid slowdowns. Upward rounding in Eq. 5 cannot repair an ordinary FP64 reconstruction and subtraction already used to store the radius. Recompute that offline using interval bounds, then repeat pruning and timing. They also asked for a tuned oracle, the separate contributions of filtering and cross-request sharing, and cached serving. [Appendix A, pp. 12–13](https://openreview.net/pdf?id=zvUKaj1qLw#page=12) gives good reasons. Default small-batch LEMP-LI eliminates nothing and batched multiplication's selection alone takes 33.8 ms versus 9.4 ms separately.
- [NkGu](https://openreview.net/forum?id=zvUKaj1qLw&noteId=ONJ0uKCIsi) praised a rigorous certificate yet also flagged its missing radius premise. The latter matches §6. They asked about fine-tuning's effect on margins, wider hidden layers, saturation under concurrent traffic and a KV-cached engine. [Table 1](https://openreview.net/pdf?id=zvUKaj1qLw#page=6) gives 4.30× by dividing medians but 2.03× paired against an oracle always choosing BMM. Three very slow repetitions matter. At batch 24 the paired interval spans 0.73–2.36×. The 95th percentile worsens from 145.4 to 229.0 ms and under memory load the point estimate falls to 0.873×. I would withhold the reviewer's predictions of certain reversal at 32 and dilution by caching. Faster backbone execution alone could increase the head's share of time.

The [chair](https://openreview.net/forum?id=zvUKaj1qLw&noteId=WXCRxEWdMq) cited agreement on narrow scope and insufficient analysis. No response is archived. [Section 4.4](https://openreview.net/pdf?id=zvUKaj1qLw#page=7) adds separate uncached model and head times for 1.088× against single-query 8-bit search. An integrated service remains unmeasured.

## Test to carry forward

Check every discarded candidate's bound on difficult inputs, especially ties, and prove the inequalities for stored quantities separately. Preserve the empirical win even if the universal guarantee is open. For speed, hold survivors and scoring fixed while switching from independent to shared passes, then vary the incumbent to change survivor counts at fixed layout. Repeat under contention with a tuned selector and a predeclared tail budget. A median gain can coexist with failure of the intended latency target.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [jKo1](https://openreview.net/forum?id=zvUKaj1qLw&noteId=4av1SJX8c3) | 60 | substantive | Connects candidate counts and search effort to survivors alongside broad transfer requests. |
| [XEoh](https://openreview.net/forum?id=zvUKaj1qLw&noteId=l6QpuHpNa1) | 70 | substantive | Traces rounding back to the offline radius computation and identifies the direction of error still unprotected. |
| [NkGu](https://openreview.net/forum?id=zvUKaj1qLw&noteId=ONJ0uKCIsi) | 60 | mixed | Questions margin selection and the missing radius premise while also endorsing the certificate too broadly. |

<!-- checked pages=1-13 reviews=all discussion=all -->
