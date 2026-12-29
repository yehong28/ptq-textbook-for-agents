# Understanding Efficiency — Quantization, Batching, and Serving Strategies in LLM Energy Use

Coverage | Paper: pp. 1–15, all extracted text including references, with the captions of the latency plots in Appendices A and B. The separate paper cited as supplementary material on p. 10 is outside this file | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · m1lq5lg6r1](https://openreview.net/pdf?id=m1lq5lg6r1) · [Reject](https://openreview.net/forum?id=m1lq5lg6r1&noteId=1yvoZROG9m)

## What needs measuring?

The authors want to explain why apparently efficient models draw so much energy in service. [Sections 2–3, pp. 2–5](https://openreview.net/pdf?id=m1lq5lg6r1#page=2) split generation by subtracting a one-token run from a full run. On H100, lower precision helps large-model prefill, while bitsandbytes INT8 decode can cost two to three times FP32 per token. Outlier handling, extra launches and idle periods are plausible explanations. The intervention changes implementation alongside precision, and subtraction also propagates measurement error. Treat this as a finding about the measured stack.

The strongest design choice comes in [Figure 2 and its interpretation, pp. 5–6](https://openreview.net/pdf?id=m1lq5lg6r1#page=5). A static batch of two minimizes total joules per useful input token here, four minimizes decode energy on the same denominator and a larger batch looks better when padding counts as productive work. Verify whether completed rows actually leave the kernel before accepting the claim that every output token computed is useful. Counting valid outputs and recording tensor shapes would settle that cheaply.

## Why scores ran from 2 to 8

- [4k4a, 6](https://openreview.net/forum?id=m1lq5lg6r1&noteId=uisu10ucQP) liked the end-to-end experiment and sought uncertainty, roofline analysis, a second GPU generation, accuracy and broader power accounting. [Authors](https://openreview.net/forum?id=m1lq5lg6r1&noteId=WnO7yIHoE4) distinguish CPU counters from estimated RAM and local networking, and report ten-run error bars for microbenchmarks, consistent with the latency captions in [Appendix A](https://openreview.net/pdf?id=m1lq5lg6r1#page=13). Dynamic batches complicate per-request attribution but still permit uncertainty across repeated complete traces. Four H100s test scale within one generation.
- [P7xL, 2](https://openreview.net/forum?id=m1lq5lg6r1&noteId=apeMjSIE43) saw familiar results, wanted clearer presentation, accuracy, alternative engines and hardware, and pushed into MoE, FP8, lower bits and pruning. The [reply](https://openreview.net/forum?id=m1lq5lg6r1&noteId=o7mGcxwAd8) offers predictions based on kernels and argues novelty in resolving conflicting aggregate results. A testable prediction would be that fusing dequantization narrows or reverses the decode penalty at fixed weights. The reply provides no such intervention. Exhausting the catalog of variants is unnecessary for that test.
- [Kmpb, 4](https://openreview.net/forum?id=m1lq5lg6r1&noteId=b3e57UTy7t) valued the normalization but wanted transfer costs, input/output length combinations tied to applications and joint latency plots. The [reply](https://openreview.net/forum?id=m1lq5lg6r1&noteId=uHaMAW7FcW) confirms no separate interconnect instrumentation and promises discussion. This limits attribution to particular transfers. It does not establish that board power excludes all memory activity. Replotting existing paired runs would already expose faster configurations drawing more power.
- [1ird, 8](https://openreview.net/forum?id=m1lq5lg6r1&noteId=U8AcuWI07A) saw explanatory value in the phase split while proposing identical traffic and metrics on other engines and devices plus batch optima by length. The [authors](https://openreview.net/forum?id=m1lq5lg6r1&noteId=ZPR4UxhIO4) defend TGI instrumentation and predict transfer without running the checks. The [chair](https://openreview.net/forum?id=m1lq5lg6r1&noteId=64e5RMaqZG) highlights the gap between promised revisions and evidence available at decision time. Its unchanged scores are estimates.

## The overlooked arithmetic

[Section 5.2, p. 7](https://openreview.net/pdf?id=m1lq5lg6r1#page=7) goes from 0.12 Wh per request to 0.0096 after switching engines, then 0.0011 at fixed 500 ms spacing. Only the last ratio, about 8.7×, even compares two TGI conditions. Equal mean load remains to be checked. [Section 6, p. 8](https://openreview.net/pdf?id=m1lq5lg6r1#page=8) also changes the baseline label from BF16 to FP32.

A more decisive check uses the paper’s own units. At two requests per second, 0.0011 Wh per request implies **7.92 W** averaged over that stream. [Page 5](https://openreview.net/pdf?id=m1lq5lg6r1#page=5) gives roughly 120 W for idle GPU power. Reconcile concurrent clients, actual dispatch timestamps, idle subtraction and integration windows before extrapolating to a million requests daily. One stream at that rate carries only 172,800 requests per day. Replay the same completed workload at equal offered rate and latency limits. Publish elapsed time, total joules, completions, output quality and queue tails so a reader can reproduce both the denominator and the implied power.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 4k4a](https://openreview.net/forum?id=m1lq5lg6r1&noteId=uisu10ucQP) | 50 | mixed | Asks for a useful analytical model but misses reported variance for part of the study and attributes the whole gain to scheduling. |
| [Reviewer P7xL](https://openreview.net/forum?id=m1lq5lg6r1&noteId=apeMjSIE43) | 50 | mixed | Useful hardware and accuracy questions sit among many extensions with little evidence for which finding would change. |
| [Reviewer Kmpb](https://openreview.net/forum?id=m1lq5lg6r1&noteId=b3e57UTy7t) | 60 | substantive | Connects length combinations to specific applications and asks to use existing latency data. Transfer attribution is underspecified. |
| [Reviewer 1ird](https://openreview.net/forum?id=m1lq5lg6r1&noteId=U8AcuWI07A) | 60 | substantive | Proposes replay controls and links context length to batch optima. Does not check the implied power of the headline result. |

<!-- checked pages=1-15 reviews=all discussion=all -->
