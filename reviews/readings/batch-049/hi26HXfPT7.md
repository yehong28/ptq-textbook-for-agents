# QuantV2X — A Fully Quantized Multi-Agent System for Cooperative Perception

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=hi26HXfPT7#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=hi26HXfPT7) · [Chair](https://openreview.net/forum?id=hi26HXfPT7&noteId=427rayZQJ7) · [Reject](https://openreview.net/forum?id=hi26HXfPT7&noteId=lEbMYeFW3n)

## When a faster detector sees better

A delayed feature can describe a vehicle that has already moved. QuantV2X asks whether reducing both model cost and message size improves detection at the time the result arrives. Equations 3–4 train a shared codebook for bird’s-eye-view features. Appendix E.3 specifies 20 epochs to learn codes and another ten to update the whole system. Only the later model quantization stage uses 0.5% calibration data, adaptive rounding and losses on fused features and box regression (Equations 8–10). Appendix G discloses author LLM use for prose.

**The two headline gains use different baselines.** Figure 5’s 3.2× speedup compares 127.7 to 40 ms. The [authors’ decomposition](https://openreview.net/forum?id=hi26HXfPT7&noteId=kgJrDaF9LQ) identifies the former as full precision with 16× message compression. In Table 4 the gain against that configuration is 52.6 minus 48.8, or **3.8 mAP30**. The advertised 9.5 points compare with 43.1 for uncompressed messages. CodeFilling at the same 0.03 MB reaches 51.4. Section 3.2.2 simulates message delay for accuracy. At 27 Mbps even 0.54 MB takes 160 ms before jitter, so the 68.2 ms reported separately for transmission cannot be the delay from that formula. Request the timing protocol for each result before projecting a deployment gain.

## Which change mattered?

[HTY5](https://openreview.net/forum?id=hi26HXfPT7&noteId=UvSUG0lqQK) asks for the trade-off and the most sensitive module. The [response](https://openreview.net/forum?id=hi26HXfPT7&noteId=HSSlHbU0hR) reports 51.6 with the learned codebook alone and 52.6 after adding INT8 inference. The [attribution to fusion](https://openreview.net/forum?id=hi26HXfPT7&noteId=CD7wU2Q9lp) rests on a described preliminary experiment without module scores. Even the model-only comparison lowers communication time from 286.8 to 87 ms.

[d6fb](https://openreview.net/forum?id=hi26HXfPT7&noteId=RKrLEQYY1a) asks for fixed communication, multiple fusion methods, training pairs, settings and a collaboration-specific invention. The [protocol](https://openreview.net/forum?id=hi26HXfPT7&noteId=sqvILQean9) and [loss details](https://openreview.net/forum?id=hi26HXfPT7&noteId=UnO2RFQUui) clarify pose perturbations and regression. The [initial reply](https://openreview.net/forum?id=hi26HXfPT7&noteId=f2MZboCHej) and [scope clarification](https://openreview.net/forum?id=hi26HXfPT7&noteId=vAi2mo6U1D) confirm known sensor pairs. The [follow-up](https://openreview.net/forum?id=hi26HXfPT7&noteId=XE5GTb1o1E) distinguishes generic distillation from the [authors’ rationale for calibrating across agent counts](https://openreview.net/forum?id=hi26HXfPT7&noteId=2Y1NNVQQlQ) and requests alignment without AdaRound. The [new ablations](https://openreview.net/forum?id=hi26HXfPT7&noteId=EGfdHcEQpA), Tables 10–11, yield just 58.6 to 59.3 AP50 after naive rounding versus 65.1 to 66.7 after AdaRound. For targets beyond 50 m, AP70 after AdaRound rises from 22.0 to 27.9 with alignment, still below 36.7 full precision. That is a useful conditional gain. To test specificity, compare ordinary feature distillation and agent-balanced calibration at equal budgets as the number of agents changes.

[zipq](https://openreview.net/forum?id=hi26HXfPT7&noteId=7LSPlDfDtv) [raises to six](https://openreview.net/forum?id=hi26HXfPT7&noteId=NSTSDTSEwC) after [existing controls](https://openreview.net/forum?id=hi26HXfPT7&noteId=TPb7uLxpGn) and a [reminder](https://openreview.net/forum?id=hi26HXfPT7&noteId=5uRbzyEngN). Figure 4 simulates pose noise and Table 3 beats LiDAR-PTQ by one AP50 point. Other driving tasks remain prospective. [cVYj](https://openreview.net/forum?id=hi26HXfPT7&noteId=nQjIVYQEDI) secures a [two-bit check](https://openreview.net/forum?id=hi26HXfPT7&noteId=SSIr74Exxr), Table 5, where AP50 falls from 66.7 at W4A8 to 37.0 at W2A8. Radar, weather, other chips and GPTQ remain open. Despite the [authors’ summary](https://openreview.net/forum?id=hi26HXfPT7&noteId=n5a0xCf5n9) of three sixes and one four, the [chair](https://openreview.net/forum?id=hi26HXfPT7&noteId=427rayZQJ7) finds insufficient methodological novelty. The timing and accuracy comparisons offer a more defensible lesson about experimental design.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [zipq](https://openreview.net/forum?id=hi26HXfPT7&noteId=7LSPlDfDtv) | 60 | mixed | Returns to raise the score after clarification. Initially overlooks the stronger baselines and pose experiment. |
| [d6fb](https://openreview.net/forum?id=hi26HXfPT7&noteId=RKrLEQYY1a) | 80 | substantive | Checks the regression head, proposes controlled latency comparisons and returns with a missing rounding control. Treats unseen sensors as necessary even for a known fleet. |
| [cVYj](https://openreview.net/forum?id=hi26HXfPT7&noteId=nQjIVYQEDI) | 60 | mixed | Obtains concrete two-bit results. The GPTQ request lacks an account of which sensor operations would transfer. |
| [HTY5](https://openreview.net/forum?id=hi26HXfPT7&noteId=UvSUG0lqQK) | 60 | substantive | Separates module sensitivity from the overall latency trade-off. Does not probe the different baselines behind the two headline numbers. |

<!-- checked pages=1-22 reviews=all discussion=all -->
