# SchurQuant — Groupwise Discrete Optimization for Layer-Wise LLM Quantization

Coverage | Paper: pp. 1–14, all extracted text including references and appendices. Revised results are taken from the thread | Reviews: 3/3 | Discussion: 8/8 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mBjfVGFp8m](https://openreview.net/pdf?id=mBjfVGFp8m) · [Reject](https://openreview.net/forum?id=mBjfVGFp8m&noteId=ZLqsgr3vYG)

## A solver can improve its objective and hurt the model

For each 128-column block, [SchurOpt](https://openreview.net/pdf?id=mBjfVGFp8m#page=4) fixes previous blocks, minimizes the quadratic over a still continuous suffix, then optimizes the remaining conditional quadratic. [Equations 15–16](https://openreview.net/pdf?id=mBjfVGFp8m#page=5) alternate enumerating zero points with a closed-form scale fit and sweeping individual integer codes. The analytical elimination is exact under the stated invertibility assumption. Future discrete choices need not realize the continuous response. Coordinate improvement also falls short of a joint optimum.

[Table 3](https://openreview.net/pdf?id=mBjfVGFp8m#page=8) is the most useful design. Under a common reconstruction target, initialization, code descent and number of sweeps, cross raw versus reduced curvature with fixed versus refitted grids. On two-bit Qwen3-4B with refitting, reduced curvature takes layer-zero QKV loss increase from 0.872% to 0.550% and perplexity from 152.95 to 86.64. [Table 4](https://openreview.net/pdf?id=mBjfVGFp8m#page=9) changes the question. With the GPTQ objective fixed, replacing GPTQ with SchurOpt gains 11.88 accuracy points at two bits but worsens perplexity at three and four. The full SchurQuant changes targets, regularization and weights. Its two-bit result cannot all be assigned to the solver.

There is a small reproducibility warning in [Table 5](https://openreview.net/pdf?id=mBjfVGFp8m#page=9). In extracted row order the 49.92 improvement is from 70.46 to 20.54 at two sweeps, while four sweeps give 28.75, inconsistent with the prose's plateau from four onward. Check source row mapping before using this as a stopping rule.

## The revision changes the object under test

The [general reply](https://openreview.net/forum?id=mBjfVGFp8m&noteId=IKGImZRtIe) replaces the per-layer teacher-disagreement recalibration of [§3.5 and Appendix D](https://openreview.net/pdf?id=mBjfVGFp8m#page=6) with a forward Fisher estimate. A separate variant adds gradient-derived weights and end-to-end scale tuning. Keep both distinct from the PDF.

- [5HKd](https://openreview.net/forum?id=mBjfVGFp8m&noteId=C3r8yZ2y3k) credited the original ablations but challenged limited scale, architecture, baselines, memory, serving metrics and the [offline cost](https://openreview.net/pdf?id=mBjfVGFp8m#page=13). The [new evidence](https://openreview.net/forum?id=mBjfVGFp8m&noteId=kOekXBi5GB) adds a 70B model, routed experts, a vision-language model, CDQuant, QuantEase and LoaQ. On Qwen3-8B, time to first token increases from 21.22 ms BF16 to 30.81 ms while time per output token falls from 6.49 to 3.05 ms, close to GPTQ. Offline Qwen3-4B drops from 253.7 minutes to 458.53 seconds with changed weighting, implementation and GPU variant. This is a different pipeline.
- [RBZV](https://openreview.net/forum?id=mBjfVGFp8m&noteId=c2etFWChrQ) distinguished avoiding collapse from a production-quality two-bit model and pressed on FOEM settings, closest competitors and opportunity cost versus training. The [authors](https://openreview.net/forum?id=mBjfVGFp8m&noteId=qEndPwSK4X) give FOEM settings and note the original study covered three and four bits. New two-bit mean accuracy is 53.41 versus CDQuant 51.62, much narrower than the original 9.65-point margin over QEP. Scale-tuned means are 58.91 versus 58.60 with full precision at 68.40. Under identical GuidedQuant statistics, SchurOpt does beat CDQuant by 2.1 and 0.3 points on two 8B models. [RBZV explicitly raised 2 to 3](https://openreview.net/forum?id=mBjfVGFp8m&noteId=BVOhxjCbQn) and requested speedup details, which the [authors promised](https://openreview.net/forum?id=mBjfVGFp8m&noteId=ligelcGQ9t).
- [Tti5](https://openreview.net/forum?id=mBjfVGFp8m&noteId=sdMMlLPrr7) questioned three- and four-bit consistency and multimodal transfer. The [response](https://openreview.net/forum?id=mBjfVGFp8m&noteId=GiNVDZ7as4) concedes smaller high-bit gaps. Two-bit Qwen3.5-9B with vision encoder untouched averages 48.17 against CDQuant 7.64 and FP16 80.81. At three bits CDQuant leads. Investigate blank or unparseable generations behind near-zero baseline tasks. Mixture-of-Transformers remains open. [Recommendation maintained](https://openreview.net/forum?id=mBjfVGFp8m&noteId=fbhqOudOpZ).

## What would isolate the contribution?

The [chair](https://openreview.net/forum?id=mBjfVGFp8m&noteId=d4Q57hZc1q) remained unsure of value beyond the objective and scale tuning, and questioned reproduced CDQuant times. Some matched solver evidence exists. The missing comparison crosses both solvers with both the original and revised statistics on the headline models, with and without common scale tuning, identical starting grids and measured calibration and search times separately. Report the gain left after tuning. A solver that mainly reduces time to a common accuracy still has a defensible contribution.

Additional thread records · [Authors 11](https://openreview.net/forum?id=mBjfVGFp8m&noteId=Cn8QKtG8kU)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5HKd](https://openreview.net/forum?id=mBjfVGFp8m&noteId=C3r8yZ2y3k) | 60 | substantive | Connects the cost of preparing a model to the deployment comparison. Other requests focus on general coverage. |
| [RBZV](https://openreview.net/forum?id=mBjfVGFp8m&noteId=c2etFWChrQ) | 70 | substantive | Separates collapse avoidance from usable two-bit quality and revisits the value of the result after stronger comparisons. |
| [Tti5](https://openreview.net/forum?id=mBjfVGFp8m&noteId=sdMMlLPrr7) | 60 | substantive | Reconsiders the response on precision and multimodal transfer. No independent verification of the new runs is visible. |

<!-- checked pages=1-14 reviews=all discussion=all -->
