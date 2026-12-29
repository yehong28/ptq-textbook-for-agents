# RoQAT: A Robust Quantization-aware Training Method for LLMs Extremely Low-bit Downstream Reasoning
Coverage | Paper: archived extracted text pp. 1–18 of 18 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RQPH4EysHa) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=RQPH4EysHa&noteId=TuQb5hCN5I)

## The harder endpoint for low-bit training

RoQAT studies **quantization-aware training** for two- and three-bit grouped weights. [Table 1](https://openreview.net/pdf?id=RQPH4EysHa#page=7) makes the motivation tangible. On Qwen3-4B at two bits, EfficientQAT and RoQAT differ by just 0.24 points on a general benchmark mean, yet their averages across GSM8K, MATH, IFEval, HumanEval and MBPP differ by 16.15 points. The latter combines several skills, including instruction following. The useful observation is the mismatch between endpoints. How much the optimizer contributes requires a second comparison.

[Sections 2.1–2.3](https://openreview.net/pdf?id=RQPH4EysHa#page=3) introduce two changes to EfficientQAT. During block reconstruction each 128-weight group interpolates between its dequantized eight-bit source and target. The absolute inner product of the reconstruction gradient with that change estimates directional sensitivity. A clipped inverse sensitivity target, smoothed by an exponential moving average, delays groups judged sensitive. The second change asks for low loss even under local perturbation, first of weights during reconstruction, then of scales with weights frozen during autoregressive refinement. [Section 3.1](https://openreview.net/pdf?id=RQPH4EysHa#page=6) specifies 4,096 sequences of length 2,048 for ten epochs per block on OpenThoughts and RedPajama, then 1,000 refinement steps on Deita. The schedule strength, smoothing coefficient and perturbation radius are all 0.05.

## Read the same checkpoint comparison three ways

| Qwen3-4B two-bit downstream mean | Comparator | RoQAT | Difference in points |
| --- | ---: | ---: | ---: |
| [Table 1](https://openreview.net/pdf?id=RQPH4EysHa#page=7), EfficientQAT | 24.15 | 40.30 | 16.15 |
| Table 1, strongest baseline ReasoningQAT | 32.54 | 40.30 | 7.76 |
| [Table 5](https://openreview.net/pdf?id=RQPH4EysHa#page=16), shared ReasoningQAT data, EfficientQAT | 38.83 | 40.30 | 1.47 |

The matched-data gain remains positive on Qwen3.5-4B too, 38.17 versus 35.97. But RoQAT itself changes from 37.27 in the main table there. The archive does not establish a unique cause of all cross-table differences. [Table 4](https://openreview.net/pdf?id=RQPH4EysHa#page=9) shows a large cost advantage versus the authors’ DAPO comparison, leaving the incremental compute of sharpness-aware updates versus the nearest matched QAT control open.

## Why the reviews matter

- [bMWB](https://openreview.net/forum?id=RQPH4EysHa&noteId=k5iAifdXmB) credits the block-only comparisons and matched-data evidence but asks for method-by-method mixtures, budgets and target conversion. [Table 3](https://openreview.net/pdf?id=RQPH4EysHa#page=8) gives HumanEval 33.54 with adaptive progression alone, 31.10 adding scale perturbations, 34.15 adding both spaces. There is no arm adding only weight perturbations to progression, and no repeated-run uncertainty. The same reviewer flags block-only 37.33 in Table 2 versus 34.01 under the defaults in [Tables 6–7](https://openreview.net/pdf?id=RQPH4EysHa#page=17).
- [AgQ5](https://openreview.net/forum?id=RQPH4EysHa&noteId=bSiqay1vqX) independently identifies the shrinking gain and an unexplained ablation starting point. Disabling every proposed component gives GSM8K 55.42 in Table 3 versus EfficientQAT’s 36.92 in Table 1 and 57.92 under shared data. Adapting HESTIA to block-wise two-bit training isolates some algorithm choices but changes its original ternary setup.
- [RJNc](https://openreview.net/forum?id=RQPH4EysHa&noteId=tJFMGHLAa1) credits empirical improvements but traces prior sensitivity schedules and sharpness-aware quantization, including HESTIA, SAQ and SQuAT, also discussed in [Appendix A](https://openreview.net/pdf?id=RQPH4EysHa#page=14). The questions concern benefit over simple combinations, first-order sensitivity near stationarity, reaching the final precision and transfer beyond Qwen or below two bits. A group can have zero gradient yet a large positive curvature cost. And [Eqs. 7–8](https://openreview.net/pdf?id=RQPH4EysHa#page=5) allow a target permanently below one. Even a target fixed at one only approaches it asymptotically in exact arithmetic from below.
- The [chair](https://openreview.net/forum?id=RQPH4EysHa&noteId=mCfXURVGwp) says the authors supplied no rebuttal. RJNc’s final-rating preface mentions discussion, but the archive contains no exchange resolving these issues.

**Textbook experiment.** Save the group interpolation coefficients, then evaluate the same checkpoint before and after hard projection to the actual stored codebook. Rank groups by the predicted cost and measure loss changes when each is forced to finish. Repeat near stationarity. Match data, exposure to the final grid and gradient evaluations across uniform, shuffled and sensitivity-based schedules, then cross weight and scale perturbations independently. This separates easier training on the interpolated path from retention after export.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bMWB](https://openreview.net/forum?id=RQPH4EysHa&noteId=k5iAifdXmB) | 70 | substantive | Checks which mixtures and conversion targets the matched-data comparison actually covers and asks for method-level budgets. |
| [RJNc](https://openreview.net/forum?id=RQPH4EysHa&noteId=tJFMGHLAa1) | 60 | substantive | Locates specific precedents for both schedules and sharpness-aware quantization. No direct substitution test. |
| [AgQ5](https://openreview.net/forum?id=RQPH4EysHa&noteId=bSiqay1vqX) | 70 | substantive | Checks the all-disabled row against the stated starting point and identifies the shrinkage in gain. |

<!-- checked pages=1-18 reviews=all discussion=all -->
