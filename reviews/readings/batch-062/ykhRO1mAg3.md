# FPTQ — FINE-GRAINED POST-TRAINING QUANTIZATION FOR LARGE LANGUAGE MODELS

Coverage | Paper: pp. 1–18, all extracted text including references, including revision additions A.3–A.4 and extracted plot text through A.5 | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · ykhRO1mAg3](https://openreview.net/pdf?id=ykhRO1mAg3) · [Reject](https://openreview.net/forum?id=ykhRO1mAg3&noteId=0lD8SjD0l5)

## How much of the gain is the new scaling law?

[Figure 2 and Table 1, p. 3](https://openreview.net/pdf?id=ykhRO1mAg3#page=3) motivate packed four-bit weights for bandwidth-limited generation and eight-bit matrix products for compute-limited prompt processing. [Algorithm 1, p. 4](https://openreview.net/pdf?id=ykhRO1mAg3#page=4) adds groupwise weights and chooses static, equalized static or dynamic per-token activation quantization using typical boundaries of 15 and 150. [Equations 1–2, p. 5](https://openreview.net/pdf?id=ykhRO1mAg3#page=5) logarithmically compress a channel maximum to choose a fixed diagonal scale. Applying that scale and its inverse preserves the floating-point product. The log shapes the choice of scale, while the operations on individual activations are linear. [Figure 4, p. 6](https://openreview.net/pdf?id=ykhRO1mAg3#page=6) folds these factors into normalization for QKV and up/gate projections.

Read this copy as a revision. The [authors' change list](https://openreview.net/forum?id=ykhRO1mAg3&noteId=8C9iAhIYWS) explicitly adds the W4A8 control, QAT comparison, range tables and component analysis and corrects the illustration and table formatting. Criticizing a reviewer for missing those results would invert the order of events.

## How three reactions separate

* [yeXC](https://openreview.net/forum?id=ykhRO1mAg3&noteId=N13d3rcQE9) asked whether SmoothQuant failed because of its formula or because FC2 needed different treatment. In the [new experiment](https://openreview.net/forum?id=ykhRO1mAg3&noteId=WLKZqfN2tB) and [Table 10, p. 14](https://openreview.net/pdf?id=ykhRO1mAg3#page=14), LLaMA-2-7B LAMBADA climbs from 17.02 all-static to 55.60 all-dynamic, then 71.53 with fine-grained weights and FC2 dynamic, finally 72.48 with FPTQ. Most recovery predates logarithmic scaling. On LLaMA-1-13B the last step falls from 76.09 to 75.74. The intermediate change still bundles two choices. The reviewer also reasoned through conversion overhead in each phase. The authors redrew the conceptual timeline and deferred real W4A8 timing. [Rating held at 3](https://openreview.net/forum?id=ykhRO1mAg3&noteId=ZLd88WDWnu).
* [uu7J](https://openreview.net/forum?id=ykhRO1mAg3&noteId=WJ7FAdUKSt) challenged MMLU loss, generic benefits of the format, conversion costs and rule sensitivity. The [response](https://openreview.net/forum?id=ykhRO1mAg3&noteId=MIwA03RxoA) confirms unclipped activations and static KV, acknowledges conversion and quotes LLM-QAT scores. LLaMA-7B reaches 32.02 against QAT 30.0, still behind FP16 35.20 in [Table 4, p. 7](https://openreview.net/pdf?id=ykhRO1mAg3#page=7). A stronger W4A8 result and a real deployment regression can coexist. The [reviewer retained 3](https://openreview.net/forum?id=ykhRO1mAg3&noteId=sXk6HlAEAg).
* [WDjT](https://openreview.net/forum?id=ykhRO1mAg3&noteId=JnFGEQXmec) liked practical simplicity but asked about dynamic overhead, MMLU, calibration, thresholds, cache and weight granularity. The [timings and clarifications](https://openreview.net/forum?id=ykhRO1mAg3&noteId=1W8qeHmUTf) show A100 LLaMA-2-13B per-token versus per-tensor latency of 4492 versus 4013 ms at batch 32, about 11.9% extra even though the heading says up to 10%. These are W8A8 runs. Range summaries explain the heuristic, without sweeping the boundaries. [Table 8, p. 13](https://openreview.net/pdf?id=ykhRO1mAg3#page=13) even has dense maxima above 15 and some FC2 maxima below 150. Publish actual assignments. [WDjT wanted a 7](https://openreview.net/forum?id=ykhRO1mAg3&noteId=nvv7YhU9Ah) and kept 6 because 7 was unavailable.

The [chair](https://openreview.net/forum?id=ykhRO1mAg3&noteId=ZPOlaRBVRU) cited novelty, timing and quality in the [rejection](https://openreview.net/forum?id=ykhRO1mAg3&noteId=0lD8SjD0l5). Keep two separate tests. With matched groups and FC2 policy, swap only the scale function and test MMLU across calibration draws since [Table 6, p. 8](https://openreview.net/pdf?id=ykhRO1mAg3#page=8) moves 32.02 to 33.64 with random tokens. For speed, measure prompt and generation with actual unpacking and rescaling. [Section 6, p. 9](https://openreview.net/pdf?id=ykhRO1mAg3#page=9) describes an envisioned kernel. Neither the revised diagram nor the W8A8 proxy establishes its wall time.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer uu7J](https://openreview.net/forum?id=ykhRO1mAg3&noteId=WJ7FAdUKSt) | 60 | substantive | Separates format benefits from the contribution of grouping and flags conversion overhead. The follow-up leaves the relative importance of the remaining concerns open. |
| [Reviewer yeXC](https://openreview.net/forum?id=ykhRO1mAg3&noteId=N13d3rcQE9) | 70 | substantive | Derives separate bounds for the illustrated stages and proposes an FC2 control that materially changes interpretation. Does not independently time the kernel. |
| [Reviewer WDjT](https://openreview.net/forum?id=ykhRO1mAg3&noteId=JnFGEQXmec) | 60 | substantive | Singles out an expensive operation and tolerable score loss and supplies a concrete voting constraint. Accepts a timing proxy in place of direct evidence. |

Additional thread records · [Authors 8](https://openreview.net/forum?id=ykhRO1mAg3&noteId=6ADMgJdHbw) · [Authors 9](https://openreview.net/forum?id=ykhRO1mAg3&noteId=0ZDpoF90Rb)

<!-- checked pages=1-18 reviews=all discussion=all -->
