# Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=JXm3QYlNPn#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=JXm3QYlNPn) · [Chair](https://openreview.net/forum?id=JXm3QYlNPn&noteId=SadUmFkct1) · [Reject](https://openreview.net/forum?id=JXm3QYlNPn&noteId=8QjjPi3lpI)

## What does a known rounding boundary buy?

SignRound adds a bounded perturbation before rounding each scaled weight. Since crossing a threshold suffices, a sign update with linearly decaying learning rate can move a parameter from zero to a boundary in 400 steps if its direction persists. Sign changes can cancel. A straight-through gradient guides block reconstruction (§3, pp. 4–5). Only 4.10–5.29% of rounding choices change on four models at W4 (§4.4). Appendix E finds roughly 1% of the changes in the top 1% of activation channels. Counting locations cannot establish which changes matter most.

[yH6X](https://openreview.net/forum?id=JXm3QYlNPn&noteId=xVNXryt6uK) asks why discard magnitude and whether small gains justify adoption. The [answer](https://openreview.net/forum?id=JXm3QYlNPn&noteId=biDgthGtAM) adds Table 6 and a bounded-travel argument. The [follow-up](https://openreview.net/forum?id=JXm3QYlNPn&noteId=sa6HbUnhwi) asks whether a short horizon specifically favors signs. The [final reply](https://openreview.net/forum?id=JXm3QYlNPn&noteId=v13zvrdZ4Z) emphasizes fixed defaults. Table 6 favors signed updates over the tested SGD configuration but shows mixed results against AdamW. Table 13 reports 730 versus 937 seconds for SignRound and Adam on 7B. A portable default and the best individually tuned optimizer are separate research questions.

[vB5y](https://openreview.net/forum?id=JXm3QYlNPn&noteId=3xwNh0Jgj2) flags GPTQ activation ordering, static groups, missing code, calibration, perplexity and large-model costs. The [response](https://openreview.net/forum?id=JXm3QYlNPn&noteId=5gyS57y62E) adds runtime, code and reruns. At LLaMA-7B W3G128, average accuracy is 58.29 for GPTQ, 66.46 with activation ordering and 66.62 for SignRound (Table 1). The [reviewer](https://openreview.net/forum?id=JXm3QYlNPn&noteId=lJ7qhYFB2A) recounts large-model comparisons and excludes the new clipping variant. The [authors](https://openreview.net/forum?id=JXm3QYlNPn&noteId=IXSN6g0xAe) defend runtime compromises. GPTQ's 128 sequences of 2,048 tokens and SignRound's small-model default of 512 by 512 nominally cover the same number of tokens. Segment diversity, context and reuse still differ.

[TRJs](https://openreview.net/forum?id=JXm3QYlNPn&noteId=D3JNnEZSMm) requests AdaRound and FlexRound, ordering, AWQ data parity, timing and an explanation for losses against nearest rounding. The [authors](https://openreview.net/forum?id=JXm3QYlNPn&noteId=yVERCgwUWU) update AWQ and cite incompatible training protocols. [Further discussion](https://openreview.net/forum?id=JXm3QYlNPn&noteId=D9sw8gqFfl) and the [answer](https://openreview.net/forum?id=JXm3QYlNPn&noteId=7lBuw5AYj2) leave the closest baselines missing. The [chair](https://openreview.net/forum?id=JXm3QYlNPn&noteId=SadUmFkct1) weighs that gap heavily despite the [expanded revision](https://openreview.net/forum?id=JXm3QYlNPn&noteId=jCTkbmTNtn).

## Preserve the anomalous runs

[GzCp](https://openreview.net/forum?id=JXm3QYlNPn&noteId=I4EqaziHwc) values simplicity while questioning instability, equations and runtime. The [authors](https://openreview.net/forum?id=JXm3QYlNPn&noteId=G6F92cIbPa) distinguish the scale factors in Eqs. 6–7 and hypothesize outliers without identifying a cause. The [reviewer stays positive](https://openreview.net/forum?id=JXm3QYlNPn&noteId=CHWyeY1CgW). Table 16, p. 18 gives LLaMA-2-7B W4 average accuracy 67.74 against 69.02 full precision, yet WikiText perplexity rises from 5.47 to 298.4. Inspect per-sequence log loss and the first nonfinite intermediate separately. A small number of confident errors can dominate log loss without changing many answers. That alone cannot explain undefined metrics.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [vB5y](https://openreview.net/forum?id=JXm3QYlNPn&noteId=3xwNh0Jgj2) | 80 | substantive | Identifies a specific implementation switch and reevaluates large-model results after reruns. Sample counts alone obscure sequence length. |
| [GzCp](https://openreview.net/forum?id=JXm3QYlNPn&noteId=I4EqaziHwc) | 60 | mixed | Spots instability and distinguishes practical simplicity. Attributes GPTQ value to sample efficiency without a controlled sweep. |
| [yH6X](https://openreview.net/forum?id=JXm3QYlNPn&noteId=xVNXryt6uK) | 70 | substantive | Converts the authors' rationale into a short-budget prediction and checks revised results. The prediction remains open. |
| [TRJs](https://openreview.net/forum?id=JXm3QYlNPn&noteId=D3JNnEZSMm) | 70 | substantive | Identifies missing direct controls, model-specific losses and inconsistent protocols. The follow-up emphasizes sample counts over context. |

<!-- checked pages=1-19 reviews=all discussion=all -->
