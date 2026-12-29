# Looped Latent Attention — Cross-Loop Key-Value Compression For Looped Transformers

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix H. Revised tables described in replies are separate | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · JcQlSCOUlH](https://openreview.net/pdf?id=JcQlSCOUlH) · [Reject](https://openreview.net/forum?id=JcQlSCOUlH&noteId=iUxqh59Iqv)

## Separate two kinds of exposure

[Equations 1–3](https://openreview.net/pdf?id=JcQlSCOUlH#page=3) exploit a model that repeats the same layers. For each token, layer and head, stack the pre-rotary keys across recurrence steps, center them and project onto a low-rank subspace. Do likewise for values. Train the reconstruction maps with the backbone frozen. [Table 8](https://openreview.net/pdf?id=JcQlSCOUlH#page=16) gives more rank to the slower-converging values and shows why SVD initialization is a serious baseline. After 300 steps KL is 0.105 versus 0.771 from random initialization.

Two distinct inputs drift. Which tokens did the student generate? Which past keys and values did the student itself write while generating them? [Section 6](https://openreview.net/pdf?id=JcQlSCOUlH#page=6) changes the prefix distribution. [Table 3](https://openreview.net/pdf?id=JcQlSCOUlH#page=8) holds the teacher's continuation fixed to expose the second error. At 14.2× compression, streaming KL grows from 0.338 in positions 0–31 to 0.474 in positions 64–127. At 4× on-policy training barely changes streaming KL. [Table 12](https://openreview.net/pdf?id=JcQlSCOUlH#page=18) gets 0.788 oracle versus 0.288 served GSM8K on the same 500 prompts. Fitting to recursively stored states with an exact recent window restores 0.672 served. [Table 4](https://openreview.net/pdf?id=JcQlSCOUlH#page=9) prices that ring at 204 instead of 192 KiB/token at 4k, reducing 4× to 3.8×. The absorbed kernel's 21-fold peak throughput coexists with served GSM8K at most 0.006 [Table 10](https://openreview.net/pdf?id=JcQlSCOUlH#page=17).

## The same rebuttal moved three reviewers differently

All asked about startup. [Table 13](https://openreview.net/pdf?id=JcQlSCOUlH#page=19) gives 109 versus 6.1 seconds at 64k. [The new encoder](https://openreview.net/forum?id=JcQlSCOUlH&noteId=i6AmxJkgAK) sums each loop's linear contribution during the ordinary forward, cutting that to 6.23 seconds versus 6.01, or 12.3 seconds to recompute first-token logits through the store. [Whole requests](https://openreview.net/forum?id=JcQlSCOUlH&noteId=C4axsPeKnm) at batch 32 with 4k prompts and two passes take 29.5 versus 27.1 seconds at 128 output tokens and 89.5 versus 99.6 at 512.

- [gujv](https://openreview.net/forum?id=JcQlSCOUlH&noteId=zzIpHOR22S) asks whether the kernel creates the advantage. [The concurrency sweep](https://openreview.net/forum?id=JcQlSCOUlH&noteId=a612ay0rZa) also explains that the oracle is an evaluation device. [A decisive control](https://openreview.net/forum?id=JcQlSCOUlH&noteId=Lkv22zTFIH) routes full KV through the same fused kernel at batch 32 and 4k. It takes 126 ms versus 162 latent and 180 teacher SDPA. Graph replay gives the teacher 526 tokens/s at batch 32 and 4× LLA 525 at batch 128. More simultaneous users can fit even with unchanged aggregate output. [RULER](https://openreview.net/forum?id=JcQlSCOUlH&noteId=TcsJXbwflh) shows 32k single retrieval of 0.99 but multivalue retrieval of 0.15 versus 0.90. Joint backbone adaptation did little. [gujv announces a raise from 2 to 3](https://openreview.net/forum?id=JcQlSCOUlH&noteId=Pxq2Wr6A6a). [Later SnapKV tests](https://openreview.net/forum?id=JcQlSCOUlH&noteId=9wfjL7KcHo) favor eviction on retrieval and LLA on few-shot format, with different final cache sizes despite matched prompt bytes. The authors also identify a changed high-compression checkpoint.
- [asQG](https://openreview.net/forum?id=JcQlSCOUlH&noteId=CZPE72sVCr) receives [batch-one timing](https://openreview.net/forum?id=JcQlSCOUlH&noteId=5Yef8TR6n4) and [Huginn's own sharing baseline](https://openreview.net/forum?id=JcQlSCOUlH&noteId=2D9S5IBjnL), which holds accuracy to 16.5× and combines with per-slot PCA to 26.4×. [The reviewer retains 2](https://openreview.net/forum?id=JcQlSCOUlH&noteId=JvKGsTZIzu), distinguishing composition from standalone competition and startup from capacity. [The final reply](https://openreview.net/forum?id=JcQlSCOUlH&noteId=iKrpZtgbJq) tests the cheaper one-pass setup on full GSM8K, 0.697 versus 0.698 for the stricter protocol at nominal 4×. Batch-one decode still takes 21.1 versus 17.7 ms. The reply also corrects the impression that generated-token-only reuse saves 4× over the whole request. It saves 1.12× in this few-shot setting.
- [AbkY](https://openreview.net/forum?id=JcQlSCOUlH&noteId=ozsudodzCO) asks for MELT. [Published numbers under separate protocols](https://openreview.net/forum?id=JcQlSCOUlH&noteId=S2eUrq2ePs) and a [revision recap](https://openreview.net/forum?id=JcQlSCOUlH&noteId=LezorJL4WY) satisfy the questions. [The reviewer keeps 2 over novelty](https://openreview.net/forum?id=JcQlSCOUlH&noteId=pqQN19yNSI). [The authors distinguish](https://openreview.net/forum?id=JcQlSCOUlH&noteId=ENgB8OTDJl) full-model gated state learning, raw sharing and analysis of hidden-state convergence from a frozen model with a variable-rank trajectory codec. A matched MELT experiment remains open.

[P7AS](https://openreview.net/forum?id=JcQlSCOUlH&noteId=19VpzNUNBX) credits the technical repairs and a real contribution while judging the novelty margin small. The [AI disclosure](https://openreview.net/pdf?id=JcQlSCOUlH#page=10) covers grammar and identifying passages needing detail.

## Lesson for PTQ

Force identical tokens while switching only the source of persistent state. Then let decoding run freely. Finally time the exact path that passed, including the cheapest competing implementation. This sequence can recover a credible capacity result even after a latency claim fails.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer AbkY](https://openreview.net/forum?id=JcQlSCOUlH&noteId=ozsudodzCO) | 60 | substantive | Keeps novelty separate from resolved questions and names three specific precedents. Does not demonstrate equivalence to the proposed codec. |
| [Reviewer gujv](https://openreview.net/forum?id=JcQlSCOUlH&noteId=zzIpHOR22S) | 70 | substantive | Separates kernel, batch, retrieval and token-selection rivals and explicitly updates the recommendation. Initially conflates oracle evaluation with serving. |
| [Reviewer asQG](https://openreview.net/forum?id=JcQlSCOUlH&noteId=CZPE72sVCr) | 70 | substantive | Rechecks the accuracy path after the speed fix and distinguishes composition from matched standalone controls. The cheaper-path accuracy reply comes later. |

<!-- checked pages=1-21 reviews=all discussion=all -->
