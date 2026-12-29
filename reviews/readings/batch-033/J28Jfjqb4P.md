# AB-Sparse — Sparse Attention with Adaptive Block Size for Accurate and Efficient Long-Context Inference

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=J28Jfjqb4P#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=J28Jfjqb4P) · [Chair](https://openreview.net/forum?id=J28Jfjqb4P&noteId=nGjJ1Lbype) · [Reject](https://openreview.net/forum?id=J28Jfjqb4P&noteId=FU1fdGsk57)

## Shuffle the assignments while keeping their cost

The authors see some attention heads lose over 90% of their relative recall when blocks double from 16 to 32 tokens at fixed token budget. They choose the largest of 16, 32 and 64 retaining at least 95% of each KV head’s recall at 16 (pp. 3–5, Equation 2). INT4 summaries rank blocks. Original precision keys and values remain resident. A prefix array and physical-page indices let heterogeneous block counts use batched kernels (pp. 5–6). Summary count scales with the mean reciprocal block size, so equal arithmetic means alone would miss a cost difference.

At 4% token access, Llama-3.1-8B improves from 78.23 to 81.74 RULER over Quest, with dense attention at 88.71 (Table 1, p. 7). The initial comparison changes both block allocation and precision. Appendix A.3 (pp. 13–14) already shows that uniform methods also benefit from quantization.

## Three reviewers press different boundaries

[aaoM](https://openreview.net/forum?id=J28Jfjqb4P&noteId=mJTUfT1xgD) asks for real serving integration, comparable quantization, memory and competitive alternatives. The [SGLang experiment](https://openreview.net/forum?id=J28Jfjqb4P&noteId=tA0FRuXQzZ) finds 5.67 versus 5.88 ms per step at 64K for AB-Sparse versus Quest. The [follow-up](https://openreview.net/forum?id=J28Jfjqb4P&noteId=Yo5r5TtwNC) checks the 256K dense result against peak memory bandwidth. This prompts a [GPU correction from H100 to H200](https://openreview.net/forum?id=J28Jfjqb4P&noteId=dUiX6JXYyw). The authors also correctly separate the speed comparison against Quest from the accuracy gap to dense attention. Some claimed [full-model A100 measurements](https://openreview.net/forum?id=J28Jfjqb4P&noteId=VIJnGO02Ve) [sum separately timed layer groups](https://openreview.net/forum?id=J28Jfjqb4P&noteId=CFFwP20Cs8) when resident memory would overflow.

The most informative request costs little. Shuffle block sizes across heads while keeping the histogram fixed. On 64K Llama [the shuffle scores 74.54 against calibrated 81.49](https://openreview.net/forum?id=J28Jfjqb4P&noteId=RDAIy2H3ZT). This supports matching assignments to heads in that setting. Repeated shuffles and BLASST comparisons remain open. The [reviewer maintains the score](https://openreview.net/forum?id=J28Jfjqb4P&noteId=ud0S5c29Jr).

[Xk5F](https://openreview.net/forum?id=J28Jfjqb4P&noteId=JAEwCoHxg6) asks for matched precision, LServe, calibration and throughput boundaries. The [reply](https://openreview.net/forum?id=J28Jfjqb4P&noteId=2rQhEkzAYe) reports INT4 RULER and attention latency of 81.69 at 5.33 ms for uniform 16, 76.93 at 4.25 ms for uniform 32 and 81.49 at 4.53 ms for adaptive. This intermediate trade earns a [score increase from 2 to 3](https://openreview.net/forum?id=J28Jfjqb4P&noteId=FBR6g6Tq9T). Figures 9–10 measure attention only, including selection. Calibration uses 30 sequences in the reply versus 128 samples on p. 4. Qwen uses positional scaling beyond 32K.

[iVcF](https://openreview.net/forum?id=J28Jfjqb4P&noteId=XXoiU7suTO) separates novel selection granularity from earlier head policies and asks how many inputs actually exercise the claimed length. [Only 2.38–2.48% of LongBench inputs](https://openreview.net/forum?id=J28Jfjqb4P&noteId=ViiW5YBBlG) reach 32,768 tokens. The added LongBench v2 subset gains 0.60 and 1.21 points over Quest.

## Why the decision turns on a different reference

The [authors narrow their claim](https://openreview.net/forum?id=J28Jfjqb4P&noteId=qWUlOk17v6). AIME24 pass@4 rises from 20.0% to 23.3% over Quest (Table 2, p. 8), far below the [dense 50.8%](https://openreview.net/forum?id=J28Jfjqb4P&noteId=2rQhEkzAYe). The [chair](https://openreview.net/forum?id=J28Jfjqb4P&noteId=nGjJ1Lbype) wants that loss explained or the scope narrowed to retrieval before [rejection](https://openreview.net/forum?id=J28Jfjqb4P&noteId=FU1fdGsk57). An assignment test can validate the mechanism even as a dense reference limits the application. Authors disclose AI language polishing (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [aaoM](https://openreview.net/forum?id=J28Jfjqb4P&noteId=mJTUfT1xgD) | 80 | substantive | Checks device bandwidth and resident capacity, then proposes shuffling the allocation. The bandwidth check elicits a hardware correction, though the reviewer initially mixes comparison baselines. |
| [Xk5F](https://openreview.net/forum?id=J28Jfjqb4P&noteId=JAEwCoHxg6) | 70 | substantive | Recomputes a same-precision trade, distinguishes attention throughput from full decoding and raises the rating. The explicit INT4 comparison covers one setting. |
| [iVcF](https://openreview.net/forum?id=J28Jfjqb4P&noteId=XXoiU7suTO) | 70 | substantive | Separates a generation cap from actual lengths and asks for the natural-text distribution and dense references. The extra benchmark does not isolate the very longest subset. |

<!-- checked pages=1-14 reviews=all discussion=all -->
