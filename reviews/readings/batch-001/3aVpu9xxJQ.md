# ARGUS — Seeing Beyond the Kernel in Stage-Aware NVFP4 Attention

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 1 author reply, 1 reviewer follow-up, chair report and decision. The parent of the author reply and other referenced exchanges are absent

[Manuscript](https://openreview.net/pdf?id=3aVpu9xxJQ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=3aVpu9xxJQ) · [Chair](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=4UbglfqbzZ) · [Reject](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=56GQf1Dsiu)

## A quality failure changes size when the reference is repaired

All four reviewers saw a 36-point passage retrieval loss on Llama-3.1-8B-Instruct in Table 2 (p. 7). One also noticed that uncompressed Llama got only 10.58 on TriviaQA. That observation changed how to interpret the loss. In the [authors’ corrected LongBench-E comparison](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=kiUaSXkyBL), BF16 scores 91.85 on TriviaQA, and passage retrieval changes from 99.67 to 98.33 under compression. Both original arms moved drastically. The 13-task means of the replacement table check out at 54.44 and 53.90. The preserved reply does not identify the precise evaluation defect.

The engineering claim has separate evidence. ARGUS splits decisions about computation and storage. In prefill, fixed offsets center queries and keys before quantization. The correction in Eq. 5 preserves full-precision softmax probabilities. Values need a second packing axis for single-token appends. At decode, cache blocks are converted to BF16 as loaded (§3, pp. 3–6 and Appendix B, p. 17). Table 4 (p. 9) gives a particularly useful negative result. With the same compressed cache, 4K decode runs at 2.04× baseline speed in BF16 and only 0.62× with NVFP4 arithmetic. This finding is specific to the implementation and RTX 5090. Appendix H (pp. 23–27) gives conditions for transfer to other devices.

## Four ways to interrogate one table

- [16hD](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=RLl3xbzsVI) flagged the abnormal BF16 baseline, requested matched serving comparisons, calibration specifics, broader scale and separation of existing techniques from new work. The [authors](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=kiUaSXkyBL) report four matched Transformers runs and a separate two-way SGLang test. The corrected quality table addresses the initial anomaly. The review’s suggestion that 4over6 accounts for most reconstruction improvement conflicts with Table 5 (p. 9). Centering already brings MSE from .012553 to .003569 before 4over6 reaches .003051.
- [i6ND](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=5wlb1QoH9S) wanted stage-specific quality attribution, fixed-center transfer and longer generations. Figure 6 and Appendix F (pp. 21–23) in the archived version cover 4,096 output tokens. At 16K input, speedup falls from 1.27× to about 1.20×. The separate 64K RULER loss of 82.83 to 77.61 stands. The reply does not isolate the responsible stage.
- [ej2H](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=MkU3gcn5rK) asked for KV-only serving, calibration and mask sensitivity, matched centering timings, paired uncertainty and clarification of the AIME25 arithmetic. The [reviewer](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=b2shdSUFrS) stayed positive after additional tests. One reproducibility question remains visible. Table 1’s 67.75% BF16 accuracy cannot arise from 240 binary responses as specified in Table 6 (pp. 6, 18). It implies 162.6 successes.
- [oUDu](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=vSl5TiYyc0) separated the effect of using offline centers from sparsifying them and pressed for absolute latency at the headline 128K input. The [reply](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=kiUaSXkyBL) gives a useful adjacent test on Qwen3-8B at 64K. Cache compression alone yields 1.04× against 1.62× for full ARGUS. This does not establish how much of the 2.40× result on Qwen3-4B at 128K comes from prefill. Dense and sparse centering after 4over6 differ by just .000026 MSE.

## Transfer

Keep the stage ablation and retire the original retrieval collapse. The [chair](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=4UbglfqbzZ) still found accuracy, distinctiveness, usability and direct comparison with strong serving baselines insufficient. Quantify each claimed gain against the same control on the same request, including the task that motivated deployment.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [16hD](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=RLl3xbzsVI) | 60 | substantive | Flags the unexpected BF16 result and asks for serving conditions before attributing gains. No second check in view. |
| [i6ND](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=5wlb1QoH9S) | 60 | mixed | Separates stage attribution and transfer. Some requested generation evidence is already in the archived appendix, whose revision timing matters. |
| [ej2H](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=MkU3gcn5rK) | 70 | substantive | Checks the AIME arithmetic and requests paired uncertainty alongside a KV-only serving comparison. Responds to the clarifications. |
| [oUDu](https://openreview.net/forum?id=3aVpu9xxJQ&noteId=vSl5TiYyc0) | 70 | substantive | Distinguishes sparsification from moving centering offline and asks for absolute time at the actual headline length. The nearby run answers only part. |

<!-- checked pages=1-27 reviews=all discussion=all -->
