# COMPACT — A Unified Framework for Multimodal Split Learning with Compressed Activations

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7nJpaxcCEv#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7nJpaxcCEv) · [Chair](https://openreview.net/forum?id=7nJpaxcCEv&noteId=qEzgFP0O2C) · [Reject](https://openreview.net/forum?id=7nJpaxcCEv&noteId=78PJy4L7RZ)

## What made the winner win?

COMPACT freezes image patch projection and text embedding on each client, sends compressed activations and de-identified supervision to a trusted server, and trains the connector and low-rank language adapters there (pp. 3–5, 15). Seven compressors share this interface across four vision-language models in a one-epoch medical question-answering study. In Table 1 (p. 6), four-bit per-tensor uniform quantization leaves Qwen’s MedXpert accuracy close to baseline but cuts PaliGemma’s from 18.22% to 3.34%. Blockwise NormalFloat looks consistently strong. Its nominal four bits cost 4.39 with metadata (Table D.1, p. 18).

[cvWs](https://openreview.net/forum?id=7nJpaxcCEv&noteId=gxSfnk3KId) catches the missing comparison. The preferred method changed both the levels and the number of values sharing the scale. Proposition 3 (pp. 25–26) compares worst-case error bounds for **uniform** quantizers with exact metadata. It cannot single out NormalFloat.

In the [matched control](https://openreview.net/forum?id=7nJpaxcCEv&noteId=tV1sYFsfFu), moving from tensor-wide to 64-value blocks takes uniform quantization on PaliGemma from 20.80% to 36.43% mean accuracy. Blockwise NormalFloat scores 35.99%. Even tensor-wide Lloyd–Max scores 35.96%. NormalFloat uses more levels effectively yet often ties uniform on the task. The [complete factorial table](https://openreview.net/forum?id=7nJpaxcCEv&noteId=gcUjXLRFrZ) includes a fourth backbone absent from that reply. On DeepSeek, blockwise uniform scores 35.81% versus 37.13% for NormalFloat. The chair’s half-point summary fits only the first three. These are single-seed comparisons.

## What made the losers lose?

[cvWs](https://openreview.net/forum?id=7nJpaxcCEv&noteId=gxSfnk3KId) and [srKy](https://openreview.net/forum?id=7nJpaxcCEv&noteId=sAnUTJFPjW) ask whether a random reconstruction layer ahead of a largely frozen network doomed the learned compressors. Proposition 1 (pp. 8, 23–24) analyzes initial misalignment and recovery under a linear quadratic model. The [direct test](https://openreview.net/forum?id=7nJpaxcCEv&noteId=CRrElVRh9G) extends Qwen FSQ training to two epochs and mean accuracy moves from 10.13% to 9.61%. Calibrate the decoder first on 10% of samples, then train for the original epoch, and it reaches 44.62%. All eight method–backbone pairs recover 18.41–35.42 points. [Calibration costs](https://openreview.net/forum?id=7nJpaxcCEv&noteId=tV1sYFsfFu) range from 13.93 to 24.68 V100 minutes. Drift can flag disastrous initializations while poorly ranking viable candidates.

srKy also requests heterogeneous clients and stratified correlations. The [reply](https://openreview.net/forum?id=7nJpaxcCEv&noteId=CRrElVRh9G) adds five-client Dirichlet splits and finds one near-zero positive exception for four-bit MedXpert image drift. [srKy supports weak acceptance](https://openreview.net/forum?id=7nJpaxcCEv&noteId=XRW2QEISW2). The [authors](https://openreview.net/forum?id=7nJpaxcCEv&noteId=ITos2ldi3C) acknowledge that natural institutional splits remain untested.

## Name the constraint that makes the benchmark relevant

[XkAv](https://openreview.net/forum?id=7nJpaxcCEv&noteId=LgDcLSSvKH) notes cheaper token IDs, potential leakage, frozen vision adaptation and prior art. The [reply](https://openreview.net/forum?id=7nJpaxcCEv&noteId=3WTDEIbHPF) states a policy against sharing input prompts, acknowledges the lack of formal privacy and demonstrates server-side vision adaptation. The [timing correction](https://openreview.net/forum?id=7nJpaxcCEv&noteId=tV1sYFsfFu) resolves conflicting captions on pp. 29–30. BF16 versus four-bit took 32.7 versus 32.3 hours co-located. The 230.3 versus 68.0 hour constrained-link comparison is simulated. The 98.5% on p. 8 is relative performance retained.

The [chair](https://openreview.net/forum?id=7nJpaxcCEv&noteId=qEzgFP0O2C) rejects after the controls weakened the headline. The durable result is how strongly the comparison depends on granularity and decoder preparation. Cross those factors before ranking compressors.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [srKy](https://openreview.net/forum?id=7nJpaxcCEv&noteId=sAnUTJFPjW) | 70 | substantive | Suggests decoder initialization as a confound with the frozen backbone and revisits the experiment after receiving the control. |
| [cvWs](https://openreview.net/forum?id=7nJpaxcCEv&noteId=gxSfnk3KId) | 70 | substantive | Finds the comparison changes both the number of levels and scale-sharing granularity. The theorem alone cannot separate them. |
| [XkAv](https://openreview.net/forum?id=7nJpaxcCEv&noteId=LgDcLSSvKH) | 60 | substantive | Prices the simpler token-ID alternative and questions applicability with frozen vision components. A policy constraint limits the first comparison. |

<!-- checked pages=1-30 reviews=all discussion=all -->
