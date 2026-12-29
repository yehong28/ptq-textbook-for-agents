# Transformer-FSQ — Discrete Latents for Extreme KV-Cache Compression

Coverage | Paper: pp. 1–42 of 42 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=YvrtNbSjDZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=YvrtNbSjDZ) · [Chair](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=cSf2pdoWXT) · [Reject](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=lIbRVgNS6q)

## Which cache and which model earned the result?

Transformer-FSQ learns one packed vector per token per layer, shared by every key and value head. With four bits per coordinate and no token scales, a fixed budget can carry four times the coordinates of an FP16 latent. Linearity lets attention pool codes before value projection. Position-dependent rotation requires reconstructing keys for every cached position on each decode step (pp. 4–6). The authors initialize from residual principal directions and ridge regression, then tune only the inserted parameters (pp. 19–21).

The strongest controlled evidence is at 80 bytes per token per layer on Qwen3-0.6B (Tables 2 and 7, pp. 9, 29). Training with rounding scores 0.182 RULER versus 0.144 for applying it afterward at the same width. The 16-bit control scores 0.001 at one quarter the width. Min–max scores 0.153 with fewer coordinates because it stores metadata. The underlying model scores about 0.72. At 32× on 8B, Table 15 (p. 39) shows 0.50 overall against 0.92 uncompressed, with perfect retrieval on the first single-key task but zero on one multikey task.

## Three interventions that changed the interpretation

[nH4H](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=CLaZlUt1Bj) aligns the throughput and quality tables. The submission’s 1.7B speedup of 2.02× occurs at 409.6× compression, where RULER rounds to zero (pp. 36, 38). The reviewer asks for serving measurements, low-precision accumulation checks and a hybrid with directly stored quantized keys. [The reply](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=N1vi368I5R) reports a negative result at 8× on 0.6B, 0.145 versus 0.557. The 4× comparison used an over-budget proxy. An improved kernel raises 1.7B speed to 1.34× native at 32×, with 0.26 RULER. At 32k the authors report a batch limit of 256 versus eight. The reviewer [raises the rating](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=NAyMTq4IZV).

[Wfe3](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=07iUaGxeLp) asks whether the grid deserves credit, given the costs of recovery training and decode. The [authors](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=2031IRVURx) retain learned projections and substitute HIGGS. The FSQ advantage at 256 bytes is 0.4 points with an interval of −5 to +6. This leaves grid superiority unresolved. AQUA-KV wins near 4×. Muon loses to AdamW. Offloading remains untested. Eviction leads on non-needle tasks, and MATH-500 falls to 19.4% at 12× versus 55.4% uncompressed and 17.0% with PyramidKV. Wfe3 [holds the score](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=EeSKOkk1AQ) without specifying why, despite a [request for detail](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=ZZgqFC39by).

[wRXh](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=QBGOSIBdol) spots a mismatch between half-precision capacity projections and float32 evaluations. Appendix A (p. 16) attributed a BF16 collapse to quantizer boundaries. [The response](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=KXsHR0Ndsi) instead diagnoses inconsistent rounding of rotary tables and reports 0.22 restored, BF16 agreement in 28 of 32 groups, longer-context tests and a limited baseline sweep. The 3.8M aggregate capacity remains projected. After [renewed scrutiny of VecInfer](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=imVl7xJ6bP), the authors [vary grouping and calibration](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=7XIcyTzzKS) and [restore exact prefill](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=HqWCLLh8F3). At 322 bytes VecInfer reaches 0.055 versus 0.383 for FSQ at 341 bytes. These are nearby budgets.

## Keep a complete row for every claim

The [revision](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=F7xs1eR560) and [late supplement report](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=FViYlA81ov) extend the archived manuscript. The supplement itself is outside this extraction. At 8× on 8B, replacing tanh with clipping and fitting initialization to keys and values yields 83.3% and 85.1% versus 66.4%, with less training and a different decoding path. The [chair](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=cSf2pdoWXT) rejects borrowing speed or capacity from a different configuration. The chair’s claim that reasoning went untested overlooks the MATH-500 reply. A decisive row would measure retrieval, task quality, peak memory and latency together on that same checkpoint and kernel.

Page 10 discloses AI assistance with the stacking experiment’s design, fused kernel implementation, evaluation, figures and editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [nH4H](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=CLaZlUt1Bj) | 70 | substantive | Checks whether useful accuracy and throughput coexist and proposes a concrete hybrid. The upward revision gives no breakdown of which tests changed the judgment. |
| [Wfe3](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=07iUaGxeLp) | 60 | substantive | Suggests a learned-projection comparison and a task needing distributed information. The original paper already included one eviction competitor, and the follow-up gives little detail. |
| [wRXh](https://openreview.net/forum?id=YvrtNbSjDZ&noteId=QBGOSIBdol) | 80 | substantive | Reprices the proposed device under float32, checks disparate tasks and singles out VecInfer again after other tests. The prediction that float32 was necessary fails after the reported rotary-table fix. |

<!-- checked pages=1-42 reviews=all discussion=all -->
