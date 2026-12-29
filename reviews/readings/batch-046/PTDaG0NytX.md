# Optimized Minimal 4D Gaussian Splatting

Coverage | Paper: pp. 1–15, all extracted text including references, through Appendix A and Table 8. External videos and the linked rebuttal gallery were outside the archived text | Reviews: 3/3 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · PTDaG0NytX](https://openreview.net/pdf?id=PTDaG0NytX) · [Reject](https://openreview.net/forum?id=PTDaG0NytX&noteId=k39ib923Im)

## What the method buys

The authors want to compress a trained dynamic scene without learning its geometry from scratch. [Eq. 1, p. 5](https://openreview.net/pdf?id=PTDaG0NytX#page=5) multiplies accumulated image-plane gradient norms by a **signed** sum of time derivatives. Flicker cancels, but a consistently negative trend also ranks differently from an equally large positive one. Try ranking by the magnitude of the signed sum. After optimizing the survivors, [Eqs. 2–5, p. 6](https://openreview.net/pdf?id=PTDaG0NytX#page=6) retain points above either marginal cutoff, cluster within space-time cells and learn weighted positions and color. Other attributes come from the maximum-weight member. Check the sign convention before implementation. As extracted, a positive λ in Eq. 3 rewards greater color distance. [Section 4.4](https://openreview.net/pdf?id=PTDaG0NytX#page=7) keeps means full precision, fits time-conditioned networks and codes 3D then temporal attributes via subvector quantization, Huffman and LZMA.

[Table 1](https://openreview.net/pdf?id=PTDaG0NytX#page=7) gives an impressive conversion on N3DV at 1352 × 1014. Real-Time4DGS goes from 2,087 to 3.61 MB, 57 to 246 FPS and 31.96 to 31.80 dB. GIFStream gets 31.75 dB at 10 MB but better LPIPS, 0.051 against 0.059. [Tables 2–3](https://openreview.net/pdf?id=PTDaG0NytX#page=8) restrict Bartender to the first 65 frames and use an in-house FreeTimeGS implementation whose large version **slows** from 129 to 91 FPS after compression. [Table 4](https://openreview.net/pdf?id=PTDaG0NytX#page=9) reports out-of-memory for attribute compression alone on the dense original. Separating sampling and pruning improves 31.68 to 31.80 dB at 3.61 MB.

## Three different tests of generality

[3wjx](https://openreview.net/forum?id=PTDaG0NytX&noteId=JD75sUhaDG) proposes making portability the contribution given the familiar ingredients. Can one avoid tuning by scene, transfer to another model and replace temporal sensitivity with motion detection? The [reply](https://openreview.net/forum?id=PTDaG0NytX&noteId=ZIpkNhYQ9A) gives a 5.75–2.09 MB curve, relabels the published L point M and reports fixed settings within each dataset. [Appendix A.2](https://openreview.net/pdf?id=PTDaG0NytX#page=13) confirms different sampling rates across datasets and backbones. The [flow substitution](https://openreview.net/pdf?id=PTDaG0NytX#page=14) loses badly despite using more bytes, 27.19 versus 31.60 dB, and [STG](https://openreview.net/forum?id=PTDaG0NytX&noteId=0C7Al7FjDR) drops from 200 to 24.38 MB with a 0.28 dB loss. [3wjx accepts the answer](https://openreview.net/forum?id=PTDaG0NytX&noteId=A1cW6OoIzr), [acknowledged by the authors](https://openreview.net/forum?id=PTDaG0NytX&noteId=u4sYCewNoN). The exact 4 to 8 change comes from the [authors’ recap](https://openreview.net/forum?id=PTDaG0NytX&noteId=c08Wu5FcbY). The reviewer confirms intent to adjust.

[jaTu](https://openreview.net/forum?id=PTDaG0NytX&noteId=yinJSakFLk) asks for long, fast scenes, initialization and resource costs. The [reply](https://openreview.net/forum?id=PTDaG0NytX&noteId=ZTpFXg4Dst) confirms a pretrained all-frame representation, with aggressive sampling early, leaving peak memory open. The [first new table](https://openreview.net/forum?id=PTDaG0NytX&noteId=Fcr7ElIDzp) reveals a failure of the base model on dancing and a 30.34 to 28.31 dB loss for FTGS there. [jaTu checks the losses](https://openreview.net/forum?id=PTDaG0NytX&noteId=xPW3DioXzq) and questions MeetRoom as a motion stress test. The [second reply](https://openreview.net/forum?id=PTDaG0NytX&noteId=DsdEyMrKFT) increases FTGS MLP training from 5,000 to 12,000 steps and substitutes Cinema for the dancing clip, citing incompatible training implementations.

Compare the [updated rows](https://openreview.net/forum?id=PTDaG0NytX&noteId=ulkC2q0JNo) with the first table. Bartender FTGS-L recovers from 30.51 to 32.08 dB against a 32.14 reference, but 592,571 points become 1,235,010 and 11.41 MB becomes 23.38. Flame Salmon improves from 29.28 to 29.95 dB while shrinking from 12.20 to 7.18 MB. Both results are interesting. Neither isolates the effect of more optimization.

[ZNMV](https://openreview.net/forum?id=PTDaG0NytX&noteId=HPFqp9ahSZ) requests diverse baselines, duration, stability curves, differentiability and timing. ADC-GS already appears in Table 1. The [response](https://openreview.net/forum?id=PTDaG0NytX&noteId=CgaWhb2YXL) shows staged quantization improves 31.57 to 31.80 dB near 3.6 MB, an endpoint rather than a convergence trace. Merging is baked in before rendering, though the claim of full differentiability needs explanation for the discrete representative choice. [RTX 4090 timing](https://openreview.net/forum?id=PTDaG0NytX&noteId=udyLdoFnBq) adds 45.17 minutes to 155.05 minutes of pretraining, including 16.35 minutes of gradient computation, then about eight seconds to decode once.

## What to carry forward

The [chair](https://openreview.net/forum?id=PTDaG0NytX&noteId=kP4ijnB51G) accepts several local answers but questions test substitution, cites 1,200-frame ENeRF sequences and asks for time to comparable quality. The changed test set creates uncertainty about transfer. It does not establish intentional selection. Keep failed rows visible, rerun the same scenes with fixed point sets at both step counts, then independently sweep bytes. A reviewer can accept the practical improvement while asking which change caused it.

[Appendix A.1](https://openreview.net/pdf?id=PTDaG0NytX#page=12) discloses LLM help with manuscript wording and proofreading. This says nothing about review authorship.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 3wjx](https://openreview.net/forum?id=PTDaG0NytX&noteId=JD75sUhaDG) | 70 | substantive | Turns novelty into a concrete transfer test, suggests a motion proxy and responds to the new evidence. Gives no check of the changing byte budgets. |
| [Reviewer jaTu](https://openreview.net/forum?id=PTDaG0NytX&noteId=yinJSakFLk) | 80 | substantive | Re-examines several new rows against their respective starting models and challenges the motion label. No judgment on the second revision is archived. |
| [Reviewer ZNMV](https://openreview.net/forum?id=PTDaG0NytX&noteId=HPFqp9ahSZ) | 60 | substantive | Distinguishes staging stability, rendering and merging costs. Includes an already listed baseline and leaves the endpoint evidence unevaluated. |

<!-- checked pages=1-15 reviews=all discussion=all -->
