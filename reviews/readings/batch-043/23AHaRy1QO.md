# Efficient Fine-tuning with Decomposed Foundation Model
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 5 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=23AHaRy1QO) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=23AHaRy1QO&noteId=8njmuXviCw)

## Which 65B model fits?

The goal is to fit an adaptation job by shrinking the frozen foundation model itself. [Sections 2.1–2.2](https://openreview.net/pdf?id=23AHaRy1QO#page=2) take 256 downstream calibration examples, factor XXᵀ = SSᵀ, truncate the SVD of WS and absorb the inverse transform. The last r components **among those kept** initialize trainable adapters. The earlier components remain frozen. [Sections 2.3–2.6](https://openreview.net/pdf?id=23AHaRy1QO#page=4) score retained squared singular energy, then greedily remove rank in chunks of 32 according to energy lost per memory saved, with an outlier multiplier. Offline caching and selective loading avoid materializing all original weights on the training GPU.

The distinction between settings is decisive. [Table 1](https://openreview.net/pdf?id=23AHaRy1QO#page=6) has 357M trainable parameters on both sides, 65.29B versus 55.49B total and arithmetic scores of 78.71 versus 80.84. The latter retains 85%. The [24 GB claim](https://openreview.net/pdf?id=23AHaRy1QO#page=9) instead retains **55%**, giving 76.56 in [Figure 7](https://openreview.net/pdf?id=23AHaRy1QO#page=18), 2.15 points below QLoRA. Table 4's batch-two memory of 23.37 versus 36.34 GB and time of 424.5 versus 637.9 minutes are A800 measurements. The 4090 run is reported separately at 15.9 hours. [Table 9](https://openreview.net/pdf?id=23AHaRy1QO#page=17) measures 33B on that consumer card. A teaching example should pair quality and resources at the same retention and device.

## Review tests and responses

- [ZfCd](https://openreview.net/forum?id=23AHaRy1QO&noteId=V3Bq585SfE) asked whether compression removes distracting directions, whether discarded components aid adaptation, and how much large-model preparation and calibration choice matter. The [answer](https://openreview.net/forum?id=23AHaRy1QO&noteId=t7YKeaWQr9) gives about 1.5 hours for decomposition and search at 65B/70B, and 85.65–87.11 over three Qwen calibration draws. Fixing one draw makes runs repeatable without removing this uncertainty. The regularization story remains conjectural. [Table 3](https://openreview.net/pdf?id=23AHaRy1QO#page=8) shows just .38 points for tail initialization versus 5.30 for the search. At 85% retention [Table 13](https://openreview.net/pdf?id=23AHaRy1QO#page=18) reports .52 standard deviation on 7B. A paired comparison needs uncertainty on the *difference*.
- [mCwb](https://openreview.net/forum?id=23AHaRy1QO&noteId=ZVJf8zKez4) pressed on what WS, layer position, starred adapters, repeated scoring, caching and memory savings mean. The [clarification](https://openreview.net/forum?id=23AHaRy1QO&noteId=SY0TIWsoe6) identifies block depth, initial versus updated factors, seconds for search over cached spectra and reduced frozen storage. SVD results can be reused across budgets for the same calibration. A changed downstream distribution changes the matrix being decomposed.
- [LY5k](https://openreview.net/forum?id=23AHaRy1QO&noteId=q8Q7ZUlEDI) asked for alternative adaptation methods and more difficult math. The [reply](https://openreview.net/forum?id=23AHaRy1QO&noteId=4Ik2yDFMwM) adds [LoftQ](https://openreview.net/pdf?id=23AHaRy1QO#page=10), 76.05 to 75.55, and [MATH-500](https://openreview.net/pdf?id=23AHaRy1QO#page=16), 4.80 to 6.80 on Llama-2 13B but 36.3 to 36.0 on Qwen. Compatibility is plausible, with memory at matched LoftQ quality still missing.
- [QxzS](https://openreview.net/forum?id=23AHaRy1QO&noteId=n8gBdYQgyS) isolated inherited SVD-LLM machinery, asked for pseudocode and competing weight compression or offloading, and disputed savings. The [reply](https://openreview.net/forum?id=23AHaRy1QO&noteId=F23GigVEDl) correctly reports 22.4–36.1% measured savings at the more aggressive setting. No matched pruning or offloading trial follows. The [added pseudocode](https://openreview.net/pdf?id=23AHaRy1QO#page=14) admits further checks. It states smallest qualifying rank in prose but uses argmax, omits the per-layer floors in Eq. 5 and uses 1 + ηα instead of α. The procedure is a heuristic even when single-matrix reconstruction is exact at its optimum.

The [revision summary](https://openreview.net/forum?id=23AHaRy1QO&noteId=4SJV0CMIcl) and [request for follow-up](https://openreview.net/forum?id=23AHaRy1QO&noteId=zXKG9NwxBQ) precede a [chair assessment](https://openreview.net/forum?id=23AHaRy1QO&noteId=CEKXWX5NXF) that credits memory savings but rejects on breadth and unmatched baselines. Correct the chair's description of fewer updated parameters. The central saving is frozen storage. [Appendix A](https://openreview.net/pdf?id=23AHaRy1QO#page=13) discloses author use of LLMs for writing polish only. This says nothing about reviewer provenance.

## A useful control

Hold the reconstructed initial matrix fixed. Rotate which retained components are assigned to the trainable branch while putting the complement into the frozen factors, matching rank and quantization error. Compare head, tail and randomly chosen subspaces on fresh calibration draws. This tests whether tail directions are privileged for adaptation independently of preserving the original function better at step zero.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [ZfCd](https://openreview.net/forum?id=23AHaRy1QO&noteId=V3Bq585SfE) | 60 | substantive | Distinguishes calibration sample identity from sample count and asks about the adapter tail. Conflates hardware evidence and quality settings. |
| [mCwb](https://openreview.net/forum?id=23AHaRy1QO&noteId=ZVJf8zKez4) | 60 | mixed | Separates frozen, activation and gradient memory and asks about repeated scoring costs. Several notation questions are resolved by reading the product WS. |
| [LY5k](https://openreview.net/forum?id=23AHaRy1QO&noteId=q8Q7ZUlEDI) | 50 | mixed | Requests LoftQ and MATH and elicits both experiments. The requested evidence does not specify a memory-matched comparison. |
| [QxzS](https://openreview.net/forum?id=23AHaRy1QO&noteId=n8gBdYQgyS) | 70 | substantive | Separates weight storage from other training costs and develops a concrete competing approach. Confuses the covariance with its factor and underestimates reported savings. |

<!-- checked pages=1-19 reviews=all discussion=all -->
