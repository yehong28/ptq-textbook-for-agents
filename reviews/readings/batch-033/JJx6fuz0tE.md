# DVD — Dynamic Vector Decoding for Efficient MLLM-based Perception

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=JJx6fuz0tE#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=JJx6fuz0tE) · [Chair](https://openreview.net/forum?id=JJx6fuz0tE&noteId=EaPcOpy7UN) · [Reject](https://openreview.net/forum?id=JJx6fuz0tE&noteId=oemejeXdeq)

## The easiest code to reconstruct may be hard to predict

DVD trains one vector quantizer for normalized 2D geometry and unscaled 3D boxes. Flattening a 3D center, size and rotation yields 15 numbers. Padding and downsampling by two produce eight vocabulary tokens. A bidirectional nearest-point loss adds geometric supervision to sequence and quantization losses (pp. 4–6, Equations 1–4). A fine-tuned multimodal model emits these discrete codes and a separate decoder reconstructs the output. That separation makes two evaluations essential.

The shortened training comparison on SUN-RGBD (pp. 8–9, Table 8, p. 14) gives 37.5 AP3D@15 for text versus 34.1 for DVD, with 74 versus eight tokens and 4,165 versus 499 ms. The [new latency breakdown](https://openreview.net/forum?id=JJx6fuz0tE&noteId=ua23rWL48H) reports different totals of 5,493 and 620 ms, including 7.4 ms for DVD detokenization. Both support savings in autoregressive decoding. Keep the runs separate.

## Ask what each comparison holds constant

[AMXN](https://openreview.net/forum?id=JJx6fuz0tE&noteId=MudEmheg7o) points out that a fixed decoder with eight tokens from 4,096 entries still has finitely many outputs. The reviewer asks for per-parameter scalar calibration and independent evaluation of quantization and prediction. In the [reply](https://openreview.net/forum?id=JJx6fuz0tE&noteId=LKj3rLEWni), calibration improves reconstruction from 89.78 to 96.18 AP3D@15. End-to-end scores move only from 23.5 to 25.1, behind DVD at 33.7. The coding bottleneck alone cannot explain this gap. Mask reconstruction likewise changes with budget. Choosing the best of 64, 128 or 256 points per mask reaches 90.1 cIoU at 94.7 points on average versus 84.8 with 64. This is an oracle reconstruction test. [AMXN’s follow-up](https://openreview.net/forum?id=JJx6fuz0tE&noteId=du7afV0Bq2) presses on generalization. With outdoor training excluded, KITTI reconstruction beyond 35 meters falls from 83.6 to 26.8. [Adding nuScenes without KITTI](https://openreview.net/forum?id=JJx6fuz0tE&noteId=rphd6nERH9) restores 77.1.

[6ogY](https://openreview.net/forum?id=JJx6fuz0tE&noteId=uUthzybLWl) asks whether sharing and geometric supervision improve downstream predictions. The [initial ablation](https://openreview.net/forum?id=JJx6fuz0tE&noteId=RSyHgJ0lSZ) gives 31.8 to 33.7 AP with geometric loss. The [follow-up](https://openreview.net/forum?id=JJx6fuz0tE&noteId=RrCDmioeKY) recognizes that splitting a fixed vocabulary three ways reduces each task’s accessible capacity. With [4,096 entries per task](https://openreview.net/forum?id=JJx6fuz0tE&noteId=MXnRd9UQMP), separate codebooks still trail the shared one downstream by 2.4 AP for boxes in 3D and 3.4 cIoU for masks. The authors also explain that two tables label calibrated and original scalar results differently. A later [reviewer comment](https://openreview.net/forum?id=JJx6fuz0tE&noteId=rUYrzFXNR0) speaks from the authors’ perspective and the [authors flag a mistaken reply](https://openreview.net/forum?id=JJx6fuz0tE&noteId=nYulXizR7C). It supplies no reliable assessment update or proof of AI use.

[gD3h](https://openreview.net/forum?id=JJx6fuz0tE&noteId=uwW6FSk15c) spots reversals across model sizes and asks about lost general capabilities. In the [authors’ evaluation](https://openreview.net/forum?id=JJx6fuz0tE&noteId=8znmRbWzVN), DVD-8B drops from the Qwen checkpoint’s 88.6 to 70.2 on MMBench despite added general QA examples. Training mix and representation remain entangled.

## What survives

The [chair](https://openreview.net/forum?id=JJx6fuz0tE&noteId=EaPcOpy7UN) credits shorter outputs but cites these limitations in recommending [rejection](https://openreview.net/forum?id=JJx6fuz0tE&noteId=oemejeXdeq). Match total storage and per-task access in separate controls, then test each at reconstruction and generation. Authors disclose AI help with drafting, editing, translation and writing proofs (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gD3h](https://openreview.net/forum?id=JJx6fuz0tE&noteId=uwW6FSk15c) | 60 | substantive | Cross-checks scale reversals and requests a general-capability test. Comparisons against larger specialist models do little to identify the representation effect. |
| [AMXN](https://openreview.net/forum?id=JJx6fuz0tE&noteId=MudEmheg7o) | 70 | substantive | Derives the finite output constraint and requests calibrated scalar reconstruction separately from prediction. The measured mask score is an empirical reference whose value can vary with the codec. |
| [6ogY](https://openreview.net/forum?id=JJx6fuz0tE&noteId=uUthzybLWl) | 60 | substantive | Separates total from per-task capacity in follow-up and catches inconsistent baseline labels. A later mistaken author-perspective reply makes the final judgment unclear. |

<!-- checked pages=1-19 reviews=all discussion=all -->
