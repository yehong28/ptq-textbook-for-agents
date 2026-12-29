# HashPose — Memory-Efficient Human Pose Estimation via Progressive Hash Codes

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix G. Some table and chart labels are interleaved. Separately mentioned code, models and evaluation tools were outside this manuscript reading | Reviews: 4/4 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · P4M6TkaU7Q](https://openreview.net/pdf?id=P4M6TkaU7Q) · [Reject](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=cPJir1gtUe)

## What shrinks, and by how much

This adjacent representation study replaces a dense spatial prediction head with per-coordinate binary decisions. A pooled classification backbone feeds parallel sigmoid outputs [Eq. 2](https://openreview.net/pdf?id=P4M6TkaU7Q#page=5). Progressive refers to the refinement encoded in successive bits and position/entropy loss weights. The network does not have to stop computation after an easy prefix. [Table 2](https://openreview.net/pdf?id=P4M6TkaU7Q#page=8) shows the practical trade on COCO validation at 256 × 192 without extra processing. HashPose-L beats HRNet-W48 by 1.9 points at AP50 but trails by 0.7 at AP75 and 0.9 in AP.

Rebuild [Appendix C](https://openreview.net/pdf?id=P4M6TkaU7Q#page=14) for **one person crop**. Seventeen 64 × 48 heatmaps in FP32 occupy 208,896 bytes. Seventeen pairs of six BF16 logits occupy 408 bytes. With the paper’s 20% allowance these become 244.8 **KiB** and 0.478 **KiB**. The ratio before rounding is 512, falling to 256 for a BF16 heatmap. [Appendix E](https://openreview.net/pdf?id=P4M6TkaU7Q#page=15) instead says the default grid is half input resolution, which would require seven bits per axis here. The formula uses quarter resolution. State which head was actually timed.

## How a productive objection develops

- [uPDs, 4](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=3G5m9PGWNW) catches the units, mixed precision, detector boundary, fine-detail loss and apparent tension between label smoothing and sharpening. [The first response](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=UW0clqKFcf) supplies a batch of 1,024 and excludes detection from timing. [The reviewer returns](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=3LB9eStHJf) to ask why that batch corresponds to deployment. It need not represent a thousand people in a single frame, but [p. 13](https://openreview.net/pdf?id=P4M6TkaU7Q#page=13) reports an **effective** batch via gradient accumulation. That cannot establish simultaneous residency. [The second reply](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=7KYZd2Koo0) concedes the conflation and gives a batch-one 4K illustration. The proposed early smoothing and later sharpening story needs trajectories or a factorial test. [Table 3](https://openreview.net/pdf?id=P4M6TkaU7Q#page=8) adds them sequentially in the ablation, with 2.8 AP75 points from smoothing and 0.6 from sharpening.
- [MNtu, 4](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=nRwOCT68CF) requests the same backbone and postprocessing, full metrics, unoptimized latency and a parameter explanation. [The first answer](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=pJN1Yt6yXU) attributes size to ConvNeXt-v2 and reports **6.7 to 1.7 ms** for HashPose-T with TensorRT. [MNtu maintains the score](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=bVaPZ4DXZX). [The defense](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=tYv3HN2RJG) recasts this as a request to sweep all backbones. A single matched swap would address attribution.
- [5Xfc, 4](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=h0agVF6SP4) additionally flags different GPUs, unknown box files, XT parameter counts, GroupPose, whole-model memory, training implied by modularity and disproportionate space for bounds. [The response](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=hBYqxzi5A0) clarifies compatibility and defends best-system comparisons. It leaves several details unresolved, particularly the box protocol and peak memory. GPU class alone cannot certify implementation fairness.
- [dayx, 6](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=hF752izK4D) asks about unstable low bits, occlusions and mobile joints. [The answer](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=G4iMiblWfY) cites overall COCO performance. A mean over varied examples cannot identify accuracy on the difficult slice. The scale-dependent ankle example in [Appendix F](https://openreview.net/pdf?id=P4M6TkaU7Q#page=15) also cannot turn an aggregate AP gap into a uniform pixel error.

[The authors’ final argument](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=JBEn9pMWLX) retains logarithmic scaling. [The chair](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=BOi1qYuWO2) credits novelty and rejects on attribution and completeness.

## Two independent checks

The [uniqueness argument](https://openreview.net/pdf?id=P4M6TkaU7Q#page=3) permits relabeling left and right bits while preserving prefix geometry. The no-unused-code condition also fails on a non-square 64 × 48 grid with 4,096 possible words and only 3,072 positions. [Eq. 1](https://openreview.net/pdf?id=P4M6TkaU7Q#page=5) assigns a first-bit error one quarter of the axis length, yet flipping that bit alone moves the decoded cell half an axis. Separate quantization error with correct predictions from errors caused by wrong bits.

Keep the compact head. Match detector boxes, backbone, postprocessing, compiler and dtype, measure live memory and latency versus people per frame, then ask what remains at the precision the application needs.

[Appendix G](https://openreview.net/pdf?id=P4M6TkaU7Q#page=16) limits disclosed LLM assistance to writing, editing or formatting.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 5Xfc](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=h0agVF6SP4) | 70 | substantive | Checks detector protocol, the smallest parameter count and differing GPU sources. The possible box-induced shift is a concern, not a measured cause here. |
| [Reviewer MNtu](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=nRwOCT68CF) | 60 | substantive | Requests a clean representation swap and obtains the unoptimized runtime. Follow-up is brief and supplies no new analysis. |
| [Reviewer uPDs](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=3G5m9PGWNW) | 80 | substantive | Independently reconstructs the unit error and interrogates batch size after the answer. Equating batch with simultaneous crowd size is too restrictive. |
| [Reviewer dayx](https://openreview.net/forum?id=P4M6TkaU7Q&noteId=hF752izK4D) | 50 | mixed | Links low-bit errors to joint and occlusion tests. Accepts the memory headline without checking units. |

<!-- checked pages=1-16 reviews=all discussion=all -->
