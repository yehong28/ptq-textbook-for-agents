# MedQuanBench — Quantization-Aware Analysis for Efficient Medical Imaging Models

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 10 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eqG8h5Ztq0#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=eqG8h5Ztq0) · [Chair](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=0SYNe7b7wP) · [Reject](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=uw3c6kIERv)

## When does architecture change the right quantization unit?

MedQuanBench tests whether post-training recipes transfer to 3D segmentation, where large activations can be concentrated in space within a channel. An output for a pointwise convolution sums over channels at one spatial position. Assigning one scale per voxel then fits the computation particularly well. Larger kernels span multiple positions and scales (§2.2, Figure 2). The adaptive rule uses voxel scaling for 1×1×1 convolutions and channel scaling for other convolutions. On BTCV the STU-Net-B four-bit Dice score rises from .647 with channel scaling to .829 with this rule. MedSam2 still scores only .010 under the same adaptive policy (Table 6). Dataset size, label set and sometimes modality change together in Table 8, precluding an isolated data scaling law.

## How review changes the evidence

[CQLJ](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=xrQOQYqQ2d) spots matching model sizes and inference timings in an earlier report and flags an attribution concern. [The authors confirm](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=OYQ9EMjJpD) that the FP32 and INT8 sizes and latencies in revised Table 3 originate there. They add a citation in Appendix D alongside prior medical quantization methods and present GPU memory as an additional measurement. Treat the timings as reused evidence. The exchange establishes provenance without establishing intent. [The second reply](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=NSNu1jzMA8) defines a benchmark for testing factors with two common segmentation metrics, leaving users to decide how to value accuracy against speed.

[zJSB](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=CCHmdRjMbY) also wants comparable scores and asks whether simply raising one layer's precision suffices. [The direct comparison](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=UsK5I8ZfRi) in Table 2 moves MedFormer Dice from .654 to .661 with INT8 or .673 with FP32 at that layer. Replacing the sensitive 1×3×3 convolution with 1×1×1 yields .721 under channel/token scaling and .847 under adaptive scaling. Compare the latter with **.719** for the original model using the same adaptive policy. Figure 6 describes progressive restoration. Table 1's incremental .783 should be kept separate from the isolated-layer .673 until the restored layer sets are specified.

[aXnd](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=8ks4UaCWdW) asks whether transfer failed because defaults were imported unchanged. The [smoothing sweep](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=vGo9Z2qNfM) over .1–.9 yields .648–.651 and global smoothing .650. This strengthens the negative result on this model. Section 4.3 also adds calibration comparisons. The [hardware reply](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=Y0SHVunJW6) explains why a linear-only test would miss the dominant convolution workload. Four-bit speed remains open.

## What aggregation conceals

[1ZXZ](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=BaBoABA8mP) asks why each dataset matters, which structures fail under shift and what would justify deployment. The authors [explain dataset selection](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=AveRvvrwoT), discuss [training access and mixed precision](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=6j5llg7ftO) and [expand task coverage](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=fxy9JIpcpt). The [organ-level test](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=8dYRjo8JAJ) is the clearest addition. BTCV gallbladder Dice falls from .803 to .100 while right kidney falls from .919 to .885. The gallbladder pattern recurs on TotalSegmentator V2 (.712 to .099). Preserve these paired differences alongside the average. The [chair](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=0SYNe7b7wP) finds the [additions](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=dmmn1dJ7ON) insufficient for the clinical claims. Observer variation alone cannot validate a deployment threshold. Appendix K discloses author use of an LLM for wording and grammar.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [zJSB](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=CCHmdRjMbY) | 60 | substantive | Proposes two targeted precision controls. A single score would need a principled way to weight distinct failure types. |
| [CQLJ](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=xrQOQYqQ2d) | 80 | substantive | Traces exact U-Net measurements across studies and secures confirmation of provenance. The separate claim of increasing sensitivity with model size is too broad for Table 7. |
| [1ZXZ](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=BaBoABA8mP) | 70 | substantive | Predicts that structure size and boundary errors matter under distribution shift. The organ breakdown supports concern but supplies no clinical endpoint. |
| [aXnd](https://openreview.net/forum?id=eqG8h5Ztq0&noteId=8ks4UaCWdW) | 70 | substantive | Separates smoothing strength from scope and calibration from hardware. Proposed KL and percentile gains do not consistently materialize. |

<!-- checked pages=1-27 reviews=all discussion=all -->
