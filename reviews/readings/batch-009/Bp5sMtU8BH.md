# Repurposing Influence Diagnostics for Low-Bit 3D Object Detection Models

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author notes, three reviewer follow-ups, chair report and decision. The archived manuscript ends at Appendix C and lacks the later revision’s Section 5.3

[Manuscript](https://openreview.net/pdf?id=Bp5sMtU8BH#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Bp5sMtU8BH) · [Chair](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=E8qIUT78l8) · [Reject](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=VqvGTbEM9M)

## Influence on a fitted subspace and influence on a detector

The authors want to keep useful activation outliers without letting incidental extremes set a coarse quantization grid. Rows of the calibration matrix contain gradients of a heatmap objective with respect to activation vectors. A truncated singular value decomposition supplies two quantities. Leverage measures a row’s contribution to the fitted subspace. The residual measures how much the approximation misses. Multiplying their normalized scores gives a criterion inspired by Cook’s distance (pp. 3–5).

Selected activations determine smoothing scales, or both scales and the AWQ search objective (p. 6). The selection happens offline. Appendix A uses 64 nuScenes samples from one sequence, retaining the top 10% for SmoothQuant and 30% for AWQ. The top 5% in Figure 4 illustrates a structural test. CenterPoint’s first and last convolutions retain FP16. At W4A4, CenterPoint reaches 52.2 mAP versus 46.6 for InlierQ, at 30.3 versus 26.8 calibration minutes (pp. 7, 12–13).

## Three tests of the same score

[P7qM](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=MDXH10VUm4) asks whether the score really approximates deletion influence, whether selection alone improves accuracy, and whether simpler combinations suffice. The [explicit deletion test](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=kS75uiXL2i) refits the leading gradient subspace after removing a row. On one CenterPoint calibration seed, top-5% index overlap measured by mean intersection over union is 88.3% for the proposed score versus 64.4% for InlierQ’s. The [ten-subset comparison](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=UUnTQq9Hf7) changes only the score. W4A4 mAP rises from 49.7 to 51.4, whereas W4A16 shifts from 55.6 to 55.5. Gradient magnitude alone gives 49.4 at W4A4, low-rank projection gives 49.6 and adding the influence formula gives 51.4. [P7qM asks for the revised account](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=UOGOsQ1x4p).

[hEyT](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=vyllIU0qBv) distinguishes [subspace movement](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=TDSxO05mcC) from task damage. [Amplifying selected activations by 50%](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=r4KH8vONGr) increases classification loss by 0.479 versus 0.263 for Fisher selection. The authors clarify that the gradients require no labels. [hEyT remains cautious](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=fTAKgBVGrt). An influential activation can lie exactly on a quantizer grid point. Even a large rounding error can be nearly orthogonal to its gradient. Both examples break the inference from saliency to actual loss.

[V5ft](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=nS3Ee4Y6nA) requests [Fisher and residual controls](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=ZSbKRpt0id), [repeated calibration and transformers](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=zWo51q8MOD), and [isolated AWQ changes](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=ZPxrKpB1f2). Mean and maximum statistics tie at 51.2 mAP under W3A16. That leaves [matched W4A4 clipping](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=Nl36q9aZg0) open. On [BEVFormer-Tiny](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=33jTNzA8rr), W4A8 improves from 3.0 to 6.7 mAP against 25.2 in full precision. All W4A4 methods collapse.

## Preserve the revision gap

The final replies report adding [real quantization-error injection](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=dr9BSUYQLC), [additional ablations](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=tsYb3i0BxP) and [matched W4A4 clipping](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=GsOp6Ebbn2). Their new numerical tables are unavailable here. The [chair](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=E8qIUT78l8) credits calibration utility but still requests direct evidence on quantization damage. Compare individual held-out loss changes under the actual error vectors, then repeat with matched error norms. The first test measures operational risk. The second asks whether the score captures sensitivity beyond simply locating large perturbations.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [V5ft](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=nS3Ee4Y6nA) | 70 | substantive | Separates the AWQ changes and asks for repeated comparisons with simpler statistics before reassessment. |
| [P7qM](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=MDXH10VUm4) | 70 | substantive | Separates deletion influence from actual selection benefit and requests a direct connection between added experiments and the central claim. |
| [hEyT](https://openreview.net/forum?id=Bp5sMtU8BH&noteId=vyllIU0qBv) | 70 | substantive | Distinguishes subspace movement from damage to the task and asks to see the added intervention incorporated before a verdict. |

<!-- checked pages=1-13 reviews=all discussion=all -->
