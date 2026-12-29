# Relation Matters — Learning Local Relations for Binary Infrared-Visible Image Fusion

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7Y0QIJSohA#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7Y0QIJSohA) · [Chair](https://openreview.net/forum?id=7Y0QIJSohA&noteId=KXDOdJTFmR) · [Reject](https://openreview.net/forum?id=7Y0QIJSohA&noteId=nz1tbVoMeh)

## A redundant coordinate can convey a new bit

SDRTNet fuses thermal targets with visible detail. Between a full-precision encoder and decoder, its backbone processes overlapping two-by-two patches. Five separate binary branches receive a normalized sum and four directional differences. Before least-squares reconstruction and overlap averaging, the model uses local statistics from the unbinarized signal to adjust binary branch outputs. Training also teaches the student a distribution over codewords learned by reconstructing a teacher’s fused images and gradients (pp. 3–5). Tables 2–4 (pp. 7–8) test representation, alignment and training separately.

[UPUj](https://openreview.net/forum?id=7Y0QIJSohA&noteId=fi6V55IE98) asks why five measurements are useful when four suffice to reconstruct the patch. Appendix A (pp. 13–15) proves that the anti-diagonal difference equals the vertical difference minus the horizontal one. The [authors’ counterexample](https://openreview.net/forum?id=7Y0QIJSohA&noteId=HJMzc7yfGF) is stronger pedagogy than the rank argument. Arrange 0 and 3 on the main diagonal, place 1 and 2 in the remaining positions, then swap them. At zero threshold the first four signs stay positive. Only the fifth bit reveals which neighbor is larger. A linear dependence before thresholding can disappear after thresholding.

Removing that branch drops TNO edge intensity from 39.85 to 25.99 but also drops parameters from 0.3766M to 0.3032M. The [first response](https://openreview.net/forum?id=7Y0QIJSohA&noteId=QfuiPq0e4Q) contrasts local binary patterns and a pixel-difference filter with unit weights. [UPUj maintains the rating](https://openreview.net/forum?id=7Y0QIJSohA&noteId=WDb9Mxg6lu) because learned weights could also distinguish the patches and because the need for this particular relation in image fusion remains unclear. The [second response](https://openreview.net/forum?id=7Y0QIJSohA&noteId=GOC9BPQwjj) connects it to edges and teacher supervision, leaving the broader novelty of the distillation objective open.

## What does the extra information cost?

[vz6X](https://openreview.net/forum?id=7Y0QIJSohA&noteId=2cZkU0JSiJ) likes the component-by-component controls and calls for a redundancy-matched transform, an activation-shaping baseline, and a test of whether merely supplying the raw statistics helps. In the [reply](https://openreview.net/forum?id=7Y0QIJSohA&noteId=YEqbp5XtNV), directly adding the local mean and standard deviation raises edge intensity from 19.87 to 27.06. Full calibration reaches 39.85. This benefit carries a specific cost. Local alignment accounts for an estimated 32.59 of 82 ms despite contributing zero convolutional MACs. The [timing clarification](https://openreview.net/forum?id=7Y0QIJSohA&noteId=hQNyHJ86qI) specifies sign-valued floats in ordinary convolutions, with the resource-limited benchmark using synthetic inputs. The timing supports an efficient architecture. A native one-bit speedup remains unmeasured.

[4Wcn](https://openreview.net/forum?id=7Y0QIJSohA&noteId=FDqOWdIRCI) asks about real-time competitors, adapted baselines, matched compute, repetitions and pedestrian privacy. The [reply](https://openreview.net/forum?id=7Y0QIJSohA&noteId=KHCjpGdGOH) describes per-backbone adaptations, common base training, comparisons to GIFNet and PCDFusion, reports three downstream runs per method and promises image review. It gives no run dispersion. Table 5 (p. 9) shows 55.5 versus 55.1 mIoU, a 0.4 point gain, correcting the text’s 1.1.

## What the chair still needed

The [chair](https://openreview.net/forum?id=7Y0QIJSohA&noteId=KXDOdJTFmR) credits efficiency but finds the methodological advance and gains over existing fusion systems too small. A sharper test would replace the fifth branch with a learned difference at identical cost. Stratify patches by whether the two modalities disagree on local ordering. An advantage concentrated where the extra bit resolves an ambiguous boundary would connect the counterexample to fusion.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vz6X](https://openreview.net/forum?id=7Y0QIJSohA&noteId=2cZkU0JSiJ) | 70 | substantive | Proposes matching transform redundancy and separating it from activation shaping. Both isolate the source of improvement. |
| [UPUj](https://openreview.net/forum?id=7Y0QIJSohA&noteId=fi6V55IE98) | 70 | substantive | Checks linear dependence of the extra measurement and revisits how redundant information might help training after clarification. |
| [4Wcn](https://openreview.net/forum?id=7Y0QIJSohA&noteId=FDqOWdIRCI) | 60 | substantive | Requests matching adaptation effort, compute and timing against specific competitors. The authors perform the comparisons. |

<!-- checked pages=1-15 reviews=all discussion=all -->
