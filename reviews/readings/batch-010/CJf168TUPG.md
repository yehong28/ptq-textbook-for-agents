# Marrying Capacity and Precision for Efficient 2D Gaussian Image Representation

Coverage | Paper: pp. 1–12, all extracted text including references | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CJf168TUPG](https://openreview.net/pdf?id=CJf168TUPG) · [Reject](https://openreview.net/forum?id=CJf168TUPG&noteId=dJZlP9yK6c)

## Which part of the rate advantage needs both decisions?

The authors ask how to exchange more Gaussians for more accurate parameters at fixed storage. There are two distinct operations on count. First merge similar primitives and place replacements where reconstruction residuals are large and their gradients coherent, preserving count. Then consider retaining 40, 60, 80 or 100 percent. Recalibrate position, geometry and color bits for each count, with two color groups. [Sections 4.2–4.3, pp. 4–5](https://openreview.net/pdf?id=CJf168TUPG#page=5) approximate joint distortion by adding isolated effects measured around 16 bits, requiring 19 requests for 16 distinct settings. [Equations 6–8, p. 6](https://openreview.net/pdf?id=CJf168TUPG#page=6) compare the surviving candidates by actually serializing and decoding them, including group metadata. The final comparisons can be exact even if the approximation misses good candidates.

[Table 3, p. 9](https://openreview.net/pdf?id=CJf168TUPG#page=9) is unusually instructive. On Kodak the additive shortcut costs 0.032 dB in mean PSNR relative to exhaustive attribute search at matched nominal payload. The much larger 53.35% BD-rate saving for the full method compares with a fixed-count uniform baseline. Count alone already saves 48.12% on that reference, with 50.14% for joint search before hierarchical refinement. The latter improvement over count alone is 2.02 percentage points of savings on a common reference. It does not estimate the incremental value over an allocator that chooses both sequentially.

## What the reviewers wanted to distinguish

- [cyAq](https://openreview.net/forum?id=CJf168TUPG&noteId=pCRhQkqIWc) liked the calibration comparison and ablations. They wanted matched compressed rates against external codecs, sequential selection within the same resource space, and a timer that includes initial Image-GS fitting. Section 5.1 lists the later stages. [Table 1, p. 7](https://openreview.net/pdf?id=CJf168TUPG#page=7) reports lower optimization times even though Image-GS provides the input. Fitting costs and stopping rules need a common accounting. [cyAq’s follow-up](https://openreview.net/forum?id=CJf168TUPG&noteId=atBdnzzRqS) says most concerns were addressed and keeps 3. The missing reply prevents attributing any individual resolution.
- [V86y](https://openreview.net/forum?id=CJf168TUPG&noteId=65O7tBJUW2) questioned whether compression speed limits adoption more than fidelity and suggested applications where editable primitives matter. They asked for a true Image-GS starting row, training stability versus ordinary deletion and splitting, a clearer schematic and evidence that the residual direction requires new capacity. [Section 5.3.2, p. 8](https://openreview.net/pdf?id=CJf168TUPG#page=8) gives 24.520 vs 24.275 dB for random placement, a 0.245 dB difference, and 24.211 without reallocation. The reviewer’s checkerboard is a sharper objection. A mid-gray reconstruction of black and white squares has constant absolute error and zero interior gradient of that magnitude. The score can vanish exactly where the representation is inadequate.
- [yQ83](https://openreview.net/forum?id=CJf168TUPG&noteId=4m8C7GFQAe) found the motivation convincing but saw precedent for coupling, insufficient detail on configurations and an unjustified additive approximation in Eq. 5. The small oracle gap gives empirical support for selection in this grid. It cannot establish additivity, originality or better use of a fixed search budget.

[The chair](https://openreview.net/forum?id=CJf168TUPG&noteId=E1jW9CX1S1) credits new experiments in rebuttal but finds the methodological advance over existing techniques and candidate selection insufficient. The archive contains no author reply. The [reproducibility statement, p. 10](https://openreview.net/pdf?id=CJf168TUPG#page=10) refers to an appendix absent from this manuscript file.

## A reusable test for PTQ

Give a sequential and a joint selector the same candidate generator, total evaluations and serialized byte ceiling. Record how often revisiting the count after quantization changes the winner and how much decoded quality it recovers. Separately test a structured high-error case where the proposed sensitivity score is zero, allowing either repair of existing parameters or extra capacity at equal cost. A failed sensitivity explanation can coexist with a useful empirical search.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [cyAq](https://openreview.net/forum?id=CJf168TUPG&noteId=pCRhQkqIWc) | 70 | substantive | Requests sequential selection in the same resource space and matched compressed rates, then responds to the additional comparisons. |
| [V86y](https://openreview.net/forum?id=CJf168TUPG&noteId=65O7tBJUW2) | 60 | substantive | Questions whether speed or fidelity constrains the application and proposes settings where retained editability matters. |
| [yQ83](https://openreview.net/forum?id=CJf168TUPG&noteId=4m8C7GFQAe) | 70 | substantive | Challenges a specific additive approximation and identifies precedent for coordinating the choices. Missing appendices limit verification. |

<!-- checked pages=1-12 reviews=all discussion=all -->
