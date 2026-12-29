# When Does Quantization Form Reusable Concepts?

Coverage | Paper: pp. 1–29, all extracted text including references, through Appendix E.7 | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Me4aIRmI32](https://openreview.net/pdf?id=Me4aIRmI32) · [Reject](https://openreview.net/forum?id=Me4aIRmI32&noteId=EehQxSP5w2)

## Retaining a label and making it easy to use

For every tuple of residual codebook indices, imagine a downstream reader predicting the target without being told the context. [Eq. 2](https://openreview.net/pdf?id=Me4aIRmI32#page=3) minimizes the worst context error over such readers under a description-length budget. A shared reader spans contexts. A fixed reader also spans training checkpoints. A newly selected reader at each endpoint measures how easily a fresh downstream user could exploit the representation.

On eight noiseless inputs two jointly trained quantizers from one initialization each preserve the target in a three-bit tuple. [Fig. 3](https://openreview.net/pdf?id=Me4aIRmI32#page=5) and [Table S1](https://openreview.net/pdf?id=Me4aIRmI32#page=21) give minimum zero-error readout lengths of 15 and 34 bits. [Appendix E.1](https://openreview.net/pdf?id=Me4aIRmI32#page=20) enumerates all 256 functions. One test plus two leaves costs 9 + 6 bits, while three tests and four leaves cost 8 + 8 + 6 + 12. These are exact within that grammar. As a sensitivity check of our own, if a reader already knows the ordered four-by-two alphabet, a dense lookup vector needs only eight prediction bits plus a common operation tag. Omitting repeated keys and a length field can eliminate the gap. That accounting favors a different downstream implementation.

## Which mechanism survives review?

[§3.2](https://openreview.net/pdf?id=Me4aIRmI32#page=4) and [Appendix B](https://openreview.net/pdf?id=Me4aIRmI32#page=14) hold distortion and selected moments fixed while varying density near a boundary. The multiplier for a small tilt crosses one. [Appendix D](https://openreview.net/pdf?id=Me4aIRmI32#page=18) separately bounds arrival at a target-separating code for frozen inputs with positive initial tilt and a specified uniform residual. These results concern local attraction and a restricted formation problem. On joint training [Table S6](https://openreview.net/pdf?id=Me4aIRmI32#page=28) reports 717 of 768 endpoint pairs unchanged and the surrounding text records intermediate failures even for pairs passing both endpoints.

- [aFHR](https://openreview.net/forum?id=Me4aIRmI32&noteId=G9xF5o7cAB) values the exact pair and the decomposition into corrected, introduced and unchanged errors. The reviewer asks which states move in each result and whether modeling exchanges adds predictive value. In [Table 2](https://openreview.net/pdf?id=Me4aIRmI32#page=7) the small-model advantage over fixed assignments is inconclusive. On Shapes3D the rank correlation improves from 0.280 to 0.598, but [p. 24](https://openreview.net/pdf?id=Me4aIRmI32#page=24) also gives the richer predictor boundary mass and churn. Its sign error of 67.7% loses to always predicting no change at 52.2%. This supports prioritizing an experiment more than prescribing its direction.
- [oGmy](https://openreview.net/forum?id=Me4aIRmI32&noteId=3dRnSmzdnO) appreciates replacing an unconstrained probe with a counted program but reads the result as an existence proof. The reviewer asks whether the exact gap survives other grammars. [Table S2](https://openreview.net/pdf?id=Me4aIRmI32#page=22) also shows the paired average changes for increasing encoder rate all have intervals including zero. The striking pair supplies no general rate prescription.
- [KWhd](https://openreview.net/forum?id=Me4aIRmI32&noteId=wM5ynXymTu) requests equal auxiliary features and challenges the cost assigned to shared preprocessing and thresholds. [Appendix E.5](https://openreview.net/pdf?id=Me4aIRmI32#page=27) reports only five changed selections out of 896 with a bitmask alternative on Shapes3D, a different question from certifying the original pair. A 1,033-bit header excludes every nonconstant continuous readout at budget 256. [The ECG comparison](https://openreview.net/pdf?id=Me4aIRmI32#page=29) charges 32 bits for a continuous threshold. Its target is itself derived from duration.
- [P7MD](https://openreview.net/forum?id=Me4aIRmI32&noteId=mLEHoUc2uY) documents why the opening is difficult to parse, including undefined layers, reader, endpoint and grammar. Showing the eight tuples and one worked test first would give the definitions a purpose. This critique leaves technical validity largely unexamined.

The [chair](https://openreview.net/forum?id=Me4aIRmI32&noteId=ilg4CCSIVl) reports encoding sensitivity and unchanged reviewer positions after rebuttal. Neither rebuttal nor reviewer follow-ups appear in this archive. Authors disclose AI help with writing and literature discovery on [p. 10](https://openreview.net/pdf?id=Me4aIRmI32#page=10).

## Transfer to PTQ

Declare which costs the recipient already paid. Compare independent decoding with decoding that shares metadata across layers or requests. Require the same recovery level before comparing access costs, then switch the accounting convention and retest. A fixed reader failing after a token permutation can signal a broken interface even if an equally short replacement reader still exists.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer aFHR](https://openreview.net/forum?id=Me4aIRmI32&noteId=G9xF5o7cAB) | 70 | substantive | Reconciles null results on the small task with an unequal feature comparison on Shapes3D. No direct ablation in the note. |
| [Reviewer oGmy](https://openreview.net/forum?id=Me4aIRmI32&noteId=3dRnSmzdnO) | 60 | substantive | Separates an existence example from a formation law and proposes alternative grammars. No concrete recoding supplied. |
| [Reviewer KWhd](https://openreview.net/forum?id=Me4aIRmI32&noteId=wM5ynXymTu) | 60 | substantive | Identifies shared preprocessing and threshold precision as cost choices and specifies a matched comparator. No estimate of their effect. |
| [Reviewer P7MD](https://openreview.net/forum?id=Me4aIRmI32&noteId=mLEHoUc2uY) | 60 | mixed | Links specific early lines to prerequisites the reader lacks. The technical evaluation stops at comprehensibility. |

<!-- checked pages=1-29 reviews=all discussion=all -->
