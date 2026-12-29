# Precision and Recall Reject Curves for Classification
Coverage | Paper: archived extracted text pp. 1–10 of 10 through references. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=2CxkRDMIG4) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=2CxkRDMIG4&noteId=QpEik7O1w8)

## Which positives survive the threshold?

The word quantization here refers to prototype classification, outside post-training compression. The useful transfer is to evaluation of any low precision system allowed to defer uncertain inputs. [Sections 3–4](https://openreview.net/pdf?id=2CxkRDMIG4#page=3) consider three prototype models with either maximum posterior or a relative distance margin. A single certainty threshold retains examples from either predicted class. In [Equations 5–7](https://openreview.net/pdf?id=2CxkRDMIG4#page=5), the horizontal coordinate is total acceptance. Each vertical coordinate, including recall, is computed exclusively on retained examples. That restriction can change the positive population itself.

The authors want to warn users who see aggregate accuracy improve while class-specific performance deteriorates. [Figure 1](https://openreview.net/pdf?id=2CxkRDMIG4#page=6) describes similar curves on balanced simulated data in the region above 80% acceptance. The posterior baseline is justified for error versus rejection, leaving precision and recall optimality separate questions. [Figures 2–3](https://openreview.net/pdf?id=2CxkRDMIG4#page=7) describe divergence on imbalanced benchmarks with ten repeats of ten-fold validation. The last figure caption says precision tracks accuracy in the high-coverage region, so the strongest claim concerns the remaining range. Counts for Adrenal give 102/147 ≈ 69.4%, inconsistent with 68.4% in §6.1.

## Four tests of the interpretation

- [EkHi](https://openreview.net/forum?id=2CxkRDMIG4&noteId=HnER9f2CM8) calls substitution of a familiar metric a small contribution, suggests a rejection algorithm, and asks why show two curves over F1. Figure 2 better illustrates the issue than Figure 1. Separate plots would earn their place if asymmetric costs lead to a demonstrably different choice.
- [YWY1](https://openreview.net/forum?id=2CxkRDMIG4&noteId=UcFgajaf28) asks whether binary cases collapse to ordinary precision–recall curves. They generally differ. A conventional positive threshold relabels examples on a fixed population. Here even an uncertain negative prediction can be removed, lowering the denominator of conditional recall. A binary worked example would answer the novelty objection in part.
- [uffc](https://openreview.net/forum?id=2CxkRDMIG4&noteId=3Jx9KXTFrb) expects exceptional validation for so simple a modification. Each listed minority share exceeds 25%. Vary prevalence, compare to the cited F1 approach and allow class-dependent thresholds. Their limiting example retaining only predicted positives equates accepted accuracy with precision when such predictions remain. Under §4 a threshold of one still retains certainty exactly one.
- [zM2w](https://openreview.net/forum?id=2CxkRDMIG4&noteId=oaj5nzDl9g) asks why both curves fall and whether minority examples disproportionately disappear. This is testable by counting accepted positives within true class and error type. Assigning 100% to zero coverage as suggested would hide undefined ratios. Even earlier, one denominator can vanish.

[The chair](https://openreview.net/forum?id=2CxkRDMIG4&noteId=ZVn3sysuZo) records unanimous rejection. Silence during rebuttal leaves objections unresolved and supplies no evidence for their correctness. Preserve a concrete identity. The fraction of *all* positives correctly handled automatically equals conditional recall times positive-class acceptance wherever defined. A system can achieve perfect conditional recall by deferring nearly every positive. Report that product, the two factors, and performance after fallback at equal deferral cost.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [EkHi](https://openreview.net/forum?id=2CxkRDMIG4&noteId=HnER9f2CM8) | 60 | mixed | Distinguishes the two figures' diagnostic value and raises F1. Suggesting an algorithm leaves the metric's decision value unresolved. |
| [YWY1](https://openreview.net/forum?id=2CxkRDMIG4&noteId=UcFgajaf28) | 50 | mixed | Poses an equivalence question but overlooks that abstention removes cases from the recall denominator. |
| [uffc](https://openreview.net/forum?id=2CxkRDMIG4&noteId=3Jx9KXTFrb) | 70 | substantive | Checks actual class frequencies and proposes a local-threshold limiting case. The endpoint requires a tie rule. |
| [zM2w](https://openreview.net/forum?id=2CxkRDMIG4&noteId=oaj5nzDl9g) | 70 | substantive | Identifies the simultaneous decline and a mechanism involving class-specific coverage. The proposed perfect empty-set score lacks a basis. |

<!-- checked pages=1-10 reviews=all discussion=all -->
