# Quantization Enhanced Cross-modal Alignment for Gene Expression Prediction
Coverage | Paper: archived extracted text pp. 1–12 of 12 through references and a placeholder appendix. Cited separate supplement unavailable. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=Le823SjZEc) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=Le823SjZEc&noteId=VlU1TvLf79)

## The evidentiary question

This case is useful for evaluating the claims a metric can support. The authors seek to predict a continuous profile from images and argue that compressing a learned representation reduces irrelevant variation and prevents predictions from clustering near the mean. [Figure 2 and §3](https://openreview.net/pdf?id=Le823SjZEc#page=4) describe a system with three changes, cross-modal alignment, quantization of image features and a regularizer. The quantization is part of training. No post-training weight compression, model throughput advantage or downstream outcome is demonstrated.

[Sections 4.1–4.2](https://openreview.net/pdf?id=Le823SjZEc#page=6) describe 36 samples from eight patients. These counts represent different levels of replication. The main paper leaves the split and uncertainty calculation unresolved. Page 7 refers to supplementary implementation details. [Page 12](https://openreview.net/pdf?id=Le823SjZEc#page=12) has only placeholder appendix text. The separate material was unavailable for this reading.

[Table 1](https://openreview.net/pdf?id=Le823SjZEc#page=7) reports three mean Pearson correlations of 0.168, 0.207 and 0.340 versus the strongest baseline in each column at 0.138, 0.151 and 0.299. The advertised relative gains correspond to absolute changes of 0.030, 0.056 and 0.041. The table measures association on selected subsets. Pearson correlation is invariant to adding a constant and multiplying by a positive scalar. Predictions tightly contracted around a mean can have exactly the same correlation as predictions with the right spread. This is a direct obstacle to the mechanism claim.

## What each reviewer contributed

- [ANtH, 5](https://openreview.net/forum?id=Le823SjZEc&noteId=0HzlUgYR3N) distinguished a promising benchmark gain from an interpretable relation between specific inputs and predictions. The review asked how participants were split, whether acquisition effects were controlled, how the paired data were registered, what encoders were used, whether rank correlation agreed and whether comparisons would transfer to other cohorts and stronger image representations. Rank agreement would add context but would also be insensitive to shrinkage. The reviewer correctly distinguished prediction of a measurement from prediction of an outcome.
- [tGur, 3](https://openreview.net/forum?id=Le823SjZEc&noteId=HCaM6vsECP) questioned whether the input contains enough information to distinguish similar-looking examples. [Algorithm 1 and Eq. 1](https://openreview.net/pdf?id=Le823SjZEc#page=5) disagree on the second similarity argument and the explicit softmax. The reviewer also challenged the regularization rationale, marker selection and the use of target entropy as evidence of prediction spread. One qualification is that [Table 3](https://openreview.net/pdf?id=Le823SjZEc#page=9) includes a zero-coefficient row. That comparison isolates part of the regularization and still leaves the claimed mechanism untested.
- [PLY6, 1](https://openreview.net/forum?id=Le823SjZEc&noteId=UBMz3vRFmO) initially credited the ablation coverage, then asked what input relevance means when similar inputs admit several outputs. Questions extended to the measurement definitions, pairing reliability, scope of the output subset, selection of settings, computational cost, external comparisons and consequences of an erroneous prediction. The clinical implications exceed any endpoint measured by these tables.
- [zr77, 3](https://openreview.net/forum?id=Le823SjZEc&noteId=AjGIxrOobk) identified a gap between the opening distributional example and the intervention, questioned citation relevance, terminology, preprocessing and alternative explanations, and asked whether the evaluated subsets were chosen using held-out observations. That is an unresolved risk of selection bias. The report's praise of linear probing has no clearly identified counterpart in the results.

The [chair](https://openreview.net/forum?id=Le823SjZEc&noteId=bOHkbzctTZ) recorded no author response and retained objections to clarity, design and analysis. None of these omissions establishes actual leakage.

## A reusable check for compression papers

[Table 2](https://openreview.net/pdf?id=Le823SjZEc#page=8) gives 0.180 versus 0.168 in the first group and 0.152 versus 0.207 in the second for identical versus asymmetric alignment with quantization. This is a tradeoff. Aggregate performance, output calibration and evidence that a particular nuisance was removed require separate tests. For a generic compression benchmark, preserve the grouping unit during evaluation and compare error, rank agreement and output spread on the same examples. A single correlation column cannot carry all three conclusions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [ANtH](https://openreview.net/forum?id=Le823SjZEc&noteId=0HzlUgYR3N) | 70 | substantive | Separates prediction from interpretation and requests the split unit. The additional rank metric still cannot resolve output scale. |
| [tGur](https://openreview.net/forum?id=Le823SjZEc&noteId=HCaM6vsECP) | 70 | substantive | Checks the loss against pseudocode and distinguishes entropy from predictive variance. The zero-penalty row qualifies the claim of no ablation. |
| [PLY6](https://openreview.net/forum?id=Le823SjZEc&noteId=UBMz3vRFmO) | 60 | mixed | The many-to-one ambiguity raises an identification problem. Praise for complete validation overstates what the tables measure. |
| [zr77](https://openreview.net/forum?id=Le823SjZEc&noteId=AjGIxrOobk) | 70 | substantive | Targets the provenance of evaluation subsets and the untested nuisance-removal claim. A claimed probing result is hard to locate. |

<!-- checked pages=1-12 reviews=all discussion=all -->
