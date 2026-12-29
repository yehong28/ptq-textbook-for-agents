# Compression-Induced Representational Dissonance — Anticipating and Suppressing Prediction Flips

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=78hwS03RCf#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=78hwS03RCf) · [Chair](https://openreview.net/forum?id=78hwS03RCf&noteId=6VDL0Y7xrl) · [Reject](https://openreview.net/forum?id=78hwS03RCf&noteId=IgHLWFyDQf)

## A small error in a count can conceal two large errors

The authors ask how much individual behavior changes when benchmark accuracy holds steady. Across 58 vision models they report a 0.42 point accuracy loss alongside 9.4% changed decisions (p. 1). Their proposed forecast uses the original winner’s margin over its nearest competitor and how that margin responds to signed weight and activation perturbations (Eqs. 6–7, p. 7). The sensitivities can be reused across candidate compressions. Table 5 (p. 14) separates the 435 configurations in Figure 6 from the 18 retrained configurations that complete the 453 behind the headline median relative error of 5.7%.

[FcHe](https://openreview.net/forum?id=78hwS03RCf&noteId=d1ZiIUC1mx) asks which decision this forecast would support. The original runner-up overtaking the winner covers a median 87% of all flips. Another class may win instead (Appendix F, p. 17). Even within that narrower event, false alarms and misses largely offset under rounding (Table 7, p. 19). The [reply](https://openreview.net/forum?id=78hwS03RCf&noteId=548T7EuHw7) reports a rank correlation of 0.98 with total flip rate over 420 configurations. For rounding, the median rate error is 8% for runner-up reversals and 20.5% for all changes before correction, 11.5% after. At the individual level all-change precision and recall are 62% and 48%. Selecting a compression looks much more plausible than clearing a particular image for use.

## A cleaner experiment resolves one link in the explanation

With three-bit weights and activations, 407 of 512 ResNet-18 feature directions fall below unit signal-to-noise ratio yet carry only 12.1% of variance. A ridge probe finds poorer recovery after constrained retraining than after a single perturbation (Table 2, p. 6). FcHe and [T3KE](https://openreview.net/forum?id=78hwS03RCf&noteId=N5KFxTEKOZ) object that even the direction of the initial damage can differ across arms (p. 15). FcHe proposes branching from identical compressed weights and releasing the constraint in only one arm. The [new experiment](https://openreview.net/forum?id=78hwS03RCf&noteId=548T7EuHw7) reports weaker recovery in all six comparisons. In the ResNet three-bit case the reported recovery scores are 0.619 versus 0.768 and disagreement 19.2% versus 11.2%. This supports an effect of keeping the constraint. To test whether the weak directions mediate the decision effect, restore only those feature components at the frozen classifier and compare with an equal-energy restoration elsewhere. They account for a median 28% of gap change on flipped inputs and 30% on unchanged inputs (p. 5).

## Count the changes that matter

T3KE also requests independent selection, stronger comparisons, repeat runs and a breakdown of harm. The [authors](https://openreview.net/forum?id=78hwS03RCf&noteId=qFPUsBrMLr) acknowledge reusing validation inputs for selection and scoring. On a 44-model repeat, splitting the inputs raises disagreement from 12.65% to 13.31%. On ImageNet-Sketch, correct-to-wrong, wrong-to-correct and wrong-to-wrong rates are 1.00%, 0.93% and 5.13%. They also report gains against matched RepQ-ViT and official QuaRot pipelines over three seeds.

[U7Z7](https://openreview.net/forum?id=78hwS03RCf&noteId=AUlkpw8PLO) questions the original language baseline and why a weak-direction account leads to weighting high-energy layer inputs before matching features (pp. 8, 16). The [reply](https://openreview.net/forum?id=78hwS03RCf&noteId=03hEeusyF7) reports lower overall noise, little change from full covariance in tested settings, and fewer ViT-B/16 flips with feature matching than direct margin training after preprocessing (1.73% versus 2.35%). Strong W8A8 pipelines still change 7–12.5% of Llama answers. Keep this separate from teacher-forced token disagreement (Tables 12 and 15).

After [soliciting discussion](https://openreview.net/forum?id=78hwS03RCf&noteId=0G33BR3uMx), the [chair](https://openreview.net/forum?id=78hwS03RCf&noteId=6VDL0Y7xrl) credits aggregate forecasting and the improved controls but rejects on causal attribution and individual prediction. The reported reviewer follow-up is absent from the archive.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FcHe](https://openreview.net/forum?id=78hwS03RCf&noteId=d1ZiIUC1mx) | 70 | substantive | Checks how often the original runner-up actually accounts for a changed decision and asks what action the narrower forecast supports. |
| [U7Z7](https://openreview.net/forum?id=78hwS03RCf&noteId=AUlkpw8PLO) | 60 | substantive | Questions the jump from weak directions to the high-energy weighting used for repair. No matched intervention reported. |
| [T3KE](https://openreview.net/forum?id=78hwS03RCf&noteId=N5KFxTEKOZ) | 70 | substantive | Looks for the purported mechanism in cases without flips and checks whether the recovery arms start with comparable damage. |

<!-- checked pages=1-21 reviews=all discussion=all -->
