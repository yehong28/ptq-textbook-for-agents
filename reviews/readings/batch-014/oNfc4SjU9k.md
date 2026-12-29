# Q-PAT — Quantization-Aware Pruning-Aware Tuning for Low-Bit Large Language Models

Coverage | Paper: pp. 1–11, all extracted text including references. The replies describe revised tables absent from the archived text | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · oNfc4SjU9k](https://openreview.net/pdf?id=oNfc4SjU9k) · [Reject](https://openreview.net/forum?id=oNfc4SjU9k&noteId=qCdExp67d1)

## Three links in the argument

Q-PAT asks whether choosing channels while adapting a model can anticipate later INT4 damage. The training branch fake-quantizes each low-rank factor row by row. It combines errors by hidden channel, normalizes within the module, and detaches the result before multiplying by the sigmoid of the retention score. [Equations 9–16, p. 5](https://openreview.net/pdf?id=oNfc4SjU9k#page=5) therefore penalize retention of locally high-error channels. [Section 3.2, p. 4](https://openreview.net/pdf?id=oNfc4SjU9k#page=4) detaches the forward gate from the task loss. The task can influence those rankings indirectly through the factors. Count and polarization penalties encourage a target width, and training and inference disagree at a score of zero.

Three links need separate checks. Does the penalty change the mask? Does the proxy predict damage to the exported network? Does dropping the channel help more than preserving it? [Figure 3, p. 9](https://openreview.net/pdf?id=oNfc4SjU9k#page=9) reports Spearman −0.9761 between sensitivity and continuous retention weight in one branch. This supports the first link. Even the second, if strong, would not settle the third. A difficult channel to quantize may be more costly still to delete.

## How the reviewers separated the claims

* [uUMW](https://openreview.net/forum?id=oNfc4SjU9k&noteId=WuKZEIo0q1) pressed precisely that direction-of-action question, alongside direct validation and seed variability. [The response](https://openreview.net/forum?id=oNfc4SjU9k&noteId=IEARbN74EP) explains the soft penalty and reports a seed-42 physical export retaining 2,304 of 3,072 channels. Group-128 symmetric GPTQ, with 128 calibration and 128 disjoint validation samples, yielded Spearman +0.07 and Pearson +0.06 between the proxy and hidden-state distortion. These statistics concern surviving channels only. They neither identify deletion costs for the missing channels nor validate a task-importance criterion.
* [BrVw](https://openreview.net/forum?id=oNfc4SjU9k&noteId=TRqMpVCmtl) identified a factorization dependence, a row-wise versus group-wise quantizer mismatch and a different mask-gradient path from released PAT. With symmetric initial scores and the proxy removed, what breaks the symmetry? [The reply](https://openreview.net/forum?id=oNfc4SjU9k&noteId=Thkfyaiim3) specifies the remaining losses and a common step-600 budget lock in the later protocol, but leaves the identity of selected channels in a tie unclear. Removing mask-aware coupling also changes budget enforcement. [The further reply](https://openreview.net/forum?id=oNfc4SjU9k&noteId=bcgnuZEuf3) reports a main coefficient of 0.05 versus the default 0.02 on [p. 6](https://openreview.net/pdf?id=oNfc4SjU9k#page=6). Accuracy uses a different evaluation path from the physical GPTQ check. Equal physical parameter counts for the original pair remain unverified.
* [nFsy](https://openreview.net/forum?id=oNfc4SjU9k&noteId=qg7GwaUVDD) liked the cross-group-size result and asked for negative cases, surrogate validation, statistical evidence and newer adapter baselines. [The reply](https://openreview.net/forum?id=oNfc4SjU9k&noteId=zZGZi9cKys) reports an independent three-seed comparison with mean INT4 advantage over removal of the proxy of 1.12 points, sample SD 0.18. The exploratory 95% interval of 0.67–1.57 is assumption-sensitive with three runs. No new adapter comparison or causal explanation of individual task losses followed.

## Check the arithmetic before choosing the claim

[Table 3, p. 7](https://openreview.net/pdf?id=oNfc4SjU9k#page=7) gives a 0.6902-point final INT4 gain over PAT on Gemma-7B. Of this, 0.5139 points already exist at BF16. Removing MMLU from the 14-task average leaves (14 × 0.6902 − 9.6069) / 13 ≈ 0.0043 points. On Gemma-2B at 200k, the final score improves while the conversion loss grows from 0.73 to 3.98 points. [Table 4, p. 8](https://openreview.net/pdf?id=oNfc4SjU9k#page=8) uses another reference and gives only 0.061 points for the proxy. The later [matched runs](https://openreview.net/forum?id=oNfc4SjU9k&noteId=Thkfyaiim3) give 1.63 MMLU points over PAT and 0.69 over proxy removal. These cannot decompose the original 9.61.

The [chair](https://openreview.net/forum?id=oNfc4SjU9k&noteId=KQ2ElhrKgK) found the deletion rationale unresolved. Keep the positive paired results alongside that judgment. For PTQ, compare equal-width channel swaps under the actual export path, reporting changes in task loss before and after quantization. Predict the benefit of the choice between the two actions. Correlation with the regularized mask alone only verifies that the optimizer followed its instructions.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [nFsy](https://openreview.net/forum?id=oNfc4SjU9k&noteId=qg7GwaUVDD) | 60 | substantive | Asks for negative cases and independent surrogate validation. Little evidence of a direct check. |
| [BrVw](https://openreview.net/forum?id=oNfc4SjU9k&noteId=TRqMpVCmtl) | 80 | substantive | Traces the mask gradient against released PAT, checks the quantizer granularity and identifies factorization dependence. |
| [uUMW](https://openreview.net/forum?id=oNfc4SjU9k&noteId=WuKZEIo0q1) | 70 | substantive | Identifies a possible reversal in the direction of the penalty and demands a direct check. |

<!-- checked pages=1-11 reviews=all discussion=all -->
