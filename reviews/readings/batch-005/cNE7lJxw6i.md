# Beyond Local Error — Functional Reconstruction for Vision-Language Model Quantization

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all four author replies, chair report and decision. No reviewer updates. The separate supplement cited by reviewers is absent from the archived 11 pages.

[Manuscript](https://openreview.net/pdf?id=cNE7lJxw6i#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cNE7lJxw6i) · [Chair](https://openreview.net/forum?id=cNE7lJxw6i&noteId=zU3vbEcAaQ) · [Reject](https://openreview.net/forum?id=cNE7lJxw6i&noteId=oR1nkeCdEn)

## When a reviewer correctly predicts a blind spot

Two branches receive the residual after attention. The MLP reads it through RMSNorm, while the residual stream carries it forward directly. A nearly uniform change of scale can disappear at the normalized input yet survive in the other branch. [cQne](https://openreview.net/forum?id=cNE7lJxw6i&noteId=E6PTfbL2Fp) identified this as a possible failure of the proposed target. The [authors tested it](https://openreview.net/forum?id=cNE7lJxw6i&noteId=XxfCt5aZGK) on Qwen2.5-VL-7B at W4A8. Matching the normalized state increased residual norm error from 8.86 to 9.45 in units of 10⁻⁵ versus local reconstruction, yet raised the nine-task score from 73.95 to 74.21. Matching the attention block output cut that error to 7.80 and scored 74.08. The reviewer correctly predicted a missing signal. Its practical cost remains unestablished.

MNFE changes the state used to score channel scales. It reconstructs the normalized MLP input for attention, the gated features and residual output for gate/up, and the next normalized state for the down projection. It scores each active group against fixed inputs and surroundings, balances errors for image, context and answer tokens, then refines scales in channel groups (Eqs. 1–9, pp. 3–5). This is short-range reconstruction. The model sees the same architecture at inference.

## Three experiments assign three different effect sizes

[HYy8](https://openreview.net/forum?id=cNE7lJxw6i&noteId=3yGtCbzFBT) challenged both the attribution of gains and the reach of the targets. With a shared 128-candidate pool and fixed role weights, Table 4 (p. 8) shows 71.3 versus 74.7 for local and functional targets. The [general reply](https://openreview.net/forum?id=cNE7lJxw6i&noteId=YfLnG2nU6H) reports +3.34 before rounding. In the [new factorial comparison](https://openreview.net/forum?id=cNE7lJxw6i&noteId=Yazi2tEbzX), changing targets averages +0.33 across initialization and refinement with two weighting rules. Refinement itself contributes +0.49 and weighting +0.11. The [three-seed comparison](https://openreview.net/forum?id=cNE7lJxw6i&noteId=uSMQDgkpJI) using a common block-output control gives 74.09 for functional, 73.86 for block output and 73.99 for local. The replies leave the striking shift in the local baseline across candidate protocols unexplained.

The factorial reply also tests 18 intervention positions. The new objective tracks hidden-state deviations slightly better through eight further blocks, yet its rank correlation with final-answer KL falls from 0.7459 to 0.7228. Both correlations with labeled answer loss are near zero.

## What else is worth the cost?

[v98r](https://openreview.net/forum?id=cNE7lJxw6i&noteId=IYi6XlSCk8) requested matched weighting, a block comparator, domain transfer and investigation of an anomalous 3.3 score (Table 3, p. 7). The [audit](https://openreview.net/forum?id=cNE7lJxw6i&noteId=uSMQDgkpJI) finds 17,099 empty responses among 21,673 W4A6 round-to-nearest examples on Qwen-32B. The scoring correction leaves the rounded result unchanged. Three COCO draws support a modest adaptive-weight advantage over fixed weights. The MBQ-style and QIG-style weighting comparisons cover one draw, and document-domain calibration remains open. The [timing reply](https://openreview.net/forum?id=cNE7lJxw6i&noteId=XxfCt5aZGK) prices fixed-weight refinement at 97.60 versus 31.34 minutes for initialization alone, gaining 0.50 points but trailing the fixed pool by 0.11.

The [chair](https://openreview.net/forum?id=cNE7lJxw6i&noteId=zU3vbEcAaQ) concurs with rejection without specifying which objections remained. The useful design rule is to freeze the candidate pool before comparing objectives, then change the pool deliberately and check whether the ranking survives.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [HYy8](https://openreview.net/forum?id=cNE7lJxw6i&noteId=3yGtCbzFBT) | 70 | substantive | Uses the shared candidate pool and fixed role weights to probe attribution and asks where the targets apply. Missing appendices limit checking. |
| [cQne](https://openreview.net/forum?id=cNE7lJxw6i&noteId=E6PTfbL2Fp) | 70 | substantive | Predicts a failure of normalized-state matching and elicits a direct test. The response is specific to one model and setting. |
| [v98r](https://openreview.net/forum?id=cNE7lJxw6i&noteId=IYi6XlSCk8) | 70 | substantive | Spots the anomalous 3.3 score and requests matched controls, prompting an audit of the evaluation. |

<!-- checked pages=1-11 reviews=all discussion=all -->
