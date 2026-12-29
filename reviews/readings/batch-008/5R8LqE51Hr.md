# Better Fixed-State Fidelity Need Not Improve Closed-Loop Performance in Quantized Neural Policies

Coverage | Paper: pp. 1–81 of 81 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all archived notes beyond the reviews are the chair report and decision. The chair mentions a rebuttal absent from the archive. The separate auxiliary technical record referenced on p. 10 is outside the extracted manuscript

[Manuscript](https://openreview.net/pdf?id=5R8LqE51Hr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5R8LqE51Hr) · [Chair](https://openreview.net/forum?id=5R8LqE51Hr&noteId=PpxHTtwuFt) · [Reject](https://openreview.net/forum?id=5R8LqE51Hr&noteId=1aCyNdOgA7)

## How much does a ranking error cost?

Take one trained controller, vary calibration or compiler settings, and execute the actual INT8 programs on Edge TPU and Hailo in simulated tasks. Section 3 (pp. 4–5) first checks program identity and output repeatability, then starts FP32 and compiled episodes from identical resets. An interval wholly below the allowed mean task loss supports approval. One wholly above it establishes degradation. Otherwise defer. On FetchReach a loss of 0.5 return corresponds to one extra centimeter of average goal distance over 50 steps. The Ant threshold instead comes from detectability considerations, with no external application requirement. These are evaluations of particular builds under given task conditions.

Table 6 (p. 19) contains three different answers to whether fidelity works.

* As a broad predictor, mean action-error norm and loss of return have Spearman correlation 0.833 over eight Hailo builds.
* As a universal ordering it fails dramatically. Middle-phase calibration yields a smaller error norm than fixed-random, 0.1779 versus 0.2114, but roughly 34 times the estimated loss, 15.0834 versus 0.4429. The latter interval extends to 0.5120, so even the better build lacks clear approval.
* As a selection rule, minimum norm would have picked the even-episodes build, the best of the eight by observed return. A spectacular inversion lower in the ranking need never change first place. In the separate retrospective selection audit (Table 50, p. 52), minimum RMSE never demonstrably passed over a compatible alternative to select a degraded one. Within-level differences from selection by audit loss remain unresolved.

## Which replication answers which objection?

[qK53](https://openreview.net/forum?id=5R8LqE51Hr&noteId=tYni2sQWm0) finds the exposition and figure labeling hard to follow, regards compounding errors and FP32 comparison as familiar and questions authorship. Page 10 discloses AI assistance and author responsibility. The review’s stronger speculation is unverified. Its summary also blurs the distinction between checking numerical errors and deciding against a task-loss tolerance. A contribution beyond ordinary rollout evaluation would have to show what that distinction changes in practice.

[rdEf](https://openreview.net/forum?id=5R8LqE51Hr&noteId=iMrYpj97Fv) values matched starts, full families and careful uncertainty reporting, yet asks for an explanation with predictive value, including error tails, and materially harmful reversals in another setting. The seven positive early-versus-middle contrasts across eight new policies (Table 19, p. 29) replicate a calibration preference on FetchReach. The single FetchPush Hailo contrast of 1.708 (Table 23, p. 31) extends that question. Neither directly replicates the 34-fold ordering reversal. On Ant a prospective prediction from the error tail gets both sign and scale wrong for the cohort step (p. 34). That failed transfer deserves prominence.

[yobZ](https://openreview.net/forum?id=5R8LqE51Hr&noteId=wfc0ltwj1c) wants the workflow and compiler levels explained up front, a broader test, joint uncertainty and a practical reason to use interval decisions. Changing the whole compiler recipe from level 0 to AdaRound-enabled level 3 improves RMSE eight times. All five return decreases stay inside the practical band after retrospective family adjustment (Table 9, p. 21). Among 64 comparisons clustered within eight fresh policies, 53 improve RMSE and 22 of these lose mean return. Fifteen return intervals lie below zero and none entirely below −0.5. Resampling the fidelity episodes leaves only five overlaps between resolved improvements and negative return intervals under the reported stream (Tables 12–14, pp. 23–25). Separate adjustments do not guarantee joint coverage. At 32 audit seeds the interval and fixed-margin rules both have zero observed conflicts with resolved holdout statuses (Table 45, p. 49).

## A stronger follow-up

The [chair](https://openreview.net/forum?id=5R8LqE51Hr&noteId=PpxHTtwuFt) credits the counterexample but finds limited incremental utility and breadth. The [decision](https://openreview.net/forum?id=5R8LqE51Hr&noteId=1aCyNdOgA7) is rejection. The chair mentions additional architecture results in rebuttal. Their details cannot be checked here.

A useful lead hides in Tables 32 and 36 (pp. 39, 41). Reversing the same 256 inputs moves one build’s terminal success from 69.9% to 97.1%. Each order exactly matches its own first-64 control. Only one of three follow-up cases meets the practical effect criterion. Record the rows actually consumed at each stage. Then lock a prediction of when subset changes will move the chosen build across the task threshold. Evaluate that decision with matched budgets, including deferrals and unresolved holdouts. This tests whether an apparently incidental compiler choice changes what an engineer should deploy.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [qK53](https://openreview.net/forum?id=5R8LqE51Hr&noteId=tYni2sQWm0) | 50 | mixed | The missing definitions and labels are verifiable. The claim about how much of the manuscript was AI-written is unsupported. |
| [rdEf](https://openreview.net/forum?id=5R8LqE51Hr&noteId=iMrYpj97Fv) | 70 | substantive | Asks for predictors of reversals such as error tails after crediting matched starts. Separates replication from explanatory value. |
| [yobZ](https://openreview.net/forum?id=5R8LqE51Hr&noteId=wfc0ltwj1c) | 60 | mixed | Links joint uncertainty to the practical decision. Several additional requests address exposition. |

<!-- checked pages=1-81 reviews=all discussion=all -->
