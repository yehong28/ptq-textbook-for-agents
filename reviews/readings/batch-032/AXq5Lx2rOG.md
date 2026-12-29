# ACU-RL | When three reviewers ask the same question

[Submission](https://openreview.net/pdf?id=AXq5Lx2rOG#page=1) · 2027 · [Rejected](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=d54nPVjJPA) · Extracted text pp. 1–16 including Appendices A–C. All three reviews, chair and decision. The [chair](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=jYZ4g22wNe) reports no rebuttal.

## The two interventions

The rollout engine samples with four-bit arithmetic. The learner assigns those same tokens probabilities in BF16 before updating. If the learner would have been much less likely to sample a token, ordinary clipped importance weighting can nearly erase its contribution. The [authors](https://openreview.net/pdf?id=AXq5Lx2rOG#page=4) put a floor of 1/5 and a ceiling of 5 on the ratio, then raise it to a changing power between zero and one. This biases the update deliberately. Some fixed floors buy early reward and precede late deterioration. The new idea is to preserve the early signal and **change the update itself** when the risk becomes sustained.

[Appendix B](https://openreview.net/pdf?id=AXq5Lx2rOG#page=14) matters. Eight consecutive excessive mismatches plus a degradation signal can start increasing a drift penalty. The penalty can persist after the gate closes. The policy gradient multiplier falls only under a more severe condition. Their 20% budget is on gradients with respect to sampled log probabilities per microbatch. It says little about the parameter update after multiplication by the Jacobian. A log of gate-open steps alone would miss both the penalty's persistence and the cap's intervention.

## What the objections establish

[zCmq](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=XjK8JBx8lF), [iRFL](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=qTh0oNTXCO) and [eKfY](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=Ksx57DBJmx) independently signed reports asking for the two actuators separately, transfer to TIS or AIS and repeated runs. Treat this as **one experimental question in one forum**. Each reviewer could reach it by comparing the two curves in [Figure 4](https://openreview.net/pdf?id=AXq5Lx2rOG#page=7) with [the switch definitions](https://openreview.net/pdf?id=AXq5Lx2rOG#page=13). The wording and overlap do not establish three independent discoveries or any particular drafting process.

- The controlled comparison exists. With AT-TIS on Omni, mean reward over steps 241–270 rises from 0.213 to 0.381 when both actuators are enabled. Neither individual effect nor the value of timing is identified. The 1.17× speedup concerns the rollout precision change in Qwen3. It does not measure incremental controller cost.
- [Table 1](https://openreview.net/pdf?id=AXq5Lx2rOG#page=8) lets us check zCmq's concentration point. The mean gain over TIS is 1.86 points. WeMath contributes (57.87 − 44.48)/6 = 2.23 points by itself. Across the other five tasks, the changes are −0.17, −1.90, −0.47, −0.67 and +1.00, averaging **−0.44**. Keep the advertised average but change the claim of breadth.
- iRFL identifies a more serious rival. The authors chose [AIS settings](https://openreview.net/pdf?id=AXq5Lx2rOG#page=16) under which the mismatch gate is always one and the variance penalty always zero on Omni. The comparator can still respond to effective sample size. The result tests that setting, and AIS wins by 1.39 points on the math mean anyway. Repeated answers per math problem in [Table 2](https://openreview.net/pdf?id=AXq5Lx2rOG#page=13) cannot replace independent training seeds.

## How to test whether feedback is worth building

Start with the four combinations of scaling and regularization, then transfer the winning pair to ordinary importance sampling. To distinguish feedback from just doing less, replay another seed's recorded multiplier and penalty schedule, aligned by training step. Compare with a reduced learning rate and tune both competitors on equal validation budgets. Log actual post-cap weights, cumulative update sizes, frequency of collapse and time to a specified held-out score. If replay works equally well across seeds, keep the schedule and reconsider the diagnostic story. A schedule learned on the same run would leak information about the trajectory.

## Reviewer evidence

The [paper's AI disclosure](https://openreview.net/pdf?id=AXq5Lx2rOG#page=9) covers the authors' work. No reviewer workflow is disclosed. The public record ends without discussion.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [zCmq](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=XjK8JBx8lF) | 60 | substantive | Points out concentration on WeMath and asks for controller overhead and cross-method controls. Some information repeats the results section. |
| [iRFL](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=qTh0oNTXCO) | 70 | substantive | Connects the inactive AIS terms in Appendix C to unequal validation effort and asks for timing of failures across runs. No follow-up evidence. |
| [eKfY](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=Ksx57DBJmx) | 50 | substantive | The shared-switch objection is correct and the question about fixing thresholds in advance matters. No independent check or discussion distinguishes the reasoning process. |

<!-- checked pages=1-16 reviews=all discussion=all -->
