# Optimal Depth of Neural Networks — Resource-Correct Stopping with Bounded Logit Increments

Coverage | Paper: pp. 1–99 of 99 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=aIMXLQfuIK#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aIMXLQfuIK) · [Chair](https://openreview.net/forum?id=aIMXLQfuIK&noteId=KDj278e3tR) · [Reject](https://openreview.net/forum?id=aIMXLQfuIK&noteId=yYL0sc2cBT)

## What is optimal when an earlier exit can still win?

A classifier can execute three more layers and still return the first prediction. The authors charge for all three plus every attempted inspection. Their benchmark is the best confidence minus execution cost at any depth in hindsight, without inspection charges. They seek the earliest point on a fixed inspection schedule where the observed past and all allowed future trajectories put regret below tolerance (Theorem 1, pp. 2–3). The hidden computation may be complex. The imposed restriction is that each step can only change each accumulated logit by a known amount.

One feasible future raises the currently largest logit and lowers every other logit by the maximum at each step. It attains the confidence ceiling throughout. A separate test asks whether another class could ever beat the best score already recorded, with ties going to earlier exits (Theorem 3, pp. 4–5, 44). Page 62 illustrates why this needs extra information. At the same top probability of 0.6 and remaining radius of 0.6, competitors starting at 0.39 and 0.20 can reach about 0.680 and 0.454 respectively. Only the first can overturn recall. Even exact agreement with full recall can preserve a wrong decision.

## What do the reviewers disagree about?

[Haux](https://openreview.net/forum?id=aIMXLQfuIK&noteId=BvUA4aTyHe) values the single trajectory proving attainability and the distinction between regret and label preservation. The reviewer asks why batch 32 slows down, and criticizes scope and presentation. The current dataset is named on pp. 2 and 9, but the two convolutional layers, frozen prefix and three residual updates are much easier to find on p. 54. The older CIFAR-100 result (pp. 84–85, 96) concerns a different ResNet verifier. Its failure to improve on trivial headroom says little about applying a bounded-update architecture at scale.

[MqKy](https://openreview.net/forum?id=aIMXLQfuIK&noteId=CyQbETPTZf) regards the first theorem as elementary and the literature comparison and tasks as inadequate. The fully connected description fits the older MNIST study. The active comparison uses Fashion-MNIST and a convolutional prefix. A sharper objection follows from the authors’ own archived proof on p. 90. For a scalar worst-case maximum, exact marginal supports suffice even if different paths attain them. The joint witness gives an elegant construction. Its simultaneous attainment is stronger than this regret calculation requires.

[Rvpb](https://openreview.net/forum?id=aIMXLQfuIK&noteId=QwwfLmIbNm) asks which rules compete, how recall differs from Qi and Yang’s policies, and why confidence is the objective. Equations 1–3 specify the increment limits and comparator, but the treatment of randomized policies is implicit. Under zero-error certification, positive acceptance probability on a failed prefix encounters the same violating continuation. Allowing occasional errors changes the question. The reviewer also distinguishes precomputed thresholds, bounded integer arithmetic and native compilation. Proposition 2’s implementation guarantee covers ten classes and four exits.

## Which effects survive timing?

Tables 2–4 and 7 show that protecting recall changes two of 300 schedule choices, yet an unchanged schedule can still refuse more stops. At price 0.04, ratio one-third and fee 4,096, selected schedules inspect only exit zero. That path yields paired median speedups of 1.104× and 1.073× at batch 1,000, 0.915× and 0.991× at 32. Test the cost of masking and shrinking the active batch separately from the arithmetic gate. The timing totals alone cannot assign blame.

The [chair](https://openreview.net/forum?id=aIMXLQfuIK&noteId=KDj278e3tR) cites presentation, motivation for the bound and scale, referring to responses and discussion absent from both archived note sources. Page 12 marks pp. 22–99 as archival development. Repeated results there are not independent replications. Page 10 discloses AI help with derivations, implementation, literature checks, editing and artifact validation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Haux](https://openreview.net/forum?id=aIMXLQfuIK&noteId=BvUA4aTyHe) | 60 | substantive | Locates the distinction between two guarantees and asks for batch-specific profiling. The older ResNet run uses a different verifier. |
| [MqKy](https://openreview.net/forum?id=aIMXLQfuIK&noteId=CyQbETPTZf) | 50 | mixed | Raises novelty relative to conditional computation but offers no competing theorem and conflates the older and active models. |
| [Rvpb](https://openreview.net/forum?id=aIMXLQfuIK&noteId=QwwfLmIbNm) | 70 | substantive | Distinguishes three implementation claims and asks for the precise policy class and relation to two recall problems. The increment inequality itself is already explicit. |

<!-- checked pages=1-99 reviews=all discussion=all -->
