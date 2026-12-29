# Tail-W4: Predictive Precision Scheduling for the Long Tail of RL Rollouts
Coverage | Paper: submitted extracted text pp. 1–25 of 25 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 5 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=LfMs6G4Duf) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=LfMs6G4Duf&noteId=34EYfBYk6U)

## Two prices for a token

The proposal schedules a single switch in a synchronous RL rollout. Under weight-only INT4 a late token can cost less GPU time, yet an early change in the sampler may keep many more requests alive. Each additional token then incurs both decoding and training costs. [Figures 2–4 and Eq. 2, pp. 3–4](https://openreview.net/pdf?id=LfMs6G4Duf#page=3) document this on Qwen3.5-9B. Under matched prompts W4 produces 44% more tokens and hits the cap 7.8% versus 2.0% of the time. Fitted downstream cost adds 0.694 s per thousand tokens. The 44% figure uses B = 64 and is distinct from the training-window estimate in Table 1.

[Sections 4.2–4.5](https://openreview.net/pdf?id=LfMs6G4Duf#page=5) condition completion probabilities on the BF16 prefix length before switching. For each candidate frontier, predict total surviving tokens and the chance that the batch is still nonempty, then charge decoding at the conditional mean live batch. Revisit the decision until the current switch beats waiting. [Appendices A.3–A.5](https://openreview.net/pdf?id=LfMs6G4Duf#page=14) discount previous observations, treat switches and caps as censoring, and constrain each group's change to a hazard multiplier. This cannot see drift confined to an unobserved tail. Runtime retains BF16 prefix state while [calibration](https://openreview.net/pdf?id=LfMs6G4Duf#page=21) recomputes it under W4. The simulated, teacher-forced divergence test on 16 traces favors reuse. The packed LoRA branch and stream overlap also speed BF16 [Table 3](https://openreview.net/pdf?id=LfMs6G4Duf#page=12).

## What the same checkpoint costs

[Table 1](https://openreview.net/pdf?id=LfMs6G4Duf#page=7) gives the sharpest systems counterexample. At B = 32 on 9B the BF16 and uniform-W4 rollout means are both 261 s. Total step time goes from 359 to 408 s because downstream work grows. Delaying quantization gives 329 s. On 4B the corresponding totals are 302, 294 and 239 s. These are measured steps 9–48, independently sampled at identical prompt order. [Table 2](https://openreview.net/pdf?id=LfMs6G4Duf#page=8) shows removing the online adjustment costs 27 s, versus roughly 13 s each for removing downstream cost, variable decode latency or replanning. [Figures 14–16](https://openreview.net/pdf?id=LfMs6G4Duf#page=17) distinguish replicated-worker measurements from projections and actual trajectories from hypothetical continuations.

- [8k4i](https://openreview.net/forum?id=LfMs6G4Duf&noteId=Ihvs9ZrsL5) questioned training quality, W8 alternatives and dual residency. [The reply](https://openreview.net/forum?id=LfMs6G4Duf&noteId=ujLkJcbgFG) reports fewer truncated importance ratios, closer Eurus-2-RL rollout accuracy and faster W4 than W8A16 for small batches on RTX PRO 6000. This still leaves W8A8 and the W8 training cost-quality comparison open. Rollout cache capacity pays for the extra weights even if peak memory occurs during training.
- [F2w1](https://openreview.net/forum?id=LfMs6G4Duf&noteId=sbF0XwmlDy) credited the engineering and requested matched preparation costs, cheap fixed schedules, PMPD and FlexQuant comparisons, and identical training budgets and correction across seeds. [The authors](https://openreview.net/forum?id=LfMs6G4Duf&noteId=0kJe9SVGca) measured about 30 minutes of extra preparation on 4B assuming BF16 reuse, implying 29 steps to break even at 63 s saved. This replaces neither the separate mixed-source 9B estimate of 3.02 steps nor an end-to-end deployment measurement. Reported KV occupancy was at most 17%. Calibration-only and pilot choices were 10% and 6.3% slower while hindsight fixed switches tied. [The revision notice](https://openreview.net/forum?id=LfMs6G4Duf&noteId=reWLCxaST6) adds related work and suggests combining training corrections. It leaves the negative quality result unexplained.
- [FnYH](https://openreview.net/forum?id=LfMs6G4Duf&noteId=9DJIAV3Cup) asked about forecast errors, policy drift and transfer beyond GSM8K. [The reply](https://openreview.net/forum?id=LfMs6G4Duf&noteId=wCxXmUBrs1) cites the frozen-calibration speedup of 1.14× and estimates 1.23× with periodic BF16 exploration. The latter is a projection. [The reported revision](https://openreview.net/forum?id=LfMs6G4Duf&noteId=J7V1ezwtRa) gives 1.16–1.31× length inflation across tasks, evidence for the cost mechanism. It supplies no corresponding matched learning trajectories in this archive. The submitted appendix ends at A.12.

## A fast step can still teach the wrong policy

[Appendix A.11, p. 23](https://openreview.net/pdf?id=LfMs6G4Duf#page=23) is decisive for interpretation. Phi trained with truncated importance sampling and Tail-W4 reaches 63.1% versus 61.7% BF16 at 32 steps on 211 selected questions. Both started at 62.5%. The 9.5% training-cost reduction counts step timers. Another 48-step configuration with 1,024 training questions ends at 56.8% versus 60.9%. Dataset, budget and evaluation sampling changed, so this cannot isolate duration.

The [chair](https://openreview.net/forum?id=LfMs6G4Duf&noteId=wlf4rDaLeK) identifies the deeper issue. Equal lengths can conceal altered EOS hazards, entropy and reasoning choices. Teach generated workload as an outcome of precision. Test whether a workload predictor also protects learning by matching lengths across policies, comparing teacher-forced EOS and nonterminal distributions on shared prefixes, then running the four requested policies with identical correction and independent training seeds. Report total cost to a prespecified common-precision held-out target, including runs that never reach it.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [8k4i](https://openreview.net/forum?id=LfMs6G4Duf&noteId=Ihvs9ZrsL5) | 60 | substantive | Questions dual residency and W8 alternatives while requiring actual training quality. No independent timing evidence. |
| [F2w1](https://openreview.net/forum?id=LfMs6G4Duf&noteId=sbF0XwmlDy) | 70 | substantive | Fixes training and preparation budgets and asks whether a cheap fixed schedule yields the same benefit as prediction. |
| [FnYH](https://openreview.net/forum?id=LfMs6G4Duf&noteId=9DJIAV3Cup) | 60 | substantive | Raises forecast drift after calibration and transfer beyond GSM8K. The refreshed speed estimate comes from the reply. |

<!-- checked pages=1-25 reviews=all discussion=all -->
