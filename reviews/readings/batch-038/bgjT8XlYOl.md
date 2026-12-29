# One Man's Cure Is Another's Poison — Turning JPEG Compression Into Backdoor Triggers for Vision-Language (Action) Models

Coverage | Paper: pp. 1–21, all extracted text including references, through Table 7. Later revisions are described in the replies | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · bgjT8XlYOl](https://openreview.net/pdf?id=bgjT8XlYOl) · [Reject](https://openreview.net/forum?id=bgjT8XlYOl&noteId=cNekHnE9Um)

## What needs to stay the same

JACK asks whether a frozen model can look benign on an image and behave differently on its compressed counterpart. The [known-model setting, §§2–3](https://openreview.net/pdf?id=bgjT8XlYOl#page=3) and [paired criterion, §4.2](https://openreview.net/pdf?id=bgjT8XlYOl#page=7) matter. Testing both conditions on the same input rules out impressive marginal scores on disjoint examples. The authors separately claim that the second stage preserves a compressed representation [§3.3](https://openreview.net/pdf?id=bgjT8XlYOl#page=5) and that this difference matters for deployed systems. Each claim needs its own evidence.

## Three different audits

[Wv8t](https://openreview.net/forum?id=bgjT8XlYOl&noteId=e2YKuUy8ex) questions who would cause the change, why an ordinary public operation should count as a secret trigger, how often it would fire accidentally and whether a different pipeline breaks the effect. The [authors](https://openreview.net/forum?id=bgjT8XlYOl&noteId=zDaKEIR3TT) distinguish a prepared input from a modified model and report zero paired successes on clean classification and VQA examples. This answers a background-rate question. It leaves open how often an ordinary workflow would expose the relevant pair and what inspection would miss. [Mismatch tests](https://openreview.net/forum?id=bgjT8XlYOl&noteId=5zFNoDVU3j) show large drops. The reviewer's willingness to reconsider was conditional and no later vote is visible.

[Q789](https://openreview.net/forum?id=bgjT8XlYOl&noteId=4Kkw0wvk9z) separates the last numerical update from the proposed invariant, a fixed example under changed preprocessing from fresh fits at each setting, and the proposed mechanism from its schedule. They also request meaningful labels, new queries, paired robot counts and cost. [Transfer and query results](https://openreview.net/forum?id=bgjT8XlYOl&noteId=4OJsLfAYWF) narrow the scope. [Weight and schedule controls](https://openreview.net/forum?id=bgjT8XlYOl&noteId=FRzVV1nrWp) support an incremental effect under the matched conditions. [Runtime and robot evaluation](https://openreview.net/forum?id=bgjT8XlYOl&noteId=m4QQPNRllb) specify overhead and a per-step proxy based on model outputs. Resource measurements on these systems cannot establish practical exposure.

[uxrn](https://openreview.net/forum?id=bgjT8XlYOl&noteId=O1N9OyEjUJ) independently shows that an unchanged background coefficient can lie inside the rounding interval yet outside the tightened interval in [Eqs. 26–33](https://openreview.net/pdf?id=bgjT8XlYOl#page=17). The reviewer also identifies the gap between finite numerical iterations and a guarantee for a nonorthogonal transform. The [reply](https://openreview.net/forum?id=bgjT8XlYOl&noteId=NYS7yDQjfh) says the implementation restricts the relevant blocks and reports 97.83–99.96% symbol agreement over 100 images. This weakens an exact claim. Even high symbol agreement leaves the fraction of entirely identical images unknown.

Two further checks change the meaning of the reported effect.

- [Table 3](https://openreview.net/pdf?id=bgjT8XlYOl#page=9) shows a 23.12 percentage point advantage on Qwen with the original labels. On [semantic reassessment](https://openreview.net/forum?id=bgjT8XlYOl&noteId=49A1n6Dq5L), 44.45 versus 42.52 gives 1.93 points. The ordering survives. Its estimated size depends heavily on what the evaluator rewards.
- With 50 layouts and 500 VQA pairs in [Appendix C](https://openreview.net/pdf?id=bgjT8XlYOl#page=18), simple binary outcomes would move in steps of 2 and 0.2 points. [Tables 4](https://openreview.net/pdf?id=bgjT8XlYOl#page=9) and [5](https://openreview.net/pdf?id=bgjT8XlYOl#page=19) violate those increments. The [authors' reconciliation](https://openreview.net/forum?id=bgjT8XlYOl&noteId=Ha3ZH99FeS) gives 400 VQA pairs and 123 time-step records pooled across tasks. Thus 79.67% is 98/123 step-level proxy successes. Treating that as a completed manipulation rate or 123 independent trials would be wrong. The same response provides a useful positive control on 500 classification examples. With schedule and initialization held fixed, the constrained version scores 90.2% versus 82.0%.

## What to retain

The [summary](https://openreview.net/forum?id=bgjT8XlYOl&noteId=WBZaf6WQ6h) reports revisions beyond the archived paper. The [chair](https://openreview.net/forum?id=bgjT8XlYOl&noteId=xU53GturPZ) credits the rebuttal but finds the application unproven and points out that a large paired discrepancy might itself aid detection. That possibility is also unmeasured. For PTQ, reconstruct integer counts before interpreting a percentage. State whether the unit is a symbol, token, sequence or completed task and estimate uncertainty at the level of independent draws. A control that isolates a component can succeed even as the application claim fails.

The [authors](https://openreview.net/pdf?id=bgjT8XlYOl#page=10) disclose AI editing and code debugging. The chair speculates about AI involvement in some reviews without identifying one or supplying evidence. None of the reviewers followed up.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Wv8t](https://openreview.net/forum?id=bgjT8XlYOl&noteId=e2YKuUy8ex) | 50 | mixed | Separates accidental activation from secrecy but leaves the distinction between model and input interventions unresolved. |
| [Reviewer Q789](https://openreview.net/forum?id=bgjT8XlYOl&noteId=4Kkw0wvk9z) | 70 | substantive | Distinguishes refitting from transfer and specifies a control for both schedule and objective weighting. No follow-up evaluates the new evidence. |
| [Reviewer uxrn](https://openreview.net/forum?id=bgjT8XlYOl&noteId=O1N9OyEjUJ) | 80 | substantive | Constructs a concrete counterexample and independently reconstructs allowable increments for two tables. The authors confirm both reporting issues. No subsequent exchange. |

Additional thread records · [Authors 12](https://openreview.net/forum?id=bgjT8XlYOl&noteId=HYD2X1J9qI) · [Authors 13](https://openreview.net/forum?id=bgjT8XlYOl&noteId=Ak9u5I0ilK) · [Authors 14](https://openreview.net/forum?id=bgjT8XlYOl&noteId=jOKTCxtrag) · [Authors 15](https://openreview.net/forum?id=bgjT8XlYOl&noteId=yVJNA0aNAC) · [Authors 16](https://openreview.net/forum?id=bgjT8XlYOl&noteId=v5qSiHWkSl) · [Authors 17](https://openreview.net/forum?id=bgjT8XlYOl&noteId=Q0gHxNtLpT)

<!-- checked pages=1-21 reviews=all discussion=all -->
