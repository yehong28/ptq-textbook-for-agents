# The Price of Waiting — Budgeted Online Routing for Latency-Tiered LLM Services

Coverage | Paper: pp. 1–34, all extracted text including references, through Appendix F.5 | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · NFUiPrlPj0](https://openreview.net/pdf?id=NFUiPrlPj0) · [Reject](https://openreview.net/forum?id=NFUiPrlPj0&noteId=2M7IbJxcUv)

## Two kinds of uncertainty

[Assumption 1 and Eq. 3](https://openreview.net/pdf?id=NFUiPrlPj0#page=4) describe fresh stationary requests. A service’s raw quality distribution is common to priority and standard access. Priority costs a known premium and reveals quality before the next decision. Standard costs zero **premium** and pays quality times a known discount of delay. Quality and delay may correlate, so counting completed submissions alone biases the estimate. A request still pending at age k must have delay above k−1. Its discounted reward lies between zero and the supremum of the discount over those possible delays. [Lemmas 5–7](https://openreview.net/pdf?id=NFUiPrlPj0#page=15) use all submissions in the denominator, bound the latent sample mean, then charge each pending item by its cumulative discount envelope.

[Algorithms 1 and 2](https://openreview.net/pdf?id=NFUiPrlPj0#page=6) distinguish penalizing expenditure from constraining it. EQF-LADA rounds running minimum confidence bounds upward. While the resulting cost–value frontier is fixed, a local balance accrues B/T each step and only funds an expensive endpoint when affordable. [Lemmas 9–11](https://openreview.net/pdf?id=NFUiPrlPj0#page=19) certify every prefix and bound lost fractional value by one per binding epoch. This quantization limits scheduler restarts. It concerns allocation estimates, with no weight compression. The [zero-budget lower bound](https://openreview.net/pdf?id=NFUiPrlPj0#page=24) isolates revelation cost, leaving positive-budget optimality open.

## What each objection tests

- [FygH](https://openreview.net/forum?id=NFUiPrlPj0&noteId=wQbdkSCUSp) credits the mathematics but doubts that waiting is selectable in a real multi-GPU service. Separate model pools still allow a scheduler to sell priority. The decisive issue is whether a caller can buy essentially the same output distribution with the promised change in timing. [Appendix F.1](https://openreview.net/pdf?id=NFUiPrlPj0#page=31) constructs both modes from each recorded answer and rescales costs into 0.1–0.3. This construction satisfies the abstraction by design.
- [mjhD](https://openreview.net/forum?id=NFUiPrlPj0&noteId=df90TZRIwH) points out that PD-AO and PD-DC get 0.8416 and 0.8414 on MMLU, 0.8448 and 0.8447 on HellaSwag. [Table 1](https://openreview.net/pdf?id=NFUiPrlPj0#page=33) puts EQF at 0.8916 and 0.8948. Thus switching estimators under one common allocator barely moves the means. The missing cell is the frontier scheduler with arrived-only estimation. The reviewer also flags differences between the analyzed and replayed variants, two fixed binary question populations, synthetic priority, and absent queue feedback. [Appendix F.2–4](https://openreview.net/pdf?id=NFUiPrlPj0#page=32) specifies seeds and sweeps yet leaves the calibrated radius and step unspecified. One hundred paired seeds describe replay variability.
- [gsi6](https://openreview.net/forum?id=NFUiPrlPj0&noteId=ST7Zpoy3fP) challenges overlap with Lancewicki and virtual queues, the additive decomposition in Theorem 4, and lack of policy-induced delays. [Appendix E](https://openreview.net/pdf?id=NFUiPrlPj0#page=29) distinguishes the shrinking upper imputation from zero/one censoring and compares knapsack rules. A sharper comparison would ask which queue controller certifies every prefix, which tolerates temporary excess, and what each loses under repeated restarts. The reviewer asks for theorem settings, modern asynchronous tasks and a wall-clock interpretation. At a constant r decisions per second, discount rate γ per second becomes γ/r per decision. [Eq. 35](https://openreview.net/pdf?id=NFUiPrlPj0#page=16) then gives limiting mass 1/(1−exp(−γ/r)). Higher traffic increases ambiguity even before congestion alters actual delay.

## Verdict and portable test

[The chair](https://openreview.net/forum?id=NFUiPrlPj0&noteId=neRpXkNwPJ) reports no author response and cites applicability, calibration and evidence. [The authors](https://openreview.net/pdf?id=NFUiPrlPj0#page=10) disclose AI help with drafting, proof explanations, interpretation and execution. The prefix certificate survives independently of calibration. The empirical attribution remains unresolved. Cross the two estimators with both allocators, then vary quantization and credit separately under the same prefix rule and tuning allowance. Record reward, unused premium and restart count on identical draws. A gain confined to one scheduler supports an interaction. A gain shared by both estimators under that scheduler would redirect credit to allocation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer FygH](https://openreview.net/forum?id=NFUiPrlPj0&noteId=wQbdkSCUSp) | 60 | mixed | Challenges whether the purported action is available in a multi-pool deployment. GPU separation alone cannot rule out priority scheduling. |
| [Reviewer mjhD](https://openreview.net/forum?id=NFUiPrlPj0&noteId=df90TZRIwH) | 70 | substantive | Uses the near-identical PD pair to design a factorial control and checks calibration against the stated theory. No result for the missing cell. |
| [Reviewer gsi6](https://openreview.net/forum?id=NFUiPrlPj0&noteId=ST7Zpoy3fP) | 70 | substantive | Converts the discount clock into a traffic-rate question and tests where budget and delay actually interact. The suggested queue alternatives still need aligned guarantees. |

<!-- checked pages=1-34 reviews=all discussion=all -->
