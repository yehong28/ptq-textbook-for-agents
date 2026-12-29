# ACT-SNN — Activity-Constrained Two-Stage Conversion for Efficient Spiking Large Language Models

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=TlO7NHkqAg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=TlO7NHkqAg) · [Chair](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ZApn2jnjDf) · [Accept](https://openreview.net/forum?id=TlO7NHkqAg&noteId=TpSX5tQD4U)

## The reviewer who found the missing memory condition

ACT-SNN fits a change of basis and static channel thresholds to a frozen language model. Calibration penalizes excessive average absolute transformed activation. Inference emits signed unit spikes for eight stimulus steps and allows another eight steps for signals to settle (pp. 4–7, Algorithm 1). The rationale for pipelining is that a later stage can begin before the preceding stage finishes its entire temporal sequence (p. 23).

[qZjp](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ijLTylMdIP) first asks which part is new relative to FlatQuant, earlier activity control and differential coding. [The authors](https://openreview.net/forum?id=TlO7NHkqAg&noteId=Ekcobfq4Ce) distinguish calibration of a representation from training the network, and a one-sided excess penalty from matching a target. [The next reply](https://openreview.net/forum?id=TlO7NHkqAg&noteId=nhq4kErKa4) acknowledges inherited operators and gives their mixed precisions. A requested [factorial ablation](https://openreview.net/forum?id=TlO7NHkqAg&noteId=s5ziENDl7e) finds that projecting conflicting reconstruction gradients helps the budget penalty slightly, raising five-task accuracy from 71.26 to 71.97, but devastates plain L1 at the tested strength, from 68.13 to 29.77. The projected gradient can leave the activity term unopposed. Comparing tuned penalties at equal realized activity could separate this interaction from poor tuning.

Then [qZjp constructs a counterexample](https://openreview.net/forum?id=TlO7NHkqAg&noteId=YqOlEmqDjH). Two successive layers each require 80 KiB per processor with only 96 KiB of data memory available. Alternating them eagerly for sixteen steps means 32 loads instead of two. [The authors concede](https://openreview.net/forum?id=TlO7NHkqAg&noteId=RtiHDjV7sb) that keeping one stage resident and buffering its whole output avoids the extra loads but eliminates pipeline speedup. Benefits require simultaneous residency of consecutive stages.

[qZjp still wants validation](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ZhfcCAFbuR). [A new simulation](https://openreview.net/forum?id=TlO7NHkqAg&noteId=mBV9f8WTEl) models aggregated events in one Llama-2-7B block and adds analytical costs for unsupported operations and transfers. Hybrid latency drops from 22.134 seconds with one resident stage to 10.332 with five. Each resident stage gets its own partition. This is a resource sweep, and the benefit over an optimized serial baseline using the same total resources remains open. [qZjp moves to weak acceptance](https://openreview.net/forum?id=TlO7NHkqAg&noteId=Ot1wbF9JST), requesting explicit budgets and scripts.

## Net spikes and elapsed time answer different questions

[XXvK](https://openreview.net/forum?id=TlO7NHkqAg&noteId=mowXMxSA7J) observes that +1 followed by −1 costs two events despite a net response of zero. [The reply](https://openreview.net/forum?id=TlO7NHkqAg&noteId=7cBe8Z2OgG) confirms actual unfolded activity falls from 2.32 to 1.42 in Table 3. A budget parameter of one cannot be interpreted as a guaranteed limit of one event. The [expanded accounting](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ldl0p0YXiq) includes repeated floating-point nonlinearities and predicts 19.2% savings per 7B block against a conventional SNN. The paper’s original INT4 arithmetic comparisons use a different baseline and narrower boundary (pp. 23–26). [XXvK’s second answer](https://openreview.net/forum?id=TlO7NHkqAg&noteId=RUk01TTdqx) clarifies the finite-time issue. The review records an increase to 3.

[VmUZ](https://openreview.net/forum?id=TlO7NHkqAg&noteId=VDSttlUyYb) asks whether eight relaxation steps suffice. [The authors](https://openreview.net/forum?id=TlO7NHkqAg&noteId=6rOrIdxjbd) report complete silence only after 68 relaxation steps on the tested Qwen model. Mean layer discrepancy actually rises from 0.1944 to 0.2069. The theorem concerns the ideal settled response (pp. 16–19). Numerical precision remains a plausible explanation for the discrepancy. [VmUZ maintains weak acceptance](https://openreview.net/forum?id=TlO7NHkqAg&noteId=NPX9mI56Sw) and the [chair](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ZApn2jnjDf) accepts the narrower contribution. The simulation and settling results are discussion evidence.

## Place duplicated text by technical content

All four prose fields of VmUZ match [FGw6 on QuantaSpike](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=EKWeRYnb0m). The neuron, transformation and eight-step question fit ACT-SNN. Ratings differ. Repetition proves neither shared identity nor AI authorship. Excluding this text entirely still leaves the independent resource counterexample and XXvK’s challenge about settling. Page 10 discloses author LLM use for writing and formatting.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qZjp](https://openreview.net/forum?id=TlO7NHkqAg&noteId=ijLTylMdIP) | 80 | substantive | Constructs a resource-specific counterexample, distinguishes analytical from simulated validation and updates conditionally. Equal-resource scheduling remains open. |
| [XXvK](https://openreview.net/forum?id=TlO7NHkqAg&noteId=mowXMxSA7J) | 70 | substantive | Distinguishes net signed count from actual spike activity and challenges repeated nonlinear costs. Reports a score change without detailing each resolution. |
| [VmUZ](https://openreview.net/forum?id=TlO7NHkqAg&noteId=VDSttlUyYb) | 60 | substantive | The duplicated review belongs here and correctly distinguishes finite termination from an eight-step bound. The follow-up is brief and the original cost omission claim needs qualification. |

<!-- checked pages=1-26 reviews=all discussion=all -->
