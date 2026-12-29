# How You Build Superintelligence — From Scaling Laws to Construction Laws

Coverage | Paper: pp. 1–24, all extracted text including references and supplement A–K, using continuous PDF page numbers | Reviews: 5/5 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · ELBs8YHQwb](https://openreview.net/pdf?id=ELBs8YHQwb) · [Reject](https://openreview.net/forum?id=ELBs8YHQwb&noteId=jYJGJ6YxwQ)

## Does the optimizer solve the problem used to grade it?

The paper asks which configuration can reach a stated performance target within multiple resource limits. [Sections 2–3, pp. 2–3](https://openreview.net/pdf?id=ELBs8YHQwb#page=3) separate reliability per task from breadth across tasks. Given simultaneous bounds on prediction, costs and task sampling, Theorem 3.1 brackets the minimum cost using possible and conservative qualifying configurations. A small prediction error can still force large extra expenditure if tightening the target leaves only expensive options. [Appendix C.3, p. 15](https://openreview.net/pdf?id=ELBs8YHQwb#page=15) constructs two observationally identical worlds where the cheap choice qualifies in only one.

[Table 3, p. 7](https://openreview.net/pdf?id=ELBs8YHQwb#page=7) applies a fitted loss relation to choose architecture, bits and training tokens on TinyStories. [Appendix J.1, p. 20](https://openreview.net/pdf?id=ELBs8YHQwb#page=20) describes row-wise straight-through quantization during training, floating-point kernels and packed-weight accounting. The six selected comparisons all pass a **relative** 0.010-nat/byte noninferiority test against eight bits. Selection used an **absolute** loss target. E3 seed 0 qualifies despite missing that target, 0.792312 vs 0.786164. The largest held-out fit residual, 0.040094, is much larger than the tolerance and supplies no uniform uncertainty envelope.

## The counterexample elicited by review

[wMg3](https://openreview.net/forum?id=ELBs8YHQwb&noteId=yrXo18iI1p) valued prospective testing and honest failure reporting, questioned the broad title and theoretical advance, and asked for fit sensitivity, matched search and a single cheaper neighbor. [The initial reply](https://openreview.net/forum?id=ELBs8YHQwb&noteId=aMRK8Lsgb1) notes the predicted five-bit E2 loss of 0.820668 exceeds the absolute target of 0.818168. [The completed experiment](https://openreview.net/forum?id=ELBs8YHQwb&noteId=2RMI9lYV6c) holds model C, 70,189,056 tokens and two seeds fixed. The five-bit model needs 4.501 MB vs 5.391 MB at six bits, 16.5% less. Both simultaneous upper limits for excess loss, 0.005124 and 0.003738, pass the declared comparative criterion. The test stream was reused. This defeats a claim of minimal storage under that criterion while preserving the original six-bit feasibility finding.

[The revision summary](https://openreview.net/forum?id=ELBs8YHQwb&noteId=gHGeYN9yAt) reports four alternative fits, simultaneous adjustment and a retrospective grid also choosing five bits. Those analyses are absent from this archived manuscript. A retrospective grid over recorded models is weaker than prospective comparison against independent search at equal cost. [wMg3](https://openreview.net/forum?id=ELBs8YHQwb&noteId=tCAsl1iTOS) retained 2 and considered fit sensitivity and matched search unresolved.

## Four other readings of the argument

- [caiU](https://openreview.net/forum?id=ELBs8YHQwb&noteId=s8y50glLAH) saw straightforward inversion of existing compute-optimal scaling. [The authors](https://openreview.net/forum?id=ELBs8YHQwb&noteId=jklSenkyzz) gave two settings with the same best loss at every budget yet opposite three-to-one allocations. After [a request for precision](https://openreview.net/forum?id=ELBs8YHQwb&noteId=RsxJcezQyz), [they conceded](https://openreview.net/forum?id=ELBs8YHQwb&noteId=oltnqRMHR4) a known multivariate response can already determine the optimizer. The distinction holds for observing optimal values alone.
- [bMmT](https://openreview.net/forum?id=ELBs8YHQwb&noteId=AbVHX52csS) valued the failed retrieval prediction and asked how separability and convexity could survive larger scales. [The reply](https://openreview.net/forum?id=ELBs8YHQwb&noteId=tvbIcibKZf) distinguishes the finite-family uncertainty theorem from closed forms requiring those assumptions. Extrapolation to large models remains untested.
- [k9Hz](https://openreview.net/forum?id=ELBs8YHQwb&noteId=col4d4zaiX) wanted motivated hypotheses and a plot auditing the 11 fit points. [The reply](https://openreview.net/forum?id=ELBs8YHQwb&noteId=v52MEfwqpo) explains that task outcomes induce the distribution, independent samples allow a concentration bound, and the divergence formula measures the cost of fixed allocation. The user specifies thresholds and breadth.
- [tzf6](https://openreview.net/forum?id=ELBs8YHQwb&noteId=NQSraQMS5h) objected to jargon, predictive value and a path example they judged refuted by varying each resource. [The reply](https://openreview.net/forum?id=ELBs8YHQwb&noteId=40XEJwKgTz) correctly notes that intervention supplies precisely the missing information. [Appendix B, pp. 13–14](https://openreview.net/pdf?id=ELBs8YHQwb#page=14) explicitly restricts observation to the equal-resource path.

[The chair](https://openreview.net/forum?id=ELBs8YHQwb&noteId=0Z2tuQ6DwW) found the presentation, novelty and broad capability claims unresolved.

## What travels to PTQ

Predeclare a single decision inequality and apply it during search and qualification. Test the cheapest excluded neighbor before optimizing the predictor further. For a discrete speedup, inspect actual threshold counts. [Table 4 and Appendix J.3, p. 22](https://openreview.net/pdf?id=ELBs8YHQwb#page=22) show the separate retrieval intervention improved four-probe coverage by 6.63 points but achieved 251/362 successes where 254 were needed. Both policies required eight probes on the tested grid. The declared twofold saving failed despite a real descriptive gain.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [wMg3](https://openreview.net/forum?id=ELBs8YHQwb&noteId=yrXo18iI1p) | 70 | substantive | Narrows an ambitious headline to a prospective five-bit test and returns to the unresolved fixed-budget comparison. |
| [caiU](https://openreview.net/forum?id=ELBs8YHQwb&noteId=s8y50glLAH) | 70 | substantive | Compares the proposed inversion with an existing scaling law and follows up on what the authors’ counterexample distinguishes. |
| [bMmT](https://openreview.net/forum?id=ELBs8YHQwb&noteId=AbVHX52csS) | 60 | substantive | Values the failed forecast and questions when separability and convexity survive scale. No larger test available. |
| [k9Hz](https://openreview.net/forum?id=ELBs8YHQwb&noteId=col4d4zaiX) | 60 | mixed | Requests the plot needed to inspect the eleven fit observations. Many other concerns address presentation. |
| [tzf6](https://openreview.net/forum?id=ELBs8YHQwb&noteId=NQSraQMS5h) | 50 | mixed | The objection about predictive value matters. The response identifies a difference between resource interventions and path evidence. Style is uninformative. |

<!-- checked pages=1-24 reviews=all discussion=all -->
