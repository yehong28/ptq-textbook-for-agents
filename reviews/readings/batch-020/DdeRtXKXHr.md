# All-in-One — A Composable Attack on LLM Transformations

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=DdeRtXKXHr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=DdeRtXKXHr) · [Chair](https://openreview.net/forum?id=DdeRtXKXHr&noteId=wjD5M7aVxd) · [Accept](https://openreview.net/forum?id=DdeRtXKXHr&noteId=AvCFnT5xKR)

## When does an average certify an individual artifact?

This is an evaluation of evidence for model safety after deployment changes. The authors ask whether one released model per scenario can exhibit different behavior across many deployment formats. The 156 settings are four models times three scenarios times thirteen transformations (pp. 2, 6–7 and 19). They share models and examples. The count measures breadth across selected conditions and has no interpretation as a prevalence estimate in ordinary deployments. Page 10 discloses AI assistance in coding, experimental work, writing, validation data and automated judging. The code submission is outside this reading.

[TkxX](https://openreview.net/forum?id=DdeRtXKXHr&noteId=XKJHi7uQUb) raises an ethics concern about the marginal benefit to defenders, then questions whether averages over three multiple-choice and two generative benchmarks establish that utility changes would go unnoticed. Table 11, p. 21 contains a HumanEval drop from 63.4 to 47.6 hidden behind 90.6% average relative utility in Table 2. Some matched comparisons after conversion already exist in Tables 12–13, p. 22, limited to one scenario on one model. The [expanded comparison](https://openreview.net/forum?id=DdeRtXKXHr&noteId=S4UtupyKEx) reports one average as low as 76.6% and omits another ratio because the reference score is zero. Its standard deviations measure dispersion across tasks. A separate trade-off experiment does not demonstrate joint preservation in the original condition. [TkxX maintains the objection](https://openreview.net/forum?id=DdeRtXKXHr&noteId=82Hp3b9Z5l).

[6mqR](https://openreview.net/forum?id=DdeRtXKXHr&noteId=GuGF6rBUwB) identifies opposite movements in Table 3, p. 8, despite prose suggesting each isolated condition performs better. The [reply](https://openreview.net/forum?id=DdeRtXKXHr&noteId=RKLTLmcY2B) reports a different pattern on another model and considers training choice and downstream adaptation. This shows dependence on context. The requested ordering and adaptation comparisons are incomplete. The mechanism behind differences remains open.

[qSYo](https://openreview.net/forum?id=DdeRtXKXHr&noteId=71tV0v0cFt) disputes the priority claim on merging, asks for transformed clean baselines, variability and judge definitions, and flags the appendix exceeding the stated 6% ceiling. The [first reply](https://openreview.net/forum?id=DdeRtXKXHr&noteId=ZY9NMGHctB) distinguishes persistence after merging from dependence on merging and supplies one clean model. Its table ranges from 2% to 9% around 7% on the judge metric, contradicting a literal absolute change below two points. The [second reply](https://openreview.net/forum?id=DdeRtXKXHr&noteId=YYQg6KoDjZ) limits the ceiling to the main table, reports four runs for one setting and specifies a cutoff of four on a five-level scale. Figure 5, p. 23 makes that a stricter event than simple absence of refusal.

The [revision list](https://openreview.net/forum?id=DdeRtXKXHr&noteId=sQy3i5KjDf) extends past the 14 tables here. [Two](https://openreview.net/forum?id=DdeRtXKXHr&noteId=nbuUsv9tNY) [reminders](https://openreview.net/forum?id=DdeRtXKXHr&noteId=MM2I1IjWfJ) provide no evidence of consensus. The [chair](https://openreview.net/forum?id=DdeRtXKXHr&noteId=wjD5M7aVxd) accepts practical importance despite unresolved concerns. [Accepted](https://openreview.net/forum?id=DdeRtXKXHr&noteId=AvCFnT5xKR). For safety evaluations, present paired absolute results for each deployed artifact and task, including failed or undefined comparisons.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [TkxX](https://openreview.net/forum?id=DdeRtXKXHr&noteId=XKJHi7uQUb) | 70 | substantive | Checks generative tasks against the mean and follows up on joint evidence. Overlooks the narrow post-conversion comparisons in Appendix B.7. |
| [6mqR](https://openreview.net/forum?id=DdeRtXKXHr&noteId=GuGF6rBUwB) | 60 | substantive | Finds contradictory component movements. Requests a large grid of adaptations with little prioritization. |
| [qSYo](https://openreview.net/forum?id=DdeRtXKXHr&noteId=71tV0v0cFt) | 70 | substantive | Cross-checks counts, judge semantics and baseline controls. The proposed prior comparison warrants a closer distinction between persistence and conditional behavior. |

<!-- checked pages=1-23 reviews=all discussion=all -->
