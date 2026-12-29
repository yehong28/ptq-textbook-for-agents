# Neural Dynamics as the Composition of Quantized Units

Coverage | Paper: pp. 1–22, all extracted text including references and appendices. Some figure labels are garbled | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · IYnHo278PI](https://openreview.net/pdf?id=IYnHo278PI) · [Reject](https://openreview.net/forum?id=IYnHo278PI&noteId=PQ3PkxVI40)

## What would let a learning theory predict the next skill?

Here “quanta” are reusable computations acquired over training. This is a learning dynamics paper, with no low-precision arithmetic. [Sections 3–4, pp. 3–6](https://openreview.net/pdf?id=IYnHo278PI#page=3) posit an accessible frontier of skills given those already acquired. A skill needed by fraction p of examples, requiring projected progress d at conditional speed s, should take time proportional to κ/p with κ = d/s. This heuristic needs a useful direction in parameter space, negligible systematic progress from unrelated examples and approximately stable conditions. The point of κ is that learning a parent can make a child easier.

Hierarchical sparse parity composes local parities by NAND. The learner can take shortcuts. At direct child-to-parent sampling ratios 1.1 and 5, children cross the sustained functional threshold first in 0/96 and 73/96 comparisons respectively. In a separate 60-node hierarchy the time fit against direct query frequency has exponent −0.982 and R² 0.914, rising to 0.932 with depth as a cost proxy [Appendix B, p. 15](https://openreview.net/pdf?id=IYnHo278PI#page=15). Direct frequency and aggregate demand including descendant queries diverge. A dependency in the task generator need not constrain the learner.

## Which part convinced each reader?

- [J7bq](https://openreview.net/forum?id=IYnHo278PI&noteId=rjsI1Q1pXi) valued the abstraction but questioned a unique learning direction in an overparameterized model, whether d is available before training and the density of the derivation. [After clarification](https://openreview.net/forum?id=IYnHo278PI&noteId=AzO23jQbhk) both estimators still appeared to require separate runs. The score stood. Charge those runs to any claim of cheap prediction.
- [mMj3](https://openreview.net/forum?id=IYnHo278PI&noteId=ijmZ7sFkRn) found the hierarchy unusually useful. Sigmoidal learning in linear nets challenged the constant-speed step. Could the authors predict the magnitude of time, establish the law in a toy architecture or drop unsupported intermediate variables? The numerical frequency slope actually appears in Appendix B. In [follow-up](https://openreview.net/forum?id=IYnHo278PI&noteId=ASjxg5WdeF) the reviewer reported a variable-speed argument, a deep linear calculation clarifying noninterference and a parent-pretraining experiment strong enough to move to weak acceptance. The reviewer still challenged a reported 4.78% prediction result. Averaging speed over the pilot's acquisition interval can turn d/s into the number of relevant updates already observed. Independent linear modes also eliminate the interesting effect of conditioning.
- [j35i](https://openreview.net/forum?id=IYnHo278PI&noteId=XYBSfv53zm) valued the known components and measurable clock but identified a nested baseline. All scaling experiments set both extra cost exponents to zero [p. 6](https://openreview.net/pdf?id=IYnHo278PI#page=6). Even a perfect fit could recover the prior law. [The follow-up](https://openreview.net/forum?id=IYnHo278PI&noteId=fFLrRpDzJ8) wanted the progress coordinate defined, timing versus independently varied complexity at fixed frequency and the reverse experiment. The reviewer also questioned discovery outside structured tasks. The [chair](https://openreview.net/forum?id=IYnHo278PI&noteId=6V4Y6z6z3Z) retained the predictive-validity objection despite the split. Only [three](https://openreview.net/forum?id=IYnHo278PI&noteId=DDyqmiosbj) [author](https://openreview.net/forum?id=IYnHo278PI&noteId=sjyagbUPbd) [reminders](https://openreview.net/forum?id=IYnHo278PI&noteId=YsIWwJB48y) survive here. Details of rebuttal experiments above come from reviewers.

## Two further controls hiding in the appendix

[Table 2, p. 16](https://openreview.net/pdf?id=IYnHo278PI#page=16) gives a fitted data exponent 0.2879 against target 0.2533. Splitting the selected window yields 0.4339 then 0.1164. Predeclare the fit interval and test adjacent windows. A good aggregate slope can average two incompatible regimes.

For number naming, a 13-factor model reconstructed from Transformer checkpoints has 84.7% teacher-forced token agreement, yet greedy sequence accuracy falls from 70.3% to 45.7%. A rank-matched signed SVD also explains more priority variation. Message deletion changes the surrogate's behavior [Appendix G, pp. 18–20](https://openreview.net/pdf?id=IYnHo278PI#page=18). The strong steering result uses a *separate program-derived teacher*. Matched students improve 84.9% to 94.7% overall and 61.7% to 89.0% on disjoint zero-gap examples [Table 1, p. 9](https://openreview.net/pdf?id=IYnHo278PI#page=9). Overall evaluation has 160 overlaps. [Page 22](https://openreview.net/pdf?id=IYnHo278PI#page=22) leaves shuffled-target controls and extra seeds open. Useful supervision survives even if reconstruction fails.

**For PTQ** freeze a sensitivity predictor before observing target degradation. Vary activation frequency with a fixed layer and manipulate upstream error while holding frequency fixed. Compare magnitude forecasts to frequency alone on new layers. A predictor that only recovers a pilot ranking earns a narrower claim and owes the cost of the pilot.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [J7bq](https://openreview.net/forum?id=IYnHo278PI&noteId=rjsI1Q1pXi) | 70 | substantive | Identifies information unavailable before training and checks whether both proposed estimators still require separate runs. |
| [mMj3](https://openreview.net/forum?id=IYnHo278PI&noteId=ijmZ7sFkRn) | 80 | substantive | Uses nonlinear learning speed in a linear model to challenge a premise and rechecks the variable-speed reformulation against quantitative prediction. |
| [j35i](https://openreview.net/forum?id=IYnHo278PI&noteId=XYBSfv53zm) | 70 | substantive | Checks when the extra exponents vanish and follows up on what predictive use remains for conditional complexity. |

<!-- checked pages=1-22 reviews=all discussion=all -->
