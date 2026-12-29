# Distributed QA | Can quantization pay for the ensemble?

[Submission](https://openreview.net/pdf?id=viySlQiXEA#page=1) · [Rejected](https://openreview.net/forum?id=viySlQiXEA&noteId=xI9Dw9Wczr) · 11 extracted pages

[Two independent responses](https://openreview.net/pdf?id=viySlQiXEA#page=3) feed an instruction-tuned summarizer. The experiment compares full precision and INT8 on 1,000 Natural Questions examples. The [chair](https://openreview.net/forum?id=viySlQiXEA&noteId=dmWNiKtBTi) stresses the conventional ingredients. No author replies are archived. Treat this as a boundary example for combinations of known ideas. [SPfu](https://openreview.net/forum?id=viySlQiXEA&noteId=qfO9vxN9za) goes back to the original memory constraint. In [Table 3](https://openreview.net/pdf?id=viySlQiXEA#page=7) 14.8 GB becomes 9.19 GB. That last number exactly equals 4.4 + 2.09 + 2.7, exceeds the stated 8 GB edge device capacity, and accompanies 11.74 versus 4.74 seconds per iteration. It need not be peak live memory per node. Draw the placement, measure residency and transfer on each node and give time to the final answer.

[xr1W](https://openreview.net/forum?id=viySlQiXEA&noteId=VLWWu30oUE) asks for complementarity and [Skky](https://openreview.net/forum?id=viySlQiXEA&noteId=6H9ImSEpui) for fidelity. Quantized combination raises BERTScore over Phi-2 from .8292 to .8655 while sentence similarity falls from .6645 to .5625. On examples with exactly one correct candidate, swap the order, duplicate each candidate and count when the combiner keeps the correct fact. On examples with both wrong, measure how often the combiner introduces the right answer. This separates selection, acquiescence and independent knowledge at one budget.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [MPnZ](https://openreview.net/forum?id=viySlQiXEA&noteId=782DNhxKKv) | 50 | mixed | Identifies an imbalance between metric definitions and method. Equivalence to the cited precedents is asserted without a close mapping. |
| [xr1W](https://openreview.net/forum?id=viySlQiXEA&noteId=VLWWu30oUE) | 60 | mixed | Suggests diversity and fusion controls, yet takes larger-model and edge advantages as demonstrated. |
| [SPfu](https://openreview.net/forum?id=viySlQiXEA&noteId=qfO9vxN9za) | 60 | substantive | Checks the added models against constrained memory and raises subset selection. Does not consider distributed residency. |
| [Skky](https://openreview.net/forum?id=viySlQiXEA&noteId=6H9ImSEpui) | 50 | substantive | Factual consistency after fusion is consequential. No particular failure or follow-up supplied. |

<!-- checked pages=1-11 reviews=all discussion=all -->
