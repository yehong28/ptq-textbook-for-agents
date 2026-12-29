# HAQA | Did the search discover a choice supplied in its input?

[From Bits to Chips](https://openreview.net/pdf?id=sYxct6G8Ut#page=1) · [Rejected](https://openreview.net/forum?id=sYxct6G8Ut&noteId=l0hevF4VoE) · 19 extracted pages, four reviews, meta-review and decision. Use the prose for the generation-speed range because of plot and table extraction noise.

The unit of innovation is a joint deployment workflow for nonexperts. GPT-4 receives code, hardware descriptions, allowable settings and a history of accuracy and timing. It can propose both training hyperparameters and kernel changes. The [abstract](https://openreview.net/pdf?id=sYxct6G8Ut#page=1) advertises 2.3×. [Sections 4.3–4.4](https://openreview.net/pdf?id=sYxct6G8Ut#page=9) separate 1.2–1.5× generation from up to 2.3× for individual kernels, e.g. 10.44 to 4.51 µs for one SiLU shape in [Table 3](https://openreview.net/pdf?id=sYxct6G8Ut#page=8).

[1qQf](https://openreview.net/forum?id=sYxct6G8Ut&noteId=HQ0imdHBdh) caught two independent problems. The [OnePlus prompt](https://openreview.net/pdf?id=sYxct6G8Ut#page=19) tells the agent INT4 is emulated via INT8. Choosing INT8 on that information may help the user. It says little about adapting to an unknown backend. [LR7t](https://openreview.net/forum?id=sYxct6G8Ut&noteId=T3zExDzG6O) proposes the right baseline, a feedback rule. Compare a native-format heuristic, timing every feasible format and the agent on identical information. Then mask device identity, vary whether support is given and include a case where the native format loses. Score regret on held-out runs.

The [Table 2](https://openreview.net/pdf?id=sYxct6G8Ut#page=7) Llama 3.2 3B INT4 human aggregate beats the agent’s despite lower constituent scores. [Table 6](https://openreview.net/pdf?id=sYxct6G8Ut#page=13) confirms the agent’s eight values average 58.63. Even on Llama 2 7B INT4 those eight HAQA entries average 58.7925 against a printed 63.11. Recover the weighting rule, evaluation split and run IDs. A common nonnegative weighting cannot reverse strict dominance.

[C2Fi](https://openreview.net/forum?id=sYxct6G8Ut&noteId=FEONKVDUfF) asks what a trial costs. Ten rounds can hide very different compute. The [sample](https://openreview.net/pdf?id=sYxct6G8Ut#page=17) changes from 8 × 12 × 400 to [12 × 16 × 500](https://openreview.net/pdf?id=sYxct6G8Ut#page=18) batch × accumulation × updates, a 2.5× increase in nominal examples per device if fully run. The sample also exceeds the stated batch range in [Appendix D](https://openreview.net/pdf?id=sYxct6G8Ut#page=13). Match total tokens, device time and retries. [ySir](https://openreview.net/forum?id=sYxct6G8Ut&noteId=xfzAToNHl9) flags provider dependence but takes low API cost as evidence for scalability. Format and constraint failures appear on [p. 5](https://openreview.net/pdf?id=sYxct6G8Ut#page=5), without rates. The [chair](https://openreview.net/forum?id=sYxct6G8Ut&noteId=hGBSvPn7pO) records no response.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1qQf](https://openreview.net/forum?id=sYxct6G8Ut&noteId=HQ0imdHBdh) | 70 | substantive | Checks prompt against novelty claim and finds a row-level reversal. No direct evidence of drafting process. |
| [C2Fi](https://openreview.net/forum?id=sYxct6G8Ut&noteId=FEONKVDUfF) | 60 | substantive | Separates proposal cost from training and evaluation calls. Does not reconcile the ten-round limit or appendix traces. |
| [ySir](https://openreview.net/forum?id=sYxct6G8Ut&noteId=xfzAToNHl9) | 50 | mixed | Provider dependence is real. Low-cost praise omits execution and failure handling is partly described. Authorship unclear. |
| [LR7t](https://openreview.net/forum?id=sYxct6G8Ut&noteId=T3zExDzG6O) | 60 | substantive | Separates scale settings from adaptation knobs and supplies a feedback control. Compute disadvantage is conjectural. |

<!-- checked pages=1-19 reviews=all discussion=all -->
