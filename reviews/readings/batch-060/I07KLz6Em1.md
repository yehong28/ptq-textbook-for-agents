# QuantEase — Optimization-based Quantization for Large Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=I07KLz6Em1#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=I07KLz6Em1) · [Chair](https://openreview.net/forum?id=I07KLz6Em1&noteId=ph5IE8mpDi) · [Reject](https://openreview.net/forum?id=I07KLz6Em1&noteId=yjoYG00F8w)

## Does the optimization gain survive the choice of quantization grid?

QuantEase minimizes preactivation reconstruction error over fixed per-channel grids. It solves one scalar quadratic exactly and rounds its minimizer, updating a whole column in parallel across independent output rows. Maintaining products with the input Gram matrix via rank-one updates avoids its inverse (§2, pp. 4–6). The sparse variant alternates those updates with hard thresholding of a full-precision correction whose support can move (§3, p. 7). Such a correction need not restore the original weight exactly.

[3JsL](https://openreview.net/forum?id=I07KLz6Em1&noteId=aMKW2oc9Py) asks why coordinate descent beats GPTQ and requests common group sizes and timing. The [response](https://openreview.net/forum?id=I07KLz6Em1&noteId=gZ1j7Tkm57) explains that QuantEase also uses curvature and revisits coordinates. Its grouped test reveals what changes. On OPT-6.7B at three bits the difference in WikiText-2 perplexity shrinks from 15.16 versus 12.95 (Table 1) to 11.37 versus 11.27 at group size 128. On OPT-2.7B the ranking reverses.

[3JsL lowers the rating from 6 to 3](https://openreview.net/forum?id=I07KLz6Em1&noteId=cIirMOmzbE), citing small grouped gains and QuIP. The authors [contest the comparison](https://openreview.net/forum?id=I07KLz6Em1&noteId=NmvaSW5vn1) and [appeal to timing of publication](https://openreview.net/forum?id=I07KLz6Em1&noteId=ODY3p6OmTb). The [next exchange](https://openreview.net/forum?id=I07KLz6Em1&noteId=Cru81RFDpx) asks for evidence on quantization time or robustness. The [answer](https://openreview.net/forum?id=I07KLz6Em1&noteId=p93ZObZZv2) reframes BLOOM-1.7B's 17.30 to 16.76 as recovering 28% of the remaining gap to 15.39. Both measurements can be useful. Neither answers the timing question. Table B.5 reports 33.8 hours for OPT-13B without a matched GPTQ time.

## Which comparisons did the rebuttal actually restore?

[g6vC](https://openreview.net/forum?id=I07KLz6Em1&noteId=8fIjszPwgQ) asks for OPT-66B baselines despite memory failures and raises two-bit QuIP. The [A100 rerun](https://openreview.net/forum?id=I07KLz6Em1&noteId=fLNf6aCCdI) puts three-bit GPTQ at 14.13, AWQ at 17.94 and QuantEase at 13.08. The [reviewer accepts concerns about projection costs](https://openreview.net/forum?id=I07KLz6Em1&noteId=Kk58kVrVsR) but seeks wider tests. The [authors point to Falcon](https://openreview.net/forum?id=I07KLz6Em1&noteId=sC2DoUphlP).

[Y8vm](https://openreview.net/forum?id=I07KLz6Em1&noteId=Hu7z4CU3f7) doubts sparse inference speed and coverage. The [reply](https://openreview.net/forum?id=I07KLz6Em1&noteId=BLWBIhwV0l) correctly points out existing LAMBADA results. The [follow-up](https://openreview.net/forum?id=I07KLz6Em1&noteId=CGxuQyg7iH) distinguishes reasoning benchmarks from next-word prediction. The [authors](https://openreview.net/forum?id=I07KLz6Em1&noteId=BFlYXOLHMr) explain access limits and add Falcon perplexity, with GPTQ numerical failures at the two larger sizes. They provide no comparable sparse latency table. The [chair](https://openreview.net/forum?id=I07KLz6Em1&noteId=ph5IE8mpDi) retains breadth concerns.

One more distinction affects what survives. Lemma 2 assumes feasible iterates and strict decreases for changes. Appendix D.1 periodically skips quantization, breaking feasibility. Log the best feasible iterate and compare that heuristic against the strictly discrete algorithm at equal wall time. The proof for the latter cannot certify the former.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [g6vC](https://openreview.net/forum?id=I07KLz6Em1&noteId=8fIjszPwgQ) | 60 | mixed | Secures the missing 66B results and revisits QuIP. Misnames the method in a question and leaves practicality unmeasured. |
| [3JsL](https://openreview.net/forum?id=I07KLz6Em1&noteId=aMKW2oc9Py) | 80 | substantive | Reassesses a grouped control across turns and asks for an operational benefit. Initially assumes faster optimization without comparative timing. |
| [Y8vm](https://openreview.net/forum?id=I07KLz6Em1&noteId=Hu7z4CU3f7) | 70 | substantive | Separates sparse implementation costs and reasoning quality after clarification. Initially overlooks LAMBADA and misjudges access constraints. |

<!-- checked pages=1-20 reviews=all discussion=all -->
