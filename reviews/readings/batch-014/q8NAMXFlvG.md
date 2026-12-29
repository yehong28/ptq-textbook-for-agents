# CellCert — Exact Visual Late-Interaction Retrieval by Adaptive Cellwise Certification

Coverage | Paper: pp. 1–14, all extracted text including references and appendices A–E | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · q8NAMXFlvG](https://openreview.net/pdf?id=q8NAMXFlvG) · [Reject](https://openreview.net/forum?id=q8NAMXFlvG&noteId=ZZTvpzVdZi)

## Why preserve the identity of a result?

The authors want to skip scoring work in visual document retrieval while matching a frozen model's ordered top-k for each query. The distinction is measurable. In [Table 2, p. 7](https://openreview.net/pdf?id=q8NAMXFlvG#page=7), replacing patches by 128 centroids improves Pharmaceuticals nDCG@5 by 0.0098 yet retains just 78.41% of the top five. A shortlist method matches aggregate quality with 99.89% overlap. Whether the remaining differences matter depends on the consumer.

A page score sums maxima over patches, one per query token. [Equations 2–9 and Algorithm 1, pp. 4–5](https://openreview.net/pdf?id=q8NAMXFlvG#page=4) bound each maximum independently using group means, balls, spherical caps and an envelope for FP16 direction error. Spending one batch on uncertain terms of still-competitive pages can exclude a page before its other terms are scored. Within a term, entire groups may be safely omitted. Correctness depends on conservative intervals and consistent tie handling. The width-per-cost heuristic only chooses what to reveal next.

[§4.4, p. 8](https://openreview.net/pdf?id=q8NAMXFlvG#page=8) holds group geometry fixed on the untouched Pharmaceuticals domain. At k = 5 moving from whole-page to cell decisions lowers the fraction of exhaustive multiply-accumulates from 0.5946 to 0.4859, an 18.3% reduction relative to the matched baseline. Across 1,174 queries and three k values all 3,522 ordered lists match. [Appendix C](https://openreview.net/pdf?id=q8NAMXFlvG#page=13) discloses two evaluation corrections and distinguishes untouched from previously inspected domains.

## Three ways a successful test can miss its target

- [bw2w](https://openreview.net/forum?id=q8NAMXFlvG&noteId=AwkZ6luVS8) inferred a hard cost floor simply by combining summary size and patch counts, then asked for decomposition, comparable accounting, guard selection and FP32 timings. The [reply](https://openreview.net/forum?id=q8NAMXFlvG&noteId=BSXfdOo3Fc) confirms 79–91% of remaining dot-product work is scanning summaries. On Pharmaceuticals this alone costs 0.4412 of exhaustive scoring, leaving 0.0425 for refinement and 0.0022 for rescoring. The policy and group-budget studies used different cost models. Two analytic priorities nearly tie under common accounting, with no full rerun of learned policies. Native FP32 Flash timing remains unavailable.
- [Mo9S](https://openreview.net/forum?id=q8NAMXFlvG&noteId=2QPMhZR9bn) distinguished the [conditional proof, p. 12](https://openreview.net/pdf?id=q8NAMXFlvG#page=12) from empirical floating-point margins. A final exact pass cannot rescue a page already incorrectly discarded. The [response](https://openreview.net/forum?id=q8NAMXFlvG&noteId=UkVJZhGCqp) admits the old CPU implementation omitted the stated extra lower padding. A shared fixed FP32 reduction matches all original top-five results and 96 stress configurations, still short of a worst-case error analysis. On novelty, an adapted Col-Bandit replay already reveals cells progressively and matches 46/48 with less work or 48/48 with more. New bounds and pruning ablations show cap alone nearly matches both bounds. Disabling pruning on 32 Pharmaceuticals queries raises work from 0.4970 to 0.6930 yet **lowers** time from 66.48 to 58.92 ms in the earlier executor. Added nested pools, two model checks and index build timings extend coverage. Actual traffic is unmeasured.
- [Ubut](https://openreview.net/forum?id=q8NAMXFlvG&noteId=IIsf6AFCe8) wanted a use case that pays for preserving order, given [roughly sixtyfold GPU slowdowns on development data, p. 9](https://openreview.net/pdf?id=q8NAMXFlvG#page=9) and 36.7–47.7% extra storage relative to FP16 patches. The [new executor](https://openreview.net/forum?id=q8NAMXFlvG&noteId=AKTp41c353) beats same-scorer exhaustive time in four of five domains on eight queries each, yet loses to optimized GEMM and Flash under different numerical contracts. A stronger fixed shortlist misses 39 of 1,174 top-five lists. One Industrial example loses 0.2375 nDCG. The 16-question QA pilot, however, samples Pharmaceuticals, where that shortlist already matches **364/364**. It provides no exposure to a shortlist-induced ranking error. Only one alternative replay context changes.

[Ubut's follow-up](https://openreview.net/forum?id=q8NAMXFlvG&noteId=eJMKCt2FSI) and the [chair](https://openreview.net/forum?id=q8NAMXFlvG&noteId=Fo9IJeVBwc) still question the value of exact order and practical latency. Read the timing table for the direction of the comparison, since the follow-up's wording is inconsistent.

## A stronger PTQ experiment

When a quantization method preserves token identity, collect disagreements with a cheaper baseline first. Blindly score the resulting completions on those inputs and matched agreements, then reweight by disagreement prevalence. Report both corrections and useful changes lost by enforcing identity. If exact behavior is itself contractually required, specify who checks it, under which reductions, and what a mismatch costs.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Ubut](https://openreview.net/forum?id=q8NAMXFlvG&noteId=IIsf6AFCe8) | 70 | substantive | Returns to the need for exact order after considering the reported time and storage penalties. |
| [bw2w](https://openreview.net/forum?id=q8NAMXFlvG&noteId=AwkZ6luVS8) | 70 | substantive | Derives a cost floor from patch counts and summary size before requesting a timing breakdown. |
| [Mo9S](https://openreview.net/forum?id=q8NAMXFlvG&noteId=2QPMhZR9bn) | 70 | substantive | Traces a mistaken discard through the last exact pass and identifies the missing numerical guarantee. |

<!-- checked pages=1-14 reviews=all discussion=all -->
