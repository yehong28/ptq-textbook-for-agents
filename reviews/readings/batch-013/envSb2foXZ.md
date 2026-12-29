# SANAI — Bit-Flip Attack-Resistant Secure Neural Network with Embedded and Keyed Parity

Coverage | Paper: pp. 1–34 of 34 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=envSb2foXZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=envSb2foXZ) · [Chair](https://openreview.net/forum?id=envSb2foXZ&noteId=CCTsqzOmQV) · [Reject](https://openreview.net/forum?id=envSb2foXZ&noteId=476F0u016r)

## What is included in the price of resilience?

The authors want an INT8 model to recover useful predictions after memory faults without allocating a separate parity array. They rank sensitivity, selectively encode important portions of weights, and use capacity elsewhere in the model to store redundancy. At lower precision spare capacity shrinks while the demand for protection grows (Eq. 6, pp. 4–5 and Appendix G, pp. 21–22). A file with unchanged length can still contain perturbed values. Appendix F’s SimpleCNN export illustrates the distinction with a constant 154,589 bytes but a 0.18-point accuracy cost under the broader coverage choice.

The abstract’s roughly one point of loss through a 12% bit-error rate is too broad. Under the localized experiment, MaxViT-T loses 0.59 points while ViT-B/16 loses 7.70 at that rate (Table 3, p. 15). ResNet-18 on CIFAR-10 scores 93.06 under localized faults and 89.34 in the uniform experiment in Table 18 (p. 29). The LLM accuracy sweep ends at 6%, and the perplexity and accuracy experiments use different parity placement conditions (Table 7, p. 17). Their discrepancy cannot be attributed solely to metric sensitivity.

## Three different verdicts on the rebuttal

[9A44](https://openreview.net/forum?id=envSb2foXZ&noteId=nv2tnxQwe1) praises selective allocation but challenges the localized comparison, inconsistent coverage policies, accounting, algebra, related work, single seeds and visibly unfinished tables. The [reply](https://openreview.net/forum?id=envSb2foXZ&noteId=SlYXvvCp09) distinguishes stored from logical parity counts, adds uniform-error and three-seed measurements, and explains a switch to per-channel INT8. Its account of one ranking policy differs from the archived Table 7. After a [request for visible revisions](https://openreview.net/forum?id=envSb2foXZ&noteId=HxY1b2C1wr), the authors provide a [change list](https://openreview.net/forum?id=envSb2foXZ&noteId=clhNVNuoae) and [reminder](https://openreview.net/forum?id=envSb2foXZ&noteId=OEigadkBU8). The reviewer [raises to 3](https://openreview.net/forum?id=envSb2foXZ&noteId=Uu4bmkwNL0) while requesting substantial editing, which the [authors acknowledge](https://openreview.net/forum?id=envSb2foXZ&noteId=oEmxqTIuCf). The archived pp. 21 and 28 retain placeholders that the change list describes as fixed.

[hCjq](https://openreview.net/forum?id=envSb2foXZ&noteId=fEyv4Q1CXC) wants fetch throughput, larger arrays, coverage, offline time, and memory-system compatibility. The [synthesis rerun](https://openreview.net/forum?id=envSb2foXZ&noteId=13KIhE3OyL) finds logic omitted from the original flow. Design A rises from 0.41% to 0.61% of accelerator area and its reported critical path from 1.27 to 2.59 ns. The [summary](https://openreview.net/forum?id=envSb2foXZ&noteId=wKInpGiJ93) supersedes Table 21 on p. 32. After the [reminder](https://openreview.net/forum?id=envSb2foXZ&noteId=BeUaIJCUGe), the [reviewer](https://openreview.net/forum?id=envSb2foXZ&noteId=O7vDNVL7jc) accepts the throughput clarification. The [authors](https://openreview.net/forum?id=envSb2foXZ&noteId=v3SFSN29Ka) defer encrypted-memory testing. The hardware flags errors and a separate software path performs recovery.

[5JAH](https://openreview.net/forum?id=envSb2foXZ&noteId=j8Cuq6NIN9) asks whether selective protection supports whole-model claims, requests comparisons to RADAR and checksums, and catches a nonmonotone reported failure probability. The [reply](https://openreview.net/forum?id=envSb2foXZ&noteId=G7e9xRQxFv) corrects the probability, adds comparator and write-back results, and changes to a two-tier defense. Following [two](https://openreview.net/forum?id=envSb2foXZ&noteId=jHrtDvrhRQ) [reminders](https://openreview.net/forum?id=envSb2foXZ&noteId=tnxZZryK8T), the [reviewer maintains their score](https://openreview.net/forum?id=envSb2foXZ&noteId=2K29QqlJ5Z), citing independent contrary evidence and incomplete coverage. The [final response](https://openreview.net/forum?id=envSb2foXZ&noteId=RtEwoDxNld) confirms unprotected FP32 scales and reports 3.51 s verification, 6.79 s decoding and 0.058 s write-back on ResNet-50, including device transfer and excluding model loading. Broader floating-point LLM tests remain prospective.

## What survives

The [chair](https://openreview.net/forum?id=envSb2foXZ&noteId=CCTsqzOmQV) credits the added experiments while citing unresolved coverage and repair costs in recommending [rejection](https://openreview.net/forum?id=envSb2foXZ&noteId=476F0u016r). For any reliability system, report the normal path and recovery path separately. Pair each accuracy with the exact stored representation, fault population and repair policy. A small detector and strong software recovery can each be real while their combined deployment cost remains unknown.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9A44](https://openreview.net/forum?id=envSb2foXZ&noteId=nv2tnxQwe1) | 70 | substantive | Tracks inconsistent protection coverage and cost accounting and revisits the contribution after clarification. Speculation about writing is separate. |
| [hCjq](https://openreview.net/forum?id=envSb2foXZ&noteId=fEyv4Q1CXC) | 70 | substantive | Checks the synthesis boundary and asks about normal operation after the revised accounting. This is a concrete functional question. |
| [5JAH](https://openreview.net/forum?id=envSb2foXZ&noteId=j8Cuq6NIN9) | 70 | substantive | Identifies a nonmonotone measurement and revisits the scope of the reliability comparison and omitted system costs. |

<!-- checked pages=1-34 reviews=all discussion=all -->
