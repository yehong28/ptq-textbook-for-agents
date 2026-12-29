# GapSQ — Closing the Pruning-Induced Gap for Joint Sparsification and Quantization of LLMs

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ShjsDbBcCq#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ShjsDbBcCq) · [Chair](https://openreview.net/forum?id=ShjsDbBcCq&noteId=FZFItk505G) · [Accept](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Vhb3QKxwcm)

## Can a uniform quantizer spend fewer codes on empty space?

After pruning, the smallest surviving positive weight and the least negative survivor can lie far apart. Table 1 (p. 3) estimates that gap at roughly 18–27% of the retained range across methods and models at half sparsity. Its unused-level statistic counts every idle code in the group. Equation 7 (p. 4) estimates the possible benefit from shrinking the range using a squared-step approximation.

GapSQ moves the two branches inward by the same amount, quantizes and decodes each candidate, and minimizes output reconstruction error on calibration inputs (Eqs. 10–16, pp. 5–6). Every shifted negative must have a lower final code than every shifted positive. Storing the lowest positive code and the shift per group then suffices to undo the shift. Reversibility here means retrieving branch membership. Rounding still loses information. At two bits, the gap can be smaller than a code interval. The authors allow outward shifts and test a floating zero point (Table 8, p. 9), broadening the mechanism to redistribution of scarce levels.

## Three different reasons to withhold a general claim

[jj7G](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Tr6Dq38xMY) asks whether the method simply gets more calibration search, whether larger gaps really help more and which accuracy belongs to the fast kernel. The [diagnostics](https://openreview.net/forum?id=ShjsDbBcCq&noteId=WMifPklGVI) show 2.377 unused central levels per SparseGPT group on Llama-3.1-8B at four bits. On Llama 3-8B, mean relative reconstruction MSE reduction rises from 10.05% in the smallest-gap decile to 42.70% in the largest. With eight candidates, sparse GPTQ clipping gives 11.97 perplexity versus 10.60 for shifting. Combining them reaches 10.32. This is a useful control for search count.

The [deployment clarification](https://openreview.net/forum?id=ShjsDbBcCq&noteId=7b5k8mo5Q9) links the kernel to four-bit 2-of-4 sparsity, 56.4% accuracy and 18.66 perplexity (Table 3), while the abstract’s 62.5% and 11.72 use three-bit unstructured sparsity (Table 2, p. 7). Table 13 (p. 15) shows a 3.3% end-to-end penalty versus Sparse-Marlin on GH200 while still beating FP16. [jj7G](https://openreview.net/forum?id=ShjsDbBcCq&noteId=3Eisf95lQv) maintains the rating. The [authors](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Cbl291hXNZ) defend a narrower quality contribution.

[FwBM](https://openreview.net/forum?id=ShjsDbBcCq&noteId=3o37AU0pce) questions final-code validity, a failing baseline and packed sizes. [Pseudocode](https://openreview.net/forum?id=ShjsDbBcCq&noteId=d9b1tCbCE7) tests after within-group error compensation, commits once, then updates only future groups. Empty or single-sign groups use zero shift. [New calibration seeds](https://openreview.net/forum?id=ShjsDbBcCq&noteId=eApm26Ugn9) reproduce severe C4 baseline failure on 3B. WikiText calibration reduces the baseline from 359.47 to 42.56, still behind GapSQ at 16.86. [Budget controls](https://openreview.net/forum?id=ShjsDbBcCq&noteId=IOYy2mlSGe) double group size to 256 to offset metadata. At nominal 3.16 bits per original weight, shifted sparse AWQ scores 68.3% versus 68.1% dense. Packed bytes remain unreported. [FwBM](https://openreview.net/forum?id=ShjsDbBcCq&noteId=E77ioX9GdP) retains the score despite the [scope defense](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Ano9mPJ6TR).

[PYBo](https://openreview.net/forum?id=ShjsDbBcCq&noteId=5M0tKEClpV) asks about operation order, vector quantizers and structured joint pruning. The [reply](https://openreview.net/forum?id=ShjsDbBcCq&noteId=2cLjrcpaX8) favors pruning first in four comparisons, reports smaller QuIP# gains and distinguishes learned mixed-precision channel pruning. Vector-code branch recovery needs more detail.

## What acceptance settles

The [chair](https://openreview.net/forum?id=ShjsDbBcCq&noteId=FZFItk505G) recommends conditional [acceptance](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Vhb3QKxwcm) on mechanism and matched pipeline improvements. Use one control for attribution, another for selection among deployable alternatives. A better sparse quantizer can answer the first question while the second still needs packed bytes and matched quality and speed measurements.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FwBM](https://openreview.net/forum?id=ShjsDbBcCq&noteId=3o37AU0pce) | 70 | substantive | Traces the validity check through compensation and narrows the unresolved comparison after the reply. |
| [jj7G](https://openreview.net/forum?id=ShjsDbBcCq&noteId=Tr6Dq38xMY) | 70 | substantive | Asks whether the fast kernel realizes the measured accuracy and returns to actual inference cost after the diagnostics. |
| [PYBo](https://openreview.net/forum?id=ShjsDbBcCq&noteId=5M0tKEClpV) | 60 | substantive | Connects order of operations to other quantizer types and structured sparsity. No rerun is visible. |

<!-- checked pages=1-18 reviews=all discussion=all -->
