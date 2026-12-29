# Depth-Aware KV Cache Compression in Looped Transformers
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 6 author responses, 3 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=y2leeVD37g) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=y2leeVD37g&noteId=cDZrzbS0UO)

## The same layer can be cheap to share and expensive to round

Each Ouro layer has four distinct recurrent KV histories. [Table 1](https://openreview.net/pdf?id=y2leeVD37g#page=3) substitutes the last state for earlier ones in equally many shallow or deep layers at fixed storage. Deep/shallow output KL is .061 on 1.4B and .51 on 2.6B. A different perturbation gives **1.62** on 1.4B. It keeps all histories but changes residual precision from 3333 to 4332, moving one bit from the last recurrence to the first. This reversal was measured only on the smaller model. In shallow layers, the first state also beats the second or third as an equal-cost companion to the last [Figure 1](https://openreview.net/pdf?id=y2leeVD37g#page=4). A layer's sensitivity depends on which information will be discarded.

[Sections 3.1–3.3](https://openreview.net/pdf?id=y2leeVD37g#page=4) price whole histories. Residuals are measured from the preceding reconstruction, so rounding the first state changes what the next residual must encode. A 3003 plan instead saves direct three-bit states 1 and 4, with state 4 serving recurrences 2–4. For eight layer groups the method changes one group at a time from a common background and evaluates output KL on 16 documents. [Algorithm 1](https://openreview.net/pdf?id=y2leeVD37g#page=13) solves the resulting additive knapsack exactly. It approximates joint KL. [Table 2](https://openreview.net/pdf?id=y2leeVD37g#page=7) finds single-group reductions of 10.75, an interaction penalty of 4.90 and net 5.86 in thousandths of a nat for one 1.4B policy on calibration documents. The penalty interval crosses zero.

[Table 3](https://openreview.net/pdf?id=y2leeVD37g#page=9) compares policy menus on 256 documents half WikiText and half CPython. At one quarter of the gap between uniform residual two- and three-bit storage, KL ratios versus precision-only are .64 and .76. Retention without extra within-recurrence precision choices often does as well. Placement beats the average cyclic shift on 31/32 documents per model, although one shift beats it on mean KL. The larger search space guarantees a weakly better additive optimum only.

## Follow the policy changes through review

* [t9MK](https://openreview.net/forum?id=y2leeVD37g&noteId=x1gcpiyOv9) found the reversal compelling and asked for actual costs, an explanation of the looser-budget 2.6B ratio 1.07 and empirical checks of Proposition 3.1. [Authors](https://openreview.net/forum?id=y2leeVD37g&noteId=0DTgo0MSzV) confirm the uniform interaction and transfer bounds were never verified. Linux recalibration gave a different policy and ratio .81 there. Neither that result nor a new BF16 decomposition replaces the original. The original evaluator stored reconstructed floating-point tensors.
* [kQFD](https://openreview.net/forum?id=y2leeVD37g&noteId=CDJCmT2cRH) asked for absolute task results, matched bytes and cross-scale scope. [Authors](https://openreview.net/forum?id=y2leeVD37g&noteId=sbztJmUzxM) supplied the original GSM8K result at the uniform two-bit cap. On 1,287 questions, allocations versus uniform score 975 versus 980 correct on 1.4B and 1,029 versus 1,018 on 2.6B. Both unresolved. A **separate KIVI study** fixes codec and byte cap including tails and metadata. Retention-aware versus precision-only improves 1.4B GSM8K from 72.9% to 76.6% and MATH-500 from 62.0% to 70.6%. [kQFD maintained the rating](https://openreview.net/forum?id=y2leeVD37g&noteId=IeNF0Qu43X) over scale, backend and speed. [Later results](https://openreview.net/forum?id=y2leeVD37g&noteId=hpO4VxdKuI) add 2.6B MATH 48.8% to 54.6% in a supplementary test family. Larger-model GSM8K remains unresolved.
* [SL2J](https://openreview.net/forum?id=y2leeVD37g&noteId=O0fupkGZge) asked for generation, simpler reuse, external methods, native sharing and real service costs. [Authors](https://openreview.net/forum?id=y2leeVD37g&noteId=xyzKjmbIFU) report retention-aware KL ratios .33–.75 versus selected fixed first-plus-last, with a post-comparator 1.4B task supplement. Their KVTuner and LLA adaptations omit important steps. At 1.4B, MATH accuracy equals exact but 34 answers improve and 34 worsen. Already shared single-state architectures may remove the decision entirely. [SL2J pressed on larger batches and presentation](https://openreview.net/forum?id=y2leeVD37g&noteId=WROFtbEAG7). [Tiled reconstruction](https://openreview.net/forum?id=y2leeVD37g&noteId=uR6eXP4q9F) changes a batch-four latency loss into a near tie with precision-only, and batch eight is 2.1% slower. [Offline generation](https://openreview.net/forum?id=y2leeVD37g&noteId=22F66UNasW) under an 8 GiB allocator cap reaches 45.29 versus 44.92 tokens/s at batch four and 25.84 uncompressed at batch one. Sixteen complete trajectories agree across implementations. [SL2J maintained the rating](https://openreview.net/forum?id=y2leeVD37g&noteId=B5Ih5SEdd9).

## Textbook correction

The [chair](https://openreview.net/forum?id=y2leeVD37g&noteId=cvMRWTAA5r) cites missing throughput and figures. The archive includes offline throughput and [figures](https://openreview.net/pdf?id=y2leeVD37g#page=14). The draft under discussion may differ. Online service remains untested. Attribute the capacity gain to compression and the stronger task results to retention under KIVI's particular constraints. Replicate the reversed depth ordering on another architecture and report the policy selected on each backend before comparing benefits.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [SL2J](https://openreview.net/forum?id=y2leeVD37g&noteId=O0fupkGZge) | 60 | substantive | Proposes simpler reuse policies and direct generation checks. Little detail on the response. |
| [kQFD](https://openreview.net/forum?id=y2leeVD37g&noteId=CDJCmT2cRH) | 70 | substantive | Revisits the absolute and matched-byte results, distinguishing available timing from the remaining throughput question. |
| [t9MK](https://openreview.net/forum?id=y2leeVD37g&noteId=x1gcpiyOv9) | 70 | substantive | Picks a precise looser-budget reversal and asks for a direct test of the proposition. |

<!-- checked pages=1-14 reviews=all discussion=all -->
