# Depth-as-Budget — Patch-Adaptive Residual Quantization for Visual Document Retrieval

Coverage | Paper: pp. 1–17, all extracted text including references, through Appendix F.3. Figure 1 labels are partly garbled. No author rebuttal is present despite the chair’s reference | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Rl0Ur3UcoU](https://openreview.net/pdf?id=Rl0Ur3UcoU) · [Accept](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=cx7NwpY78b)

## Is an average reconstruction objective enough for ranking?

Late interaction sums the best matching patch score for each query token. PARQ keeps every patch eligible while allocating a residual-code prefix before queries arrive. It extends whichever prefix would next remove the most squared reconstruction error under a per-page budget [Eqs. 5–10](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=4). Bucketing by prefix length allows the same quantized scores via lookup tables [§3.4](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=5). Exhaustive search still scales with patch count.

The most useful evidence is [Table 3](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=8) with its [exchange protocol](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=17). Move one stage between patches on a page, keep the code budget exact and the page’s reconstruction loss within 1% of the reference, and drive error toward or away from the worst 10%. At the same reported mean residual of 0.138, tail residuals of 0.290 versus 0.550 accompany 10.5% versus 15% pair reversals and 63.60 versus 61.40 nDCG@5. Pair reversals use a fixed dense top 20. The ranking metric uses the full collection. The tail-favoring control even edges PARQ by 0.12. Error distribution merits a separate test before treating mean error as sufficient.

## How far the comparisons reach

- [JVRa](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=ujQRut8ESH) credits the matched patch and payload contrasts but asks whether the closest external comparator actually uses supervised semantic clustering. [Appendix B.3](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=13) gives several sourcing options without mapping them to the Light rows. At 64× the margins are only 0.27 and 0.26. The second challenge is byte accounting. [Table 5](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=12) gives 345.80 MB of IDs plus 0.79 MB of codebooks, exactly 346.59 MB at displayed precision. Twelve stages × 256 centers × 128 coordinates × two bytes gives 0.786 MB for one family. Identify where boundaries are encoded and how many fitted families the measured collection requires. The totals alone leave open whether boundary bytes are already included.
- [Tmsd](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=wz1XbBY5qH) locates precedents for variable depth, compressed scoring and greedy allocation. The sharper request is for the exact definition and update schedule of the norm heuristic. Static embedding norm, current residual and next gain induce different decisions. The reviewer also requests Light provenance, [Fig. 5](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=14) settings and whether always filling a budget ever adds negative gains. Eq. 5 permits unused capacity. A negative gain could also unlock a later positive gain, so audit complete legal prefixes.
- [RM8m](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=n7OHOBoTrA) proposes a corpus-wide budget, a single mixed-domain codebook and reporting offline allocation time. These test real deployment constraints. [Table 9](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=16) transfers single-source families, leaving the mixed-source experiment distinct. The low-value noisy patch example illustrates a loose bound. Two corrections matter. Eq. 8 already includes individual query norms. [Theorem 1 and Table 7](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=14) require weakly decreasing nonnegative gains for a guarantee. Violating that sufficient condition need not cause failure. Sampled greedy gaps versus dynamic programming are 0.18% and 0.23% on the surrogate.

## What survives removing all three reviews

The [chair](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=oWcOWGoOZI) discounts potential overlap from assisted reviews without identifying individuals. The chair reports satisfactory rebuttal explanations on provenance, metadata, budgets and greedy performance. No rebuttal is archived, so those resolutions remain chair testimony. The [authors disclose editing assistance](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=9).

Even without reviewer votes, [Tables 1–2](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=6) show gains of 6.32 and 5.77 over fixed depth at 32 bits versus 0.49 and 0.45 at 80 bits, with both depth and stage width changing. The tail exchange and [latency decomposition](https://openreview.net/pdf?id=Rl0Ur3UcoU#page=9) stand independently. Compared with fixed depth, adding only 0.17 ms end to end still takes non-encoding cost from 0.22 to 0.39 ms. Report both denominators and limit claims to the tested budgets and workload.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer JVRa](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=ujQRut8ESH) | 70 | substantive | Reconciles codebook sizes and serialized totals and distinguishes fine-tuned clustering from frozen variants. Possible overlap is a chair-level concern with no individual attribution. |
| [Reviewer Tmsd](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=wz1XbBY5qH) | 60 | substantive | Identifies negative-gain behavior under an inequality budget and the missing norm update rule. The baseline question overlaps another report and remains unresolved in the available text. |
| [Reviewer RM8m](https://openreview.net/forum?id=Rl0Ur3UcoU&noteId=n7OHOBoTrA) | 60 | mixed | Proposes a global allocation and a mixed-domain codebook. Overstates what monotonicity violations imply and overlooks the norm term in Eq. 8. |

<!-- checked pages=1-17 reviews=all discussion=all -->
