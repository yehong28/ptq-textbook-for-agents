# TailorPiece — Tailoring Linear Models for Joint Representation

Coverage | Paper: pp. 1–12, all extracted text including references, with Table 2 columns interleaved in extraction. Figure 13 appears on p. 10 despite the appendix reference | Reviews: 4/4 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · iUUIk8Nhnj](https://openreview.net/pdf?id=iUUIk8Nhnj) · [Reject](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=EptwBjfVcW)

## What is being optimized

Quantizing the start of each disjoint time-series segment to a neighboring multiple of ε creates a reason to end the previous segment early. [Figure 3 and Equation 2](https://openreview.net/pdf?id=iUUIk8Nhnj#page=4) show how starting the second segment at time 4 instead of 6 can cover the rest in one step. MinSegments minimizes segment count over the specified endpoint choices. [Equation 3](https://openreview.net/pdf?id=iUUIk8Nhnj#page=5) rewards wide admissible slope intervals, because segments sharing a quantized intercept can share a slope where intervals intersect. [Equation 4](https://openreview.net/pdf?id=iUUIk8Nhnj#page=6) cheaply searches for the earliest endpoint maximizing two-segment coverage.

The clever experiment is [Figure 6](https://openreview.net/pdf?id=iUUIk8Nhnj#page=8). Change only the tie-break from earliest to latest endpoint and the greedy advantage over minimum count disappears. [Table 1](https://openreview.net/pdf?id=iUUIk8Nhnj#page=7) shows the greedy method can use slightly more segments yet compress better. [Figures 11–13](https://openreview.net/pdf?id=iUUIk8Nhnj#page=10) report a large encoding speed advantage over dynamic programming and show why a strong width reward can backfire. The 34% headline is an improvement in compression ratio over MixPiece in a selected setting, not 34% fewer bytes. A ratio multiplied by 1.34 gives about 25% fewer bytes at fixed input size.

## Where the reports hold up

- [72nW](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=98NbKEIP63) simultaneously endorsed global optimality and requested a proof, scaling and a link from width to compression. [The authors](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=ms2ZJO61Hl) added the count induction and explained that adding constraints can only shrink a fixed segment’s slope interval. Neither fact certifies Equation 3. O(nR) with maximum reach R allows quadratic time on long straight signals. Extrapolating 100 seconds per million points assumes stable reach. Streaming and multidimensional extensions remain proposals.
- [RHoX](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=Zy4C2VJFZO) challenged the selected 41 datasets, missing values, significance, downstream utility, ε and positioning. [The response](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=twUfeEgvBE) explains the 1–10% range sweep and points to full-archive aggregates. [Page 7](https://openreview.net/pdf?id=iUUIk8Nhnj#page=7) also screens for Slide compression above ten at 1% and says undefined values are excluded. The response claims inclusion of missing values without documenting their treatment. Even universal first place would not automatically imply all pairwise Nemenyi comparisons pass. Small maximum error also need not preserve a threshold decision.
- [6z6d](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=TFyuBTSIo3) questioned greedy optimality, two tuning knobs, coincident quantization levels, unusual ratios and HIRE’s classification. [The first reply](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=NQo7HMivUz) correctly separates greedy q from DP p and explains that one possible intercept still permits a slope interval. The reviewer then [checks HIRE’s section in context](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=VvB2xernBg). [Authors concede the distinction](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=0fY03Fozhb) between the original maximum-error objective and optional extensions, reporting that their HIRE run missed the requested threshold on 78% of datasets. Showing achieved RMSE separately is sensible. The cause of the missed threshold is undiagnosed.
- [DXa6](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=BegXwYxZuY) liked the time tradeoff, asked for other optimization families and an adaptive selector. [The response](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=Dk4MsCG48p) cites [Figure 10](https://openreview.net/pdf?id=iUUIk8Nhnj#page=9) and acceptance of an ε input. Accepting a target does not choose the fastest method meeting it. The [chair](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=BAXDKHcMxA) credits the corrections but retains concerns about contribution, theoretical depth and broader impact.

## A cheap check for PTQ allocation

Try prefixing the same decision to two candidate suffixes. Equation 3 retains the best ratio S/L². Abstract suffixes with (S,L) of (1,1) and (3.5,2) score 1 and 0.875. Prepend (0.5,1) and the second wins, 4/9 against 1.5/4. This algebra identifies a missing optimal-substructure justification, without claiming these particular suffixes occur in the benchmark. Keep best S by count or verify a dominance condition against exhaustive tiny cases. Then measure packed bytes separately. A locally preferable representation can be worse once shared metadata is charged.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 72nW](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=98NbKEIP63) | 50 | mixed | Raises reach and scalability, but simultaneously accepts the optimality argument and describes it as missing. No test of the composite recurrence. |
| [Reviewer RHoX](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=Zy4C2VJFZO) | 60 | substantive | Connects archive selection to missingness and utility after storage. A preferred significance test cannot resolve selection effects. |
| [Reviewer 6z6d](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=TFyuBTSIo3) | 70 | mixed | Checks the cited HIRE section again and obtains an explicit correction. Initial objections about two greedy parameters and exact grid values are misplaced. |
| [Reviewer DXa6](https://openreview.net/forum?id=iUUIk8Nhnj&noteId=BegXwYxZuY) | 50 | mixed | Reads the Figure 11 cost tradeoff and asks about adaptive choice. Leaves the competing optimization procedure unspecified. |

<!-- checked pages=1-12 reviews=all discussion=all -->
