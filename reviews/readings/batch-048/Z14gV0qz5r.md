# LAVQ | Three reports supply zero tests of the idea

[Submission](https://openreview.net/pdf?id=Z14gV0qz5r#page=1) · [Rejected](https://openreview.net/forum?id=Z14gV0qz5r&noteId=t20OTND1te) · Seven extracted pages including references and settings. Plot not visible.

All three reviews stop on anonymity or formatting. [Chair](https://openreview.net/forum?id=Z14gV0qz5r&noteId=VpTl98ikQq) explicitly reports no technical evaluation. The archived first page says anonymous and the abstract and tables disagree on memory. Do not assume the reviewers received this exact version or infer a verdict on percentile clipping. No reply in the archive.

**Independent checks.** [The method](https://openreview.net/pdf?id=Z14gV0qz5r#page=2) clips each embedding coordinate to its first and 99th percentiles, maps to bytes, and uses an [integer distance](https://openreview.net/pdf?id=Z14gV0qz5r#page=3) during graph search. Are the coordinate scales restored? Take bin widths 1 and 10 and a query at the origin. Candidates (2,0) and (0,10) have squared distances 4 and 100. In code units they become 4 and 1. Even with no clipping or rounding error, raw code distance reverses the neighbor. Compare weighted and unweighted distances on identical candidate lists before attributing recall changes to outliers. Then compare traversal with identical graphs.

[Table 1](https://openreview.net/pdf?id=Z14gV0qz5r#page=4) gives 512 → 128 MB of vectors, 576 → 192 MB overall including links. That is 4× and 3× respectively, neither the abstract's 3.8×. The second compressed baseline also occupies 192 MB. The 4.46× throughput ratio 3,570/800 accompanies 99.8 → 97.2 recall. Relative to the other byte index it is 1.14× with 96.5 → 97.2 recall. [Appendix](https://openreview.net/pdf?id=Z14gV0qz5r#page=7) lists HNSW32 for that comparator despite the table's common M = 16. Recover actual graph degrees and beam widths, match recall and measure the total resident index before pricing a new kernel. The reported min–max to clipping gain 84.3 → 97.2 warrants that check. None of these findings comes from a reviewer.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZHfn](https://openreview.net/forum?id=Z14gV0qz5r&noteId=ZCE71PuGFX) | 50 | superficial | Repeats an anonymity concern in four fields. Neither repetition nor subject identifies the drafting process. |
| [JagX](https://openreview.net/forum?id=Z14gV0qz5r&noteId=PifQf70EeW) | 50 | superficial | Names the byline and template. Version discrepancy prevents checking the byline and no scientific analysis follows. |
| [Bz8v](https://openreview.net/forum?id=Z14gV0qz5r&noteId=AaUV2R3yQQ) | 50 | superficial | Explicitly declines technical review. No further reasoning to assess. |

<!-- checked pages=1-7 reviews=all discussion=all -->
