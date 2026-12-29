# Binary Measure Sketches for Persistent Homology — All-Scale Interleavings and Memory Lower Bounds

Coverage | Paper: pp. 1–57 of 57 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=sCoImSgfq0#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=sCoImSgfq0) · [Chair](https://openreview.net/forum?id=sCoImSgfq0&noteId=H67mgq3DPo) · [Reject](https://openreview.net/forum?id=sCoImSgfq0&noteId=BHgiUDpcvX)

## Ask what a compression step buys beyond subsampling

The sketch keeps one binary code per representative and its cell’s mass. A vertex enters the filtration at the root mean square distance to the closest fraction β of the mass, with edges also subject to a distance threshold (p. 3). Replacing each point by its representative changes distances by at most twice the largest assignment radius. In that geometry, summing masses within cells preserves each representative’s radial distribution exactly. Coding then perturbs every relevant distance and therefore the root mean square by at most η. This gives a single diagram bound of 2r + η across all scales and degrees (Theorems 2 and 4, pp. 4–5, proof pp. 16–20). General Euclidean data need norms too (p. 31).

[ZpRt](https://openreview.net/forum?id=sCoImSgfq0&noteId=ZvmDB335px) asks why encode at all when weighted representatives suffice. The [response](https://openreview.net/forum?id=sCoImSgfq0&noteId=5NfXzIJa76) makes the research question concrete. At 4 KiB for Fashion-MNIST, BMS retains 102 representatives with 256 sign bits each. INT8 coordinates fit at most five, and development selection chose just one. Mean maximum error across connected components and loops is 0.0638 versus 0.3336. The comparison establishes a benefit against the specified coordinate storage policy. A learned low-dimensional coordinate representation could change that result.

## Turn a nominal cap into a binding one

[QQji](https://openreview.net/forum?id=sCoImSgfq0&noteId=7tiFh4gIcH) notices that the graph payload tops out at 2,344 bytes against caps starting at 32 KiB. There are only two nominal encoder configurations (p. 55). The advantage over a fixed Gaussian projection cannot establish an optimized frontier. Even close mean accuracies against exact representatives miss the noninferiority criterion on both datasets (p. 56).

The [new cap sweep](https://openreview.net/forum?id=sCoImSgfq0&noteId=02AcNj9E1z) favors BMS in 19 of 20 feasible pairs. INT8 wins on Digits at 8 KiB. The [isometric circle control](https://openreview.net/forum?id=sCoImSgfq0&noteId=APHLcnwW5r) clarifies why. Raise ambient dimension while preserving the distances and coordinate storage alone gets more expensive. At 8 KiB, INT8 has lower loop error through dimension 128 and loses at 256. Changing intrinsic complexity could also raise the partition term. Outliers still inflate the worst-case bound despite the robust vertex statistic.

[CWFb](https://openreview.net/forum?id=sCoImSgfq0&noteId=rxSlvNeFTW) asks whether the algorithm scales. [Full input timing](https://openreview.net/forum?id=sCoImSgfq0&noteId=ul1OklYxbP) covers 15,000 rows but computes persistence on 128 representatives, as on p. 51. The response counts 2,640 bytes versus the original 2,624, without itemizing the difference. [CWFb maintains weak acceptance](https://openreview.net/forum?id=sCoImSgfq0&noteId=b4itpptKmx).

## What remains scientifically distinctive?

The [chair](https://openreview.net/forum?id=sCoImSgfq0&noteId=H67mgq3DPo) credits the cap tests and rejects over technical novelty. The less routine question is whether compressing just the desired **output** evades a geometric memory bound. Theorem 6 packs distinguishable component diagrams directly (pp. 21–24). Its construction requires β small enough to make vertex weights vanish. The stronger fixed-β construction changes the filtration to a power-weighted rule (pp. 25–29). Neither proves bit optimality of BMS. Also distinguish sharpness of the coding coefficient for diagrams from sharpness of the partition coefficient for pairwise distances (pp. 45–46). The submitted appendix ends at M. The cited revision N is outside this extraction. Page 10 discloses AI editing and literature, theorem and proof checks.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZpRt](https://openreview.net/forum?id=sCoImSgfq0&noteId=ZvmDB335px) | 60 | substantive | Isolates the value of coding conditional on already having representatives and asks where dimension enters. Explicitly skimmed proofs. |
| [QQji](https://openreview.net/forum?id=sCoImSgfq0&noteId=7tiFh4gIcH) | 70 | substantive | Computes the cap slack, names relevant weighted alternatives and proposes optimizing coordinate count at several precisions. Leaves the diagram packing comparatively unexplored. |
| [CWFb](https://openreview.net/forum?id=sCoImSgfq0&noteId=rxSlvNeFTW) | 50 | mixed | Elicits representative-level timings and clarifies what stays fixed across bits. Self-reported limited expertise and relative score position constrain the endorsement. |

<!-- checked pages=1-57 reviews=all discussion=all -->
