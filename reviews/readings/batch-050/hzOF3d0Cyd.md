# RegionUDF — Region-Aware Unsigned Distance Fields for Surface Reconstruction from Point Clouds

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix A.4.3, including revisions described in the replies | Reviews: 4/4 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · hzOF3d0Cyd](https://openreview.net/pdf?id=hzOF3d0Cyd) · [Reject](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=dq3xlk60AD)

## What the representation buys

RegionUDF asks how to reconstruct open surfaces without blurring nearby sheets together. Each query sees both wide-context point features and an independent representation of its own neighborhood. [Equations 1–3, pp. 3–4](https://openreview.net/pdf?id=hzOF3d0Cyd#page=3) pool relative offsets, then use angular order on a sphere around the query to group consecutive neighbors into triplets. A plane through three noncollinear points gives the intuition. There is no constraint that the three belong to the same sheet. Even the coordinate convention merits a code check. [Equation 3](https://openreview.net/pdf?id=hzOF3d0Cyd#page=4) defines the center from offsets but subtracts the query again in the pooled term, awkward for the [translation argument](https://openreview.net/pdf?id=hzOF3d0Cyd#page=14).

[ScanNet Table 5](https://openreview.net/pdf?id=hzOF3d0Cyd#page=9) is the useful comparison. Holding PointTransformer V2 and 11.32–11.37M parameters nearly fixed, scaled mean Chamfer L1 goes from 2.10 with interpolation to 1.90 with the neighborhood and 1.86 with triplets. The better positional baselines reach 1.92 and tie the middle model at 95.3 F-score. The added value depends strongly on where one starts.

## What the reviews changed

- [vLCg](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=s1GvWWUBYj) wanted the pooling rationale, indices, neighbor sensitivity, extraction details, newer comparisons and evidence beyond within-category training. [The first reply](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=apKK82HjLJ) distinguishes backbone K=16 from query K=8. Query K of 4, 8, 16 gives 2.00, 1.86, 2.50, a material reversal at the wide end. [The second](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=26zvlrAaWW) explains gradient-based pseudo-signs and points to cross-domain tests and SALS. [Table 4](https://openreview.net/pdf?id=hzOF3d0Cyd#page=7) actually favors SALS on ScanNet F-score at resolution 128, 94.7 to 94.3. It runs out of memory at 256.
- [ZfDP](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=G3WaUwVxNx) liked the simplicity but questioned novelty, comparator strength, robustness and whether improvements occur at boundaries. [The authors](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=8v2PwwK2cA) distinguish NKSR's normal inputs, [add stronger noise](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=OfLwRnPcVF) with F-score 64.8 versus NVF's 62.0 at σ=0.025 and [separate SALS query segments from neighborhood primitives](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=l1pT3Wjutw). Testing two, three and four neighbors supports triplets here, with errors 1.96, 1.86 and 2.06. [Selected details and a cabinet failure](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=3OFPwT0NHe) still lack a distribution of thin-region errors. A high starting F-score alone cannot establish statistical significance.
- [iTLm](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=LjqRg2MDgP) endorsed the qualitative improvements but requested UODF, costs, failures and an explanation of reduced gradient-loss sensitivity. [The response](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=ro2G0Uybqu) distinguishes per-scene optimization and reports that adding gradient supervision improves scaled squared Chamfer from 7.56 to 6.33 without triplets and 6.16 to 6.03 with them. This supports a smaller marginal effect. Good distance prediction alone gives no guarantee about derivatives.
- [4PSj](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=J1GOGVSEqj) requested controlled capacity, identical meshing, cross-sheet error rates and complete runtime. [The extractor swap](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=iM4pZSSKRV) is decisive. On MeshUDF versus E-MC the method scores 95.7 versus 96.5, NVF 94.6 versus 94.4 and GeoUDF 9.6 versus 93.8. The authors attribute the collapse to a double layer. [The cost reply](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=TR86UlLI3B) and [Tables 12–13](https://openreview.net/pdf?id=hzOF3d0Cyd#page=21) show 18.6 versus 17.0 for 256-resolution room time but 20.9 versus 8.9 GB per 100k queries against NVF. Frequency of invalid triplets remains unknown.

The [revision guide](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=o4q59gZ1Id) maps the additions. [Authors report](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=e5ApCItqnG) a ZfDP score increase, while the archived score is 4 and the [chair](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=S4lWJriGSm) estimates improvement, crediting most controls while retaining novelty and thin-structure concerns.

## Transfer to PTQ

Cross every representation with both the native and common finalizer. A common backend can destroy one representation through incompatibility. Compare pre-finalization error, then end-to-end rankings under each valid pairing. For a mechanism claim, label the vulnerable subset independently, measure how often the suspected failure occurs and test whether the gain concentrates there.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer vLCg](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=s1GvWWUBYj) | 60 | mixed | Separates two ambiguous indices and asks about neighborhood size. The categorical generalization objection misses transfer evidence in the available manuscript. |
| [Reviewer ZfDP](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=G3WaUwVxNx) | 60 | substantive | Names a harder noise range and a targeted boundary test. The proposed segment analogy conflates two distinct operations. |
| [Reviewer iTLm](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=LjqRg2MDgP) | 60 | substantive | Identifies the weak effect of gradient loss in a supplementary table and asks what drives it. The requested comparator has different adaptation costs. |
| [Reviewer 4PSj](https://openreview.net/forum?id=hzOF3d0Cyd&noteId=J1GOGVSEqj) | 70 | substantive | Connects a thresholding step to a concrete extractor crossover and asks for the actual cross-sheet error rate. No measurement of that rate accompanies the review. |

<!-- checked pages=1-22 reviews=all discussion=all -->
