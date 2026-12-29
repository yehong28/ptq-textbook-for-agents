# Quantizing Recursive Reasoning Models

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=9fAgUx2f15#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9fAgUx2f15) · [Chair](https://openreview.net/forum?id=9fAgUx2f15&noteId=g23iy5q9oP) · [Accept](https://openreview.net/forum?id=9fAgUx2f15&noteId=brbMUvwh91)

## Can a diagnostic distinguish two ways of reaching the same error?

A small recursive reasoner reuses the same layers up to 336 times on Sudoku. The submission attributes failed exact solutions to coherent activation error accumulating with reuse. Table 1, p. 7 goes from 84.1% full precision to zero at tensorwise W4A4 and back to 80.1% with MXINT4, which shares a power-of-two scale over 32 elements. Appendix A.10, p. 22 measures alignment between differences of two evolving states. That mixes prior displacement with fresh error. Proposition 1, p. 23 bounds eventual distance **if** local contraction and an invariant neighborhood hold. Decaying observed differences do not establish these conditions. The untied control changes capacity, retains 48 reuses and picks a checkpoint on test accuracy (pp. 19, 25). Authors disclose Claude and Codex for code optimization, literature, language and proof formalization with reported Lean checking (pp. 9–10). Separate code and predictions were not audited here.

[i9cj](https://openreview.net/forum?id=9fAgUx2f15&noteId=ENRSHodGy8) reports rescoring ARC predictions and proposes three controlled tests. The [authors](https://openreview.net/forum?id=9fAgUx2f15&noteId=6cTu5AGGcK) compare updates from identical full-precision states, propagate a single disturbance through clean steps, then vary when corruption occurs. An isolated late error shrinks from 138 to 9.6 on puzzles solved in full precision. On one seed quantizing the final step versus the preceding fifteen yields almost identical terminal divergence, 153.6 versus 153.1, with **83.9% versus 12.9%** solved. A norm-only explanation fails.

The [reviewer reconsiders](https://openreview.net/forum?id=9fAgUx2f15&noteId=zwO3KMW6JQ) but asks whether reused and redrawn weight perturbations match in induced state error. The [final answer](https://openreview.net/forum?id=9fAgUx2f15&noteId=JkblZUHlaf) reports 4.40% and 4.39% output error per call, similar initial divergence and 64.9% versus 81.5% solved. Persistence matters at that size. Real W4A4 errors are larger. [Matched isotropic noise](https://openreview.net/forum?id=9fAgUx2f15&noteId=jcSbdFSYtm) alone costs about 60 of 83 points. Authors retract the coherent-bias inference. The proposed new short summary still overreaches. Quantizing the final supervision step alone leaves Maze at 1.4% and 0% on two seeds. One block call and a full step are different interventions.

[3wq4](https://openreview.net/forum?id=9fAgUx2f15&noteId=d4L7aWiR99) notices Table 3, p. 21 leaves the high-error down-projection of Fig. 12 unrotated. [Full rotation](https://openreview.net/forum?id=9fAgUx2f15&noteId=JPReuKnvxb) plus channel and token scales reaches 79.9 versus 79.3 for MXINT4 across new Sudoku seeds. At tensor scales rotation still fails here but rescues Maze. On one seed grouping activations alone raises 2.2 to 76.1. Grouping weights too reaches 82.3. [Raised](https://openreview.net/forum?id=9fAgUx2f15&noteId=YOQzId3x6k).

[Sk9n](https://openreview.net/forum?id=9fAgUx2f15&noteId=CHFyi61M3I) asks for stronger baselines and other architectures. [HRM](https://openreview.net/forum?id=9fAgUx2f15&noteId=HTRv2ggMnk) and [new controls](https://openreview.net/forum?id=9fAgUx2f15&noteId=8ed9uyCPuC) help secure a [raise](https://openreview.net/forum?id=9fAgUx2f15&noteId=vCfTjFITM3). [ARC-AGI-2](https://openreview.net/forum?id=9fAgUx2f15&noteId=htGZ1wQZ45) parity disappears on a new model. The device speed gain in the [corrections](https://openreview.net/forum?id=9fAgUx2f15&noteId=jcSbdFSYtm) concerns weights. Native activation truncation leaves 13.1%. The [chair](https://openreview.net/forum?id=9fAgUx2f15&noteId=g23iy5q9oP) credits the empirical comparison. Preserve the intervention result separately from the withdrawn causal account.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [i9cj](https://openreview.net/forum?id=9fAgUx2f15&noteId=ENRSHodGy8) | 80 | substantive | Reports independently rescoring predictions and follows up on matching parameter versus induced errors. Reuse under full W4A4 remains unresolved. |
| [3wq4](https://openreview.net/forum?id=9fAgUx2f15&noteId=d4L7aWiR99) | 70 | substantive | Links the omitted rotation to the largest error source and requests a fair comparison. The new full rotation also changes sign handling. |
| [Sk9n](https://openreview.net/forum?id=9fAgUx2f15&noteId=CHFyi61M3I) | 50 | mixed | Broader backbone and comparator requests elicit HRM tests. The proposed vision transfer has no specific reuse prediction. |

<!-- checked pages=1-26 reviews=all discussion=all -->
