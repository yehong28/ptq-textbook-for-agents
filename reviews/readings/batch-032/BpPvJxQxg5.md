# FiT | Match the comparison to the stage it tests

[2027 paper](https://openreview.net/pdf?id=BpPvJxQxg5#page=1) · [Rejected](https://openreview.net/forum?id=BpPvJxQxg5&noteId=Kb4kHdzUqB) · All 23 extracted pages including references and Appendix B, three reviews, chair and decision. No rebuttal. Several promised results have no table in the submission.

## The experiment worth retaining

The paper aims to preserve small changes in financial time series during tokenization, predict useful future summaries, and adapt a common model to ranking tasks. Several variables change together. One comparison isolates a single one. [Pages 4–6](https://openreview.net/pdf?id=BpPvJxQxg5#page=4) define a fixed spherical alphabet with 196,560 entries. Each training bar is assigned the same code under either backward rule at the same encoder state. [The implementation](https://openreview.net/pdf?id=BpPvJxQxg5#page=18) changes the backward rotation and checks identical forward values. [Paired runs](https://openreview.net/pdf?id=BpPvJxQxg5#page=9) use one seed per arm, matching initialization and data order. At two weights on the direction loss, the authors report 4.9% and 6.4% lower test MSE for rotation versus straight-through. Agreement over ten consecutive epochs still draws on one trajectory.

A sharper question is what the gradient predicts. In [Table 10](https://openreview.net/pdf?id=BpPvJxQxg5#page=22) a first-order calculation tracks a tiny change at correlations of .995 to .999. At the first actual code switch correlations range from −.055 to −.022. A switch moves at least 60 degrees. Even among tokens where the two proposed moves reach different codes, the rotated move wins only 46.6%, 51.6% and 51.6% across checkpoints. A gradient can help training over time without predicting the better next discrete move. Check both. [Page 20](https://openreview.net/pdf?id=BpPvJxQxg5#page=20) also reports that forcing smaller angles cuts effective rate from 13.17 to 8.99 bits. A fixed alphabet ensures fixed code locations. Occupancy can still concentrate.

## What the reviews establish

- [RABe](https://openreview.net/forum?id=BpPvJxQxg5&noteId=Xoy9bQwXdX) values the decomposition and notices that the claimed 62% gain over a different tokenizer lacks the corresponding comparison. Correct. The paired runs isolate the backward rule with the alphabet held fixed. The reviewer's praise about separated codes preserving small changes needs a caveat. Two close inputs can both map to a single code. The reviewer also finds missing reward nulls promised on [page 15](https://openreview.net/pdf?id=BpPvJxQxg5#page=15), a scaling reversal and an apparent mismatch between constant and adaptive loss weights. No answer identifies which results use the adaptive controller.
- [x6r2](https://openreview.net/forum?id=BpPvJxQxg5&noteId=MnJRvjKsYP) calculates the relative gains from [Table 3](https://openreview.net/pdf?id=BpPvJxQxg5#page=8). Dividing .0831 by .0587 and subtracting one yields 41.6%. The corresponding .0916 and .0638 yield 43.6%. The headline is 52% and 95%. Missing comparisons and unresolved placeholders in [§4.3](https://openreview.net/pdf?id=BpPvJxQxg5#page=9) prevent reconstructing alternative denominators. The empty code repository is a reviewer report, unverified here.
- [Bmwn](https://openreview.net/forum?id=BpPvJxQxg5&noteId=dDyCqOc0oJ) independently reports the arithmetic discrepancy and identifies the simplest missing pretraining arm. [Equation 6](https://openreview.net/pdf?id=BpPvJxQxg5#page=6) describes how to turn off future summaries while preserving initialization and dropout masks. Describing a paired design is insufficient without the outcome. Analogously, compare pretraining, each specialist and the consolidated student on the same tasks. The [chair](https://openreview.net/forum?id=BpPvJxQxg5&noteId=uteVYanydP) summarizes the union of issues. Only RABe spells out the specific scaling reversal.

## Transfer

For each stage, write down the two checkpoints the headline would require. Locate their results and count changed ingredients. If only one stage has matched evidence, save that discovery separately. Here the strongest follow-up would compare how well the infinitesimal proxy, the first discrete move and the final training outcome predict each other across seeds and codebooks. This is a question about discrete optimization, independent of the downstream market claims.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [RABe](https://openreview.net/forum?id=BpPvJxQxg5&noteId=Xoy9bQwXdX) | 70 | substantive | Cross-checks the claimed comparator and missing reward controls across appendices. A proposed explanation for the scaling reversal is speculative. |
| [x6r2](https://openreview.net/forum?id=BpPvJxQxg5&noteId=MnJRvjKsYP) | 70 | substantive | Reports inspecting the linked repository and reconstructs both percentage gains with explicit denominators. No further exchange. |
| [Bmwn](https://openreview.net/forum?id=BpPvJxQxg5&noteId=dDyCqOc0oJ) | 60 | substantive | Recomputes the approximate gains and chooses the appropriate pretraining control. The short review has little further process evidence. |

<!-- checked pages=1-23 reviews=all discussion=all -->
