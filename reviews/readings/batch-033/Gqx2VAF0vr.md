# Learning Structurally Distinct Factors in Many-Body Approximation for Tensors

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 14 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Gqx2VAF0vr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Gqx2VAF0vr) · [Chair](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=v8E86pDnEf) · [Reject](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=PSJb4cUh4N)

## When the product is unchanged but the factors matter

Many-body approximation (MBA) fits a nonnegative tensor as a product of factors indexed by subsets of observed dimensions. Its convention distributes lower-order contributions across the factors that contain them. With two overlapping factors, fixing the nonshared indices at the first level leaves exactly the shared contributions, forcing equality of those slices (Eq. 3, pp. 4, 13–15). Extended MBA pads a zero level on each axis, fits there, then discards the boundary and normalizes (pp. 4–5, 17). Theorem 4.1 says that each cross-factor entry pair can differ at some parameter value. It guarantees neither recovery of a unique factorization nor unequal values at a fitted solution.

On ten COIL-100 images, Table 2 (p. 9) reports identical full-precision reconstruction KL of 119.41. Quantizing the factors to one bit at 3,236 bytes gives 932.70 for EMBA versus 1,316.88 for MBA. These are generalized KL scores (p. 21). Fitting uses more parameters despite equal retained storage and takes up to 6.3 times as long in the separate random-tensor tests (p. 19).

## Four questions that changed the paper

[Lsdh](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=jJ8Zrn6NED) supplies the missing comparison to fitting the original tensor, then [checks normalization](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=njyQOqDY1U). The [authors](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=nbaMTIdia5) show that extended KL equals restricted normalized KL minus the log of retained mass. Their [clarification](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=uiZLvsvAD4) combines contributions that differ only by a common multiplier and drives retained mass toward one without changing normalized reconstruction. Both families and their KL infima coincide, leaving finite numerical fits unordered. The reply also corrects Appendix D.3 (p. 18). Newton iterations start at zero natural parameters, avoiding logs of padded zeros. [Lsdh raises the score to 3](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=c4C5aIvzy3).

[MPQk](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=xDFYSIyxel) demands a cheap comparison changing factor representation while keeping the product fixed. The authors give [linear conditions for equal slices](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=Wxz35qv5tA), [boundary and variability details](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=eO4nhAv35u) and a consequential [post-fit control](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=3xINMfsdJc). Centering log effects to sum to zero beats EMBA on the original COIL example. [MPQk](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=SIHu51byzq) asks why prefer this representation. After an [energy-based justification](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=kOLSFEhWxv), the [reviewer](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=HGtE1gAO9N) presses for practical evidence. In [15 additional Boolean tensors](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=U3113Lxnlw), deleting the truly absent interaction at density 0.5 costs 0.0070 times the mean KL cost of deleting a true interaction, versus 0.1230 under centering. The [reviewer credits this](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=hUyHYMpFBB) but retains 2 despite the [authors’ final appeal](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=pRtfU5Pime).

[LwN4](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=HK9hNHiTZe) asks for direct factor recovery, broader quantization, optimization details and the scale of the Boolean threshold. The [reply](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=JchB5KCqrE) restores original mass before thresholding at 0.5. The [additional analysis](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=xpzYxBtbGL) reports perfect ranking of true binary factor entries on six cases. A threshold selected with known truth tests separability.

[5Ppk](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=lXpMB1eJ68) asks about simpler log-linear constraints and streaming. The [authors](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=CoYUjUdvSt) distinguish streamable input marginals from memory for the extended model and Fisher matrix. The [reviewer](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=N8D1F1WMMQ) remains unconvinced. An [equivalent constrained fit remains possible](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=uJRJQWZa5h) despite the [synthetic advantage](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=yvOjUUWFOX).

## A control for quantization claims

The [chair](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=v8E86pDnEf) questions novelty, identifiability and cost before [rejection](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=PSJb4cUh4N). First compare inexpensive transformations preserving the unquantized function. Then test the property the application needs, including whether known irrelevant factors can be removed harmlessly. Winning on one property does not imply winning on the other.

The [revision summary](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=apn3VX92so) uses updated numbering beyond the extracted Appendix F.5. Authors disclose AI editing of prose and code and literature retrieval (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Lsdh](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=jJ8Zrn6NED) | 80 | substantive | Proposes the limiting argument, rechecks normalization and acknowledges overlooking added datasets. The added proof concerns infima, leaving finite-solver behavior separate. |
| [MPQk](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=xDFYSIyxel) | 80 | substantive | Proposes reexpressing the original factors, follows the strength of centering across datasets and credits the absent-interaction result. The review does not identify a uniformly preferable representation. |
| [LwN4](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=HK9hNHiTZe) | 70 | substantive | Spots the threshold-scale inconsistency and asks to measure known factors directly. No follow-up addresses threshold selection. |
| [5Ppk](https://openreview.net/forum?id=Gqx2VAF0vr&noteId=lXpMB1eJ68) | 60 | substantive | Connects padding to log-linear constraints and separates large-input concerns. The follow-up raises an equivalent formulation without exhibiting one. |

<!-- checked pages=1-25 reviews=all discussion=all -->
