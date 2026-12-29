# OSAQ: Outlier Self-Absorption for Accurate Low-bit LLM Quantization
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 10 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=poUpBxZtms) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=poUpBxZtms&noteId=7NjgYRMyKr)

## A useful preprocessing effect with a testable geometric explanation

OSAQ changes a layer's weights offline before running an ordinary quantizer. This can sacrifice a little full-precision quality if it frees enough dynamic range to make discretization easier. [Table 6](https://openreview.net/pdf?id=poUpBxZtms#page=9) shows this directly for Llama 2 7B. The additive edit worsens WikiText2 perplexity from 5.47 to 5.52 in FP16, yet improves ungrouped W3A16 GPTQ from 8.37 to 6.75. That is evidence of a useful trade. Exact loss invariance is already too strong.

[Sections 4–5](https://openreview.net/pdf?id=poUpBxZtms#page=4) motivate the edit by a task-loss Taylor expansion, then use the activation Gram matrix XᵀX as a proxy. An ascending eigenvalue prefix defines the low-energy space. For each output row, the authors weight large **original** magnitudes by a softmax, then solve a regularized weighted least-squares problem over that space. A ridge term makes the [normal equations](https://openreview.net/pdf?id=poUpBxZtms#page=6) positive definite. This proves uniqueness for the frozen-weight surrogate. Moving an original peak can create another peak elsewhere, so it provides no guarantee for the final maximum or range.

## Three different meanings of stability

**Does forming the Gram matrix create stable directions?** [PzeR](https://openreview.net/forum?id=poUpBxZtms&noteId=T1JxPE0b45) spotted the contradiction in [Figure 1](https://openreview.net/pdf?id=poUpBxZtms#page=2). The [authors](https://openreview.net/forum?id=poUpBxZtms&noteId=EHJLYft5zY) explain that they manually changed plotted lengths and argue that squaring the spectrum makes the tail more stable. For the same X, the exact identity ‖Xv‖² = vᵀXᵀXv gives equal kernels. Right singular vectors of X are eigenvectors of XᵀX. Squaring preserves their order. Different energy cutoffs may select different dimensions, and arbitrary bases can rotate in nearly degenerate spaces. Neither phenomenon establishes a new stable direction. The [follow-up experiment](https://openreview.net/forum?id=poUpBxZtms&noteId=GQryIkbMY3) reports similar leading energy for a 4,096-dimensional Hessian and the proxy, and W3 perplexity 6.73 versus 6.75 at 128 examples. Specify which Hessian block was differentiated. The full Hessian over M×N weights in Eq. 4 has MN directions.

**Does the whole subspace transfer?** [2RrR](https://openreview.net/forum?id=poUpBxZtms&noteId=v9hQvKrswo) requested principal angles across batches, calibration-size sensitivity, alternate surrogates, temperature adaptation and rotation comparisons. [Batch comparisons](https://openreview.net/forum?id=poUpBxZtms&noteId=DIjh5hjhDT) report only the largest singular value, 0.965–0.981. [A4Q1](https://openreview.net/forum?id=poUpBxZtms&noteId=swHEZl1aXy) independently asked for a distribution-shift bound, prompting [WikiText2 versus C4 values](https://openreview.net/forum?id=poUpBxZtms&noteId=Dk0wrjH2yt) of 0.967–0.977. Even with correctly oriented orthonormal bases, the largest value describes the *smallest* angle. Two spaces sharing one direction and orthogonal elsewhere score 1. With the paper's row bases the relevant matrix is N₁N₂ᵀ, so the replies' N₁ᵀN₂ notation also needs clarification. The [authors' summary](https://openreview.net/forum?id=poUpBxZtms&noteId=MWg2ZCZ5xP) claims more stability than these measurements support.

**Does the actual edit transfer?** For normalized calibration Gram G and held-out Gram G′, any edit Δ restricted rowwise to the bottom K eigenvectors satisfies

    tr(Δ G′ Δᵀ) ≤ (λ_K(G) + ‖G′ − G‖₂) ‖Δ‖²_F.

This follows by splitting G′ into G plus its difference and bounding each row's quadratic. It controls held-out linear output energy with fixed inputs. Measure the left side directly against random equal-rank spaces at equal edit norm. Separately measure the first-order task term. A4Q1's [answer](https://openreview.net/forum?id=poUpBxZtms&noteId=Dk0wrjH2yt) assumes stationarity, contrasts HAWQ-V2 trace allocation with directional editing and leaves task-level shift unbounded. The [scalability answer](https://openreview.net/forum?id=poUpBxZtms&noteId=rCWHNHVvAQ) gives per-channel solves and large-model results without condition numbers.

## What survives the ablations

- [PzeR's RTN control and missing MT-Bench results](https://openreview.net/forum?id=poUpBxZtms&noteId=s3038YjeJX) are especially revealing. Llama 2 7B ungrouped W3 RTN moves from 539 to 8.82, while grouping by 128 moves from 6.66 to 6.49. The dramatic recovery belongs to an already failing regime. In [Table 1](https://openreview.net/pdf?id=poUpBxZtms#page=7), W2 g128 GPTQ moves from 36.8 to 21.2. Reaching 10.6 also requires coordinate descent.
- [Adaptive temperature](https://openreview.net/forum?id=poUpBxZtms&noteId=xYvFsTfHmJ) reaches 6.59 versus 6.75 using manually chosen thresholds. The [calibration sweep](https://openreview.net/forum?id=poUpBxZtms&noteId=Tt81lmCTDo) moves from 6.84 at 64 to 6.75 at 128 and 6.72 at 1,024. These are outcome checks, leaving the stability of the selected directions open.
- [sBRH](https://openreview.net/forum?id=poUpBxZtms&noteId=JCKO6yLkuK) challenged dismissal of rotations and requested combinations. The [reply](https://openreview.net/forum?id=poUpBxZtms&noteId=UI72rMHs90) applies OSAQ before AWQ then QuIP, yielding 6.30 to 6.23 ungrouped. W4A4 SpinQuant goes 5.90 to 5.84. These are small compatible improvements. [Table 8](https://openreview.net/pdf?id=poUpBxZtms#page=9) shows extra calibration time while [Table 9](https://openreview.net/pdf?id=poUpBxZtms#page=14) reports ordinary low-bit decoding benefits.

The [chair](https://openreview.net/forum?id=poUpBxZtms&noteId=ZuA7xM0KfU) credits expanded tests and retains concerns over effect size and theory. The most productive follow-up would compare held-out perturbation energy with quantization gains at several group sizes. That can determine when preserving low-energy directions adds value beyond simply shrinking the range.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [PzeR](https://openreview.net/forum?id=poUpBxZtms&noteId=T1JxPE0b45) | 70 | substantive | Catches the X versus Gram contradiction and requests an unassisted rounding control that reveals strong grouping dependence. No recorded follow-up on the explanation. |
| [sBRH](https://openreview.net/forum?id=poUpBxZtms&noteId=JCKO6yLkuK) | 50 | mixed | Requests combinations with rotation and scaling, eliciting incremental gains. Accepts the loss-preservation argument without probing its assumptions. |
| [2RrR](https://openreview.net/forum?id=poUpBxZtms&noteId=v9hQvKrswo) | 70 | substantive | Proposes an appropriate subspace comparison and adaptive temperature. The reported best-aligned direction is a weak implementation of that suggestion. |
| [A4Q1](https://openreview.net/forum?id=poUpBxZtms&noteId=swHEZl1aXy) | 70 | substantive | Separates stationarity, distribution shift, trace allocation and solver stability. The replies give no task-loss bound or conditioning analysis. |

<!-- checked pages=1-14 reviews=all discussion=all -->
