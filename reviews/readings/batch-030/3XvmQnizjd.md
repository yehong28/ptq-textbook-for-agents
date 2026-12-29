# RETHINKING SUBSPACE SIMILARITY IN LOW-RANK ADAPTATION — WHAT GOVERNS LOCAL UPDATES?

Coverage | Paper: pp. 1–30, all extracted text including references, through Appendix I.4 | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 3XvmQnizjd](https://openreview.net/pdf?id=3XvmQnizjd) · [Reject](https://openreview.net/forum?id=3XvmQnizjd&noteId=se5BONRJVy)

## Same starting function, different next step

A low-rank adapter has two factors B and A and frozen residual R, giving effective weight R + sBA. [Appendix B.1](https://openreview.net/pdf?id=3XvmQnizjd#page=13) expands simultaneous SGD. The leading effective update is proportional to BBᵀG + GAᵀA for a shared weight gradient G. Scaling B up and A down by reciprocal factors preserves the product and spaces while weighting these two terms differently. This already supplies a counterexample to using subspace overlap as proof of identical learning. Whether a real modification makes the discrepancy matter is empirical.

[Sections 3.1–3.4](https://openreview.net/pdf?id=3XvmQnizjd#page=4) split a measured weight change E with fixed reference projectors on left and right. Keep just the block within the selected directions, just its complement, or the two blocks connecting them. Reinitialize factors at each intervention's actual magnitude. A pure complement leaves the principal factors' weighted maps unchanged **if** selection survives. A pure selected change can keep both projectors fixed yet alter spectral weights [pp. 14–15](https://openreview.net/pdf?id=3XvmQnizjd#page=14). The paper leaves the boundary-crossing dose untested.

## Reviewers separate three different experiments

[yGta](https://openreview.net/forum?id=3XvmQnizjd&noteId=7gzTw5CgMm) found the labels obscure enough to conceal the scale distinction. With paired input perturbations in adapted SST-2 encoders, [§4.5](https://openreview.net/pdf?id=3XvmQnizjd#page=7) reports ten-step layer separation of just 0.0054–0.251% of the reference update across both models' group means. [Appendix F](https://openreview.net/pdf?id=3XvmQnizjd#page=24) finds no predicted-class changes on 32 fixed examples and discloses 38 threshold exclusions for relative errors. By contrast [§4.6 and Table 3](https://openreview.net/pdf?id=3XvmQnizjd#page=8) deliberately move the entire selected spectrum between factors at fixed product. Ten-step update angles reach 77.5°–88.0° across layer medians. Some layers show disagreements, others none, on 128 examples reused across seeds. This establishes possibility. [Table 11](https://openreview.net/pdf?id=3XvmQnizjd#page=25) reports many decimal places on ten-seed means with uncertainty conveyed separately in Figure 6. Show intervals and a meaningful reference effect beside each estimate.

[62wh](https://openreview.net/forum?id=3XvmQnizjd&noteId=kjaTV49T6u) identifies the deeper issue. An intervention can locate the **input block** driving a change while leaving open what **property** of the resulting factors mediates it. [Table 1](https://openreview.net/pdf?id=3XvmQnizjd#page=6) finds cross blocks carrying 1.19–6.73% of perturbation energy can reproduce the principal-selection task-gradient response within 3.46% group-mean error. They may change both directions and weights. [Table 2](https://openreview.net/pdf?id=3XvmQnizjd#page=7) shows 21.25–78.74% selected-only response for minor selection with negligible relative projector motion under isotropic gradients. Testing principal versus minor selection on shared **task** gradients remains open. [Figure 4](https://openreview.net/pdf?id=3XvmQnizjd#page=22) demonstrates why. Randomizing within blocks at matched energy yields random-to-observed ratios of 0.947–1.670 on isotropic probes but 0.093–0.652 on task gradients.

[q3fo](https://openreview.net/forum?id=3XvmQnizjd&noteId=3qymAWXlhM) asks what survives changing gradients, what follows from the identity, and what action to take. The [matched initial weight experiment](https://openreview.net/pdf?id=3XvmQnizjd#page=23) partially answers. Compensating residuals gives equal first gradients and lets gradients evolve independently thereafter. Cross retention reproduces the small separations to within 3.6% group-mean error at steps one and ten. This is six single-layer principal-selection experiments with plain SGD. [Section 5](https://openreview.net/pdf?id=3XvmQnizjd#page=9) proposes ranking quantized layers for recovery. No such intervention validates that ranking. The [chair](https://openreview.net/forum?id=3XvmQnizjd&noteId=AHyIN97fdM) reports no rebuttal. [Authors disclose AI help](https://openreview.net/pdf?id=3XvmQnizjd#page=10) polishing prose and drafting experimental protocol documentation.

## A useful PTQ test

On actually quantized weights, hold gradients fixed to measure the operator, then compare matched forward starts and ordinary uncompensated starts under the deployed adaptation optimizer. For a fixed recovery budget, compare the resulting layer choices with reconstruction error and random choices on untouched evaluation examples. A large response fraction of a tiny change is weak evidence for allocating memory. Report vector error, norm and direction separately. [Appendix E.1](https://openreview.net/pdf?id=3XvmQnizjd#page=21) associates errors over 100% with near orthogonality, but twice the magnitude in the opposite direction would give 300% error. [Page 30](https://openreview.net/pdf?id=3XvmQnizjd#page=30) correctly cautions against that inference.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer yGta](https://openreview.net/forum?id=3XvmQnizjd&noteId=7gzTw5CgMm) | 70 | substantive | Separates two interventions by their denominators and checks reporting precision across sections. Leaves practical tests unspecified. |
| [Reviewer 62wh](https://openreview.net/forum?id=3XvmQnizjd&noteId=kjaTV49T6u) | 70 | substantive | Identifies a joint intervention on orientation and weighting, then asks whether isotropic comparisons survive task gradients. Gives no independent magnitude estimate. |
| [Reviewer q3fo](https://openreview.net/forum?id=3XvmQnizjd&noteId=3qymAWXlhM) | 60 | substantive | Questions the fixed gradient and the difference between algebra and new evidence. Underweights the limited evolving-gradient check. |

<!-- checked pages=1-30 reviews=all discussion=all -->
