# TameProbe — An Empirical Tameness Spectrum for Neural Decision Boundaries

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix G. The chair mentions a rebuttal unavailable in this archive | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 1ZHmTZk1D2](https://openreview.net/pdf?id=1ZHmTZk1D2) · [Reject](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=2W4utDVafG)

## What was supposed to move

The authors want a measurable analogue of mathematical tameness. Along sampled lines, [Eqs. 1–2, pp. 3–4](https://openreview.net/pdf?id=1ZHmTZk1D2#page=3) count margin sign changes plus extrema (OC) and distinct consecutive ReLU activation patterns (DC). The interesting question is whether a post-training intervention can decrease one while increasing the other. [Table 1, p. 5](https://openreview.net/pdf?id=1ZHmTZk1D2#page=5) gives OC −17.9% and DC +1.0% for distillation, both down for Jacobian regularization with weight decay, and +0.4% and −0.02% for 8-bit quantization. A separate screen picks the checkpoint with highest PGD robust-to-clean accuracy ratio in all five seed groups by minimizing OC. [Section 4.7, p. 8](https://openreview.net/pdf?id=1ZHmTZk1D2#page=8) switches to linear versus RBF probe accuracy for language models. That experiment cannot validate the same two measurements.

## Which objections reach the evidence

- [mmKK](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=7zIKPZ0fAq) wants comparisons with verification and Lipschitz methods, questions the mathematical motivation and the novelty of pattern counts, and assigns considerable weight to presentation. The paper explicitly acknowledges DC's ancestry. Requiring a proof of robustness overreaches for a ranking procedure. The review also describes changes per input dimension, whereas Eq. 1 uses random lines. The allegation of wholesale LLM generation is unverified. [Page 10](https://openreview.net/pdf?id=1ZHmTZk1D2#page=10) discloses language-model help with prose, code and formatting, with the authors claiming responsibility for the research and verification.
- [NBz5](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=wtQKUFnxk0) asks what a tied, zero or flat interval contributes to the continuous count, which oscillations a grid misses, and why one turning point should cost one crossing. These are reproducibility questions before any mathematical interpretation. The reviewer catches the CNN construction in [§4.4, p. 6](https://openreview.net/pdf?id=1ZHmTZk1D2#page=6) against the open extension claimed in [§6, p. 9](https://openreview.net/pdf?id=1ZHmTZk1D2#page=9) and asks which downstream decision actually benefits from the second axis. Only OC is used for selection.
- [vjfi](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=uWm9CHQM30) gives two decisive counterexamples. A ripple far above zero increases OC without changing any label. Cancelling pairs of ReLU units can increase DC without moving any logit. A constant classifier on a balanced dataset also attains the best possible robust-to-clean ratio, with zero oscillation. [Table 3, p. 13](https://openreview.net/pdf?id=1ZHmTZk1D2#page=13) reports three −100% OC shifts, enough reason to request absolute accuracies and class frequencies. The review further asks for seed-level uncertainty, within-regime prediction, exact small-network checks and actual timing. [Appendix D, p. 14](https://openreview.net/pdf?id=1ZHmTZk1D2#page=14) compares 800,000 forward evaluations against roughly 40,000 backward evaluations. Counts alone cannot support the asserted tenfold cost saving.

The [chair](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=SGHHoUbWkC) says the rebuttal largely reinforced concerns about mathematical justification, practical relevance and contribution. The archive contains no rebuttal text, so its experiments and any concessions remain unknown.

## What to teach

Before treating an intervention as a validation of the metric, state what observable must change and what must stay fixed. For PTQ, inject known margin perturbations near and away from zero, then repeat on nested grids with exact counts on a tiny network. Require a prespecified equivalence interval across independently trained seeds to call an 8-bit effect negligible. The [introduction](https://openreview.net/pdf?id=1ZHmTZk1D2#page=2) reports 14,400 slices and shifts below 0.3%, conflicting with the 40,000 slices and +0.4% OC of Table 1. [Table 5](https://openreview.net/pdf?id=1ZHmTZk1D2#page=13) also marks a +4.0% shift for automobile versus truck despite the blanket null claim. A narrow descriptive finding survives. The d4w512 model loses 17.8% OC while gaining 14.0% DC under distillation. Its mechanism remains open. As vjfi notes, the [Fig. 5 correlation](https://openreview.net/pdf?id=1ZHmTZk1D2#page=7) of ΔDC − ΔOC with the magnitude of a negative ΔOC reuses the predictor inside the outcome. Shuffle ΔDC across models while preserving the shared term to estimate how much association arithmetic alone produces.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer mmKK](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=7zIKPZ0fAq) | 60 | mixed | Checks the precedent for DC and challenges its use in verification, but misdescribes the probe directions and offers no evidence for the broader authorship accusation. |
| [Reviewer NBz5](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=wtQKUFnxk0) | 70 | substantive | Reconciles the CNN experiment against the limitations and identifies several distinct counting conventions that would change the estimator. No numerical test is given. |
| [Reviewer vjfi](https://openreview.net/forum?id=1ZHmTZk1D2&noteId=uWm9CHQM30) | 80 | substantive | Constructs independent counterexamples for both axes and the robustness ratio, audits operation counts and derives the shared term. Actual checkpoint collapse remains unproven. |

<!-- checked pages=1-16 reviews=all discussion=all -->
