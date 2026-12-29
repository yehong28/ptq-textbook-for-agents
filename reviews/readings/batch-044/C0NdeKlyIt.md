# Imputing Incomplete Building Attribute Data Using Expert-Guided Variational Autoencoders (EGVAE)

Coverage | Paper: pp. 1–14, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · C0NdeKlyIt](https://openreview.net/pdf?id=C0NdeKlyIt) · [Reject](https://openreview.net/forum?id=C0NdeKlyIt&noteId=uNIeRhIDhp)

## When the label itself is unavailable

This is a vector-quantized latent representation for spatial data imputation. Its connection to PTQ is experimental design. [Sections 2.1–2.4](https://openreview.net/pdf?id=C0NdeKlyIt#page=3) encode buildings with a graph convolution over neighbors within 20 meters, map each building to a learned prototype and decode categorical attributes. A second graph describes attribute dependencies. [Appendix 7.1](https://openreview.net/pdf?id=C0NdeKlyIt#page=12) supplies a conditional probability table for each expert relationship, selecting the observed parent category when possible and otherwise the decoder's most probable category. A KL penalty pulls predictions toward those targets. This can produce an answer even if an entire attribute is absent from training.

That claim needs three distinct tests. [Table 2](https://openreview.net/pdf?id=C0NdeKlyIt#page=6) tests known labels on synthetic data drawn from conditional tables, with F1 of 0.424 versus 0.121 for GBIMC on entirely hidden height under the MCAR setting. [Table 3](https://openreview.net/pdf?id=C0NdeKlyIt#page=6) holds out 10% of observations for real attributes with labels. [Table 4](https://openreview.net/pdf?id=C0NdeKlyIt#page=8) instead measures divergence from expert targets for wholly missing attributes. Closer agreement with training priors measures conformity. Real-world accuracy on these missing columns remains unknown. Moreover, [Table 1](https://openreview.net/pdf?id=C0NdeKlyIt#page=4) marks some columns such as foundation as having neither labels nor priors, yet Table 4 gives them KL scores. Identify the reference distribution before interpreting those entries.

## Reading the split

- [aCgK](https://openreview.net/forum?id=C0NdeKlyIt&noteId=gUkLCqjTlU) likes the simple integration but asks whether unweighted terms are appropriate and why removing KL barely changes [the latent projections](https://openreview.net/pdf?id=C0NdeKlyIt#page=9). The latter visualize purpose, which has observed labels. A regularizer could change predictions of missing attributes without changing visible purpose clusters. Resolve the loss definition first. Page 3 normalizes reconstruction by each attribute's observed count, undefined at zero unless skipped. [Page 14](https://openreview.net/pdf?id=C0NdeKlyIt#page=14) divides a masked sum by the number of buildings. That changes the relative contribution of sparse attributes even with identical coefficients.
- [mqzK](https://openreview.net/forum?id=C0NdeKlyIt&noteId=sC4d2PDMKe) questions breadth, novelty, baseline access to spatial data, VAE comparators and uncertainty. The numerical objection holds. GBIMC beats EGVAE on Amman area and floors, 0.239 versus 0.220 and 0.403 versus 0.318. On Mexico City floors, 99.94% missing, the mode scores 0.450 versus 0.324. The review's graph question needs refinement. The encoder already sees proximity and GBIMC models spatial correlations. The useful comparison gives the same neighbors and expert tables to competing encoders.
- [bycB](https://openreview.net/forum?id=C0NdeKlyIt&noteId=1iqm8h4FYw) asks why quantize at all, identifies a citation conflating continuous and discrete latents and proposes modern generative alternatives. Table 4 removes graph or expert supervision, leaving the 64-entry bottleneck untouched. A matched continuous encoder is essential before crediting discretization. The [chair](https://openreview.net/forum?id=C0NdeKlyIt&noteId=Ch3aoMyZ82) records no rebuttal and unresolved novelty and evaluation concerns. [Rejected](https://openreview.net/forum?id=C0NdeKlyIt&noteId=uNIeRhIDhp).

## What transfers

For any proxy-supervised model, separate improvement on the optimized proxy from recovery of a hidden outcome. Hide entire labeled fields and spatially contiguous neighborhoods, perturb the expert tables and score actual held-out labels against a prior-only predictor. Report variability across regions and masks. In PTQ the analogous question is whether reducing error against a calibration teacher preserves performance on untouched task families.

[Section 6](https://openreview.net/pdf?id=C0NdeKlyIt#page=9) discloses author use of ChatGPT to format LaTeX tables and figures. That statement concerns the manuscript and has no bearing on reviewer provenance.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer aCgK](https://openreview.net/forum?id=C0NdeKlyIt&noteId=gUkLCqjTlU) | 60 | substantive | Connects unchanged purpose clusters to KL supervision and asks about relative loss weights. Does not differentiate observed versus missing attributes in the plot. |
| [Reviewer mqzK](https://openreview.net/forum?id=C0NdeKlyIt&noteId=sC4d2PDMKe) | 70 | substantive | Catches two specific Amman rankings and the highest-missingness failure. The closing question confuses two different graphs. |
| [Reviewer bycB](https://openreview.net/forum?id=C0NdeKlyIt&noteId=1iqm8h4FYw) | 60 | substantive | Identifies the missing continuous control and a specific citation mismatch. Its own first reference is truncated and duplicated. |

<!-- checked pages=1-14 reviews=all discussion=all -->
