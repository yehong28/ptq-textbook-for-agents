# Let Attention Flow — Energy-Dissipating Guidance for Diffusion Models

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=rbuqRwx9F0#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=rbuqRwx9F0) · [Chair](https://openreview.net/forum?id=rbuqRwx9F0&noteId=2aQV9uM0gi) · [Reject](https://openreview.net/forum?id=rbuqRwx9F0&noteId=fWoiLUsU2x)

## The best intervention violates the proposed mechanism

The authors want a principled way to perturb attention in a second denoising branch. A free energy borrowed from liquid-crystal modeling penalizes magnitude, concentration and roughness (Eqs. 17–22, pp. 5–6). The sampler extrapolates **away from** the perturbed prediction. A worse perturbed branch could make a more useful contrast. Table 3 (p. 18) already hints at this. On 30,000 images with classifier-free guidance (CFG) disabled, FID at step 30 falls from 50.58 to 20.78 with middle-block perturbations yet rises to 79.52 with all blocks.

[8FxW](https://openreview.net/forum?id=rbuqRwx9F0&noteId=w88jK6KtUe) compares the small-step guarantee to the optimum at the sweep boundary. The [energy measurement](https://openreview.net/forum?id=rbuqRwx9F0&noteId=ChgMuYh5ps) changes the interpretation. In a separate 1,000-image INT4 study, effective step 0.25 reduces energy in all 4,000 calls with FID 100.39. At step 2 the update overshoots and increases energy while FID improves to 56.22. The requested extension beyond 30 remains unreported here. [8FxW](https://openreview.net/forum?id=rbuqRwx9F0&noteId=XDpvx1BzYi) explicitly identifies the contradiction. The [authors](https://openreview.net/forum?id=rbuqRwx9F0&noteId=Im7FWQnlRO) shift credit to the direction. Comparing against maximal blur also changes perturbation magnitude and spectrum. A sharper test would match the change in branch predictions and compare several directions, then compare one overshooting step with several energy-decreasing steps.

## Which part of the account survives?

[tUDW](https://openreview.net/forum?id=rbuqRwx9F0&noteId=KPDRfgMKwR) traces three different objects through the manuscript. Page 5 uses attention probabilities, p. 6 pre-softmax logits and p. 17 queries. The [reply](https://openreview.net/forum?id=rbuqRwx9F0&noteId=vtNJ2jKljO) reports negligible bulk coefficients of 10⁻⁶. A spatial Laplacian on queries commutes with multiplication by fixed transposed keys. That explains the logit update. Softmax is nonlinear, leaving the proposed attention energy and overall trajectory stability unverified.

The reviewer also requests guided FP16 alongside Table 2’s unguided comparator. In the [new 10K results](https://openreview.net/forum?id=rbuqRwx9F0&noteId=hKG7xhclMo), guidance alone raises FP16 ImageReward from −1.030 to 0.239. INT4 reaches 0.179. The [precision gap](https://openreview.net/forum?id=rbuqRwx9F0&noteId=jTJTgl4gR8) of 0.060 is smaller than SEG’s 0.127 and PAG’s 0.148. Guided INT4 takes 1.890 seconds per image versus guided FP16’s 0.750. [tUDW considers reconsideration](https://openreview.net/forum?id=rbuqRwx9F0&noteId=cQPIRZjA5j) without recording an increase.

[9TPr](https://openreview.net/forum?id=rbuqRwx9F0&noteId=OhO9Uj6EgQ) asks to distinguish empty prompts from conditional generation without CFG, broaden comparisons and explain blur. [New results](https://openreview.net/forum?id=rbuqRwx9F0&noteId=tIq0TmyAol) put TPG ahead on empty-prompt FID. At CFG 3, adding LdG improves preference proxies but worsens 10K FID from 15.71 to 16.48. The [global-mean explanation](https://openreview.net/forum?id=rbuqRwx9F0&noteId=EVN0TY5x4m) clarifies the blur limit. [Image-only query updates](https://openreview.net/forum?id=rbuqRwx9F0&noteId=UzzijqrT7s) transfer to SD3.5 and FLUX with modest gains after a layer-group search.

[9TPr maintains the score](https://openreview.net/forum?id=rbuqRwx9F0&noteId=SoInjz7mox) over the required rewrite. The [authors’ revised appendices A.8–14](https://openreview.net/forum?id=rbuqRwx9F0&noteId=3S6XV1TNAG) lie outside this extraction. The [chair](https://openreview.net/forum?id=rbuqRwx9F0&noteId=2aQV9uM0gi) rejects and lists missing tests, several supplied in [discussion](https://openreview.net/forum?id=rbuqRwx9F0&noteId=feiYQib9sv). The strongest remaining objection is what those tests found. Pages 9–10 disclose AI judging, implementation help and polishing some images, with the affected images unspecified.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8FxW](https://openreview.net/forum?id=rbuqRwx9F0&noteId=w88jK6KtUe) | 80 | substantive | Derives a falsifiable step-size prediction, requests the energy trace and changes the mechanism assessment after reading it. The test uses a different precision and sample set from the main sweep. |
| [tUDW](https://openreview.net/forum?id=rbuqRwx9F0&noteId=KPDRfgMKwR) | 70 | substantive | Cross-checks three implementation descriptions and identifies the missing precision-by-guidance comparison. The follow-up leaves the final rationale open. |
| [9TPr](https://openreview.net/forum?id=rbuqRwx9F0&noteId=OhO9Uj6EgQ) | 60 | substantive | Uses TPG to request a split between conditional and unconditional settings. The follow-up weighs the scale of revision without isolating a remaining numerical objection. |

<!-- checked pages=1-18 reviews=all discussion=all -->
