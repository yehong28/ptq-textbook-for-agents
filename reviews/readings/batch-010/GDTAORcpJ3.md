# When Weight Fidelity Misleads — Concept-Erasure Safety Edits Under Diffusion-Model Quantization

Coverage | Paper: pp. 1–21, all extracted text including references, appendices and references to unavailable historical arrays. Revised intervention results come from discussion | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · GDTAORcpJ3](https://openreview.net/pdf?id=GDTAORcpJ3) · [Reject](https://openreview.net/forum?id=GDTAORcpJ3&noteId=hZUm74EVby)

## What does a restored edit establish?

The authors study whether an intentional change survives a lower-precision deployment. [§3, p. 3](https://openreview.net/pdf?id=GDTAORcpJ3#page=3) separates the difference between two separately quantized models, the difference in their pooled activations and the difference in detector scores for paired outputs. For UCE under NF4 the weight and functional cosines are 0.568 and 0.918. In one target-specific analysis, conditioning inputs amplify the edit more strongly than its error. Relative error falls from 1.36 in weight space to 0.45 after projection [Table 1 and §4.1, p. 4](https://openreview.net/pdf?id=GDTAORcpJ3#page=4). High functional cosine still leaves magnitude and behavior to measure.

With deployed weights held fixed, selected activation precision changes can alter suppression. [Tables 2–3, p. 6](https://openreview.net/pdf?id=GDTAORcpJ3#page=6) compare related editors and checkpoints using prompt-level intervals. [Tables 5–6, p. 12](https://openreview.net/pdf?id=GDTAORcpJ3#page=12) show why to inspect both numerator and denominator. For UCE, the edited detector score rises from 0.184 to 0.282 while the base falls from 0.525 to 0.441. Absolute suppression falls by 0.182 too. Scores are detector outputs, without a calibrated prevalence interpretation. Three magnitude-matched Gaussian perturbations fail to reproduce the effect. A broader isolation study expanded after seeing an inconclusive interval. Only the added 24 prompts give fresh evidence, and three of the four activation contrasts exclude zero there [§5.1, p. 7](https://openreview.net/pdf?id=GDTAORcpJ3#page=7) and [Tables 17–18, p. 18](https://openreview.net/pdf?id=GDTAORcpJ3#page=18).

## The reviewers asked different questions about mechanism

- [JFY1](https://openreview.net/forum?id=GDTAORcpJ3&noteId=lJ80QdhvAf) valued the three levels of measurement, asking why concepts diverge and whether the result travels beyond related editors. [The response](https://openreview.net/forum?id=GDTAORcpJ3&noteId=khy9yw1nZl) pairs an isolated perturbation with high-precision protection at the implicated beginning-of-sequence value input. Protecting that input outperforms end-token protection by 0.201 in UCE normalized efficacy on NudeNet, interval 0.052 to 0.352. Absolute suppression improvement and full recovery remain uncertain. The authors also separate proportional attenuation of base and edited scores from apparent improvement accompanied by lower utility. [JFY1](https://openreview.net/forum?id=GDTAORcpJ3&noteId=FSYhvRNzJ0) held at 2. [The clarification](https://openreview.net/forum?id=GDTAORcpJ3&noteId=HM2Iavmex0) explicitly distinguishes localizing a pathway from predicting the direction for each concept.
- [wtnB](https://openreview.net/forum?id=GDTAORcpJ3&noteId=MNir4zQRo9) asked what differs from prior weight-update loss, what operation matters, and what happens on transformers and LoRA. [The response](https://openreview.net/forum?id=GDTAORcpJ3&noteId=mD2u4ZnrTj) uses unchanged weights to rule out changes in weight bins for those contrasts. FLUX with actual INT4 execution retains a 16-bit adapter branch. Its NudeNet change of −0.017 has an interval from −0.236 to +0.242. SDXL-turbo with simulated MixDQ also gives inconclusive changes and starts with a weak edit. [wtnB](https://openreview.net/forum?id=GDTAORcpJ3&noteId=vV50J2srgI) accepted the distinction but noted existing token protection and unresolved transfer. [The authors](https://openreview.net/forum?id=GDTAORcpJ3&noteId=ulIwyzNSzM) claimed the edit-specific behavioral evidence.
- [XT8k](https://openreview.net/forum?id=GDTAORcpJ3&noteId=EHq76WX3PR) wanted more than mathematical identities and a single safety target. [The reply](https://openreview.net/forum?id=GDTAORcpJ3&noteId=RlrMrbzCya) adds trained ESD and a second target, violence. [XT8k](https://openreview.net/forum?id=GDTAORcpJ3&noteId=YptKH3HvEm) recognized stronger evidence while retaining 1. [The final exchange](https://openreview.net/forum?id=GDTAORcpJ3&noteId=zry9hdX25q) makes clear that neither the behavior of unseen concepts nor transfer of the same intervention was established.

## Corrections that matter for reuse

[The revision summary](https://openreview.net/forum?id=GDTAORcpJ3&noteId=PZT4UCmdC3) corrects a published SD-1.4 ESD checkpoint paired with SD-1.5 in the submitted [§5.1, p. 8](https://openreview.net/pdf?id=GDTAORcpJ3#page=8) and [Appendix C, p. 14](https://openreview.net/pdf?id=GDTAORcpJ3#page=14). The corrected NF4 study finds lower NudeNet absolute suppression with unresolved normalized change. The activation study's CLIP explanation changes to rising edited scores. Use the reply for those corrections. Historical prompt IDs were unavailable and tie ordering changed slice membership [Appendix H, p. 20](https://openreview.net/pdf?id=GDTAORcpJ3#page=20).

[The chair](https://openreview.net/forum?id=GDTAORcpJ3&noteId=mbmd0aKEDp) records three unchanged negative scores. Keep four claims separate in future studies. A diagnostic can miss failure. An intervention can cause failure. Protecting the same component can improve outcomes. Predicting **which unseen cases** benefit requires a rule fixed before observing their outcomes. For this final claim, choose held-out concepts with comparable starting strength and utility, preregister the predicted direction of raw changes, and report normalized and absolute effects together.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [JFY1](https://openreview.net/forum?id=GDTAORcpJ3&noteId=lJ80QdhvAf) | 60 | substantive | Asks why related concepts differ and returns to external validity after the additional comparison. |
| [wtnB](https://openreview.net/forum?id=GDTAORcpJ3&noteId=MNir4zQRo9) | 70 | substantive | Separates inherited update loss from the proposed operation and revisits evidence under realistic precision and architectures. |
| [XT8k](https://openreview.net/forum?id=GDTAORcpJ3&noteId=EHq76WX3PR) | 60 | substantive | Distinguishes the expanded target set from outstanding concerns about the technical contribution. No independent replication. |

<!-- checked pages=1-21 reviews=all discussion=all -->
