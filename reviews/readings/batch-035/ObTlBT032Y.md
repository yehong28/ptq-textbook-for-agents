# Offline Specialist-to-Generalist Consolidation for Shared World Models
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=ObTlBT032Y) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=ObTlBT032Y&noteId=f1JKNavanL)

## Preserving a local assignment leaves a global question

The archived PDF title is *Consolidating Specialist Representations into a Shared World Model*. Specialists for six control problems already work separately. The authors want one shared predictor for deployment. [Sections 3.1–3.4](https://openreview.net/pdf?id=ObTlBT032Y#page=4) fit a scaled orthogonal map with translation from each frozen specialist's features to PushT using the same images through both encoders. The map moves each local codebook alongside its features. Teacher representations gradually give way to student inputs and targets during a 16-epoch schedule. The deployed student uses task identity and padded actions for planning, with no codebook. This studies quantized teacher supervision and includes a small direct inference intervention.

[Eq. 9](https://openreview.net/pdf?id=ObTlBT032Y#page=13) proves that squared distances within one dictionary all gain the same scale factor. [Table 8](https://openreview.net/pdf?id=ObTlBT032Y#page=17) reports at least 99.9949% local assignment preservation in the numerical audit. Yet training uses 49,152 pooled entries after zero merges and recomputes top-32 teacher targets there. Cross-task neighbors may change. Even within a single dictionary, soft targets change at fixed temperature when scale changes. Neither semantic sharing nor useful dynamics follows from that proof.

[Table 2](https://openreview.net/pdf?id=ObTlBT032Y#page=7) shows 50.0% macro success for native training, 75.3% for unaligned hybrid, 80.3% for both aligned hybrid and continuous, and 79.0% for discrete. Continuous achieves the best minimum, 62% against 54% hybrid. All use one training seed with 50 common starts per task. The specialists average 81%. The equal averages say little about equivalence across training runs. [Appendix D](https://openreview.net/pdf?id=ObTlBT032Y#page=20) describes intended multi-seed, matched-budget, alternate-reference, normalization, source-schedule and factorial checks, explicitly without outcomes.

## Reviews and checks

- [4Ucs](https://openreview.net/forum?id=ObTlBT032Y&noteId=SCWxUix6Ne) asks whether separated task clusters coexist without useful transfer or whether cross-task code matches create false neighbors. The requested trajectory and code-origin diagnostics would distinguish them. No direct measure of transition alignment appears. Task identity also makes specialist routing possible, so the claimed convenience needs a deployment comparison. The paper defines variants and explains skipping M1 after zero merges in [§3.3](https://openreview.net/pdf?id=ObTlBT032Y#page=5). The single-task codebook-size sweep does not settle the multi-task case. The jump from native to unaligned hybrid bundles several changes beyond teacher access.
- [PS3E](https://openreview.net/forum?id=ObTlBT032Y&noteId=lml7pA32me) points out that the reference task itself accounts for the alignment result. In [Fig. 4](https://openreview.net/pdf?id=ObTlBT032Y#page=8), PushT improves by 30 points. The remaining five changes total zero, including Scene at −6. A different reference would distinguish broadly useful alignment from preferential protection of the anchor. PS3E also questions the need for codes, novelty of a similarity map, unclear figures and labels, 16 epochs, scaling to many teachers and fairness of the native baseline. [Appendix B](https://openreview.net/pdf?id=ObTlBT032Y#page=13) lists four reused and two newly trained specialists. Their costs and a fully matched native comparison are unavailable.
- [3h7x](https://openreview.net/forum?id=ObTlBT032Y&noteId=TyA5rV9bAx) stresses the two collapsed baseline tasks, the local-versus-pooled distinction and lack of incremental codebook benefit. This reviewer also alleges that Figure 1 combines variants and raises a concern about extensive AI production. [Page 10](https://openreview.net/pdf?id=ObTlBT032Y#page=10) discloses author AI assistance with framing, experiment feedback, interpretation, proof drafting, writing, formatting and figures. That disclosure does not establish the allegation. The figure graphic is unavailable in this reading. [Table 5](https://openreview.net/pdf?id=ObTlBT032Y#page=15) supports two-task continuous PushT 94% versus specialist 90%, while six-task hybrid reaches 88% versus 90%. Verify the chart before assigning any combined result to a single model.

The [chair](https://openreview.net/forum?id=ObTlBT032Y&noteId=biIdPicIbb) cites a limited rebuttal and unresolved issues with readability and fairness. No author response appears in the archived notes, so its contents cannot be assessed.

## Textbook transfer

The direct intervention in [Appendix C.3](https://openreview.net/pdf?id=ObTlBT032Y#page=16) deserves more attention than the shared-model averages. Adding quantization to PushT's encoded features drops success from 90% to 58%, then quantizing recurrently drops it to 24%. In the distinct [200-episode sweep](https://openreview.net/pdf?id=ObTlBT032Y#page=18), increasing dictionary size moves discrete supervision from 17.5% to 62%, while hybrid stays near 75%. Compare one-time and recurrent uses with identical checkpoints and starts. For the prediction-only diagnostic, the reported tiny MSE came from epoch 40 and the 3.5% control score from epoch 10. Do not present them as paired measurements.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [4Ucs](https://openreview.net/forum?id=ObTlBT032Y&noteId=SCWxUix6Ne) | 70 | substantive | Develops two competing explanations for cluster separation and requests task-origin and trajectory diagnostics. Some variant-definition questions are already answered. |
| [PS3E](https://openreview.net/forum?id=ObTlBT032Y&noteId=lml7pA32me) | 70 | substantive | Identifies how the choice of reference alone accounts for the aggregate change and asks for an alternate anchor. Pending controls cannot establish the mechanism. |
| [3h7x](https://openreview.net/forum?id=ObTlBT032Y&noteId=TyA5rV9bAx) | 60 | mixed | Separates pooled and local guarantees and flags a specific potential chart inconsistency. The suspicion of AI authorship is unverified and concerns the submission. |

<!-- checked pages=1-21 reviews=all discussion=all -->
