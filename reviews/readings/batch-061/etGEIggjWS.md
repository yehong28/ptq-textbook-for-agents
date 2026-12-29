# Sub-token ViT Embedding via Stochastic Resonance Transformers

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=etGEIggjWS#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=etGEIggjWS) · [Chair](https://openreview.net/forum?id=etGEIggjWS&noteId=nZnCwpIuus) · [Reject](https://openreview.net/forum?id=etGEIggjWS&noteId=DiXJzhLXfE)

## Is the improvement due to seeing more of the image?

Quantization here means partitioning an image into patches. With a frozen transformer, translate the image by small integer displacements, upsample each resulting feature map, undo each shift and aggregate in aligned image coordinates. The result can be pooled back to the original token count. The authors aim to resolve boundaries that fall within a patch and to help existing prediction heads without retraining (§2, pp. 3–4). Algorithm 1 on p. 15 enumerates offsets and normalizes the sum. This matters because Eq. 3 alone accumulates an unnormalized sum while the text discusses a moving average of random samples.

The most diagnostic result is Table 2 (p. 7). On NYU-V2 with ViT-L/14 and a linear head, RMSE rises from 0.373 to 0.401 when the shifted **outputs** are combined, yet falls to 0.365 when the **features** are combined. ViT-B/14 improves under both strategies. Averaging location matters. Table 1 (p. 6) also separates a 49-pass teacher from the single-pass student on DAVIS. The F&J score rises from 0.617 to 0.642 with the ensemble and to 0.625 after distillation.

## The review process supplied the missing controls

[wDbQ](https://openreview.net/forum?id=etGEIggjWS&noteId=3XvUsEQBsU) distinguishes visually smooth maps, faithful prediction explanations and actual task improvement. The [first reply](https://openreview.net/forum?id=etGEIggjWS&noteId=pRDEMae6oO) and [continuation](https://openreview.net/forum?id=etGEIggjWS&noteId=Pb6OVQcEmi) add an overlapping-token comparison at 0.591 and specify aggregation before the last attention operation for retrieval. A [postprocessing question](https://openreview.net/forum?id=etGEIggjWS&noteId=tLWD4PZLcR) yields [bilateral solver results](https://openreview.net/forum?id=etGEIggjWS&noteId=rzXfBn2AKn). Table 3 (p. 8) warrants checking. For ViT-B/16 on DUTS the solver row's maxF drops from 74.1 to 68.8, and all three SRT entries repeat the row without the solver. The [hardware exchange](https://openreview.net/forum?id=etGEIggjWS&noteId=SrXn0W2NWH) addresses implementation. The [methodological follow-up](https://openreview.net/forum?id=etGEIggjWS&noteId=TfbyQCO4tM) prompts [Appendix E](https://openreview.net/forum?id=etGEIggjWS&noteId=ndb9ucVbII), whose final page explicitly leaves boundary recovery unproved. The [reviewer reports raising to 6](https://openreview.net/forum?id=etGEIggjWS&noteId=uhDaz8kJNE), though the archived review field reads 5.

[j1cP](https://openreview.net/forum?id=etGEIggjWS&noteId=lw5M0cRB4d) proposes alternative kernels and super-resolution. The [authors](https://openreview.net/forum?id=etGEIggjWS&noteId=fuUsknuCaI) defend translations as avoiding subpixel resampling. A [follow-up](https://openreview.net/forum?id=etGEIggjWS&noteId=IDpGU2F2Oa) obtains a [second interpolation control](https://openreview.net/forum?id=etGEIggjWS&noteId=aWCV3e6zen). ViT-S/14 depth RMSE is 0.336 originally, 0.573 after bilinear resizing and pooling and 0.572 after bicubic resizing and pooling. Both smooth a single extraction. Learned alternatives remain untested.

[3VWw](https://openreview.net/forum?id=etGEIggjWS&noteId=2pzHJwJ745) seeks transfer, a perturbation rule and noise analysis. The [authors](https://openreview.net/forum?id=etGEIggjWS&noteId=t8r81HTmY1) add ADE20K and ResNet results. Table 5 (p. 13) reports a mean **relative error reduction** of 5.87%, with accuracy gains under half a point. The [request](https://openreview.net/forum?id=etGEIggjWS&noteId=J1kiiQQWvV) to separate patch artifacts from repurposed background tokens yields a [hypothesis](https://openreview.net/forum?id=etGEIggjWS&noteId=gzM4k589tn), without causal attribution.

## Verify the decision against the revised method

The [chair](https://openreview.net/forum?id=etGEIggjWS&noteId=nZnCwpIuus) questions validation and says the pass count is missing. The [revision](https://openreview.net/forum?id=etGEIggjWS&noteId=CEeiFBQyTe) gives the count as (2d+1)² in Algorithm 1 and explicitly reports 49 passes at d=3, 2.2 seconds per DAVIS image and a fourteenfold slowdown on p. 4. One important uncertainty survives. As d grows, both spatial range and ensemble size increase. Match pass counts while varying displacement, then measure error by distance to annotated boundaries.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [wDbQ](https://openreview.net/forum?id=etGEIggjWS&noteId=3XvUsEQBsU) | 80 | substantive | Checks the original segmentation protocol, distinguishes explanation quality from task performance and revisits revisions repeatedly. A faster eigensolver alone leaves graph construction costs. |
| [j1cP](https://openreview.net/forum?id=etGEIggjWS&noteId=lw5M0cRB4d) | 70 | substantive | Follows an unexpected interpolation result down to the specific kernel. A learned alternative changes the zero-shot budget. |
| [3VWw](https://openreview.net/forum?id=etGEIggjWS&noteId=2pzHJwJ745) | 70 | substantive | Returns with a competing artifact explanation and asks about depth in the network, training stage and capacity. The extra examples do not isolate those causes. |

<!-- checked pages=1-17 reviews=all discussion=all -->
