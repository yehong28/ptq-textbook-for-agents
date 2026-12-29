# SAR4CAD: Structure-Aware Reinforcement Learning for Parametric CAD Reconstruction from Multi-View Drawings
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=f7RycDoIZM) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=f7RycDoIZM&noteId=hgbMuz1qD4)

## Which program changes should leave the reward unchanged?

[Sections 3.1–3.4](https://openreview.net/pdf?id=f7RycDoIZM#page=3) target the many-to-one correspondence between a sequence of sketch and extrusion commands and its executed solid. The authors generate four raster views and vector records from the reference solid, retain hidden-edge labels and add a Text2CAD description. Coordinates are rounded onto a 64 by 64 grid independently by view, with visible edges preferred after a collision. This represents relative dimensions within a view while discarding common physical scale. The six-bit representation concerns drawing coordinates. It supplies no evidence on weight quantization.

[Sections 3.5–4.2](https://openreview.net/pdf?id=f7RycDoIZM#page=6) first teach the format by supervised adaptation on 67,143 filtered examples. A second stage samples six completions per prompt on 1,000 examples. Any parse or CAD-kernel failure scores zero. Valid outputs earn a weighted sum of conversion, count agreement, rasterized sketch overlap, ordered extrusion agreement, point-cloud similarity and a joint sketch–extrusion term. [Appendix B](https://openreview.net/pdf?id=f7RycDoIZM#page=15) matches sketches by Hungarian assignment but requires extrusion blocks to match by position. The two forms of alignment therefore reward different equivalences.

[Tables 1–4](https://openreview.net/pdf?id=f7RycDoIZM#page=8) need separate denominators. The Drawing2CAD comparison uses 1,672 of the 2,000 test cases. Four-view validity is 90.97% versus 69.26% there. On the full set under supervised training alone, adding text raises validity from 46.25% to 92.50%. Adding vector records to images and text lowers it to 89.30%, while median Chamfer distance improves from 6.68 to 1.08 in the table's scaled units. Reinforcement then raises validity to 92.25% and reduces mean distance from 13.58 to 11.82, while the median worsens slightly to 1.13. Geometry is evaluated on valid outputs only, so the compared populations can change.

## What the reviews distinguish

[gfjo](https://openreview.net/forum?id=f7RycDoIZM&noteId=ju0mSo6THN) questions complexity, wants a substantial main-text gallery and proposes a budgeted zero-shot GPT comparison. The conjecture that a general model could solve the task is untested. [Appendix E](https://openreview.net/pdf?id=f7RycDoIZM#page=19) does describe additional successes and failures, especially ambiguous holes and tightly curved features. A breakdown by actual face count, number of operations and minimum feature size would address the scientific concern more directly than gallery size.

[WsUj](https://openreview.net/forum?id=f7RycDoIZM&noteId=Gy15RZJWoM) identifies a problem with the central motivation. Even if two independent features can be safely reordered as in Figure 1, the position-sensitive extrusion and joint terms carry 55% of the reward. That is the weight potentially exposed to the change, not the measured penalty. They also ask for a validity-plus-3D control and removal of text with the vector input retained. Neither the progressive ablation nor [Table 5](https://openreview.net/pdf?id=f7RycDoIZM#page=18)'s leave-one-out variants isolate that simple comparator. References to the authors' explanations survive in two comments. [Initially](https://openreview.net/forum?id=f7RycDoIZM&noteId=4dgAWSyjBm) the reviewer reports insufficient comparisons and declines to raise the score. [Later](https://openreview.net/forum?id=f7RycDoIZM&noteId=Miy0gJPgeZ) they announce a raise, consistent with the archived rating of 3. The latter's parent qOeSQaVOVE and the authors' replies are absent here, so the intervening results cannot be verified.

[odHL](https://openreview.net/forum?id=f7RycDoIZM&noteId=7Q7DZaIECD) credits the improvement in validity and mean distance but asks for Cadrille and ReCAD. The [chair](https://openreview.net/forum?id=f7RycDoIZM&noteId=WrODSuAAjj) cites weak baselines, reward analysis and example difficulty in recommending rejection despite the discussion. That general assessment should preserve WsUj's recorded change of mind.

## Textbook consequence

Before treating a surrogate score as task-aware, change one representation while holding execution fixed. For this example, swap two independent additions with different extrusion depths and contrast them with an order-sensitive cut. Measure the reward and executed shape in both cases. For PTQ, the analogous test is an exact reparameterization of the full-precision model followed by checking whether the surrogate changes and whether its ranking predicts the actual quantized result.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [gfjo](https://openreview.net/forum?id=f7RycDoIZM&noteId=ju0mSo6THN) | 50 | mixed | Asks for a complexity challenge and a low-budget general-model test. The implied ease of the task and the authors' motives remain speculative. |
| [WsUj](https://openreview.net/forum?id=f7RycDoIZM&noteId=Gy15RZJWoM) | 70 | substantive | Calculates the reward weight affected by order, distinguishes text from vector inputs, and updates the verdict in discussion. The missing author notes prevent checking the new evidence. |
| [odHL](https://openreview.net/forum?id=f7RycDoIZM&noteId=7Q7DZaIECD) | 50 | mixed | Identifies two omitted reinforcement baselines but gives little about how to adapt their inputs for parity. |

<!-- checked pages=1-21 reviews=all discussion=all -->
