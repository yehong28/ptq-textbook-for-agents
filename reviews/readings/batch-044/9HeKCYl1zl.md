# Auto-Regressive Surface Cutting

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix E and the final figure captions. The separate video and image contents were outside the extracted text | Reviews: 4/4 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · 9HeKCYl1zl](https://openreview.net/pdf?id=9HeKCYl1zl) · [Reject](https://openreview.net/forum?id=9HeKCYl1zl&noteId=ZAyhv3Ez1B)

## The hypothesis and its limit

A plausible new use of sequence modeling is to learn where artists place mesh seams. [Sections 3–4](https://openreview.net/pdf?id=9HeKCYl1zl#page=4) extract boundaries from UV layouts, pretrain on 1.9 million objects and refine on 560,000. Sorting by y, z, x gives a canonical sequence, without observing artists’ actual drawing order. [Page 5](https://openreview.net/pdf?id=9HeKCYl1zl#page=5) describes a point-cloud encoder using 61,440 vertex and edge samples and a length-conditioned decoder predicting six 1,024-bin coordinates per segment. The quantization here concerns **coordinates**, outside weight PTQ.

[Section 5](https://openreview.net/pdf?id=9HeKCYl1zl#page=6) snaps predictions to mesh vertices, connects them by shortest paths and flattens with Blender. [Sections 6–7](https://openreview.net/pdf?id=9HeKCYl1zl#page=8) assign each connected patch its majority PartField label. This can sharpen a boundary or erase it entirely, as the leg and hip failure in the [Figure 11 caption](https://openreview.net/pdf?id=9HeKCYl1zl#page=21) illustrates. The output depends on postprocessing and mesh topology. [Page 9](https://openreview.net/pdf?id=9HeKCYl1zl#page=9) warns that performance degrades above 20,000 faces.

## Who challenged what

[4sRE](https://openreview.net/forum?id=9HeKCYl1zl&noteId=eB3P6rtxeN) likes the reformulation, doubts much architecture is new, asks for statistics, sensitivity to resolution and length, and questions wins over XAtlas. Some named examples invert the actual comparison. [Table 2](https://openreview.net/pdf?id=9HeKCYl1zl#page=7) favors SeamGPT on Bimba and Happy, XAtlas on Dragon. The [reply](https://openreview.net/forum?id=9HeKCYl1zl&noteId=Uocj6ytMWV) explains the degeneracy of cutting every triangle separately to get low distortion and reports that 512 bins are coarse and 2,048 unstable. The latter remains qualitative. Even the distortion and fragment averages paired in that response need a common mesh list. Table 2 covers 13 objects while [Table 11](https://openreview.net/pdf?id=9HeKCYl1zl#page=17) lists 20.

[5xei](https://openreview.net/forum?id=9HeKCYl1zl&noteId=RPKa9jal8n) asks what survives a common flattening stage, a stronger mesh encoder or diffusion baseline, changes in triangle size and orientation, and a different edge sampling fraction. The [first response](https://openreview.net/forum?id=9HeKCYl1zl&noteId=0f8oP3mOFV) explains the runtime reversal between smaller Toys4K and larger FAM meshes and adds a real sampling comparison. Equal vertex and edge sampling gives 1.907 distortion and 18 fragments against 2.264 and 32.9 for random sampling. Three benchmark averages cannot isolate triangle size. The [second response](https://openreview.net/forum?id=9HeKCYl1zl&noteId=j65ZbEo6zs) clarifies rounding, connected components, an empirical length ratio of 0.2 and shared Blender processing for Edge-CLS. It also acknowledges that useful UV seams can lack semantic meaning. [5xei keeps 4](https://openreview.net/forum?id=9HeKCYl1zl&noteId=QGH3ZFhH6h), disputing the variable-length diffusion objection, UV assumptions and baseline fairness. The [last response](https://openreview.net/forum?id=9HeKCYl1zl&noteId=otBRVH1QPf) adds discussion and defers the alternative model.

[nRhE](https://openreview.net/forum?id=9HeKCYl1zl&noteId=VtQs7lbSk1) gives 10 for task novelty and downstream potential but questions data quality, partial shapes, topology, release, sample count and hierarchical control. The [reply](https://openreview.net/forum?id=9HeKCYl1zl&noteId=R8Xn0JZRgS) describes proportional edge sampling, partial data augmentation, little reported loss at 20K or 40K samples and instability with long seams. Hierarchical prediction remains future work and release is conditional. [fdf2](https://openreview.net/forum?id=9HeKCYl1zl&noteId=qBHyxtpD4j) asks for token diagrams, BPT compression and curvature to recover Fandisk boundaries. The [response](https://openreview.net/forum?id=9HeKCYl1zl&noteId=vbwil5it93) adds examples in [Figures 8–9](https://openreview.net/pdf?id=9HeKCYl1zl#page=15), reports unstable BPT and noisy curvature on non-manifold inputs. Curvature was tried on Edge-CLS, leaving its value for SeamGPT open.

## A baseline can be wrong in two independent ways

[Chair bwbJ](https://openreview.net/forum?id=9HeKCYl1zl&noteId=nTB5fACvLQ) notices FAM looks unusually weak. The [first answer](https://openreview.net/forum?id=9HeKCYl1zl&noteId=qhZ1SV2LC4) separates absolute angle difference from energy based on log singular values. Even a uniform rescaling preserves angles while changing the latter. [Appendix C](https://openreview.net/pdf?id=9HeKCYl1zl#page=14) reports 0.115 versus 0.031 on angle difference. I recalculated Table 2 without Dragon, whose FAM energy is 904.89. The means move from **86.95 versus 13.04** to **18.79 versus 14.08**. The direction survives, the magnitude depends heavily on one mesh.

The [chair presses again](https://openreview.net/forum?id=9HeKCYl1zl&noteId=BjyS3hcR9t) on appearance. The [authors change a visualization option](https://openreview.net/forum?id=9HeKCYl1zl&noteId=2W6i7YNZGb) and report unchanged metrics, with a residual difference on Fandisk. The [revision notice](https://openreview.net/forum?id=9HeKCYl1zl&noteId=SWoYCyfILp) supplies no independent verification. The [final chair wGmq](https://openreview.net/forum?id=9HeKCYl1zl&noteId=4UU0b7dwbV) still doubts fairness and contribution. Its predicted downgrade for nRhE and characterization of fdf2’s skepticism lack matching archived reviewer follow-ups. Record them as chair judgments only.

For unrelated comparisons, reproduce a competitor’s score **and** its standard rendering separately. Then compare paired cases at matched resource limits, retaining difficult examples and publishing sensitivity to their inclusion.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 4sRE](https://openreview.net/forum?id=9HeKCYl1zl&noteId=eB3P6rtxeN) | 60 | mixed | Identifies the fragmentation tradeoff and requests uncertainty, but two named XAtlas wins contradict Table 2. |
| [Reviewer 5xei](https://openreview.net/forum?id=9HeKCYl1zl&noteId=RPKa9jal8n) | 80 | substantive | Separates postprocessing, sampling geometry and supervision, then challenges the answer about variable length and states a vote. No alternative run is supplied. |
| [Reviewer nRhE](https://openreview.net/forum?id=9HeKCYl1zl&noteId=VtQs7lbSk1) | 60 | substantive | Raises hierarchical control and topology limits from a strongly favorable position. The high rating has little comparative analysis behind it. |
| [Reviewer fdf2](https://openreview.net/forum?id=9HeKCYl1zl&noteId=qBHyxtpD4j) | 60 | mixed | Ties missing curved boundaries to a concrete feature experiment, while largely accepting the claims about generalization and part quality. |

<!-- checked pages=1-21 reviews=all discussion=all -->
