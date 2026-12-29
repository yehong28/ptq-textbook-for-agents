# MoGeFlow — Flowing Through Motion Codebook Geometry for Text-to-Motion Generation

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=nM0dMst1Yg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=nM0dMst1Yg) · [Chair](https://openreview.net/forum?id=nM0dMst1Yg&noteId=ZoufB0LDnB) · [Reject](https://openreview.net/forum?id=nM0dMst1Yg&noteId=ZEJIKdo8vE)

## Two independent choices about rounding

MoGeFlow asks whether a discrete target can teach a continuous generator and whether rounding remains valuable afterward. A frozen motion tokenizer maps four frames into six body-part codes, each drawn from 128 vectors. A text-conditioned flow learns to transport noise toward concatenated, standardized embeddings. The decoder can also accept points between codes (pp. 3–6).

On HumanML3D, training the same large generator on quantized targets instead of pre-quantization encoder outputs improves top-three retrieval from 0.853 to 0.874 and lowers FID from 0.082 to 0.048 (Table 3b, p. 8). Holding generated endpoints fixed, skipping rounding lowers FID from 0.058 to 0.048 while retrieval barely moves, 0.873 to 0.874 (Table 4, p. 9). The training target and final rounding appear to affect different outcomes. These comparisons do not cover every combination of target and decoder.

## How local is the geometry?

[evSo](https://openreview.net/forum?id=nM0dMst1Yg&noteId=R4oLvXTKrW) distinguishes a global rank correlation from a guarantee about the closest pair. The mean correlation with decoder-derived prototype distances is 0.834 (Table 3a). A near-code substitution changes local motion by 0.062 on average versus 0.015 for a random direction of equal length (Table 2b). Generated offsets place 22% of energy in the span of eight nearest directions versus 6.3% at random (p. 14). Neither average excludes occasional severe local jumps. The loss uses embedding distances without an explicit decoder metric. The requested generic tokenizer control already partly exists (pp. 9 and 15), though residual depth, dimensions and ordering change too. A sharper test would report the worst local discrepancies and how often trajectories enter those regions.

[GmXN](https://openreview.net/forum?id=nM0dMst1Yg&noteId=DKt63Udqzx) cites earlier decoder bypasses in image models while distinguishing post-quantization targets. The reviewer asks for codebook-size variation, comparable PartVAE reconstruction and a replication at MotionMillion scale. There retrieval at rank one rises from 0.79 to 0.93 over MotionMillion-7B while FID worsens from 10.3 to 12.1 (Table 2a). Both GmXN and evSo question whether published baselines also receive true durations. The authors explicitly use them (p. 7). Retrieval candidate counts and real-motion retrieval on MotionMillion would help interpret that lead.

[uvSt](https://openreview.net/forum?id=nM0dMst1Yg&noteId=di6TcAXoTs) asks for part-aware competitors, alternate evaluators, human preferences and compute comparisons including Light-T2M. HumanML3D top-one retrieval beats real motion, 0.589 versus 0.511, alongside low within-caption multimodality (Table 1). A model could produce the same particularly recognizable example repeatedly. That possibility warrants testing, while overfitting remains unproven. Parameter counts alone cannot price 96 Euler steps against 18 masked updates (p. 15).

The [chair rejects](https://openreview.net/forum?id=nM0dMst1Yg&noteId=ZoufB0LDnB) over novelty, incomplete comparisons including Molingo and fidelity. The chair describes rebuttal experiments, but both archived note sources contain only three reviews, the chair report and decision. The added experiments and any reviewer updates cannot be evaluated here. Page 10 discloses author use of language models for editing, table formatting and boilerplate scripts.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [uvSt](https://openreview.net/forum?id=nM0dMst1Yg&noteId=di6TcAXoTs) | 60 | mixed | Uses the real-motion row and multimodality to question retrieval and names part-aware controls. The priority assigned to FID and the proposed user count are unsubstantiated. |
| [GmXN](https://openreview.net/forum?id=nM0dMst1Yg&noteId=DKt63Udqzx) | 70 | substantive | Distinguishes an earlier implementation option from the training target and isolates duration, candidate count and reconstruction confounds. Baseline duration differences remain hypothetical. |
| [evSo](https://openreview.net/forum?id=nM0dMst1Yg&noteId=R4oLvXTKrW) | 60 | substantive | Separates global correlation from local failures and asks how the metric enters training. The generic residual comparison partly answers one request. |

<!-- checked pages=1-15 reviews=all discussion=all -->
