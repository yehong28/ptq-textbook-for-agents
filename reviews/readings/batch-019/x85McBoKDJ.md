# Fixing the Errors That Flip Answers: Output-Weighted Low-Rank Correction for Quantized Vision-Language Models
Coverage | Paper: archived extracted text pp. 1–25 of 25 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 17 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=x85McBoKDJ) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=x85McBoKDJ&noteId=qpexDz1SKo)

## Which errors deserve the adapter?

Keep the quantized VLM frozen and spend a fixed low-rank budget preserving its FP16 teacher's answers. [Sections 3–5](https://openreview.net/pdf?id=x85McBoKDJ#page=4) use 200 calibration questions without answer labels. An input second moment and the output gradient moment of a yes/no margin weight opposite sides of the residual. [Appendix B](https://openreview.net/pdf?id=x85McBoKDJ#page=13) solves a separable surrogate by truncated SVD. Cross-token and cross-layer interactions lie outside the guarantee.

[Table 2](https://openreview.net/pdf?id=x85McBoKDJ#page=6) reports net recovery, fixes less newly introduced flips divided by initial disagreements. Rank 64 on W3 LLaVA-7B raises POPE-adversarial recovery from 34.3% with activation weighting to 57.5%, MME from 16.6% to 33.1%. [Table 6](https://openreview.net/pdf?id=x85McBoKDJ#page=9) makes the cleaner intervention. Conjugating the gradient moment by random signs preserves its spectrum and diagonal while changing directional alignment. Across POPE splits recovery falls from 59.7% to 25.3% at unchanged captured activation energy. One sign draw and unresolved Qwen MME effects limit generalization.

## What the reviews changed

[z7Jm](https://openreview.net/forum?id=x85McBoKDJ&noteId=UBvbhg3C1G) asked about competing methods, rank selection, margin bins and a joint deployment measurement. The [prior-work reply](https://openreview.net/forum?id=x85McBoKDJ&noteId=XFML9HltBj) acknowledges OBD-LLM already fits a two-sided residual. The [rank sweep](https://openreview.net/forum?id=x85McBoKDJ&noteId=OOhkI2srys) admits test-set inspection before choosing 64. Held-out confirmation cannot erase that dependence. All-layer gains over activation weighting resolve from rank 8 on POPE and 64 on MME. [Binned results](https://openreview.net/forum?id=x85McBoKDJ&noteId=SN358NKeah) put disagreement at 7.14%, 3.26% and 1.50% for activation, prompt loss and margin on POPE margins 0.5–1. Whole-prompt wins that bin on MME. The model localizes risk better than it ranks repairs. [Joint kernel measurements](https://openreview.net/forum?id=x85McBoKDJ&noteId=8GLQ7endk4) and a [recap](https://openreview.net/forum?id=x85McBoKDJ&noteId=4KlcMHd314) prompted an [explicit raise to 3](https://openreview.net/forum?id=x85McBoKDJ&noteId=FA0ktpitVl), [acknowledged by authors](https://openreview.net/forum?id=x85McBoKDJ&noteId=Gi5txmxZl0).

[choC](https://openreview.net/forum?id=x85McBoKDJ&noteId=VEhK2sh3Pa) challenged distinctiveness from LASER and transfer to open answers. [Authors](https://openreview.net/forum?id=x85McBoKDJ&noteId=mJZ6QJ43OG) concede no resolved advantage over whole-prompt gradients. [Unchanged adapters](https://openreview.net/forum?id=x85McBoKDJ&noteId=4goWy8oOIs) improve TextVQA accuracy by 0.64 points over activation weighting but leave GQA unresolved. Long generation remains open after the [summary](https://openreview.net/forum?id=x85McBoKDJ&noteId=vwacynJjWA) and [reminder](https://openreview.net/forum?id=x85McBoKDJ&noteId=JYP6lDrX5k).

[Y3RJ](https://openreview.net/forum?id=x85McBoKDJ&noteId=YdCOzaK0DJ) identified two official MME declines and the near-memory W4 alternative. [The decomposition](https://openreview.net/forum?id=x85McBoKDJ&noteId=acpnNBtUiW) explains how 13B can break 37 fewer correct answers yet lose 47 beneficial departures from teacher errors. [Broader results](https://openreview.net/forum?id=x85McBoKDJ&noteId=nMoKwGnp4O) and [novelty clarification](https://openreview.net/forum?id=x85McBoKDJ&noteId=JSVme37Aua) narrow the claim. [A6000 measurements](https://openreview.net/forum?id=x85McBoKDJ&noteId=TvEyciZptd) favor W4 when feasible at 102.8 versus 164.2 ms/token and 5.27% versus 7.83% MME disagreement against W3 plus rank 64. This uses one repacked checkpoint with slightly mismatched fitted factors. No reviewer reply follows the [recap](https://openreview.net/forum?id=x85McBoKDJ&noteId=7sJgYBnunw) or [reminder](https://openreview.net/forum?id=x85McBoKDJ&noteId=dZnk0OnP4n).

## Textbook conclusion

The [chair](https://openreview.net/forum?id=x85McBoKDJ&noteId=2FdGxYFK4m) credits the efficiency answer and empirical finding in this [acceptance](https://openreview.net/forum?id=x85McBoKDJ&noteId=qpexDz1SKo). Always count teacher regressions and beneficial deviations separately, then price the redundant branch against the next available precision. The [revision summary](https://openreview.net/forum?id=x85McBoKDJ&noteId=rVrkCiaS7o) corrects one overlapping MME calibration image and renumbers tables. Added results above come from discussion, with the revised PDF outside this reading. [Page 10](https://openreview.net/pdf?id=x85McBoKDJ#page=10) discloses author LLM assistance including coding, analysis suggestions and editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [z7Jm](https://openreview.net/forum?id=x85McBoKDJ&noteId=UBvbhg3C1G) | 80 | substantive | Reconstructs disagreement counts, requests margin strata and revises judgment after joint kernel tests. Only the efficiency concern is explicitly closed. |
| [choC](https://openreview.net/forum?id=x85McBoKDJ&noteId=VEhK2sh3Pa) | 60 | substantive | Connects the prompt-loss control to prior art and calls for open-ended transfer. No reassessment follows. |
| [Y3RJ](https://openreview.net/forum?id=x85McBoKDJ&noteId=YdCOzaK0DJ) | 70 | substantive | Pairs two official-score reversals with a near-memory higher precision comparator. The original comparison spans different execution settings. |

<!-- checked pages=1-25 reviews=all discussion=all -->
