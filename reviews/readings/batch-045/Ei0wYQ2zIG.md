# Breaking Information Impedance in Deep Spiking Neural Networks via Multi-Stage Foundation-Model Distillation

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 17 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Ei0wYQ2zIG#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=Ei0wYQ2zIG) · [Chair](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=fDk5pfhkP3) · [Reject](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=nkjPhi7fzf)

## When should supervision arrive?

The revised PDF uses *Mitigating* in the title. The authors hypothesize that spike quantization progressively impedes information transmission, especially in deep fully spiking residual networks. During training they attach small classifiers at intermediate depths, supervise each with labels and DINOv2 posteriors, and reconstruct the image near the input (Eqs. 8–11, pp. 6–7). Table 1 (p. 8) distinguishes hybrid MS-ResNet-101 at 77.14% from fully spiking Spike-ResNet-101 at 72.86%. The latter beats the matching four-step DST entry by 4.48 percentage points.

[U5GF](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=KjgmUqga0Z) turns the hypothesis into three design suggestions alongside [originality](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=pvCpoltuEZ), [cost and missing SEW comparisons](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=zuym0xBZxa). The [authors’ tests](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=DKUwoiFyqP) separate the suggestions.

* **Move three heads deeper.** Switching positions from 22, 49, 76 to 55, 67, 82 drops ImageNet100 accuracy from 69.54 to 52.02. Positions 19, 40, 61 give 70.06. Delaying the first local signal may matter more than concentrating help where accuracy is worst.
* **Increase the weight of later heads.** A mild slope helps slightly. The reply gives 70.14 and Table 10 (p. 19) gives 70.04. A steeper slope hurts. Both classification and distillation weights change together.
* **Vary temperature.** The tested schedules remain within 0.12 points of baseline. The sharper-head labels appear reversed under Eq. 9, where a higher temperature softens logits.

## Can the theory distinguish this result from shorter gradient paths?

[L8b7](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=sonuMTMHT3) questions [the entropy argument](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=L1auVYxszD), [novelty](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=VlWPI7crLb), [cost](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=PU87NNUIhO) and reconstruction reliability. The [authors narrow reconstruction to a relative proxy](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=CrkdRTSIZo). There is a separate problem with Eq. 15 (p. 22). For one neuron over two steps, assign probabilities 1/3 each to counts zero, one and two, splitting count one equally between timings. Both steps have firing probability one half. Count entropy is log₂ 3, exceeding the claimed binomial bound of 1.5 bits. Temporal independence would restrict this example. The alphabet-size bound survives. The count chain on p. 24 still requires count sufficiency. [An SNN teacher](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=NBrirs8PHH) and [adaptive weighting](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=1npKxmDczF) remain untested.

[WDs9](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=FxQ3LUhdlJ) elicits [costs](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=jnQdBb4hmE), [logit alignment and stage spacing](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=TZOxxM5wv4), [event data, stage counts and robustness](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=bF0J2CRVZY). [DrHd](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=ICfshDGYHS) requests [proper credit for predecessors](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=RH6oL5QEB0), [training overhead](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=nFwmmzWRrz) and a [smaller teacher](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=5ktOZ7deyS). ResNet-34 yields 65.33 versus DINOv2-base’s 65.95 on the short MS-ResNet-34 run. The [chair](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=fDk5pfhkP3) questions novelty and dependence on large teachers. [No reviewer follow-ups](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=0CUvqNIng0) substantiate predicted score persistence. The critical control is identical auxiliary classifiers with labels alone versus teacher targets at each depth. Table 3 (p. 9) changes the supervision structure alongside those targets.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [U5GF](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=KjgmUqga0Z) | 70 | substantive | Derives three specific interventions from the depth hypothesis. They yield different predictions, and moving heads also changes spacing. |
| [WDs9](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=FxQ3LUhdlJ) | 60 | mixed | Requests fixed-backbone stage and teacher sweeps plus event data. Assumes intermediate feature matching despite the local logits. |
| [L8b7](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=sonuMTMHT3) | 60 | substantive | Challenges probe variance and asks how an online estimate could guide weighting. Misses the flaw in the entropy bound and the removal of auxiliary modules. |
| [DrHd](https://openreview.net/forum?id=Ei0wYQ2zIG&noteId=ICfshDGYHS) | 70 | substantive | Separates foundation pretraining from intermediate supervision through a same-architecture teacher and distinct training baselines. Treats the formal analysis as established. |

<!-- checked pages=1-24 reviews=all discussion=all -->
