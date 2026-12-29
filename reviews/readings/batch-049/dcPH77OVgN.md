# Scaling Law for Quantization-Aware Training

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 11 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=dcPH77OVgN#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=dcPH77OVgN) · [Chair](https://openreview.net/forum?id=dcPH77OVgN&noteId=iqioUPVEUg) · [Reject](https://openreview.net/forum?id=dcPH77OVgN&noteId=KiEV1cPNAK)

## More training can widen the gap while helping both models

The target is the difference in smoothed training loss between a model trained from scratch with low-bit quantization and its BF16 counterpart. Use low-bit **minus** BF16 as in Equation 4 and Tables 3 and 6. Section 4.2 reverses the sign in prose. Table 3 makes the distinction tangible. For the 74M model with three-bit weights and groups of 128, moving from 10B to 50B tokens improves loss from 3.370 to 3.275, while the penalty grows from .076 to .106.

Eighty W4A4 runs within a larger study fit a penalty proportional to a power of token count and a power of log₂ group size, divided by a power of model size (Equation 5). Removing the token term raises relative prediction error from 4.7% to 8.6% (Table 5). Group size also changes the activation quantizer at 256 (§F.2). Treat this as a fit to the combined recipe.

## What the reviews actually established

[G79L](https://openreview.net/forum?id=dcPH77OVgN&noteId=WkkFor7TdT) asks for the low-budget end, mechanisms, larger models and a genuinely four-bit intervention. [The new 1B-token points](https://openreview.net/forum?id=dcPH77OVgN&noteId=fifPabOKGO) extend the observed pattern. At group size 32 the penalty rises from .027 at 1B to .039 at 100B. [The authors](https://openreview.net/forum?id=dcPH77OVgN&noteId=pMBAflIOcY) distinguish familiar outliers from those that persist after training. In Table 6 a Hadamard rotation of FC2 inputs cuts the group-256 gap from .071 to .049. Eight-bit inputs reach .042. That makes eight bits a useful reference, without proving an upper bound on possible improvement.

[Xd87](https://openreview.net/forum?id=dcPH77OVgN&noteId=t9h9mJg9VT) asks whether the proxy predicts accuracy and whether training from scratch beats switching later. [The response](https://openreview.net/forum?id=dcPH77OVgN&noteId=NXmIWL6VrV) reports a monotone association across groups for one 973M checkpoint scale. At 145M and 20B tokens, training entirely with W4A4 beats switching after 80% BF16 by .021 loss. Check the group label before combining tables. The reply gives 3.190 for group 64, where manuscript Table 6 gives 3.180. [Their deeper point](https://openreview.net/forum?id=dcPH77OVgN&noteId=QcwZkNJN14) concerns the remaining weight penalty. The .906 multiplier in Figure 6 relates separately trained models and cannot uniquely assign causality within one model.

[ff79](https://openreview.net/forum?id=dcPH77OVgN&noteId=UKE3Fr3Fpd) asks whether fitted exponents travel. [The authors explicitly decline universality](https://openreview.net/forum?id=dcPH77OVgN&noteId=96if6dE64b). [Small mixture-of-experts tests](https://openreview.net/forum?id=dcPH77OVgN&noteId=sAUi6xSwEf) agree directionally. [csyk](https://openreview.net/forum?id=dcPH77OVgN&noteId=viIRe1QDQC) asks about refitting expense, unusually high tokens per parameter and domain mixture. [The authors defend the ratios](https://openreview.net/forum?id=dcPH77OVgN&noteId=DJh29pLD9t) and [point to shuffled data](https://openreview.net/forum?id=dcPH77OVgN&noteId=utJCMtb9JC). Shuffling leaves training time and unique information confounded.

## A sharper next prediction

Despite [additional evidence](https://openreview.net/forum?id=dcPH77OVgN&noteId=OqwiVWkx7M), the [chair rejects](https://openreview.net/forum?id=dcPH77OVgN&noteId=iqioUPVEUg) on scale and mechanism. The 6.5B and 12.7B models on p. 14 inform the baseline fit only. To test the capacity explanation, hold updates and schedule fixed while varying repeated versus fresh tokens and measure held-out gaps. A widening driven equally by repetition would weaken the claim that storing additional knowledge is responsible.

Appendix C discloses manuscript polishing and initial figure code by language models. This disclosure concerns the authors.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [G79L](https://openreview.net/forum?id=dcPH77OVgN&noteId=WkkFor7TdT) | 70 | substantive | Proposes a lower-budget check and alternative weight-distribution explanations. Some phrasing conflates the absolute loss with the gap. |
| [Xd87](https://openreview.net/forum?id=dcPH77OVgN&noteId=t9h9mJg9VT) | 70 | substantive | Extracts two concrete controls on metric relevance and when quantization begins. Neither reply spans multiple scales. |
| [ff79](https://openreview.net/forum?id=dcPH77OVgN&noteId=UKE3Fr3Fpd) | 60 | mixed | Asks whether fitted exponents travel independently of qualitative trends. No explicit design separates competing explanations. |
| [csyk](https://openreview.net/forum?id=dcPH77OVgN&noteId=viIRe1QDQC) | 60 | substantive | Highlights the unusual data ratio, fitting cost and possible distribution effects. Shuffling alone cannot test the proposed mechanism. |

<!-- checked pages=1-20 reviews=all discussion=all -->
