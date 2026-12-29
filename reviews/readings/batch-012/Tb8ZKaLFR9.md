# Corruption Robustness in Post-Training Quantization of Vision Transformers — A Calibration Perspective

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Tb8ZKaLFR9#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Tb8ZKaLFR9) · [Chair](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=TrmqB6biAG) · [Reject](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=qY6sdO9hzF)

## Which part of the calibration recipe earned the gain?

The authors want to recover corrupt-input accuracy after quantizing a vision transformer, subject to a clean-accuracy constraint (p. 3, Eq. 3). Corruption and several helpful calibration augmentations both reduce middle-block activation energy. A decomposition of attention output separates attention concentration and alignment of the value vectors (pp. 5–6). Simply rescaling activations gives inconsistent benefits (Appendix E, pp. 17–18). Instead, Entropy-K ranks transformations by how evenly their squared image differences spread across patches and assigns disjoint thirds of the 1,024 calibration images to PRIME, MixUp and AugMix (pp. 6–7).

Table 2(a) on p. 9 shows ViT-S W3A3 moving from 31.17 to 33.82 on ImageNet-C. PRIME alone reaches 33.41, with clean accuracy falling to 63.34 versus 64.65 for the mixture. The clean and corrupted average in Table 1 (p. 8) can reward a clean gain even when the corruption advantage is uncertain.

## How three reviews separate the claims

[dxxm](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=86h0kvnMER) asks whether the score ranks unfamiliar candidates, whether K used test data and whether noise drives everything. The [authors](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=3syedwv0vf) report selecting K on four separate validation corruptions. On [nine fresh candidates](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=s5Pho5B4k9) they report rank correlation 0.62 with corruption gain and select FACT, ColorJitter and TokenMix. [Top beats bottom](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=Ss1cf3QnIO) by 1.24 mixed-average points at W3A3. [Excluding noise](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=NvbsJtWrWL), W2A3 accuracy rises from 24.84 to 27.30, with MixUp alone at 27.27.

[FW1p](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=EGPVFh9qfG) questions novelty beyond MetaAug, hand-picked mixtures, stability and high-scoring noise. The [ranking](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=5do2JscPHD) avoids [per-model learning](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=KOAz0fNrFX). [Robust-3](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=c9gHrIttJP) differs by just one ingredient. [Five paired ViT-S seeds](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=rWaWMTx0XB) give +0.37 corruption points over PRIME at both precisions, with both confidence intervals crossing zero. Clean gains are clearer. In Table 5 (p. 14), strengthening Gaussian noise flips corruption gain from +1.00 to −1.28 at near-constant maximal entropy. The [new correlation filter](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=KyOssqD7aY) flags all three noise levels. Its threshold still needs independent validation.

[UvDt](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=FQ3j9G5Kap) asks for model-aware and simpler pixel-level alternatives. [Energy-3](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=XMeDDY5oVo) edges ahead at W2A3. [Patch coverage](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=9c89E4dcmm) makes identical choices on the original pool but trails by 0.91 mixed-average points on the new W2A3 pool. [Feature correlations](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=ONfj6nlI6m) and [ranking stability](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=0VPc5SAq0q) leave the [reviewer](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=dh02GvEgfC) unconvinced about mechanism and marginal utility. A subsequent [author reply](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=y1FPJWhOF0) holds coverage fixed and concentrates perturbations. Activation energy falls less in all six comparisons. It also supplies the missing paired ViT-S corruption gains over Robust-3 of +0.55 and +0.75, both intervals above zero. There is no further reviewer verdict.

## A stronger prediction

The [chair](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=TrmqB6biAG) values the analysis and doubts the incremental payoff. The fixed-coverage experiment measures an intermediate quantity. Carry those same interventions through quantization and predict the order of corrupted accuracy under a prespecified clean floor. Include new candidate pools where coverage and entropy disagree. That tests both the mechanism and whether paying attention to it changes a deployment decision.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FW1p](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=EGPVFh9qfG) | 60 | substantive | Questions hand-chosen mixtures and the high ranking of noise. Distinguishes prior augmentation work without an independent search. |
| [UvDt](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=FQ3j9G5Kap) | 70 | substantive | Suggests cheap pixel-level alternatives and revisits whether the proposed score adds enough over their decisions. |
| [dxxm](https://openreview.net/forum?id=Tb8ZKaLFR9&noteId=86h0kvnMER) | 70 | substantive | Separates novelty of candidate choices from test-informed tuning and asks whether noise alone accounts for the effect. |

<!-- checked pages=1-24 reviews=all discussion=all -->
