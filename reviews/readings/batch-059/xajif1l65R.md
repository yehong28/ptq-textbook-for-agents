# Rethinking Dataset Quantization: Efficient Core Set Selection via Semantically-Aware Data Augmentation
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=xajif1l65R) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=xajif1l65R&noteId=183bQPsiOx)

## Is the reconstruction model also an augmentation policy?

This is image coreset selection. The proposed analogy to calibration is about where extra information enters an experiment. [Figure 2](https://openreview.net/pdf?id=xajif1l65R#page=4) removes the pixel compression and reconstruction stage from Dataset Quantization. ImageNette mean accuracy drops from 72.14 to 69.69 while CIFAR-10 gains slightly. Removing both patch dropping and the masked autoencoder (MAE) leaves the specific role of pretraining open. [Sections 3–4](https://openreview.net/pdf?id=xajif1l65R#page=5) instead mix original images and images with foreground retained and background patches shuffled via Tobias. Early training supplies features for GraphCut bins before sampling. The distinction between networks for masking and selection needs clarification across §§3.4, 4.1 and [Appendix A](https://openreview.net/pdf?id=xajif1l65R#page=12).

[Table 1](https://openreview.net/pdf?id=xajif1l65R#page=7) is a direct check on what improved. The proposed 1.83 GB is below the original 3.35 GB but 6.1 times DQ's 0.30 GB reconstructed representation. Accuracy and some seed variances improve. [Table 3 and Figure 6](https://openreview.net/pdf?id=xajif1l65R#page=9) show just 0.32 points separating GraphCut and random bins on ImageNet-30 and a best mixture using all originals plus half as many variants, explicitly increasing size. [Appendices C–D](https://openreview.net/pdf?id=xajif1l65R#page=13) show additional benefit from Mixup and CutMix and an accuracy versus dispersion tradeoff across backbones.

## What the reviews resolved

- [uDVp](https://openreview.net/forum?id=xajif1l65R&noteId=JGzgMkVOpN) asks how many examples remain, why no ImageNet-1k and why the older selection baselines. [Authors](https://openreview.net/forum?id=xajif1l65R&noteId=8h7RlbLlBY) describe equal final counts via a half-original, half-augmented mix, a single 4090 and omitted comparisons. That distinguishes the intended fixed-size recipe from the best enlarged recipe. It leaves the accounting per reported row unclear.
- [qJFV](https://openreview.net/forum?id=xajif1l65R&noteId=JCzgvCHt6R) notices a difference in permissible outputs. A selector constrained to original examples cannot synthesize variants. The [reply](https://openreview.net/forum?id=xajif1l65R&noteId=j4zAvlPtQJ) says candidate counts also match, contrasts DQ's external prior and suggests tiny shuffled patches carry texture alone. Neither the allowed image transformations nor object contamination are controlled by candidate counts. Recent baselines and training costs remain absent.
- [kJYW](https://openreview.net/forum?id=xajif1l65R&noteId=0ajmxStTBr) makes the storage loss explicit, asks to reverse augmentation and selection, and spots a confound between MAE pretraining domain and image resolution. [Authors](https://openreview.net/forum?id=xajif1l65R&noteId=a1OwxnqTmX) prioritize compute, explain why augmenting first could help selection and cite Food-101 as additional high-resolution evidence. Cross-domain comparisons still move several factors together.
- [QWVA](https://openreview.net/forum?id=xajif1l65R&noteId=TLy67ipIcN) requests timed computation, modern alternatives, full ImageNet and replacement augmentation controls. [Authors](https://openreview.net/forum?id=xajif1l65R&noteId=CsqScXprrY) supply a parameter comparison using ResNet-18 against ViT-large. Appendix D identifies ResNet-50 for augmentation and splitting. Resolve the actual graph before pricing it. Adding Mixup downstream does little to distinguish replacement policies upstream.

The [chair](https://openreview.net/forum?id=xajif1l65R&noteId=GuUnP0mAiv) credits clarification while retaining objections to evaluation and comparisons. Carry forward a calibration experiment with the same original examples, candidate count, retained bytes and optimization steps. Cross augmentation before versus after selection with learned versus random transforms, charging preprocessing separately. A gain only after selection would weaken any credit assigned to better sample choice.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [uDVp](https://openreview.net/forum?id=xajif1l65R&noteId=JGzgMkVOpN) | 60 | mixed | Connects augmentation to downstream training volume. The report supplies no independent accounting. |
| [qJFV](https://openreview.net/forum?id=xajif1l65R&noteId=JCzgvCHt6R) | 60 | substantive | Separates the allowed output set from its size and flags object contamination. The dates of all comparators are overstated. |
| [kJYW](https://openreview.net/forum?id=xajif1l65R&noteId=0ajmxStTBr) | 70 | substantive | Checks Table 1 against the objective, reverses operation order and identifies a specific pretraining overlap. The alternative ordering remains untested. |
| [QWVA](https://openreview.net/forum?id=xajif1l65R&noteId=TLy67ipIcN) | 60 | substantive | Requests direct resource metrics and substitute policies. Initial praise for compute savings exceeds the evidence. |

<!-- checked pages=1-14 reviews=all discussion=all -->
