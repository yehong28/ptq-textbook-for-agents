# $R^2$: Range Regularization for Model Compression and Quantization
Coverage | Paper: archived extracted text pp. 1–10 of 10 through references. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 4 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=SvEMbCMgb5) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=SvEMbCMgb5&noteId=3SPcEspBOZ)

## Training a checkpoint for later compression

[Equations 1–3](https://openreview.net/pdf?id=SvEMbCMgb5#page=3) penalize the largest absolute weight per layer, excess over a learnable margin plus its width, or the difference between soft extremes with a temperature incentive. The last permits asymmetry. The authors want one set of full-precision weights that will withstand later quantizers, including clustering. [Section 4.1](https://openreview.net/pdf?id=SvEMbCMgb5#page=5) trains base models with a penalty of 0.01 and quantizes first and last layers too. This matters. Leaving those layers untouched moves reported MobileNet-V1 two-bit size from 2.2 to 5.6 MB and EWGS top-1 from 55.96 to 59.10. The regularized all-layer version reaches 59.05 in [Table 3](https://openreview.net/pdf?id=SvEMbCMgb5#page=7).

The intervention changes training access. PACT runs from scratch with the penalty, other QAT methods start from regularized checkpoints, the ResNet-18 control uses torchvision and [MobileBERT](https://openreview.net/pdf?id=SvEMbCMgb5#page=9) receives regularization during task fine-tuning. Applicability to many conversion algorithms is plausible. Uniform improvement and a general effect against overfitting would require much stronger evidence. Even the direction of some effects depends on the rest of the pipeline.

## Which objections produced evidence

[yMkf](https://openreview.net/forum?id=SvEMbCMgb5&noteId=nCgWtcXHkj) favored acceptance and asked for a rule to choose the variant and strength. The [five-strength sweep](https://openreview.net/forum?id=SvEMbCMgb5&noteId=y0MNB8FVkG) is more informative than the winning numbers. On MobileNet-V2 margin regularization gives 71.83–71.91 with AdaRound over a hundredfold strength range, versus 67.75–72.02 with the maximum penalty. With SQuant the margin variant spans 65.04–68.57. Stability depends on the converter.

[htAB](https://openreview.net/forum?id=SvEMbCMgb5&noteId=fobts2d21l) identifies reversals in Table 4, requests recent outlier controls and clipping, and challenges the PTQ label. The [answer](https://openreview.net/forum?id=SvEMbCMgb5&noteId=VjYDstjiVo) distinguishes pretraining from subsequent PTQ and varies EWGS initialization thresholds from one to three standard deviations. MobileNet-V2 stays at 53.87–54.01 versus 57.36 with the margin. This leaves training-time clipping open. ResNet-18 two-bit EWGS actually falls from 65.42 to 64.27 with the margin, while two-bit LSQ rises from 58.33 to 62.25.

[aeAj](https://openreview.net/forum?id=SvEMbCMgb5&noteId=wyXearSkuV) asks for larger models, generalization gaps against weight decay and activation analysis. The [new ResNet-101 AdaRound result](https://openreview.net/forum?id=SvEMbCMgb5&noteId=LKw2VNvT1U) raises 67.30 to 75.45 with the maximum penalty. Improved joint weight and activation accuracy can mask worse activation sensitivity. Validation accuracy alone cannot identify the train–validation gap. [aeAj retained 3](https://openreview.net/forum?id=SvEMbCMgb5&noteId=ZqQxAVAyMP).

[vWZn](https://openreview.net/forum?id=SvEMbCMgb5&noteId=UwjYT5igv8) questions why cluster compression would benefit, high residual accuracy losses and dated comparators. The [answer](https://openreview.net/forum?id=SvEMbCMgb5&noteId=lACOciBgTU) points to movable cluster means and supplies PD-Quant and SQuant gains. It also acknowledges the practical trade. [Table 6](https://openreview.net/pdf?id=SvEMbCMgb5#page=8) gives MobileNet-V1 vector DKM gains of 5.83 and 1.50 points at equal nominal bits per weight, correcting the nearby prose. The [chair](https://openreview.net/forum?id=SvEMbCMgb5&noteId=1Noi5sjmcU) credits novelty and finds support insufficient.

## Textbook correction

Treat a checkpoint as an experimental factor. Train matched seeds with and without each penalty, report the full-precision change, then cross weight-only, activation-only and joint conversion on each checkpoint. Estimate the extra activation penalty conditional on quantized weights. A benefit concentrated in hard all-layer settings still matters when the alternatives require keeping a third of the weights at high precision.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [yMkf](https://openreview.net/forum?id=SvEMbCMgb5&noteId=nCgWtcXHkj) | 60 | substantive | The choice between three penalties motivates a useful stability sweep. No specific switching predictor is proposed. |
| [htAB](https://openreview.net/forum?id=SvEMbCMgb5&noteId=fobts2d21l) | 70 | substantive | Table 4 and the clipping control challenge broad efficacy. Assuming EWGS redundancy everywhere would conflict with Table 3. |
| [aeAj](https://openreview.net/forum?id=SvEMbCMgb5&noteId=wyXearSkuV) | 60 | substantive | Separates validation gains, generalization gaps and activation effects. The follow-up leaves the residual objections unspecified. |
| [vWZn](https://openreview.net/forum?id=SvEMbCMgb5&noteId=UwjYT5igv8) | 60 | substantive | Distinguishes moving clustering centroids from setting uniform bins and asks about absolute deployability. Does not specify a resource target. |

<!-- checked pages=1-10 reviews=all discussion=all -->
