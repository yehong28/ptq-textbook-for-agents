# Time Series Modeling at Scale: A Universal Representation Across Tasks and Domains
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=SZErAetdMu) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=SZErAetdMu&noteId=N5ZNMA9W9H)

## Exactly what transfers

[Section 3](https://openreview.net/pdf?id=SZErAetdMu#page=4) learns a convolutional VQ-VAE on individual standardized sensor channels. TimeVQ compresses four steps to one index into 256 vectors of dimension 64. The vocabulary is frozen while task-specific Transformers learn to forecast, classify or predict missing sensor envelopes. Scale returns through a separate supervised estimate of future mean and standard deviation for forecasting, or as an embedding of observed statistics in the other tasks. This side channel matters to claims about what is encoded by the tokens alone.

[Sections 4.2–3](https://openreview.net/pdf?id=SZErAetdMu#page=6) vary compression on reconstruction and use one tokenizer per dataset across forecast horizons. [Table 3](https://openreview.net/pdf?id=SZErAetdMu#page=7) reports nine of nine MAE wins on Neuro. The traffic MAE also favors TOTEM at three horizons, though traffic MSE favors TiDE throughout. [Appendix A](https://openreview.net/pdf?id=SZErAetdMu#page=13) shows the scale issue directly. NeuroC has 1,802 original examples and 709,988 forecasting windows. Their ratio is exactly 394, the number of stride-one windows fitting 512 past and 96 future steps inside 1,001 observations. A fourteenfold comparison of window counts says little about independent sample size.

[Table 6 and limitations](https://openreview.net/pdf?id=SZErAetdMu#page=9) do support within-domain generalization with both modules trained away from the held-out entity. Neuro A and B to C gives 0.569 classification accuracy against 0.530 majority and 0.475 EEGNet. Northern to southern California translation beats an MLP even though reconstruction MAE in [Table 2](https://openreview.net/pdf?id=SZErAetdMu#page=6) moves from 0.0015 on the random split to 0.0111 geographically. Absolute and relative deterioration tell quite different stories.

## Reading the reviews critically

[EFAQ](https://openreview.net/forum?id=SZErAetdMu&noteId=ySipt6UB0Y) asks for an encoder and attention diagram, separate scale paths, Crossformer and Non-stationary Transformer context, TimesNet comparison, costs with many sensors, missing-data evaluation and a linear patch replacement. The patch test targets the actual unresolved contribution. Expense depends on the task because independent channel processing and flattened sensor-time attention scale differently. The review overgeneralizes poor benchmark scores and calls the transfer cross-domain even though the authors explicitly define it within domain.

[tudQ](https://openreview.net/forum?id=SZErAetdMu&noteId=liLS6plDIw) asks which shared parameters justify universality, how sample counts arise, and how the method differs from BEiT, VQ-AR and TimesNet. The request to specify the translation target is material. [Section 4.5](https://openreview.net/pdf?id=SZErAetdMu#page=8) uses an envelope described as the Hilbert transform, leaving unclear whether the target is the magnitude of the analytic signal. The reviewer questions earthquake forecasting although the dataset here serves translation.

[9M6r](https://openreview.net/forum?id=SZErAetdMu&noteId=K1xAcvtnpp) challenges the motivation for discretization, reliance on existing VQ, dataset selection, small transfer distances, absent run variation and unclear convolution, normalization and supervision choices. A separate tokenizer per dataset limits the claim even if the approach is reusable. Cross-patient shift is real given different electrode placements, and its severity needs measurement. The [chair](https://openreview.net/forum?id=SZErAetdMu&noteId=96DzfwzYTJ) cites unanimous rejection and no response.

## Textbook correction

Track the unit of replication alongside the unit of transfer. Split original recordings first. Compare continuous patches, the same autoencoder before quantization and frozen codes under identical scale access. Vary independent recording count at fixed window budget, then swap domains with tokenizer weights frozen. This separates additional training pairs, representation reuse and the discrete bottleneck.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [EFAQ](https://openreview.net/forum?id=SZErAetdMu&noteId=ySipt6UB0Y) | 70 | substantive | Maps different scale pathways to previous designs and specifies a patch control. Some benchmark and transfer characterizations are too sweeping. |
| [tudQ](https://openreview.net/forum?id=SZErAetdMu&noteId=liLS6plDIw) | 60 | substantive | Connects the headline scale factor to Table 7 and queries the envelope target. Earthquake forecasting is outside the conducted tests. |
| [9M6r](https://openreview.net/forum?id=SZErAetdMu&noteId=K1xAcvtnpp) | 60 | mixed | Contrasts per-dataset fitting with universality and asks about runs and supervision. Assumes small patient gaps without quantifying their effect. |

<!-- checked pages=1-14 reviews=all discussion=all -->
