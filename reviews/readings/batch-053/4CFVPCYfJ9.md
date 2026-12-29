# Does Vector Quantization Fail in Spatio-Temporal Forecasting? Exploring a Differentiable Sparse Soft-Vector Quantization Approach

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 17 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=4CFVPCYfJ9#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=4CFVPCYfJ9) · [Chair](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=jVu4cJYGFB) · [Reject](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=LX6SQ1u5Wh)

## Does the dictionary change what can be represented?

The forecaster needs to discard measurement noise without erasing small predictive differences. Hard nearest-neighbor assignments can erase both. SVQ inserts a two-layer ReLU network after the spatial encoder, before the temporal translator. It produces continuous coefficients for a potentially frozen dictionary of up to 10,000 vectors. The optimization target is absolute forecast error (pp. 3–6). This concerns latent prediction. The manuscript specifies no discrete bit budget.

WeatherBench-S temperature provides a revealing interaction. With squared-error training, adding SVQ reduces test MSE from 1.105 to 1.099. With absolute-error training it drops from 1.126 to 1.018 (Table 5). Over five runs, the default baseline, frozen dictionary and learned dictionary yield 1.105 ± 0.043, 1.023 ± 0.007 and 1.018 ± 0.009 (Table 15). The gain from learning the dictionary is small relative to the spread. With 10% of training data perturbed, Table 12 reports 25.4% versus 3.2% degradation, but the arms also differ in their sensitivity to large residuals through the training loss. Repeat that corruption study across **all four cells** of Table 5.

## The unresolved alternative explanation

[PA7x](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=23zl4YoH5v) asks why adding capacity qualifies as a useful compression mechanism. The [frozen results](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=IAAhUSx0Wq), [cost comparison](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=lg5yCXv72r), [new baselines and KTH gains](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=qdu1mKoefJ) and [sample-size sweep](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=B5voqQ8dKj) establish more than a marginal change on some tasks. After a [prompt](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=k0C68a84lV), [PA7x holds](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=RFckmpMclF), emphasizing the risk of erasing high-frequency detail. The [authors distinguish weather and traffic](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=zBaWuYrMRn) and [show why scaling hard VQ alone is insufficient](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=Q4yIUIfOLD). An ordinary continuous predictor remains an open control.

Indeed, under §3.2 the last projection and dictionary are consecutive linear maps. Multiplying them together, including the transformed bias, yields the very same inference function, even when the dictionary is frozen. Train the collapsed model directly and compare it with the factorized one at matched loss. A difference could reveal an optimization benefit. Kurtosis (Table 6) alone cannot establish sparse selection, and thresholding for the perplexity diagnostic (p. 17) differs from thresholding for prediction.

[AkZ2](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=hh4sLIMJPn) asks about g′ after Eq. 8 and the link to the implemented model. The [covering argument clarification](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=8ZIzzjzzUk) identifies a nearby representative. The [placement and newer baseline results](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=hIc4mb0TIM) leave diffusion open. Despite the [authors’ summary](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=8W2vF3OyaA), [AkZ2 keeps the rating](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=mhUbpra4cf). The [chair](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=jVu4cJYGFB) independently points out that signed shrinkage in Eq. 3 can violate Eq. 1’s nonnegative constraint. Theorem 4.1 concerns attainable representations, with no guarantee that minimizing forecast error learns sparse coefficients. The chair also cites an earlier rejection. The earlier submission was not verified here.

[pbDr](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=GxDbtTOpRo) [raises to eight](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=p3WMWWDDT5) after [new comparisons](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=RIo7fXi43h) and [discussion of transfer](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=z5Xk6EWxnX). MMVP adds under 2% FLOPs, yet WeatherBench-S SimVP rises from 7.01 to 16.8 G (Table 11), exceeding the reply’s 30–70% range. [1Zsw](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=mKMbKTp4R5) emphasizes layout and generative applications. [The authors](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=YwNzOno0fu) report a revision and leave image generation untested.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [PA7x](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=23zl4YoH5v) | 70 | substantive | Reassesses cost separately from the video-specific problem of preserving detail. Understates KTH gains and overlooks some appendix measurements. |
| [AkZ2](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=hh4sLIMJPn) | 60 | substantive | Locates the missing definition after Eq. 8 and asks how approximation translates to forecasting. Does not test the coefficient constraint. |
| [pbDr](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=GxDbtTOpRo) | 60 | mixed | Asks about high-dimensional cost and raises the score following new comparisons. Misses the spread in per-backbone overhead and existing 2023 baselines. |
| [1Zsw](https://openreview.net/forum?id=4CFVPCYfJ9&noteId=mKMbKTp4R5) | 50 | superficial | Highlights useful ablations but offers only a layout issue and a general transfer question. |

<!-- checked pages=1-29 reviews=all discussion=all -->
