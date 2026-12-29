# EEGTrans: Transformer-Driven Generative Models for EEG Synthesis
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 2 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=ydw2l8zgUB) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=ydw2l8zgUB&noteId=TIzm8hfym6)

## An unseen target can still choose the model

This is residual vector quantization (RVQ) for signal representation. [Sections 3.2–3.3](https://openreview.net/pdf?id=ydw2l8zgUB#page=4) train an autoencoder, freeze encoder and codebooks, predict discrete indices from real EEG and earlier indices, and refine the waveform decoder. [Appendix C.2](https://openreview.net/pdf?id=ydw2l8zgUB#page=16) trades reconstruction MSE of 0.152 at 2,048 entries for 0.131 at 16,384 with poorer fractional usage and greater memory. The model sees the entire target trial as a conditioning signal. Autoregression over output codes alone gives no evidence of forecasting future input.

There is another route for target information. [Appendix C.5](https://openreview.net/pdf?id=ydw2l8zgUB#page=17) selects checkpoints on target cross-entropy or target generator loss for CycleGAN. This qualifies the [three-source, two-target design](https://openreview.net/pdf?id=ydw2l8zgUB#page=5) even if downstream labels never reach the generator. [Table 3](https://openreview.net/pdf?id=ydw2l8zgUB#page=9) keeps synthetic counterparts of held-out trials out of classifier training. That addresses a different stage from generator selection. Real-only EEGNet scores 83.08, synthetic-only 80.69, pooled 83.71 and paired auxiliary weighting 84.41. The significant gain belongs to the last configuration. [Table 6](https://openreview.net/pdf?id=ydw2l8zgUB#page=18) gives 90.59 versus 90.84 on High Gamma without significant benefit.

## Four questions behind the disagreement

- [v37w](https://openreview.net/forum?id=ydw2l8zgUB&noteId=wWyyxQhJPY) wants prediction error by horizon, diversity per real trial, a raw-signal GAN, subject information and RVQ cost. [Authors](https://openreview.net/forum?id=ydw2l8zgUB&noteId=b4U6sgEEfQ) clarify full conditioning and [report](https://openreview.net/forum?id=ydw2l8zgUB&noteId=tZlqLkeQ7y) a four-subject embedding visualization. This clarifies reconstruction, while a projection of encoder states cannot certify absence of subject information in decoded outputs.
- [DaYo](https://openreview.net/forum?id=ydw2l8zgUB&noteId=59fbGcpVAk) asks why synthesize if the goal is a classifier. Compare cropping, jitter, representation transfer and the tokenizer alone. The second response reports 85% next-code accuracy around epoch 75, clarifies corresponding labels and repairs the code link. [Appendix A](https://openreview.net/pdf?id=ydw2l8zgUB#page=14) already puts CycleGAN in the code domain. A direct RVQ round trip under the same auxiliary loss would isolate the incremental contribution of prediction. Cross-channel quality and source memorization remain open.
- [tVd8](https://openreview.net/forum?id=ydw2l8zgUB&noteId=iEEy2lOAgQ) asks why one 128 Hz source dictates the common rate, requests richer time-frequency and spatial tests, optimization details, other sequence models and cross-session or cross-person splits. The first response refers to architecture details, acquisition context and lower power above 30 Hz. [Table 2](https://openreview.net/pdf?id=ydw2l8zgUB#page=7) gives per-subject entropy averages, which cannot diagnose preservation of task-specific spatial dynamics.
- [yv5f](https://openreview.net/forum?id=ydw2l8zgUB&noteId=BVxyLzJh9w) asks for a stage-by-stage split, exact generation procedure and power spectra. The reply clarifies stratified five-fold classifier evaluation, leaving comparability with official splits and the checkpoint issue. The replies cite plots in a separate rebuttal.pdf outside this archived reading. The [chair](https://openreview.net/forum?id=ydw2l8zgUB&noteId=2QWEd6JfcN) emphasizes unresolved baselines and evaluation.

[Appendix E](https://openreview.net/pdf?id=ydw2l8zgUB#page=19) and its [final explanation](https://openreview.net/pdf?id=ydw2l8zgUB#page=21) supply a productive failure. Continuous prediction can reach roughly 1e−6 training MSE using true histories and then collapse during rollout. Removing RVQ also changes the loss and start symbol. For PTQ, freeze model selection before opening the target set, then separately score forced histories, free runs and the effect of merely reconstructing through the quantizer.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [v37w](https://openreview.net/forum?id=ydw2l8zgUB&noteId=wWyyxQhJPY) | 60 | substantive | Identifies the absent diversity mechanism and asks about horizon decay. Forecasting presumes a restricted input the encoder does not receive. |
| [DaYo](https://openreview.net/forum?id=ydw2l8zgUB&noteId=59fbGcpVAk) | 70 | substantive | Reframes generation in terms of downstream utility and proposes tokenizer controls. CycleGAN already consumes the token representation. |
| [tVd8](https://openreview.net/forum?id=ydw2l8zgUB&noteId=iEEy2lOAgQ) | 70 | substantive | Relates resampling to one small source and requests session-aware evaluation. Several tests concern distinct goals. |
| [yv5f](https://openreview.net/forum?id=ydw2l8zgUB&noteId=BVxyLzJh9w) | 60 | mixed | Identifies stage-specific split ambiguity and asks for spectral checks. Section 4.7 already specifies five folds. |

<!-- checked pages=1-21 reviews=all discussion=all -->
