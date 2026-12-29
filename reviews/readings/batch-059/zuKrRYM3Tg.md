# Quantized Approximately Orthogonal Recurrent Neural Networks
Coverage | Paper: archived extracted text pp. 1–27 of 27 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=zuKrRYM3Tg) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=xXaJ6rokar)

## What must survive repeated application?

A recurrent matrix can remain close in weight error and behave very differently after repeated multiplication. [Figure 1](https://openreview.net/pdf?id=zuKrRYM3Tg#page=5) shows this on random orthogonal matrices and explicitly omits the activation. [Algorithms 1–2](https://openreview.net/pdf?id=zuKrRYM3Tg#page=6) constrain the latent matrix by projection after an update or by differentiable Björck iterations before rounding. Straight-through training uses the rounded recurrent and input weights. Orthogonality can be lost in that final step. The [appendix bound](https://openreview.net/pdf?id=zuKrRYM3Tg#page=18) on the smallest singular value is 1 minus hidden width divided by two to the power of bitwidth minus one. At width 256 and five bits that gives −15, so it cannot certify memory retention.

[Table 1](https://openreview.net/pdf?id=zuKrRYM3Tg#page=8) gives 0.0025 cross-entropy with five-bit Björck weights and twelve-bit activations on copying after 1,000 blanks. [Table 8](https://openreview.net/pdf?id=zuKrRYM3Tg#page=22) records nonconvergence at five bits after 2,000 blanks. The uninformative baseline itself halves with length because [Appendix G](https://openreview.net/pdf?id=zuKrRYM3Tg#page=21) averages loss across the many blank targets. Report the fraction of sequences copying all ten informative tokens and accuracy at each requested position. The four-bit case is task-dependent, with 92.36% on permuted MNIST and 73.84% on ordinary sequential MNIST using full-precision activations.

## What the reports add

- [cZgn](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=xtr4b9GoC8) challenges maximum-range scaling and proposes learned or error-minimizing ranges for weights and activations. This tests whether the instability in Figure 1 is a property of low precision or this choice of scale. [Appendix F](https://openreview.net/pdf?id=zuKrRYM3Tg#page=20) uses train and validation maxima and power-of-two scale products for the fixed-point loop, a constraint the alternative must price.
- [LdC4](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=zqOF6qqfrz) requests actual orthogonality discrepancy throughout training, copy accuracy, training memory and a runtime breakdown. [Table 14](https://openreview.net/pdf?id=zuKrRYM3Tg#page=27) has Björck faster than FastRNN on pMNIST and slower on PTB. Profile the 15 projection iterations per update separately from recurrence per token. A size-matched sequence model would address external relevance more directly than a large general-knowledge benchmark.
- [R7W2](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=KNUIpjZhTG) focuses on terminology, citations, shared storage rows, environment and the absent projected method in the ablation. [Table 3](https://openreview.net/pdf?id=zuKrRYM3Tg#page=10) reports 92.36 versus 13.3 with four-bit weight PTQ. [Appendix K](https://openreview.net/pdf?id=zuKrRYM3Tg#page=26) uses projUNN-D for the PTQ source, changing the training method too. [Follow-up](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=TvmmGmxKG1) records silence.
- [4gTZ](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=olrHGyXtee) proposes per-channel scaling to preserve row norms, stronger rounding baselines and diagnostics on trained matrices. Also asks about the full-precision readout, differing task rankings and related state-space quantization. [Appendices G–I](https://openreview.net/pdf?id=zuKrRYM3Tg#page=21) vary optimizer and activation across methods, weakening a projection-only interpretation.

The [chair](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=mO3MBKYGOz) cites limited novelty and evaluation with no author reply. A sharper PTQ test holds integer codes fixed and rescales rows to unit norm. Compare diagonal Gram error, off-diagonal interference and state drift over real nonlinear trajectories. A scaled identity has a perfect singular-value ratio yet can exponentially amplify a signal. Unit rows alone also permit correlated rows. Predicting long-delay errors requires checking both defects.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [cZgn](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=xtr4b9GoC8) | 60 | substantive | Proposes rerunning the motivating plots with alternative scales. No direct evidence those scales improve recall. |
| [LdC4](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=zqOF6qqfrz) | 70 | substantive | Combines a discrepancy trace with a task-specific timing discrepancy and better copy metric. Some benchmark suggestions mismatch the device scale. |
| [R7W2](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=KNUIpjZhTG) | 50 | mixed | Flags a missing projected baseline and ambiguous table rows. Many requests concern punctuation. |
| [4gTZ](https://openreview.net/forum?id=zuKrRYM3Tg&noteId=olrHGyXtee) | 70 | substantive | Proposes a row-norm intervention and questions how matrix powers map to driven recurrence. Normalizing rows leaves cross-row correlations. |

<!-- checked pages=1-27 reviews=all discussion=all -->
