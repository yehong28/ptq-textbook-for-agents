# QuantGen — Parameter Generation for Controllable Model Quantization

Coverage | Paper: pp. 1–14, all extracted text including references, through Appendix C | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · B5sxtW8hlf](https://openreview.net/pdf?id=B5sxtW8hlf) · [Reject](https://openreview.net/forum?id=B5sxtW8hlf&noteId=ETlY5HIGsd)

## What is reused when the next model arrives?

QuantGen attempts to amortize quantization by learning a direct mapping from a trained model to its low-precision parameters. It flattens and normalizes layers, inserts slots for scales and zero points, adds positional and optional condition embeddings, then regresses PTQ or QAT tokens with a recurrent Mamba model. Rounding and clamping happen after prediction. [Sections 3.1–3.3, pp. 4–5](https://openreview.net/pdf?id=B5sxtW8hlf#page=4). This is potentially useful when many independent model deliveries share the same conversion rule.

The distinction between training and use matters. [Section 4.1, pp. 6–7](https://openreview.net/pdf?id=B5sxtW8hlf#page=6) describes collecting fifty checkpoints, including an epoch of post-quantization fine-tuning for ImageNet in the PTQ setting and final-epoch QAT snapshots. CIFAR-10 even freezes the feature extractor and varies the classification head. Generator training takes 50,000 iterations and evaluation uses simulated quantization. A task-data-free conversion call is plausible. The paper leaves unclear how many independent training trajectories supply the generator and which test weights have genuinely unseen ancestry.

## Four versions of the same cost question

* [rtmi](https://openreview.net/forum?id=B5sxtW8hlf&noteId=iVAkN9ddTg) asks exactly what has to be retrained for a new architecture and task, whether PTQ-only supervision could approach QAT and whether an output loss would be preferable to weight regression. Learning from a teacher does not impose a strict ceiling on task performance. The stronger point is that predicting its weights does little to identify whether the student learned the rule or the typical target checkpoint.
* [rmco](https://openreview.net/forum?id=B5sxtW8hlf&noteId=MIrHKIFMyY) proposes training on MLP-Mixer and testing on ViT, measuring similarity to stored targets and accounting for dataset creation and postprocessing. [Table 5, p. 9](https://openreview.net/pdf?id=B5sxtW8hlf#page=9) simply marks the diffusion variant as failed. A failed run without diagnosis gives weak evidence for an intrinsic advantage of recurrence. [Table 10, p. 14](https://openreview.net/pdf?id=B5sxtW8hlf#page=14) also shows LSTM and Transformer near chance. First verify a simple identity or rounding target with each implementation.
* [EscZ](https://openreview.net/forum?id=B5sxtW8hlf&noteId=s1Cmfkulxg) asks whether tiny accuracy gains pay for long tokens and whether the method scales. [Table 7, p. 13](https://openreview.net/pdf?id=B5sxtW8hlf#page=13) lists 1,018 million and 3,076 million generator parameters. [Table 4, p. 9](https://openreview.net/pdf?id=B5sxtW8hlf#page=9) gives ViT-Base four-bit accuracy 55.32 at token length 8,192 versus 84.32 at 16,384. Scalability is already an issue within the reported scope. Table 8 shows three-bit segmentation falling from 39.75 to 35.93.
* [dbQd](https://openreview.net/forum?id=B5sxtW8hlf&noteId=xWx63ah1mq) asks for stronger QAT controls and a diagnosis of low-bit failures. The opening assessment overstates the evidence. [Table 2, p. 7](https://openreview.net/pdf?id=B5sxtW8hlf#page=7) gives 75.73 versus QAT 75.61 at eight bits but 71.78 versus 72.23 at four. [Table 9, p. 13](https://openreview.net/pdf?id=B5sxtW8hlf#page=13) compares detection to PTQ, with a three-bit drop from 37.6 to 31.6. Separate weight-code errors from scale errors by restoring each component independently.

The [chair](https://openreview.net/forum?id=B5sxtW8hlf&noteId=qCW8FghhUm) records no rebuttal. None of these controls was supplied in discussion.

## Set a break-even condition before training

[Figure 1, p. 1](https://openreview.net/pdf?id=B5sxtW8hlf#page=1) suggests about 300 fixed minutes against 20 minutes per QAT model. Ignoring generation and corpus costs gives parity at fifteen conversions. Count teacher construction and generator training in the numerator and subtract tokenization, inference, packing and validation from the per-conversion time saved. If a new generator is required before that many independent conversions, abandon the efficiency claim for that workload. Split by whole source run and compare to retrieving the nearest stored target, ordinary rounding and the actual deployment baseline. Condition control on familiar inputs can survive even if cross-model transfer fails.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer rtmi](https://openreview.net/forum?id=B5sxtW8hlf&noteId=iVAkN9ddTg) | 70 | substantive | Identifies the unit of reuse and proposes changing both teacher and objective. The suggested teacher ceiling is too strong. |
| [Reviewer rmco](https://openreview.net/forum?id=B5sxtW8hlf&noteId=MIrHKIFMyY) | 70 | substantive | Proposes a concrete cross-architecture transfer direction and a memorization comparison. Untrained-network generation changes the intended task. |
| [Reviewer EscZ](https://openreview.net/forum?id=B5sxtW8hlf&noteId=s1Cmfkulxg) | 60 | mixed | Connects a specific token length with scaling and checks the appendix. Takes privacy and generalization claims too readily. |
| [Reviewer dbQd](https://openreview.net/forum?id=B5sxtW8hlf&noteId=xWx63ah1mq) | 50 | mixed | Asks about low-bit degradation but conflates appendix PTQ results with QAT wins. |

<!-- checked pages=1-14 reviews=all discussion=all -->
