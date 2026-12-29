# Self-Guidance — Training VQ-VAE Decoders to be Robust to Quantization Artifacts for High-Fidelity Neural Speech Codec

Coverage | Paper: pp. 1–20, all extracted text including references, including revisions and spectrogram captions. Separate code attachment and audio were not evaluated | Reviews: 4/4 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · lCaU7NlZ1I](https://openreview.net/pdf?id=lCaU7NlZ1I) · [Reject](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=laOu5atuRS)

## The two omitted cells change the interpretation

A decoder trained on discrete codes can reconstruct speech better when given the corresponding continuous latents [Table 1, p. 5](https://openreview.net/pdf?id=lCaU7NlZ1I#page=5). The authors reuse the same decoder at training time and match its last Transformer features on quantized inputs to detached features on continuous inputs [Eq. 2](https://openreview.net/pdf?id=lCaU7NlZ1I#page=5). Only the quantized path is needed at inference. This is a codec training result, useful by analogy for separating input error from downstream sensitivity.

[wwUD](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=CuEQr5vbHi) asks for exactly the other two combinations of codebook size and training loss, plus an explanation of the distinction between robustness and quantization error. The [completed comparison](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=pNK7cZATdz) appears in [Table 5, p. 10](https://openreview.net/pdf?id=lCaU7NlZ1I#page=10). Text-to-speech continuation word error falls from 33.03 to 28.78 by reducing vocabulary alone. Guidance at the smaller size takes it to 28.02, a further 0.76 point gain. At the larger size guidance raises error to 35.07. The apparent 5.01 point improvement across the original diagonal therefore mixes two different effects, with a reversal in one. The smaller vocabulary helps this model on this metric. A claim of a uniform guidance advantage fails.

## What the other reports add

- [ckQU](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=3P7Md1MAHe) questions the practical size of gains, decoder layer, higher word error, applicability to other codecs and interaction with semantic and adversarial losses. [The first reply](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=UJhyFGT1Ao) prioritizes a second architecture over removing auxiliary losses. [The second](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=tktX5Qklop) identifies the last block and notes mixed word-error trends. At 16,384 entries both FSQ and SimVQ worsen slightly [Table 4](https://openreview.net/pdf?id=lCaU7NlZ1I#page=9). Variability is plausible but remains unmeasured. The reviewer's compression arithmetic also needs correction. At 50 frames/s, 65,536 to 16,384 entries changes nominal fixed-length coding from 16 to 14 bits per frame, or 800 to 700 bits/s.
- [acqe](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=E4JzIZcMqT) sees a privileged teacher branch and asks for a loss sweep and residual quantization. [The sweep and residual test](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=m7xGGuypfM) show the 200k-step optimum differs between word error and PESQ and that a two-codebook variant benefits at 100k [Tables 7–8](https://openreview.net/pdf?id=lCaU7NlZ1I#page=16). [The positioning reply](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=zxF8yJWXBx) establishes a shared-weights implementation. Its blanket claim that self-distillation needs an extra teacher sits uneasily with [§2.3](https://openreview.net/pdf?id=lCaU7NlZ1I#page=3).
- [dMTW](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=PLCbqLQ0lc) argues that a small auxiliary loss needs wider or larger benefits. Their cited 0.3 PESQ change is hard to reconcile with the archived tables. [The reply](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=hspY5k6rNU) argues for 0.1–0.13 at unchanged inference cost. [The new BigCodec experiment](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=HdVgPvkVAA) uses FSQ and multiple alignment layers [§A.4](https://openreview.net/pdf?id=lCaU7NlZ1I#page=16). This supports adaptation across speech architectures. Other modalities remain open.

The [change list](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=pxZpLTd6Ct) and [closing summary](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=R5WWa7XInF) date these additions to rebuttal. The [chair](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=t9HEMRMDa0) accepts the expanded coverage while doubting significance and novelty. The possible score change is a chair estimate.

## Transfer

Recover the missing comparison before attributing a gain. Next hold the source of perturbations fixed. At 16,384 entries, mean latent error barely changes, 0.798 to 0.799, while hidden error falls from 13.551 to 4.958 [Tables 10–11](https://openreview.net/pdf?id=lCaU7NlZ1I#page=17). Matching a marginal norm allows error directions or encoder features to change through straight-through gradients. Freeze the encoder and quantizer and compare decoder responses on identical paired latents. Also reconcile the guided FSQ distortion of 3.70 in [Table 3](https://openreview.net/pdf?id=lCaU7NlZ1I#page=8) versus 3.60 in Table 4. [Appendix B](https://openreview.net/pdf?id=lCaU7NlZ1I#page=17) discloses LLM assistance with prose, preprocessing code, results collection and visualization.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer ckQU](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=3P7Md1MAHe) | 70 | substantive | Connects loss placement, adverse word error and interactions with competing losses. The suggested bitrate conversion is mistaken. |
| [Reviewer acqe](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=E4JzIZcMqT) | 60 | substantive | Identifies privileged inputs and proposes discriminating loss and architecture tests. Overstates what the error histogram proves. |
| [Reviewer wwUD](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=CuEQr5vbHi) | 70 | substantive | Requests precisely the missing factorial cells. Praise for breadth exceeds the single downstream task shown. |
| [Reviewer dMTW](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=PLCbqLQ0lc) | 50 | mixed | Raises the cost-relative value of modest gains. Its PESQ number and table citation do not match this version. |

<!-- checked pages=1-20 reviews=all discussion=all -->
