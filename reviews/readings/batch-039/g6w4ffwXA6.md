# Autoregressive Visual Generation Needs a Prologue
Coverage | Paper: archived extracted text pp. 1–35 of 35 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 8 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=g6w4ffwXA6) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=g6w4ffwXA6&noteId=1g4yNCUqXN)

## Two objectives, two token groups

Can an image code remain faithful to texture while a second code carries information useful for generation? [Sections 2–2.3](https://openreview.net/pdf?id=g6w4ffwXA6#page=3) add 16 image-dependent discrete prefix tokens to a 256-token visual grid. Only the grid feeds the decoder. A compact 40M autoregressive model sends cross-entropy gradients through the prefix inputs. The joint encoder is still shared. Prologue-Post freezes the visual pathway and trains a separate prefix. Both versions then train a new full generator on the augmented sequence. This is a post hoc tokenizer experiment, with considerable generator training.

[Table 1, p. 5](https://openreview.net/pdf?id=g6w4ffwXA6#page=5) gives a strong result on ImageNet 256. Joint training changes reconstruction FID from 2.15 to 2.24 while guided generation FID falls from 5.02 to 4.11. The frozen variant keeps 2.15 and reaches 3.88. [Figure 5](https://openreview.net/pdf?id=g6w4ffwXA6#page=7) shows the severe reconstruction deterioration from directly regularizing visual tokens at large loss weights. [Appendix E](https://openreview.net/pdf?id=g6w4ffwXA6#page=19) puts the price at 23.8% and 16% slower iterations in the two stages and 4.4% lower inference throughput. The [paper's AI disclosure](https://openreview.net/pdf?id=g6w4ffwXA6#page=10) covers language, code, mathematical checks and literature search.

## The most useful unanswered question already has numbers

[J56n](https://openreview.net/forum?id=g6w4ffwXA6&noteId=YiQae3gITG) asked for **total held-out autoregressive loss per image** with the visual tokenizer frozen. The [reply](https://openreview.net/forum?id=g6w4ffwXA6&noteId=NHkrVEMstH) and [general summary](https://openreview.net/forum?id=g6w4ffwXA6&noteId=oXNgqODCCG) give mean loss per predicted token. Convert back using the reported lengths.

| Model | Tokens | Nats per token | Approximate nats per image |
| --- | ---: | ---: | ---: |
| 2D baseline | 256 | 7.73 | 1,978.88 |
| Prologue-Post | 273 | 7.31 | 1,995.63 |

The additional cost is about 16.75 nats per image. Rounding cannot reverse the sign. Predicting the same visual tokens saves about 48.64 nats, while the prefix alone costs 65.60. Yet unguided gFID at temperature one improves from 27.68 to 18.51, precision rises and recall slips from 0.61 to 0.59. The generator can produce better samples while assigning a higher total cost to the observed joint sequence. This calculation assesses the joint code. Exact marginal likelihood of the image would require different accounting.

J56n also reads [Appendix C](https://openreview.net/pdf?id=g6w4ffwXA6#page=17) against [Appendix E](https://openreview.net/pdf?id=g6w4ffwXA6#page=20). For fixed visual codes the joint entropy increment is H(prefix given visual), a nonnegative quantity. Any net coding benefit has to overcome that cost through better model fit. The implemented estimator sends gradients from later predictions into prefix inputs, treats target IDs as fixed and masks all visual inputs half the time. The unmasked likelihood decomposition alone cannot explain this update. The [second reply](https://openreview.net/forum?id=g6w4ffwXA6&noteId=2BQ5xNEXQW) softens the causal attention claim, adds HYDRA and REPA-E to discussion, and probes every 16th grid token. That improves Top-1 from 23.71% to 27.19% versus 35.88% for the prefix. A stride of 16 on a 16-wide grid still samples a single column.

## Could other prefixes explain it?

- [6nmY](https://openreview.net/forum?id=g6w4ffwXA6&noteId=AYx4xe7uvo) reads [Tables A2–A4](https://openreview.net/pdf?id=g6w4ffwXA6#page=19) together. A shared prefix recovers 53% of the tuned unguided gain, 21.01 to 15.59, with the full method reaching 10.75. At the larger scale changing the perceptual network alone moves guided gFID from 4.56 to 2.15. Within the ConvNeXt setting the matched prefix improvement is 2.59 to 2.15. The [authors](https://openreview.net/forum?id=g6w4ffwXA6&noteId=lERSwA9ixm) acknowledge possible class sensitivity of FID, speculate that repeated class information hurts guidance, and leave the compact generator size fixed. One-stage training changes too many factors to answer that question.
- [jSa5](https://openreview.net/forum?id=g6w4ffwXA6&noteId=Y8JMOwocmP) identifies AliTok's reconstruction-trained image prefix as the nearest alternative, raises LARP and EOSTok, and requests actual code statistics and shared sampling settings. [Codebook results](https://openreview.net/forum?id=g6w4ffwXA6&noteId=Ij3M4D3ttf) show that modest direct regularization can worsen 2D reconstruction despite 100% usage. At weight 3 usage collapses to 1.39%. Mild regularization actually helps 1D generation. The [common-temperature comparison](https://openreview.net/forum?id=g6w4ffwXA6&noteId=7uAzixw9ih) preserves the joint-model advantage, 27.68 to 18.00. The [reviewer maintained weak rejection](https://openreview.net/forum?id=g6w4ffwXA6&noteId=cdOXXQ8zda) since pooling existing codes leaves the learned reconstruction prefix untested. The [final answer](https://openreview.net/forum?id=g6w4ffwXA6&noteId=QlUFhUV09r) concedes that distinction while defending the value of separate supervision. No controlled EOSTok or AliTok result appears.

The [general follow-up](https://openreview.net/forum?id=g6w4ffwXA6&noteId=CoLKek6CQo) solicits reconsideration. The [chair](https://openreview.net/forum?id=g6w4ffwXA6&noteId=fEoQBAvhhR) finds novelty and attribution unresolved. For PTQ, charge a learned side channel for every predicted or stored symbol, compare static, pooled and learned alternatives under identical sampling, and report both total coding cost and downstream quality. This example shows how those conclusions can diverge.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [J56n](https://openreview.net/forum?id=g6w4ffwXA6&noteId=YiQae3gITG) | 70 | substantive | Cross-reads the two appendix objectives and requests an unusually discriminating frozen-path test. No follow-up converts the reported means to totals. |
| [6nmY](https://openreview.net/forum?id=g6w4ffwXA6&noteId=AYx4xe7uvo) | 70 | substantive | Quantifies how much of the effect a shared prefix recovers and separates perceptual backbone choice. The proposed FID mechanism remains untested. |
| [jSa5](https://openreview.net/forum?id=g6w4ffwXA6&noteId=Y8JMOwocmP) | 80 | substantive | Reassesses two issues after the common-temperature and usage results and explains why pooling misses the AliTok control. Accepts the CE reply without checking its denominator. |

<!-- checked pages=1-35 reviews=all discussion=all -->
