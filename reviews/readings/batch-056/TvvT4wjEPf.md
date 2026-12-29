# Overflow-aware regularization | Identify what an added component actually buys

[Submission](https://openreview.net/pdf?id=TvvT4wjEPf#page=1) · [Rejected](https://openreview.net/forum?id=TvvT4wjEPf&noteId=sKdX7NdTpk) · 18 extracted pages

[The new regularizer](https://openreview.net/pdf?id=TvvT4wjEPf#page=5) penalizes a preactivation only where bounded integer arithmetic changes the sign a hidden unit would emit. Moving farther from zero can help. [The output layer](https://openreview.net/pdf?id=TvvT4wjEPf#page=18) needs magnitudes and gets a different treatment. The classifier learns on plaintext. [4xG5](https://openreview.net/forum?id=TvvT4wjEPf&noteId=fhFeMQi1Kb) repeatedly calls the runtime training speed, [accepts the inference framing](https://openreview.net/forum?id=TvvT4wjEPf&noteId=lv7pe8xT2X) after [correction](https://openreview.net/forum?id=TvvT4wjEPf&noteId=VkOwWpxmGu) and preserves a better question. How much efficiency comes from the inherited representation, how much accuracy does the new loss buy within it? The companion submission is described but its separate zip is outside this record.

[qHBX](https://openreview.net/forum?id=TvvT4wjEPf&noteId=Y7BgALgptO) spots a reversal in [Table 1](https://openreview.net/pdf?id=TvvT4wjEPf#page=7). At seven bits the sign proxy improves from 74.72 to 99.98% and accuracy falls from 95.15 to 93.97%. At five bits accuracy rises 70.85 points, at four both runs fail. [Follow-up](https://openreview.net/forum?id=TvvT4wjEPf&noteId=p2nvFEWhbC) uses the authors’ latency answer to ask why five bits at all. [Reply](https://openreview.net/forum?id=TvvT4wjEPf&noteId=Fge3qKiaBq) distinguishes plaintext simulation from deployment. [Actual evaluation](https://openreview.net/pdf?id=TvvT4wjEPf#page=9) is at six bits, with the large network 4.71 points below its quantized plaintext comparator in the faster run. [u5ZP](https://openreview.net/forum?id=TvvT4wjEPf&noteId=vRJWgnchEn) asks about pruning. [Appendix A.3](https://openreview.net/pdf?id=TvvT4wjEPf#page=16) already gives sparsity. Control it when comparing penalties.

[fiJU](https://openreview.net/forum?id=TvvT4wjEPf&noteId=CgiU2CPIGK) correctly challenges dividing Penn Treebank CPU latency by MNIST GPU latency. [Authors](https://openreview.net/forum?id=TvvT4wjEPf&noteId=vkSVAbDo8p) discuss operations but supply no matched timing. The [chair](https://openreview.net/forum?id=TvvT4wjEPf&noteId=ltrkvRiJTK) also wants a genuine sequence task. Upscaling one image tests more recurrent steps, not a new dependence structure.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [qHBX](https://openreview.net/forum?id=TvvT4wjEPf&noteId=Y7BgALgptO) | 80 | substantive | Connects the seven-bit reversal to the first timing answer and asks why the lower width is needed. Follow-up partly adopts another reviewer’s concern. |
| [u5ZP](https://openreview.net/forum?id=TvvT4wjEPf&noteId=vRJWgnchEn) | 50 | mixed | Compression is a plausible control but misses existing sparsity evidence and gives the new term credit for inherited efficiencies. |
| [fiJU](https://openreview.net/forum?id=TvvT4wjEPf&noteId=CgiU2CPIGK) | 70 | substantive | Checks two specific sources of confounding in one ratio. An unpublished dependency alone cannot determine validity. |
| [4xG5](https://openreview.net/forum?id=TvvT4wjEPf&noteId=fhFeMQi1Kb) | 70 | mixed | Uses companion results and reformulates the attribution question after correction. Misidentifies the original timing target. |

<!-- checked pages=1-18 reviews=all discussion=all -->
