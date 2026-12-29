# BORN | When the baseline is already above the reference

[Submission](https://openreview.net/pdf?id=uSNaiJmFLZ#page=1) · [Rejected](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=89flzEiLuG) · 29 extracted pages

Two successive sign changes feed a [dynamic weight surrogate](https://openreview.net/pdf?id=uSNaiJmFLZ#page=4), while activation gradients stay static. The [learning rate correction](https://openreview.net/pdf?id=uSNaiJmFLZ#page=5) depends on the preceding epoch. [sQSz](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=yVrvLBePl6) asks for separate components and a matched schedule. The [answer](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=SGorTyYFqF) delivers the first. [Table 1](https://openreview.net/pdf?id=uSNaiJmFLZ#page=8) changes CIFAR accuracy from 91.76 to 91.87 when the rate adjustment joins both approximations, ImageNet stays at 58.3 to displayed precision. Replay the same sequence on another seed to isolate adaptation from schedule shape. [Appendix B.10](https://openreview.net/pdf?id=uSNaiJmFLZ#page=22) even gives STE the smaller rate bound. The argument about eventual optima assumes [stationarity within each epoch](https://openreview.net/pdf?id=uSNaiJmFLZ#page=7) despite iteration-level adaptation.

[dcAs](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=PJBdWaPVo1) finds BiPer at 93.75 above the prior best variant at 93.41. The [new matched comparison](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=VFGirPjVrt) raises it to 94.00. That makes [nbSS's concern about what the improvements mean](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=qS96XhJ1cs) sharper. [Table 3](https://openreview.net/pdf?id=uSNaiJmFLZ#page=9) gives full precision 92.64, BiPer 93.75 and BORN 94.00. Applied literally, the [gap formula](https://openreview.net/pdf?id=uSNaiJmFLZ#page=26) yields 100 × 0.25 / (−1.11) = −22.52%, despite the gain. [Table 14](https://openreview.net/pdf?id=uSNaiJmFLZ#page=27) displays positive 22.52%. Separate already-above-reference cases and near ties before averaging the [claimed 34% recovery](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=e94ILYRKdk). The [chair](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=HMom47q0Jq) also credits adding GPT-2 although initial reviews already discuss language modeling and the authors [describe its inclusion](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=VFGirPjVrt). Avoid inferring timing from the summary.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sQSz](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=yVrvLBePl6) | 60 | substantive | Component grid draws out an actual comparison. Does not check how the rate bound would distinguish dynamic control. |
| [dcAs](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=PJBdWaPVo1) | 70 | substantive | Identifies the precise omitted result reversing the original comparison and the ambiguous variant. Sweeping proof praise goes unsubstantiated. |
| [nbSS](https://openreview.net/forum?id=uSNaiJmFLZ&noteId=qS96XhJ1cs) | 60 | mixed | Resolves variant meaning and prompts an overhead claim. Counts six knobs while listing seven and misses some tuning guidance. |

<!-- checked pages=1-29 reviews=all discussion=all -->
