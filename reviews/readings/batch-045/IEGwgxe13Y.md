# WiniQ — Accelerating Quantization-Aware Training of LLMs around Saddle Points

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 14 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=IEGwgxe13Y#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=IEGwgxe13Y) · [Chair](https://openreview.net/forum?id=IEGwgxe13Y&noteId=CulaTA9G1s) · [Reject](https://openreview.net/forum?id=IEGwgxe13Y&noteId=RIsYuBnOve)

## Can the diagnosis tell you when to intervene?

WiniQ periodically pulls latent weights toward their quantized values, retaining AdamW state. Each gradient is evaluated after adding Gaussian noise before quantization. Stochastic Lanczos estimates motivate these choices. At 80K steps on Llama-1B the estimated mass within ±0.001 rises from 41% at three bits to 63% at one bit (pp. 4–6, 14). The proposed explanation is slow movement near flat saddles. The strongest evidence concerns the recipe itself. WikiText-2 perplexity falls from 16.9 to 15.3 at W1A16 against ParetoQ. The largest speed claim measures **steps to training loss** at W1A8 (Fig. 5, Table 1).

[tGJH](https://openreview.net/forum?id=IEGwgxe13Y&noteId=WFlDiSM2CB) separates flattening from changes in the mix of signs. The [authors agree](https://openreview.net/forum?id=IEGwgxe13Y&noteId=okcP604XBl) the sign proportions hardly change. The reviewer’s more interesting suggestion is to branch from one trajectory and test a timing prediction. Does intervening at checkpoints with a pronounced peak in curvature along the interpolation segment give greater benefit? The response cites an experiment varying the interpolation **amount** after a reset (revised Fig. 6). That experiment leaves the timing prediction open despite the [summary](https://openreview.net/forum?id=IEGwgxe13Y&noteId=SJT4X0T7Bn) marking it covered.

The [cross-bit results](https://openreview.net/forum?id=IEGwgxe13Y&noteId=TOuYtN1ucx) show peak magnitude around 0.4 interpolation at two through four bits, and 0.6 at one bit. The measurement includes learnable scales. A large absolute eigenvalue by itself cannot tell us whether a direction of negative curvature drives the update. The [component controls](https://openreview.net/forum?id=IEGwgxe13Y&noteId=DLcBxEJjvi) support benefits at the reported settings. The [noise experiment](https://openreview.net/forum?id=IEGwgxe13Y&noteId=ZjxNgt3V7x) finds a modest interaction. Batch 16 favors 0.0005 over 0.001 by 0.1 perplexity. Batch 64 favors 0.001 by 0.5. Holding steps fixed also changes tokens seen (Table 7, p. 17).

## A forecast from the slope of the baseline

[wBNS](https://openreview.net/forum?id=IEGwgxe13Y&noteId=q1ndykSGnl) sees the baseline continuing to improve and asks if the advantage disappears with longer training. [At 40B tokens](https://openreview.net/forum?id=IEGwgxe13Y&noteId=Yvk1rteDkz) W1A16 still gives 14.7 versus 16.2. Treat the W3A16 column of Table 8 cautiously. Its 20B numbers, 14.0 and 12.9, match the ternary row of Table 1. The [threshold check](https://openreview.net/forum?id=IEGwgxe13Y&noteId=0JkSbNuWTF) and [discussion of bit width](https://openreview.net/forum?id=IEGwgxe13Y&noteId=wqnYJfHYD8) address remaining concerns unevenly. At four bits WiniQ is closer to full precision on accuracy because ParetoQ exceeded it by 0.2 points and WiniQ by 0.1. A [50% reduction in that gap](https://openreview.net/forum?id=IEGwgxe13Y&noteId=9n8OuXsaPk) means lower accuracy.

[1LNG](https://openreview.net/forum?id=IEGwgxe13Y&noteId=hfz2oYB9oa) requests reasoning evidence, resource accounting and a stability argument. The [math pilot](https://openreview.net/forum?id=IEGwgxe13Y&noteId=hsUMyEtQ9U) reaches only 2.29% on MATH. [Timing](https://openreview.net/forum?id=IEGwgxe13Y&noteId=YhK6ikRrI9) adds 0.004 seconds of noise generation per 0.43-second pass with unchanged reported peak memory. Keeping optimizer state offers no formal stability guarantee.

[H6wj](https://openreview.net/forum?id=IEGwgxe13Y&noteId=LipnH2gjWt) asks about larger models. The [8B result](https://openreview.net/forum?id=IEGwgxe13Y&noteId=BkfTkkeQwc) gains 0.6 accuracy points and the reviewer [maintains support](https://openreview.net/forum?id=IEGwgxe13Y&noteId=33DyVJPgRm), [acknowledged here](https://openreview.net/forum?id=IEGwgxe13Y&noteId=XKyZFEBv89). The [chair](https://openreview.net/forum?id=IEGwgxe13Y&noteId=CulaTA9G1s) rejects on scope and theoretical grounding. Other score changes in that report or the [authors’ summary](https://openreview.net/forum?id=IEGwgxe13Y&noteId=Xfqc19Up5E) are conjectures. The [procedural note](https://openreview.net/forum?id=IEGwgxe13Y&noteId=ypuqANy2AY) adds no scientific judgment. Preserve the low-bit empirical result and test whether the proposed diagnostic beats a fixed schedule on unseen runs.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [tGJH](https://openreview.net/forum?id=IEGwgxe13Y&noteId=WFlDiSM2CB) | 70 | substantive | Proposes a falsifiable timing comparison and predicts an interaction with batch size. Misses an existing no-noise control. |
| [wBNS](https://openreview.net/forum?id=IEGwgxe13Y&noteId=q1ndykSGnl) | 70 | substantive | Reads relative curve slopes into a longer-budget test and challenges threshold choice. Overlooks the W1A16 curve in Figure 1. |
| [1LNG](https://openreview.net/forum?id=IEGwgxe13Y&noteId=hfz2oYB9oa) | 60 | mixed | Elicits measured overhead and asks what happens after a sudden change of curvature. Treats training cost as marginal without estimating it. |
| [H6wj](https://openreview.net/forum?id=IEGwgxe13Y&noteId=LipnH2gjWt) | 60 | mixed | Responds explicitly to the 8B expansion. Offers little analysis of failure modes at the requested 13B to 70B sizes. |

<!-- checked pages=1-22 reviews=all discussion=all -->
