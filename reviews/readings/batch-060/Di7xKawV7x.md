# End-to-End Neural Network Compression via $\frac{\ell_1}{\ell_2}$ Regularized Latency Surrogates

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Di7xKawV7x#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=Di7xKawV7x) · [Chair](https://openreview.net/forum?id=Di7xKawV7x&noteId=TajfW9FmMq) · [Reject](https://openreview.net/forum?id=Di7xKawV7x&noteId=OvbVJmmM2o)

## What disappears when a penalty becomes scale invariant?

The paper aims to learn inexpensive layer configurations in the course of training. An ordinary sum of mask magnitudes can shrink while all neurons stay active. Compensating weight changes or normalization can preserve the output. The authors instead divide the mask's ℓ₁ norm by its ℓ₂ norm, multiply by the square root of the original width, and project updated masks onto the nonnegative orthant (§§3.1–3.3, pp. 5–7). The ratio removes the incentive to shrink every mask equally. Projection permits exact zeros. Figure 2 tracks mask statistics and weight norms. Figure 3 and §4.3 report a two to four point accuracy advantage in mid and high compute regimes over ablated alternatives.

A proxy need not equal its target. With d channels of which m have equal positive gates and the rest zero, the surrogate width is √(dm), exceeding m when the layer is pruned. For quantization the issue is sharper. Appendix A and Table 1 (pp. 16, 20) take the ratio on a vector of bit-weighted alternatives. With one option active it equals one whether that option costs two bits or sixteen. The objective as printed can reward committing to one precision while losing the price distinction among discrete choices. Test this directly by tabulating the surrogate and realized cost for every hard setting of one layer before comparing trained models.

## Where the reviewer objections land

[Hf33](https://openreview.net/forum?id=Di7xKawV7x&noteId=gr8rIkjyxE) says quantization has no experiments and asks about hardware transfer. The [authors](https://openreview.net/forum?id=Di7xKawV7x&noteId=ugv30SYdFl) point to Figure 5 on CIFAR-10 and the Pixel 6 study. Appendix A.1 calls the CNN three-layer, while Figure 5 and Appendix C.3 specify four convolutional layers. More importantly, the Pixel 6 CPU experiment explicitly uses **no quantization** (p. 17). Device-specific interpolation and end-to-end measurements support a pruning result on one platform.

[mcQZ](https://openreview.net/forum?id=Di7xKawV7x&noteId=saTeAU8zWy) asks for repeated runs to test stability, stronger comparisons and training costs. The authors cite [stable curves across tasks](https://openreview.net/forum?id=Di7xKawV7x&noteId=PbGB0m2C9H) and [existing comparisons](https://openreview.net/forum?id=Di7xKawV7x&noteId=a4JfIYCAws). Section 4.1 gives 13 hours versus two days for TuNAS and ten hours for MorphNet. Appendix C.1 also describes hyperparameter searches and 50,000 additional fine-tuning steps. Report total exploration costs and seed variation separately. [mcQZ holds](https://openreview.net/forum?id=Di7xKawV7x&noteId=CQ9LhxXGlR) and the [authors ask for closer precedents](https://openreview.net/forum?id=Di7xKawV7x&noteId=MQG1PXlhKl).

[qwYJ](https://openreview.net/forum?id=Di7xKawV7x&noteId=mnB3b1xVdw) questions mask novelty, architecture coverage and transfer ordering. The [reply](https://openreview.net/forum?id=Di7xKawV7x&noteId=HKud1siEsd) explains compression during transfer. [Soundness rises](https://openreview.net/forum?id=Di7xKawV7x&noteId=QL1vsiabaM), while novelty remains disputed. The [chair](https://openreview.net/forum?id=Di7xKawV7x&noteId=TajfW9FmMq) names Yang and Diao as ratio-penalty precedents. The most informative comparison would keep projection and initialization fixed and substitute direct sparsity, neighboring-layer compute and profiled latency in turn.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Hf33](https://openreview.net/forum?id=Di7xKawV7x&noteId=gr8rIkjyxE) | 50 | mixed | Asks a relevant portability question while overlooking Figure 5. Evidence of an independent check is limited. |
| [mcQZ](https://openreview.net/forum?id=Di7xKawV7x&noteId=saTeAU8zWy) | 60 | substantive | Identifies a specific gap between observed stability and repeated-trial evidence. The follow-up leaves the novelty comparison broad. |
| [qwYJ](https://openreview.net/forum?id=Di7xKawV7x&noteId=mnB3b1xVdw) | 60 | mixed | Distinguishes joint compression from post-compression transfer and updates soundness. The request for architecture diversity overlooks several existing experiments. |

<!-- checked pages=1-20 reviews=all discussion=all -->
