# Image Generation with Channel-wise Quantization

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 14 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=YlWvQSBCgl#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=YlWvQSBCgl) · [Chair](https://openreview.net/forum?id=YlWvQSBCgl&noteId=qOvZRMTiTC) · [Reject](https://openreview.net/forum?id=YlWvQSBCgl&noteId=gWtKonEmbv)

## What does full codebook use prove?

A spatial tokenizer assigns each location a code for its channel vector. The proposed tokenizer assigns each channel a code for its entire spatial map (Eqs. 1–2). A masked transformer predicts those codes. This is a change in visual representation, outside model PTQ. Table 6b reports 100% of codes used with vocabularies ranging from 1,024 to 131,072. Every code appearing at least once is compatible with nearly all probability mass sitting on a handful of codes. It is also compatible with many nearly identical code vectors. Measure frequency, geometric separation and the effect of substituting a code separately.

[Xmae](https://openreview.net/forum?id=YlWvQSBCgl&noteId=V1hxS1N4dg) asks for fixed compression budgets, intermediate dimensions and evidence that tokens transfer between images. The [reply](https://openreview.net/forum?id=YlWvQSBCgl&noteId=gdPKX9GHep) adds a spatial dimension-32 comparison and notes that 1,024 codes must recur over 12.8 million assignments. Recurrence is inevitable. Meaningful compositional reuse remains open. At 256 indices from a 16,384-entry vocabulary both formats require 3,584 raw index bits per image. Doubling the number of indices to improve PSNR in Table 5 doubles that budget. The [authors’ case for transfer](https://openreview.net/forum?id=YlWvQSBCgl&noteId=ou9MaYZUWg) is better supported by the COCO reconstruction results at fixed resolution than by the occupancy statistic alone.

## A changed sentence should prompt a check of unchanged tables

[xTUG](https://openreview.net/forum?id=YlWvQSBCgl&noteId=rmKIVscYgi) notices that entropy regularization can also encourage code use. The [first answer](https://openreview.net/forum?id=YlWvQSBCgl&noteId=wLQr48nQYs) gives an unregularized 131,072-entry result and refers to Appendix A.1. The [follow-up](https://openreview.net/forum?id=YlWvQSBCgl&noteId=kfVMITgcFA) catches the reversal of the training description on p. 4 with no accompanying change to Tables 5–6. [The authors clarify](https://openreview.net/forum?id=YlWvQSBCgl&noteId=2zXaKBDL5Q) that only the largest vocabulary omitted regularization. [xTUG remains unconvinced](https://openreview.net/forum?id=YlWvQSBCgl&noteId=hYPIKGZ0w0) and the [final reply](https://openreview.net/forum?id=YlWvQSBCgl&noteId=AvIOKe8ehh) confirms the exception. The largest run demonstrates feasibility. Identifying the cause calls for crossing tokenization axis and regularization at the same vocabulary size.

The reviewer also distinguishes detail encoded by the tokenizer from detail supplied by an adversarially trained decoder. Localized code activations and high Inception Score cannot separate them. One test would compare recovery of unpredictable local details after code substitutions while holding the decoder fixed.

## Generalization has two meanings

[FnTD](https://openreview.net/forum?id=YlWvQSBCgl&noteId=mHia8bW1uj) questions causality, sequence length and resolution dependence. The [reply](https://openreview.net/forum?id=YlWvQSBCgl&noteId=V7yCcfnLCx) concerns masked prediction and larger generators. [Further questioning](https://openreview.net/forum?id=YlWvQSBCgl&noteId=geTxzLv9Mr) elicits the [distinction](https://openreview.net/forum?id=YlWvQSBCgl&noteId=5B2zlltRD9) and [concession](https://openreview.net/forum?id=YlWvQSBCgl&noteId=jiVlWFNJRH) that the design can be retrained at other resolutions, while the trained vocabulary is resolution-specific.

[6xWH](https://openreview.net/forum?id=YlWvQSBCgl&noteId=zqJwTp3GJe) mixes channel-wise model quantization with representation learning. The [authors distinguish them](https://openreview.net/forum?id=YlWvQSBCgl&noteId=cItKkeZX9S) and point to 512-pixel results. The [added alignment score](https://openreview.net/forum?id=YlWvQSBCgl&noteId=wOz4HfJMXW) is 0.289 against U-ViT’s 0.296 despite better FID at 64 steps. [Resolution and utility concerns](https://openreview.net/forum?id=YlWvQSBCgl&noteId=XVEDjfpIcp) persist through [clarification](https://openreview.net/forum?id=YlWvQSBCgl&noteId=tf0PP4KJ6w), [further feedback](https://openreview.net/forum?id=YlWvQSBCgl&noteId=BgplE7WLb5) and a [deferred downstream test](https://openreview.net/forum?id=YlWvQSBCgl&noteId=JSnzxpOJot). The [revised generation results](https://openreview.net/forum?id=YlWvQSBCgl&noteId=bp5Qv3IdYd) also change guidance scheduling. Table 2’s 1.87 FID uses 64 steps versus VAR’s ten. The [chair](https://openreview.net/forum?id=YlWvQSBCgl&noteId=qOvZRMTiTC) credits the alternative while finding the improvement insufficient to justify the resolution constraint.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [xTUG](https://openreview.net/forum?id=YlWvQSBCgl&noteId=rmKIVscYgi) | 80 | substantive | Cross-checks revised training prose against unchanged tables and proposes a decoder-based alternative explanation. The exact protocol still needs a matched ablation. |
| [Xmae](https://openreview.net/forum?id=YlWvQSBCgl&noteId=V1hxS1N4dg) | 70 | substantive | Separates token count from vector dimension and challenges the meaning of reuse. Some assumed tensor shapes are corrected in the reply. |
| [FnTD](https://openreview.net/forum?id=YlWvQSBCgl&noteId=mHia8bW1uj) | 60 | mixed | Returns to the precise limitation on resolution, but the causal-order objection is underdeveloped for masked prediction. |
| [6xWH](https://openreview.net/forum?id=YlWvQSBCgl&noteId=zqJwTp3GJe) | 60 | mixed | Obtains text alignment evidence and follows up on resolution costs. Some related work targets a different quantization problem and a downstream application would test a broader claim. |

<!-- checked pages=1-13 reviews=all discussion=all -->
