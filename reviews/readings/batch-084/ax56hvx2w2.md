# Subdivision Measure Matching — Generative Modeling in Integral Form

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 0 other comments, no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=ax56hvx2w2#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ax56hvx2w2) · Chair · Decision unavailable

## Which part of subdivision changes prediction?

A point’s path through recursive cells is its base-K expansion after marginal CDF normalization. The model predicts a group of P digits jointly at each depth, reading completed earlier patches and the current coarse midpoint through masked attention (Eqs. 1–5, pp. 5–6). It can model probability masses even for a fractal support. The ImageNet variant uses seven latent channels, K = 4 and two depths (p. 18). That gives a shared 16,384-way head and 16 reconstructed levels per channel. A single flat head over the whole patch at that resolution would need 268,435,456 classes. The design trades output size against sequential prediction.

[J2MM](https://openreview.net/forum?id=ax56hvx2w2&noteId=uQJ4uTh0kt) identifies where attribution changes. The representation uses the chain rule. Compare it with digit-plane prediction and a flat head where tractable. The [authors](https://openreview.net/forum?id=ax56hvx2w2&noteId=FPj8HvuIBU) distinguish recursion over values from spatial recursion and add Subscale Pixel Networks. MNIST PCA-FID favors SMM 0.422 to 0.54 with nearly identical recall. The seven-channel FSQ comparison uses four levels per channel, matching head size while SMM transmits twice the nominal bits. The claimed encoder training through STE is clarified. Figure 8 (p. 30) measures a gradient proxy with a frozen decoder and cannot determine the effect on generation quality.

Three further distinctions survive the [second reply](https://openreview.net/forum?id=ax56hvx2w2&noteId=Fq6Mckzb2k).

- **Likelihood.** Equation 5 describes a fixed terminal depth. Appendix A.1 (p. 15) randomizes terminal depth for some training examples, changing earlier completed tokens too. This averages normalized likelihood objectives at several resolutions. The question about exact maximum likelihood at the final resolution remains unanswered.
- **Geometry.** The grid’s worst-case guarantee holds in normalized coordinates (p. 24). Uniformity over input distributions leaves the distortion of inverse CDF mapping open. The strict advantage applies only to a shared, unscaled sum decoder. Separate or scaled residual codebooks can tie.
- **Parallelism.** Theorem 3 (pp. 25–29) requires a smooth positive density and interaction control. The authors concede the fractal exclusion. Image dimensionality alone cannot establish the assumptions either, especially on discrete pixels. Tables 12–13 provide empirical evidence with a separately trained refinement network.

## What changes if the disclosed review is omitted?

[bfhs](https://openreview.net/forum?id=ax56hvx2w2&noteId=SWUUsWK6Jm) explicitly used AI for analysis and understanding, claims personal formulation of concerns and used AI for polishing. The reviewer requests sampling counts and stronger matched ImageNet competitors. The [reply](https://openreview.net/forum?id=ax56hvx2w2&noteId=SkNz8eWOsw) gives cached cost of 0.55 versus 21.3 TFLOPs per image. That comparison also appears in J2MM’s reply. J2MM independently asks for elapsed time given 2,048 sequential draws. Neither reply establishes ImageNet latency. Omitting bfhs leaves the main cost and comparison questions intact.

[wESs](https://openreview.net/forum?id=ax56hvx2w2&noteId=Uj7PEjI0J3) independently raises digit-based precedents, restricted guarantees, nonstandard CIFAR scores, seed variability, ImageNet guidance tuning and D3IL diversity. [The authors](https://openreview.net/forum?id=ax56hvx2w2&noteId=8ZZzcmDcb4) report six-seed retraining. On Avoiding, BESO falls from 95.0% in Table 2 (p. 8) to 29.8%. Investigate that discrepancy before interpreting a win. Table 5 (p. 17) gives Stack-1 entropy 0.145 versus DDPM-ACT’s 0.762. More predictable behavior could reflect lost modes. Standard CIFAR FID, a matched 256-way single-pixel head and the guidance tuning explanation remain absent.

Page 30 discloses author AI writing assistance. Neither archive contains a chair report or decision. Treat the outcome as unresolved.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [wESs](https://openreview.net/forum?id=ax56hvx2w2&noteId=Uj7PEjI0J3) | 70 | substantive | Compares guidance across two separate ImageNet tables and asks whether rollout conditions explain unusually small variation. Weak tuning remains a conjecture. |
| [bfhs](https://openreview.net/forum?id=ax56hvx2w2&noteId=SWUUsWK6Jm) | 50 | mixed | Declares AI-assisted analysis and wording alongside claimed personal formulation. Identifies the need for per-method sampling budgets, with no specific matched benchmark behind the proposed stronger score. |
| [J2MM](https://openreview.net/forum?id=ax56hvx2w2&noteId=uQJ4uTh0kt) | 70 | substantive | Checks the fixed-depth likelihood against random-depth context and asks whether CDF warping changes the guarantee. The suggested extension to singular laws remains an open problem. |

<!-- checked pages=1-31 reviews=all discussion=all -->
