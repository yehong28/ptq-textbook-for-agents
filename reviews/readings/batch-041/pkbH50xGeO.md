# Visual Tokenization with Latent Anchored Binary Quantization

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=pkbH50xGeO#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=pkbH50xGeO) · [Chair](https://openreview.net/forum?id=pkbH50xGeO&noteId=iKuEhnsTpE) · [Reject](https://openreview.net/forum?id=pkbH50xGeO&noteId=E7T6WB6OrM)

## A fixed target buys a useful reconstruction result

A moving encoder can make a recovery loss small by emitting a constant. LABQ freezes the SD3 VAE encoder, learns a ViT pair around a binary sign operation, fine-tunes the image decoder and later uses a separate trainable copy of the encoder as discriminator. A conditional Gaussian KL motivates the squared recovery loss. The implementation substitutes deterministic decoding and adds pixel, perceptual, adversarial and quantizer terms (pp. 3–5, 13–15). Joint training at alignment weight 1.0 loses code diversity and diverges, whereas 0.1 survives (Appendix D, pp. 15–16). This establishes a failure regime. Intermediate weights and other ways of stabilizing the target remain open.

At 0.5625 nominal bits per pixel, Table 1 on p. 5 reports ImageNet reconstruction FID 0.29 versus 0.41 for BSQ-36, and COCO 2.84 versus 3.42. BSQ retains both PSNR leads. At 0.070 bpp LABQ trails FlowMo-Lo on LPIPS, 0.212 versus 0.113. The SD3 discriminator beats two-phase PatchGAN 0.29 to 0.4122 on high-rate ImageNet rFID (Table 3, p. 8).

## Locate both sides of an error measurement

[tVfR](https://openreview.net/forum?id=pkbH50xGeO&noteId=Aw7zsEeqI4) asks where the 8.4-fold error ratio is measured. Appendix B (pp. 13–14) compares normalized latent errors after the recovery network in each model’s own space. The straight-through gradient approximation occurs earlier, at the sign operation. Better recovery can compensate for a poor local approximation. Neither this ratio nor hitting the baseline’s final training perceptual loss in 25.6-fold fewer steps measures gradient bias. The separate 6.7 ratio divides reported image exposure budgets.

[VxbE](https://openreview.net/forum?id=pkbH50xGeO&noteId=EVwM5jzrzd) would accept a narrower optimization and reconstruction result. Table 4 (p. 9) removes the discriminator before removing alignment, when rFID stays at 1.57. It tests pretrained initialization only with a trainable encoder. Neither comparison estimates the corresponding effect in the deployed model. Page 16’s closing reference to a frozen decoder also conflicts with the fine-tuning protocol on pp. 5–6 and 14.

## Which system improved?

[dmZ3](https://openreview.net/forum?id=pkbH50xGeO&noteId=ceJMX7EVUE) requests 256-square generation against recent CODA and lattice tokenizers and another autoencoder. Table 2 on p. 8 tests 128-square generation. LABQ beats a published BSQ result at 18 bits, 4.98 versus 5.44 gFID, but reaches 6.64 at 36 bits. VxbE notes that Appendix E gives three 12-bit groups for 36 bits while omitting the 18-bit grouping and generator budget. tVfR raises VQ-Transplant and requests VQ, BSQ and FSQ inside the same frozen backbone.

The [chair](https://openreview.net/forum?id=pkbH50xGeO&noteId=iKuEhnsTpE) rejects and reports that standard VQ won the authors’ matched comparison and CODA showed no clear generation deficit. The rebuttal referenced there is absent from both local note sources. Those outcomes have chair-level support only. For a claim about the binary quantizer, the most informative comparison would preserve the target, recovery capacity, nominal rate, discriminator and compute while swapping quantizers.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [dmZ3](https://openreview.net/forum?id=pkbH50xGeO&noteId=ceJMX7EVUE) | 60 | mixed | Recognizes the reconstruction and generation split and names available comparison systems. Does not assess whether the existing generator was matched. |
| [tVfR](https://openreview.net/forum?id=pkbH50xGeO&noteId=Aw7zsEeqI4) | 70 | substantive | Locates the gradient and recovery measurements at different points and proposes swapping quantizers on fixed latents. The reported matched test is available only through the chair. |
| [VxbE](https://openreview.net/forum?id=pkbH50xGeO&noteId=EVwM5jzrzd) | 70 | substantive | Reconstructs the order of cumulative ablations and checks Appendix E for the lower-width grouping. No independent generator run is supplied. |

<!-- checked pages=1-20 reviews=all discussion=all -->
