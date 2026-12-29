# LatentQuant — Preserving the Policy-Facing Latent Contract under NVFP4 VAE Quantization

Coverage | Paper: pp. 1–23, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · zbC2iH2uy9](https://openreview.net/pdf?id=zbC2iH2uy9) · [Reject](https://openreview.net/forum?id=zbC2iH2uy9&noteId=0NDztOPm2O)

## Is the part that caused the failure needed to serve the user?

Wan's video autoencoder feeds two consumers. Its decoder reconstructs video, while a frozen policy reads encoder latents. An invertible change of coordinates canceled by the decoder can leave the policy stranded [Eqs. 1–2, p. 1](https://openreview.net/pdf?id=zbC2iH2uy9#page=1). LatentQuant first matches the low-precision encoder to its teacher on corresponding examples, normalizing by channel standard deviation. It then freezes the encoder and trains the decoder for reconstruction [§5, pp. 6–7](https://openreview.net/pdf?id=zbC2iH2uy9#page=6).

This diagnosis deserves to survive rejection. With only the input of the first decoder convolution quantized, a frozen decoder and full-precision encoder, the latent gradient turns 67.45° while its norm rises just 1.126× [Table 10, p. 19](https://openreview.net/pdf?id=zbC2iH2uy9#page=19). After decoder-side quantization during training, switching quantization off still leaves a master encoder latent standard-deviation ratio of 1.04585 versus 1.01127 for the control [Figure 2, p. 4](https://openreview.net/pdf?id=zbC2iH2uy9#page=4). This distinguishes learned drift from immediate noise. The decomposition between output-gradient and backward-map changes depends on reference choice [Appendix E.2, p. 18](https://openreview.net/pdf?id=zbC2iH2uy9#page=18). The intervention establishes a possible route to drift, without identifying how much of the rollout collapse it explains.

## Follow the objections through to the actual decision

* [VtN8](https://openreview.net/forum?id=zbC2iH2uy9&noteId=rJr5q4H2Zs) valued those interventions and asked if freezing is needed. Matching channel moments in the main table is weaker than the sample-wise loss. [Table 4, p. 14](https://openreview.net/pdf?id=zbC2iH2uy9#page=14) already shows joint alignment at 0.03 raises PSNR and reduces drift. The [full-scale reply](https://openreview.net/forum?id=zbC2iH2uy9&noteId=mZcyKOQ115) brings joint alignment to 94.25% LIBERO versus 95.75% staged, with different checkpoint criteria. Freeze-only shares the direct encoder and hence the same policy computation. Its success is inferred. Against Direct, the RoboTwin task bootstrap gives +0.8 points with 95% interval from −2.8 to +4.2. Control used simulated quantization and speed used native kernels. Native versus simulated latent differences around 4% on 16 clips leave room for a native policy test.
* [6RHB](https://openreview.net/forum?id=zbC2iH2uy9&noteId=C9Fk5PrGPZ) challenged independent replication, alternatives, specificity and complete policy cost. The [reply](https://openreview.net/forum?id=zbC2iH2uy9&noteId=wcJPEjP5uZ) reports LingBot-VA at 450/800 versus BF16 at 448/800. This supports portability but omits Direct on that model. Explaining why image super-resolution PTQ targets different precision leaves the adapted baseline open. The intervention can apply beyond robotics wherever a fixed consumer shares an encoder.
* [BKJZ](https://openreview.net/forum?id=zbC2iH2uy9&noteId=2rMprEqBQ9) and a [clarification](https://openreview.net/forum?id=zbC2iH2uy9&noteId=JUD00LE8Ie) pressed on alternatives, incremental novelty and real completion. The [initial response](https://openreview.net/forum?id=zbC2iH2uy9&noteId=t9OSFrGjUU) says the robot uses remote B300 inference and video decoding is off the action path. [BKJZ explicitly accepts the mechanism](https://openreview.net/forum?id=zbC2iH2uy9&noteId=8hGaa0aF1x) and now asks why Stage II matters at all. The [authors agree](https://openreview.net/forum?id=zbC2iH2uy9&noteId=hKHOwYr4O4) encoder-only clients can stop at Stage I. [Further questions](https://openreview.net/forum?id=zbC2iH2uy9&noteId=ABj8aP0pBW) elicit a [final breakdown](https://openreview.net/forum?id=zbC2iH2uy9&noteId=R8Ew7vSdl7). New optimized encoding goes from 38.6 to 15.9 ms, GPU time from 130.6 to 107.9 ms and cloud time roughly 200 to 180 ms. This differs from [Table 11's complete VAE timings, p. 21](https://openreview.net/pdf?id=zbC2iH2uy9#page=21). Direct uses the same fast kernels. [BKJZ maintains rejection](https://openreview.net/forum?id=zbC2iH2uy9&noteId=y00fuDw2QP). The assertion of no physical completions exceeds the evidence. [Table 9, p. 18](https://openreview.net/pdf?id=zbC2iH2uy9#page=18) reports milestones and the authors explicitly say binary outcomes were unrecorded. The [chair](https://openreview.net/forum?id=zbC2iH2uy9&noteId=3MFhOQP4T7) retains concerns about utility and missing comparisons despite the new tests.

## The decision that matters

[Table 1, p. 8](https://openreview.net/pdf?id=zbC2iH2uy9#page=8) has joint QAT collapsing from 95.50% to 10.50% while robot VBench barely moves. Yet doing no training already gives 94.38%. Distinguish preventing a failure caused by a chosen procedure from improving on skipping that procedure. For action-only deployment, compare Direct with Stage I on identical native kernels and paired resets. For a dual-use encoder, demonstrate Stage II's value on a task actually consuming generated video. Training causality and serving necessity deserve separate diagrams.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [BKJZ](https://openreview.net/forum?id=zbC2iH2uy9&noteId=2rMprEqBQ9) | 70 | substantive | Returns to actual task completion and asks how the choice of horizon affects the test. |
| [VtN8](https://openreview.net/forum?id=zbC2iH2uy9&noteId=rJr5q4H2Zs) | 60 | mixed | Proposes a useful freezing control but some evidence about joint alignment already appears in Table 4. |
| [6RHB](https://openreview.net/forum?id=zbC2iH2uy9&noteId=C9Fk5PrGPZ) | 60 | substantive | Distinguishes cross-policy replication from the cost of operating the whole policy. |

<!-- checked pages=1-23 reviews=all discussion=all -->
