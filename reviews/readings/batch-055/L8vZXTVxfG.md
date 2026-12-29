# Towards Fine-tuning-free Few-shot Classification: A Purely Self-supervised Manner
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=L8vZXTVxfG) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=L8vZXTVxfG&noteId=fCKm5O8JPT)

## The question the experiment can answer

Can a fixed encoder recognize new image classes by comparing statistics of its feature maps? [Sections 3.1–3.2](https://openreview.net/pdf?id=L8vZXTVxfG#page=4) train a denoising hierarchical VQ-VAE without source labels. The decoder receives encoder means and a covariance square root through lateral connections. Codebook sampling uses Gumbel-softmax. At evaluation, the network stays frozen and [Eq. 6](https://openreview.net/pdf?id=L8vZXTVxfG#page=5) scores a query by Euclidean distance to class prototypes. Support labels enter explicitly in §3.1. Label-free pretraining and a labeled one-shot evaluation are compatible. The broader claim of classification without labels in the chair report obscures the distinction.

[Sections 4.1–4.3](https://openreview.net/pdf?id=L8vZXTVxfG#page=6) compare means with covariance during pretraining and several representations at test time. Conv4 favors covariance, ResNet-18 favors standard deviation. The authors suspect a shortage of spatial samples in later layers. [Table 1](https://openreview.net/pdf?id=L8vZXTVxfG#page=8) shows Conv4 covariance at 128 pixels rising from 39.96 to 45.45 with augmentation. Raising resolution alone to 256 gives 41.86. With both it reaches 46.38. [Appendix A.1](https://openreview.net/pdf?id=L8vZXTVxfG#page=14) counts twelve views per test image. Freezing weights avoids gradient updates while still buying additional observations and computation.

On five-way one-shot miniImageNet, [Tables 2–3](https://openreview.net/pdf?id=L8vZXTVxfG#page=9) put Conv4 behind C3LR's 47.92, and report ResNet-18 standard deviation at 55.43 versus ProtoNet's 54.16 from earlier work. The ResNet comparison needs a source check. Table 3 labels 55.43 as 512 pixels. [Table 6](https://openreview.net/pdf?id=L8vZXTVxfG#page=14) places 55.10 at 512 and 55.43 at 576, and calls the training source ImageNet where the main text specifies miniImageNet. Resolve the caption and experiment identities before attributing that margin.

## Which controls were missing?

- [iijw, 3](https://openreview.net/forum?id=L8vZXTVxfG&noteId=q3gt8Z5Fav) questioned the single dataset, older comparisons, input size and similarity to prototype classification. The most actionable observation is in [Algorithm 1](https://openreview.net/pdf?id=L8vZXTVxfG#page=5). The projected values V are computed but the last product uses decoder features C. With l codewords and hw spatial sites the natural assignment matrix is hw by l and C is hw by c. Their product requires l = hw as written. The extreme-corruption question also remains open. Adding clean views alongside degraded ones does not demonstrate robustness when only corrupted inputs are available.
- [H2Vt, 5](https://openreview.net/forum?id=L8vZXTVxfG&noteId=SB1ozA3rEi) welcomed the frozen representation but requested recent methods, more domains, detailed settings, statistical analysis and resource accounting. Fine-grained recognition is a plausible stress test for information lost by pooling. The cost question needs separate training and testing profiles because the decoder is used for pretraining.
- [z6Uv, 5](https://openreview.net/forum?id=L8vZXTVxfG&noteId=lPC2bAdp5z) asked what statistics were measured, why use generative pretraining over contrastive learning, and requested other VQ-VAEs, backbones, datasets and costs. Equations 1–3 and Figure 5 describe the statistics. The choice of pretraining objective still lacks a controlled alternative.
- [WiRn, 5](https://openreview.net/forum?id=L8vZXTVxfG&noteId=MgyfIfwpCg) specified the decisive comparator. Give a recent self-supervised encoder the same frozen nearest-neighbor evaluation. Match encoder size, resolution and support count, include BECLR and UniSiam, add five-shot, larger backbones and reconstructions. The [chair](https://openreview.net/forum?id=L8vZXTVxfG&noteId=xHNT4Opa3y) recorded no rebuttal and rejected on scope, baselines and methodological uncertainty.

## A test for calibration research

This study learns latent codes during pretraining. Its transferable idea concerns moment estimation. A centered empirical covariance from m vectors has rank at most m−1. Enlarging the sample matrix can improve rank even when the additional vectors are highly correlated. For PTQ, compare diagonal scales, full covariance and shrinkage at fixed encoder passes, varying independent examples versus repeated augmentations. Check held-out error and stability across draws. A rank increase alone cannot choose the best calibration policy.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [iijw](https://openreview.net/forum?id=L8vZXTVxfG&noteId=q3gt8Z5Fav) | 70 | substantive | Catches an unused value projection and requests a severe corruption test. Metric learning alone does not contradict a frozen encoder. |
| [H2Vt](https://openreview.net/forum?id=L8vZXTVxfG&noteId=SB1ozA3rEi) | 50 | mixed | Flags cross-domain and resource uncertainty without isolating the cost of twelve evaluation views. |
| [z6Uv](https://openreview.net/forum?id=L8vZXTVxfG&noteId=lPC2bAdp5z) | 50 | mixed | The contrastive alternative is useful, though the statistics being requested are partly defined in the paper. |
| [WiRn](https://openreview.net/forum?id=L8vZXTVxfG&noteId=MgyfIfwpCg) | 70 | substantive | Proposes an unsupervised frozen-neighbor control and matched capacities. No outcome for that comparison is available. |

<!-- checked pages=1-15 reviews=all discussion=all -->
