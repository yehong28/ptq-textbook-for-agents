# MQ-VAE — Training Vector-Quantized Networks via Meta Learning

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZVe2k7mNAP#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=ZVe2k7mNAP) · [Chair](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=eA496SMjYr) · [Reject](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=Hjy4KSnI7k)

## An expert predicts a vanishing signal

MQ-VAE learns a visual vocabulary during training. The authors want a codeword to earn its position by improving reconstruction after the encoder and decoder adapt to it. Algorithm 1 and Eqs. 10–14 (pp. 5–6) take a provisional network step, differentiate the loss both directly and through that step, then use the updated codebook for the actual network update. A finite difference approximates the mixed derivative. This is a short look ahead during training. Reading the nested optimization as an exact stationary solution of a shared smooth objective would remove the indirect term at an interior optimum. Here the network is moving and the quantizer uses surrogate gradients.

[rpsn](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=5P6RBrmCQa) has seen indirect gradients many orders smaller than direct gradients in other meta-learning applications. At that scale, the expensive differentiation would have little effect. The [authors](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=ChOmNgGJr0) add Appendix H. On CIFAR100 the direct norm is about **four times** the indirect norm, with directions sometimes opposed (Fig. 6, pp. 18–19). The [reviewer](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=HdrV8iBWYU) explicitly withdraws the prediction and a separate objection about distributed training. The rating holds. A component large enough to matter can help, hurt or merely rescale the update.

## What did the extra computation buy?

Section 4.4 relates the direct path to synchronized updates. rpsn notices unexpectedly poor performance from alternating plus synchronized updates. After retuning and early stopping, Table 3 gives CIFAR100 reconstruction FID of 81.8 for plain VQ-VAE, 55.3 for the combination and 53.5 for MQ. The combination has the smaller gradient estimation gap and higher codebook perplexity. A designer choosing by either proxy would prefer the runner-up. Table 6 even has synchronization alone ahead on SVHN. Under identical tuning allowances, switch off just the indirect term and track the downstream score per training hour.

[ERCU](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=lpzNVMtG6Q) asks why the codebook needs privileged access to the future. The [answer](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=QN4Q6a4bm2) distinguishes sparse code updates from the task gradients reaching network parameters. [Table 7](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=u52KIm3QGu) gives 53.5 for codebook look ahead, 56.1 for the network and 52.8 for both. [ERCU raises the score](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=4nQhOqPyGl) while reserving judgment on necessity.

[vWH6](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=xoh0CWHopD) requests a baseline given the same compute. Table 4 reports 3.95× training time per equal iteration count. The [initial response](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=p1giyKJmzc) invokes convergence, yet Appendix G uses only 10k and 5k iterations for the new CelebA-HQ and ImageNet comparisons. [Further questioning](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=4wokvqNRLB) elicits [concessions](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=uUxEUuDdX7) about short runs and K-means initialization in original VQGAN. Both reviewers also challenge the [argument](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=obWmDHkFZZ) that a fixed vocabulary is disadvantaged by finiteness. The [clarification](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=yYmQaJ1WXq) concerns movable code locations, whose downstream advantage remains open.

[fShD](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=oIKmECnrgI) [accepts](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=KgWsivLNog) the [metric and preprocessing details](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=Egj960DRiN). Fig. 5 shows reconstructions, a partial answer to the request for generated samples. The [chair](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=eA496SMjYr) prioritizes credible large-scale evaluation. The useful result of this exchange is a revised prediction about gradient size with an unresolved question about its value.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [rpsn](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=5P6RBrmCQa) | 80 | substantive | Makes and revises an experience-based quantitative prediction, checks the closest comparator and corrects the distributed training objection. The causal test remains incomplete. |
| [ERCU](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=lpzNVMtG6Q) | 70 | substantive | Proposes reversing or doubling the look ahead and separates empirical preference from necessity after seeing the results. |
| [vWH6](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=xoh0CWHopD) | 70 | substantive | Cross-checks initialization against the original implementation and presses on compute and vocabulary size. Comparability of historical FID remains uncertain. |
| [fShD](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=oIKmECnrgI) | 60 | mixed | Obtains concrete FID protocol details while accepting reconstruction examples in response to a generation request. |

<!-- checked pages=1-19 reviews=all discussion=all -->
