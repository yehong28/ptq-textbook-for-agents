# LoPRo: Enhancing Low-Rank Quantization via Permuted Block-Wise Rotation
Coverage | Paper: archived extracted text pp. 1–36 of 36 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=utXuOW0dBw) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=utXuOW0dBw&noteId=BYj029J7cf)

## A case where two reasonable transformations compete

This is the **accepted 2027 paper**. The separately reviewed same-title 2026 paper is [YEgnvoxZLq](../batch-048/YEgnvoxZLq.md). Keep their arguments and discussion records separate.

The aim is sub-3-bit weight PTQ without fine-tuning. [Eqs. 3–5](https://openreview.net/pdf?id=utXuOW0dBw#page=4) remove a low-rank approximation of activation-scaled weights *before* quantizing the residual. Columns with high activation second moment can then have unusually small residuals. Mixing those columns with much larger residuals could spend accuracy on less important directions. [Eqs. 6–10](https://openreview.net/pdf?id=utXuOW0dBw#page=5) sort by Hessian diagonal divided by mean absolute residual, shield the leading columns with an identity block, mix the rest within blocks and transform the input and Hessian consistently. [Algorithm 1](https://openreview.net/pdf?id=utXuOW0dBw#page=15) uses sequential rank-one randomized sketches, subtracting each approximation after reducing factor precision. [Appendix C](https://openreview.net/pdf?id=utXuOW0dBw#page=20) uses 128 C4 sequences of length 2,048, rank 16, eight power iterations and 256-column identity and rotation blocks.

[LLaMA-2 7B, Table 5](https://openreview.net/pdf?id=utXuOW0dBw#page=9) supplies the observation that matters. With a scalar optimizer at about 2.2 bits, no rotation, full rotation and the proposed permuted partial rotation give WikiText2 perplexities 8.4, 9.49 and 7.39. Changing the last configuration to vector quantization gives 6.53. The no-permutation partial control in [Figure 2](https://openreview.net/pdf?id=utXuOW0dBw#page=4) is a fixed-seed simulation. This distinction matters when attributing model-level gains.

## What each reviewer could establish

- [yCdZ](https://openreview.net/forum?id=utXuOW0dBw&noteId=33Fgtfnzzp) wants the same quantizer and rotation under random, unsorted and score-sorted order, layerwise coupling, storage-matched tests including codebooks, and latency by branch and batch. [Table 4](https://openreview.net/pdf?id=utXuOW0dBw#page=9) already splits the reported batch-one 7B overhead into 4.3% rotation and 6.0% low rank, with the total falling to 8.3% at batch 64. The format and denominator matter below. [Eq. 14](https://openreview.net/pdf?id=utXuOW0dBw#page=16) gives 0.0625 bits per weight for rank-16 FP8 factors on a square 4096 matrix. The other costs and vector codebooks need actual serialized sizes.
- [Rbaa](https://openreview.net/forum?id=utXuOW0dBw&noteId=WSINCz6tjq) identifies a mismatch between ranking and the proof. Equal ratios of importance to mean residual permit arbitrarily different numerators and denominators. Even equal mean residual magnitudes need not imply equal column maxima. [B.2](https://openreview.net/pdf?id=utXuOW0dBw#page=17) separately requires bounded within-block step and Hessian ratios and an unmeasured incoherence condition. Report both observed ratios and the distribution of peak-to-RMS ratios by layer and block before claiming the sort delivers them.
- [Gkm9](https://openreview.net/forum?id=utXuOW0dBw&noteId=d8LY730WzI) pinpoints why a peak bound with a factor above one cannot by itself give a nonnegative loss reduction in [Eq. 20](https://openreview.net/pdf?id=utXuOW0dBw#page=18). A1 and A2 bound marginal ranges, leaving Hessian cross terms uncontrolled. The step-squared-over-twelve expression switches from equality to an approximation between [§3.1](https://openreview.net/pdf?id=utXuOW0dBw#page=5) and [B.1](https://openreview.net/pdf?id=utXuOW0dBw#page=17). [Page 19](https://openreview.net/pdf?id=utXuOW0dBw#page=19) itself qualifies the guarantee and allows a full rotation’s peak reduction to offset its covariance penalty. Gkm9 also requests efficient randomized SVD controls, matched precision, deployment measurements on the actual 2/3-bit formats and narrower wins. [Table 8](https://openreview.net/pdf?id=utXuOW0dBw#page=23) shows the 7B scalar FP8-factor decomposition at 0.8 versus 14.0 minutes for full SVD, total 26.4 versus 42.2. It lacks a matched block RSVD comparator.

The archive contains [two](https://openreview.net/forum?id=utXuOW0dBw&noteId=GSl9Tmws1x) [chair reminders](https://openreview.net/forum?id=utXuOW0dBw&noteId=DybLV285uf) and a [positive meta-review](https://openreview.net/forum?id=utXuOW0dBw&noteId=KzuQ6nea3b) reporting that Gkm9 and Rbaa stayed positive and yCdZ raised the score. Their actual replies, the authors’ evidence and a separate revision are absent. Treat resolution as chair testimony. The [authors](https://openreview.net/pdf?id=utXuOW0dBw#page=10) disclose AI help with implementation and polishing.

## Keep the anomaly and narrow the claims

The cited 93.3→83.7 tokens/s at batch one is a 10.3% throughput decline, about **11.5% longer per token** at fixed work. The baseline is W4A16. [Table 3](https://openreview.net/pdf?id=utXuOW0dBw#page=9) gives 90 versus 32.2 minutes on 7B and 222 versus 56 on 13B for GPTVQ versus LoPRo vector, about 2.8× and 4.0×. The abstract’s 5× cannot be read as a general vector-to-vector result. [Tables 12–13](https://openreview.net/pdf?id=utXuOW0dBw#page=26) favor QTIP on 13B at two bits and show the Mixtral 4.15 versus 4.90 gain at 3.19 versus 3.00 average bits. The [Qwen table](https://openreview.net/pdf?id=utXuOW0dBw#page=27) lacks external PTQ comparators.

The durable experiment is to predict when rotation reverses sign. Log covariance, peak reduction and full held-out output error, then cross low-rank scaling, permutation and identity-block protection at matched bytes. [Lemma 1](https://openreview.net/pdf?id=utXuOW0dBw#page=19) gives the exact change of coordinates for the loss. The sign prediction additionally needs the proxy assumptions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [yCdZ](https://openreview.net/forum?id=utXuOW0dBw&noteId=33Fgtfnzzp) | 60 | substantive | Specifies permutation controls and inclusive byte accounting. Part of the latency request is already in Table 4. |
| [Rbaa](https://openreview.net/forum?id=utXuOW0dBw&noteId=WSINCz6tjq) | 70 | substantive | Identifies that one scalar score cannot enforce two separate within-block bounds. Does not measure violations. |
| [Gkm9](https://openreview.net/forum?id=utXuOW0dBw&noteId=d8LY730WzI) | 70 | substantive | Checks the direction of the peak inequality, missing cross terms and throughput denominator. The archived follow-up is only chair testimony. |

<!-- checked pages=1-36 reviews=all discussion=all -->
