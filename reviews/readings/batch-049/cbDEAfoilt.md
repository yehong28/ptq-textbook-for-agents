# Vector Quantization using Gaussian Variational Autoencoder

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 14 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=cbDEAfoilt#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=cbDEAfoilt) · [Chair](https://openreview.net/forum?id=cbDEAfoilt&noteId=iIBvgKa8vq) · [Reject](https://openreview.net/forum?id=cbDEAfoilt&noteId=hSpUBrtsRS)

## What if the model could prepare its own latents for quantization?

A continuous image autoencoder can reconstruct well while allocating vastly different information budgets to coordinates destined to receive the same number of bits. Gaussian Quant trains with a target divergence constraint (TDC) that raises or lowers KL penalties to fit the planned budget, then discretizes posterior means with a fixed Gaussian codebook (Equations 3, 6–8). In Table 6, continuous PSNR barely moves from 32.73 to 32.61 dB. After four-bit scalar conversion it moves from 26.43 to **32.11**. Table 13 confirms the latter figure despite a different value in §4.3. Even TokenBridge improves from 28.24 to 31.67 with TDC (Table 3). This is strong evidence for preparing the representation.

## Which claims survive scrutiny?

[TXyD](https://openreview.net/forum?id=cbDEAfoilt&noteId=zl9ULbR0po) worries scalar quantization lengthens autoregressive sequences. [The authors explain](https://openreview.net/forum?id=cbDEAfoilt&noteId=s1E1C0pcBM) that channels can be grouped. Table 13 distinguishes packing four indices, which leaves PSNR unchanged, from training with a group budget, which reaches 32.47. Architectures match within Table 1 but differ in Table 2. [TXyD stays positive](https://openreview.net/forum?id=cbDEAfoilt&noteId=513JVdF03n) while asking what the [visualization](https://openreview.net/forum?id=cbDEAfoilt&noteId=1dOVWEAg05) actually discriminates.

[ym9y](https://openreview.net/forum?id=cbDEAfoilt&noteId=zdYSHB9LJ8) asks about vanishing penalty weights, the norm reward for distant codes, related constraints and distortion after decoding. [The reply](https://openreview.net/forum?id=cbDEAfoilt&noteId=Qkz86qm7ze) reveals clipping and supplies Table 16. Decoding the posterior mean gives 32.92 dB versus 32.11 after quantization. The [threshold sweep](https://openreview.net/forum?id=cbDEAfoilt&noteId=ht7r5MEd9A) reveals rFID sensitivity. [ym9y accepts the empirical check](https://openreview.net/forum?id=cbDEAfoilt&noteId=QK9m9rXd7Q) but questions the bounded-mean argument. [Group budgets](https://openreview.net/forum?id=cbDEAfoilt&noteId=FYInnCiuLA) can indeed leave individual coordinates starved. The reward remains heuristic.

[uBPL](https://openreview.net/forum?id=cbDEAfoilt&noteId=aM1Ew7mqO9) gets [the training prerequisite clarified and a low-rate result](https://openreview.net/forum?id=cbDEAfoilt&noteId=10HdkiaS60) plus [parameter tests](https://openreview.net/forum?id=cbDEAfoilt&noteId=VjKZqCDewF). [The follow-up](https://openreview.net/forum?id=cbDEAfoilt&noteId=oqoYLnBdGz) makes a decisive logical point while retaining a favorable score. Weak correlation between reconstruction and generation increases the need to test generation. [FFHQ results](https://openreview.net/forum?id=cbDEAfoilt&noteId=xcIJY3hTRF) favor GQ at 5.09 gFID, though Table 20 and the response reverse the two comparator labels.

[MSjv](https://openreview.net/forum?id=cbDEAfoilt&noteId=8VDC0HKpqS) pursues codebook construction, [LFQ implementation and rate](https://openreview.net/forum?id=cbDEAfoilt&noteId=igpooyAdNp), [seed dependence and prior mismatch](https://openreview.net/forum?id=cbDEAfoilt&noteId=QrdqfIMjXc). Three seeds give nearly identical reconstruction. Marginal normality cannot establish joint fit. [After further challenge](https://openreview.net/forum?id=cbDEAfoilt&noteId=to8JTU5dDB), including [the training requirement](https://openreview.net/forum?id=cbDEAfoilt&noteId=BtG7snwNRb), [the authors](https://openreview.net/forum?id=cbDEAfoilt&noteId=x1G3mvgUEN) estimate mismatch at .000328 bits per pixel using a learned density and compare with diffusion. ImageNet generation FID 7.67 beats the two tested diffusion settings but trails FSQ at 7.33 (Table 4). Equal model dimensions and epochs do not equalize sampling compute.

## Check what the theorem actually covers

The proof on pp. 15–17 multiplies independent scalar miss probabilities. The [implementation reply](https://openreview.net/forum?id=cbDEAfoilt&noteId=xKcUJk2DUv) uses scrambled Sobol points and Table 10 uses groups of 4–16. Neither follows directly from the scalar argument. Also reconcile p. 19's reference to training on validation data with §4.1 and the explicit training-split reply before inferring leakage. Despite [revisions](https://openreview.net/forum?id=cbDEAfoilt&noteId=gZxPcIVIPb) and [three favorable positions](https://openreview.net/forum?id=cbDEAfoilt&noteId=YK1Xv1CvNl), the [chair rejects](https://openreview.net/forum?id=cbDEAfoilt&noteId=iIBvgKa8vq) on application evidence and clarity. Preserve the training insight and test it with both quantizers under the same generator.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [TXyD](https://openreview.net/forum?id=cbDEAfoilt&noteId=zl9ULbR0po) | 60 | substantive | Identifies sequence length and architecture as confounds and challenges a visualization's utility. The sequence concern weakens after grouping. |
| [ym9y](https://openreview.net/forum?id=cbDEAfoilt&noteId=zdYSHB9LJ8) | 70 | substantive | Checks the penalty update and the passage from latent to pixel error, then distinguishes resolved and outstanding claims. Does not measure decoder sensitivity independently. |
| [uBPL](https://openreview.net/forum?id=cbDEAfoilt&noteId=aM1Ew7mqO9) | 70 | substantive | Uses the conversion ablation and reverses the authors' argument about weak metric correlation. Maintains a positive view despite limited application tests. |
| [MSjv](https://openreview.net/forum?id=cbDEAfoilt&noteId=8VDC0HKpqS) | 80 | substantive | Returns to the statistical unit of the normality test, proposes joint diagnostics and identifies a feasible continuous control. The proposed comparison still changes the generative model. |

<!-- checked pages=1-28 reviews=all discussion=all -->
