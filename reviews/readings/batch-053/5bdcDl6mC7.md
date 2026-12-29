# Distribution-Aware Diffusion Model Quantization via Distortion Minimization

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=5bdcDl6mC7#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=5bdcDl6mC7) · [Chair](https://openreview.net/forum?id=5bdcDl6mC7&noteId=XdExhAgnIY) · [Reject](https://openreview.net/forum?id=5bdcDl6mC7&noteId=SRQS7BCWIk)

## Can one common price find the best assignment of bits?

Different denoising steps have different activation distributions. The authors divide 1,000 steps into ten groups and, inside each group, evaluate how much changing one layer’s weights or activations at a time distorts the network output. Under a combined size budget they seek the lowest sum of those distortions. Algorithm 1 builds the curves using forward passes. Algorithm 2 scans the curves at a common slope (pp. 17–18). There are two distinct opportunities for the optimum to go missing.

First, Eqs. 7–12 linearize network output and drop cross terms in expected squared error under independent centered perturbations. They do not establish exact separability of the actual objective in Eq. 3. That expression includes output-dependent normalization and appears to **add similarity** where minimizing a distance would require a sign change. A simple identity test would give a similarity term of one when both inputs agree. Table 3 shows some value to the combined metric on CIFAR-10 at six bits (FID 3.42 to 3.37) but a reversal at eight (3.13 to 3.16).

Second, [STQM](https://openreview.net/forum?id=5bdcDl6mC7&noteId=imHmuKKEB2) asks why differentiating discrete sizes should work. The [answer](https://openreview.net/forum?id=5bdcDl6mC7&noteId=eQXc59yTkB) restates continuous stationarity. Consider one layer with (size, distortion) choices (1, 4), (2, 3), (3, 0). At budget two the middle choice is optimal. Minimizing distortion plus price times size selects it over the first only at prices ≤ 1, and over the last only at prices ≥ 3. Even an exhaustive price sweep misses it. The [added pseudocode](https://openreview.net/forum?id=5bdcDl6mC7&noteId=7gyGKmFMro) makes this limitation testable. Its O(KMN) scan is linear in layers at fixed numbers of prices and widths, excluding curve construction.

## An ablation that cannot be joined to the main result

[9DVu](https://openreview.net/forum?id=5bdcDl6mC7&noteId=4tVqm4E1Ou) asks how groups are formed, why use SSIM instead of PSNR and whether human judgments support image quality. The [answer](https://openreview.net/forum?id=5bdcDl6mC7&noteId=remrZJ8tTQ) explains PSNR’s dependence on MSE and supplies samples and an equal-group comparison. CIFAR-10 six-bit FID improves from 74.46 to 66.39 going from two to ten groups (Table 5). Table 1 reports **3.37**. The [reply to STQM](https://openreview.net/forum?id=5bdcDl6mC7&noteId=2ZV0OrcPNg) confirms ten groups as default and reverses the DDPM/DDIM dataset mapping from §4.2. Establish the exact checkpoint, sampler, sample count and reference statistics before attributing the main result to grouping.

[pc5T](https://openreview.net/forum?id=5bdcDl6mC7&noteId=Ak4y8EyoQl) separates model storage from activation cost and asks whether four bits means a ceiling. [Actual layer samples](https://openreview.net/forum?id=5bdcDl6mC7&noteId=mXgDlzapj9) span one to ten bits. The [average-budget clarification and weight-only run](https://openreview.net/forum?id=5bdcDl6mC7&noteId=Y8xHIVj732) show that keeping activations full precision barely rescues CIFAR-10 at four bits (33.03 to 32.27). [The authors](https://openreview.net/forum?id=5bdcDl6mC7&noteId=6SBrzNrYhM) distinguish distributional FID from individual artifacts but supply no runtime comparison. [pc5T updates](https://openreview.net/forum?id=5bdcDl6mC7&noteId=ESSkURq88T) while still asking for [promised ImageNet FID](https://openreview.net/forum?id=5bdcDl6mC7&noteId=b52a8LIk0W).

[KDiN](https://openreview.net/forum?id=5bdcDl6mC7&noteId=cktSxSK2ec) connects grouping, mixed precision and missing low-bit competitors. The [qualitative comparison](https://openreview.net/forum?id=5bdcDl6mC7&noteId=pqpjpp0BcO), [four-bit table](https://openreview.net/forum?id=5bdcDl6mC7&noteId=XoyKgTKFFO) and [recap](https://openreview.net/forum?id=5bdcDl6mC7&noteId=9r9HkTGtFf) leave MixDQ and BitsFusion unmatched on task and budget. The [chair rejects](https://openreview.net/forum?id=5bdcDl6mC7&noteId=XdExhAgnIY) over evaluation scale and fairness. The most useful next baseline is an exact discrete search on a small subset with identical curves, followed by measuring true joint distortion. That separates optimization error from a faulty approximation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [STQM](https://openreview.net/forum?id=5bdcDl6mC7&noteId=imHmuKKEB2) | 70 | substantive | Separates the discrete derivative issue from the runtime claim and requests actual allocations. The review does not exhibit a failing allocation. |
| [pc5T](https://openreview.net/forum?id=5bdcDl6mC7&noteId=Ak4y8EyoQl) | 70 | substantive | Distinguishes mean precision, peak precision and separate budgets. Follows up on the difference between samples and quantitative transfer. Leaves the distortion proof unexamined. |
| [9DVu](https://openreview.net/forum?id=5bdcDl6mC7&noteId=4tVqm4E1Ou) | 60 | mixed | Obtains the group-count experiment and asks about perceptual quality. Does not reconcile the large FID discrepancy. |
| [KDiN](https://openreview.net/forum?id=5bdcDl6mC7&noteId=cktSxSK2ec) | 60 | mixed | Separates temporal variation from layer variation and asks about lower precision. Headline bit rates mix distinct tasks and training regimes. |

<!-- checked pages=1-18 reviews=all discussion=all -->
