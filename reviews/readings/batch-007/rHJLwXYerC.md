# HyperQuant: A Near-Entropy-Optimal Lattice Quantization Pipeline for Large Language and Diffusion Models
Coverage | Paper: archived extracted text pp. 1–38 of 38 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=rHJLwXYerC) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=rHJLwXYerC&noteId=9HHX2HscE8)

## Which improvement is worth paying to decode?

The authors want one code for offline weights and online KV vectors without calibration examples from the target model. [Sections 2–3, pp. 3–5](https://openreview.net/pdf?id=rHJLwXYerC#page=4) rotate and normalize tiles, round to a lattice point, remove deterministic redundancy implied by lattice membership, map signed symbols to nonnegative integers and Rice-code the result. Decoding reverses the lossless steps and optionally casts for matrix multiplication. [Table 5](https://openreview.net/pdf?id=rHJLwXYerC#page=15) gives the E8 strip saving of one bit per scalar in the integer representation. That saving, the entropy of a learned codebook's indices and the quality gained from choosing higher-dimensional cells are three different quantities.

[Appendices D.2–D.3](https://openreview.net/pdf?id=rHJLwXYerC#page=17) check a synthetic Gaussian rate calibration against sphere samples and 872 million rotated Llama weight scalars. This is evidence that the approximation works in the tested settings. [Appendix F.4](https://openreview.net/pdf?id=rHJLwXYerC#page=36) invokes a high-resolution limit and reports finite discrepancies up to about 0.02 bits per scalar between marginal entropy and a lattice ideal, with signs changing. Its equation 10 distinguishes summed marginal from joint entropy. Matching an asymptotic reference to that precision does not independently bound the residual dependence at every rate. [Appendix D.4](https://openreview.net/pdf?id=rHJLwXYerC#page=19) explicitly distrusts its own low-SNR Rice calibration for some larger-dimensional controls.

## Read the three experiments separately

1. **Weights.** [Table 17, p. 24](https://openreview.net/pdf?id=rHJLwXYerC#page=24) gives paired WikiText-2 perplexity gaps on Llama 3.1 8B of 0.934 ± 0.072 at three bits and 0.127 ± 0.066 at four bits across four sign seeds. These compare E8 to two-dimensional HIGGS. The ratios 13.0 and 1.9 are mean divided by the reported standard deviation despite a reference to standard error in the prose. [Table 18](https://openreview.net/pdf?id=rHJLwXYerC#page=24) matches dimension by switching to A2 and uses a slope conversion to attribute 0.75 of 1.11 dB at four bits to coding slack. The split is an estimate. [Table 10](https://openreview.net/pdf?id=rHJLwXYerC#page=18) measures gaps of 0.77 and 0.28 dB at three bits for matched dimensions two and four. There is no corresponding eight-dimensional test at the default rate.
2. **KV.** [Tables 22–23](https://openreview.net/pdf?id=rHJLwXYerC#page=28) compare implementations in one Qwen 4,096-token harness. At nominal two bits with the same QJL rotation, the WikiText-2 degradation with a 32-token exact window is 15.4% versus TurboQuant's 14.9%. Without the window it is 49.6% versus 77.2%. Seed counts differ across window conditions. The windowed C4 result favors TurboQuant, 12.913 versus 12.642 perplexity. Rotation-free HyperQuant reaches 12.297 at a lower effective rate. [Appendix E](https://openreview.net/pdf?id=rHJLwXYerC#page=32) gives unbiased inner products for fixed vectors averaged over ideal independent dither. The deployed sampler check pools signed errors over queries, which can hide conditional biases. Softmax also changes the target. In [Table 7](https://openreview.net/pdf?id=rHJLwXYerC#page=17) QJL without dither wins on Llama at two bits.
3. **Video.** [Table 12](https://openreview.net/pdf?id=rHJLwXYerC#page=20) reports 32 paired prompts at fixed seeds, with INT8 casting ahead of FP8 on PSNR, SSIM and LPIPS. This checks fidelity to a particular BF16 generation. The no-visible-artifacts judgment remains an inspection claim.

## What the reviewers would need to change their minds

- [mevr](https://openreview.net/forum?id=rHJLwXYerC&noteId=DVTK4ZZ61f) values the common codec and parallel decoder while explicitly qualifying confidence in the math. The reviewer asks for a worked encode/decode example, larger batches, optimized quantized baselines and real tiled attention. [Tables 13–15](https://openreview.net/pdf?id=rHJLwXYerC#page=21) separate measured weight residency of 14.96 to 5.29 GiB from a projected 3.79× KV encoding ratio. Parallel weights-only decode achieves 20.6–21.3 versus BF16 39.5 tokens/s in the same run.
- [y3we](https://openreview.net/forum?id=rHJLwXYerC&noteId=q1Cf0WsW0f) credits the controlled comparisons but asks whether the tested cache ever stays compressed. [Appendix G](https://openreview.net/pdf?id=rHJLwXYerC#page=37) says attention always receives dequantized BF16. The windowless TurboQuant reproduction gives +77.2% versus the cited +63.0%. [Tables 24–25](https://openreview.net/pdf?id=rHJLwXYerC#page=29) check synthetic fidelity and allocation. They leave downstream discrepancies, including differences in how V is encoded, unresolved.
- [yiKk](https://openreview.net/forum?id=rHJLwXYerC&noteId=Ot13Yr1VK9) asks whether the smaller four-bit benefit warrants variable-length decoding, how much comes from the competing implementation's dimension limit, and whether fusion can remove the slowdown. [Appendices D.8 and G](https://openreview.net/pdf?id=rHJLwXYerC#page=22) give about 60 microseconds per isolated activation rotation. Summing over 224 sites yields a hypothetical 13.4 ms inside the measured path. No per-site fusion benefit was measured.

[The chair](https://openreview.net/forum?id=rHJLwXYerC&noteId=zDr3qSRNH1) cites substantial rebuttal experiments. The archived thread contains no author responses, so attributing specific experiments to that exchange would be speculative.

**Textbook correction.** Compare rates against real memory limits. Fix the GPU budget and quality floor, let each method admit its largest batch and context, and measure completed requests per second including offsets, temporary decoded tiles, exact windows and online encoding. A slower decoder can still win when its smaller footprint avoids offloading. No such crossover is demonstrated here.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [mevr](https://openreview.net/forum?id=rHJLwXYerC&noteId=DVTK4ZZ61f) | 60 | substantive | Asks for an executable coding example and identifies limits of their own mathematical assessment. No independent decoding reported. |
| [y3we](https://openreview.net/forum?id=rHJLwXYerC&noteId=q1Cf0WsW0f) | 70 | substantive | Checks which representation attention actually consumes and whether compressed residence is measured. The appendix directly bears on this. |
| [yiKk](https://openreview.net/forum?id=rHJLwXYerC&noteId=Ot13Yr1VK9) | 70 | substantive | Separates lower gain at four bits from a competing implementation's dimension limit and asks whether the decoding cost pays. |

<!-- checked pages=1-38 reviews=all discussion=all -->
