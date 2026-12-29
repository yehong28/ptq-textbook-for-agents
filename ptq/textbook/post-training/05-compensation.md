# Low-rank error compensation

## Core

- [ZeroQuant-V2 (2023)](https://arxiv.org/abs/2303.08302) — Low-rank compensation keeps a compressed matrix and restores part of what its quantizer lost. The singular spectrum of the residual gives an explicit answer to how much squared weight error an additional rank can remove. · [Related code comparison](../../repository-walkthroughs/core/2303.08302.md)

- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — The quantized matrix can change in response to its correction. Alternate the low-bit approximation and the low-rank approximation. The decomposition before task training is a PTQ algorithm in its own right. · [Repository walkthrough](../../repository-walkthroughs/196-LoftQ.md)

- [QERA (2024)](https://arxiv.org/abs/2410.06040) — Formulates correction in terms of expected layer-output error. This gives a closed-form reference for comparing practical approximations that ignore input correlations or use cheaper scaling statistics. · [Repository walkthrough](../../preview-eight-new-prompt/QERA.md)

## Methods

### Change the metric used to fit the correction

- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Its data-aware decomposition weights the approximation by a Fisher estimate. In a PTQ comparison, score the decomposed weights before updating any adapter so that optimization on task labels cannot mask a poor factorization.

- [LQER (2024)](https://arxiv.org/abs/2402.02446) — Uses activation-derived rescaling to reshape the spectrum of the weight error. The rescaled residual may admit a much better truncated approximation at fixed rank.

- [EoRA (2024)](https://arxiv.org/abs/2410.21271) — Builds an eigenspace-based correction using calibration activations and no subsequent task training. Check transfer across input distributions before treating an activation-weighted fit as a general repair.

- [Align, Then Correct (2026)](https://arxiv.org/abs/2610.08164) — Aligns outputs under a Fisher-weighted asymmetric objective, then collects statistics again for a rank-constrained first-order correction. The second estimate measures an already changed model.

### Decide which signal to protect before rounding

- [QLLM (2023)](https://arxiv.org/abs/2310.08041) — Reassembles activation channels and learns a small low-rank correction. Separate how much the transformation prevents from how much the auxiliary weights repair.

- [ResQ (2024)](https://arxiv.org/abs/2412.14363) — Protects a principal subspace of the activations at higher precision. It gives a useful comparison against protecting singular directions of the weight error at an equal number of auxiliary bits.

- [ODLRI (2025)](https://arxiv.org/abs/2506.02077) — Initializes the low-rank component to represent activation-sensitive weights. This assigns the two components different roles before they compete to explain the same residual.

- [Preserve-Then-Quantize (2026)](https://arxiv.org/abs/2602.02001) — Allocates some rank to the leading activation-scaled directions before quantization and reserves the rest for repair. The split itself becomes an optimization variable.

### Correct errors that arise at the input

- [QEP (2025)](https://arxiv.org/abs/2504.09629) — An earlier quantized layer changes the input on which a correction must work. Its propagated-error objective supplies a comparison with unconstrained compensation folded into the main matrix.

- [ResCom (2026)](https://arxiv.org/abs/2610.35955) — Feeds the activation rounding residual into a low-rank correction. This addresses a varying input-dependent signal that a constant approximation to the weight residual may fail to capture.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p5)

[LPLR](../../../output/main-conference.html#paper-Q334) · [REx](../../../output/main-conference.html#paper-Q344) · [CALDERA](../../../output/main-conference.html#paper-Q384) · [LQER](../../../output/main-conference.html#paper-Q090) · [Preserve-Then-Quantize](../../../output/main-conference.html#paper-Q162) · [TwinQuant](../../../output/main-conference.html#paper-Q230)

### Manuscript studies

#### I.5.1 · Matrix Compression via Randomized Low Rank and Low Precision Factorization

**NeurIPS 2023 · #334** · Rajarshi Saha, Varun Srivastava, Mert Pilanci

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3bf4b55960aaa23553cd2a6bdc6e1b57-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=4) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=8)

A low-rank approximation writes each column of a large matrix as a weighted sum of a smaller set of basis vectors. The authors quantize both the basis and the coefficients needed to reconstruct those columns. They obtain the basis either with randomized projections or with a singular value decomposition.

The randomized version multiplies the original matrix by a narrower matrix of Gaussian entries. It rounds that sketch first, then solves a least-squares problem for the coefficients using the rounded sketch as the design matrix. Only after fitting does it round the coefficients. In the SVD experiments the authors also apply a Gaussian transformation to the leading left singular vectors before quantizing this basis.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=1) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=8)

The LLaMA experiment compares both factorizations with direct rounding of the weight matrices. The evaluation reports relative Frobenius error by layer and its mean across matrices. A separate retrieval experiment compresses BERT embeddings.

The language-model experiment applies the procedure to two-dimensional weight tensors and leaves the other tensors unchanged. Figure 2 keeps the matrices in network order. Table 8 reports the mean and standard deviation across matrices, with direct rounding fixed at four bits while the pair of factors uses either eight bits each or four bits each.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=1) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=8)

With four bits for both factors and the directly rounded baseline, mean relative Frobenius errors are 0.548 for LPLR, 0.540 for LPLR-SVD and 0.836 for direct quantization. The authors identify individual layers where direct rounding has lower error (Table 8 and Figure 2).

##### From the paper  ·  [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=10)

> “there are outliers where naïve quant. is the better choice.”

##### Our interpretation of the idea

A matrix approximation can reproduce most entries closely yet distort the directions that occur most frequently in language inputs. The occasional layers where direct rounding wins also suggest that a single rank choice may waste bits. I would compare output errors on held-out activations at equal total storage, including both factors, before using the mean matrix error to select a method.

#### I.5.2 · REx: Data-Free Residual Quantization Error Expansion

**NeurIPS 2023 · #344** · Edouard YVINEC, Arnaud Dapogny, Matthieu Cord, Kevin Bailly

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c96b559340daa7bb29f56ccfbbc9c2f-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=1) · [p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=5) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=7)

REx expands a weight approximation into a sum of terms that can each use the device’s low-precision arithmetic. After the first quantization, it subtracts the approximation from the original weights, quantizes the difference and adds the resulting correction to the computation. The authors restrict corrections to selected groups to vary the additional work.

The general algorithm keeps an accumulated reconstruction for each layer. At each order it quantizes the difference still outstanding, masks the selected neurons and adds the decoded contribution to the running reconstruction. A later order can revisit a previously omitted neuron. For OPT the authors specialize this procedure to weight outliers, encoding their correction with binary weights and 16-bit activations. They report over 99.8% sparsity for this correction.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=7)

The authors apply this expansion to several base quantizers without calibration data. On OPT-13B they compare seven task scores before and after expansion with four-bit weights and 16-bit activations.

Table 3 pairs each of DFQ, SQuant and PowerQuant with its own expanded version and includes an uncompressed OPT reference. The mean covers HellaSwag, OpenBookQA, ARC Easy and Challenge, WinoGrande, PIQA and BoolQ. Each ARC split contributes a separate score. The original model averages 54.61 across the same seven rows.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=7)

Adding REx to W4A16 PowerQuant on OPT-13B raises the reported seven-task mean from 54.38 to 54.81 but lowers BoolQ from 70.43 to 69.45 and HellaSwag from 51.29 to 50.98. With DFQ the mean rises from 51.47 to 53.76 (Table 3).

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c96b559340daa7bb29f56ccfbbc9c2f-Paper-Conference.pdf#page=1)

> “REx enables better trade-offs (in terms of accuracy given any target bit-width) on both convnets and transformers”

##### Our interpretation of the idea

A correction selected by weight error may help most where the initial approximation left large mistakes. If the base quantizer already protects the directions most used by the model, further reductions in weight error may change few answers or flip some correct ones. I would compare the two base methods at matched correction cost and report paired changes on individual examples.

#### I.5.3 · Compressing Large Language Models using Low Rank and Low Precision Decomposition

**NeurIPS 2024 · #384** · Rajarshi Saha, Naomi Sagan, Varun Srivastava, Andrea J. Goldsmith, Mert Pilanci

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a20e8451ffb07ad25282c21945ad4f19-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=1) · [pp. 3–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=3) · [pp. 7–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)

CALDERA approximates a layer by adding a correction to a two-bit weight matrix. The correction is the product of two narrower matrices. The authors fit the main matrix and correction to reproduce the layer’s outputs on calibration inputs and quantize both factors of the correction.

The authors minimize the difference between the original and compressed linear layer on sample activations. With the correction fixed, the main quantizer approximates the weights left after subtracting that correction. With the main matrix fixed, the factors approximate its residual. Their product has the same shape as the original weight matrix, but each factor has only as many columns or rows as the chosen rank. Both factors have their own precision setting.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=1) · [pp. 7–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)

Table 6 keeps the rank of the correction at 64 and the main matrix at two bits. The authors switch both factors from 16 to four bits and time generation on an A10G with batch size one and one token per decoding step.

Each call in the timing test supplies one token for a single sequence. Table 6 also reports the original FP16 model at 31.75 tokens per second. The paper gives a separate 70B measurement and notes that the uncompressed 70B reference exceeds the A10G’s 24 GiB memory. All comparisons below use the 7B rows.

##### Reported results  ·  [pp. 7–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)

For the Llama 2 7B rank-64 correction on A10G, reducing both factors from 16 to 4 bits lowers decode throughput from 61.68 to 46.29 tokens/s. The 2-bit main matrix is fixed. The authors identify factor decoding and kernel fusion as implementation costs.

##### From the paper  ·  [p. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=10)

> “CALDERA used QuIP#'s lattice dequantizers for the low-rank factors as well, adding to the compute overhead.”

##### Our interpretation of the idea

Our prior would be to compress the correction too, because reading weights is expensive at batch size one. Here that decision adds a decoding step. The result can change with kernel fusion or a different implementation of the lookup. We give weight to the measured throughput for this particular GPU and hesitate to treat the slowdown as an inherent property of low-rank corrections.

#### I.5.4 · LQER: Low-Rank Quantization Error Reconstruction for LLMs

**ICML 2024 · #090** · Cheng Zhang, Jianyi Cheng, George Anthony Constantinides, Yiren Zhao

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf) · [Proceedings](https://proceedings.mlr.press/v235/zhang24j.html) · [OpenReview](https://openreview.net/forum?id=dh8k41g775)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=4) · [p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12) · [pp. 15–16](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=15)

LQER approximates the difference between the original weights and their quantized values with two thin matrices. It keeps these higher-precision factors separate at inference and adds their contribution to the low-precision matrix product. The evaluation also revisits how an existing quantizer was scored across tasks.

The basic reconstruction takes the leading singular vectors and singular values of the matrix of weight errors. In the activation-aware version, calibration supplies one multiplier per input channel. The authors average absolute activations over tokens within each sample and take the maximum across samples. They rescale the error rows before the decomposition and absorb the inverse scaling into the resulting low-rank factors.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=7) · [p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12) · [pp. 15–16](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=15)

For OmniQuant, the authors use released parameters and the official implementation to evaluate WikiText-2 perplexity and six downstream tasks. They distinguish their own replication from an estimate that substitutes full-precision scores for the two tasks missing in the original LLaMA comparison.

The six columns comprise ARC Easy and Challenge, LAMBADA, PIQA, BoolQ and OpenBookQA. Each contributes equally to the mean accuracy, with perplexity reported separately. The appendix provides individual percentages for each checkpoint, including the OPT family on which the authors report successful reproduction of OmniQuant.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=7) · [p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12) · [pp. 15–16](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=15)

In LQER's replication of W6A6 OmniQuant, Table 4 gives six-task accuracy of 47.0% versus 63.2% FP16 on LLaMA-7B and 48.2% versus 65.0% on 13B. Appendix Tables 14–15 swap the size labels for these pairs. Both report 0% on LAMBADA, absent from the original OmniQuant evaluation.

##### From the paper  ·  [p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12)

> “the LLaMA models quantized by OmniQuant have obvious performance degradation on downstream tasks”

##### Our interpretation of the idea

A calibration procedure optimized on one corpus can preserve its average likelihood while changing which final word receives the highest score on another task. The zero on LAMBADA also warrants checking tokenization and evaluation settings. Repeating calibration on another corpus with an unchanged evaluation pipeline would help distinguish corpus specialization from an implementation issue.

#### I.5.5 · Preserve-Then-Quantize: Balancing Rank Budgets for Quantization Error Reconstruction in LLMs

**ICML 2026 · #162** · Yoonjun Cho, Dongjae Jeon, Soeun Kim, Moongyu Jeon, Albert No

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf) · [Proceedings](https://proceedings.mlr.press/v306/cho26e.html) · [OpenReview](https://openreview.net/forum?id=FHJdLypBf3)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5)

A low-rank correction adds a product of two thin matrices to the rounded weights. The number of columns in the first factor limits the number of independent directions it can restore. Structured Residual Reconstruction reserves part of that budget for the leading singular directions of the original matrix. It quantizes only the remainder and uses the remaining rank to repair errors introduced there.

Before rounding, the authors sample a matrix with entries uniform between −1 and 1 as a proxy for the unknown error. For each possible rank split they evaluate a product of spectral tail terms for the scaled weight and the scaled proxy. After choosing the split, they replace the proxy with the measured quantization error for the second decomposition and concatenate both pairs of factors.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=6)

The authors apply this allocation to three error-reconstruction methods at total ranks of 32 and 64, evaluate six models on WikiText-2 and report the split method’s mean and standard deviation over three seeds.

The paired rows apply the split to LQER, QERA-approx and QERA-exact. For each checkpoint, Table 1 also supplies BF16 perplexity and a weight-only baseline with no reconstruction at 3.25 effective bits. The model series includes TinyLlama 1.1B through Llama 3.1 70B. Evaluation uses lm-eval.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=6)

In Table 1 with three-bit MXINT on Llama 3.1 8B, using all 64 correction dimensions for QERA-exact yielded 11.00 WikiText-2 perplexity. Reserving some of those dimensions to preserve leading directions before quantization reached 10.78. Gemma-2 2B moved from 19.36 to 18.30.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=1)

> “preserves the top-k singular subspace of the activation-scaled weight before quantization, quantizes only the residual”

##### Our interpretation of the idea

The best rank-limited repair of an already rounded matrix may use much of its capacity rebuilding directions that could have been set aside exactly beforehand. Preserving those directions changes which remainder gets quantized. This makes the initial decomposition part of the optimization, even when the later reconstruction solver is exact for the residual it receives.

#### I.5.6 · TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization

**ICML 2026 · #230** · Haodong Wang, Junjie Liu, Zicong Hong, Qianli Liu, Jian Lin, Song Guo, Xu Chen

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf) · [Proceedings](https://proceedings.mlr.press/v306/wang26el.html) · [OpenReview](https://openreview.net/forum?id=ahYRAjx7UG)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=7)

A singular value decomposition separates the strongest directions in a weight matrix from a remainder. A compressed layer can then compute a narrow correction alongside the larger low-precision product. TwinQuant learns transformations for both parts together using the error that remains after quantization. The rank determines the number of directions the correction can carry.

Both the low-rank and residual branches use four-bit quantization in the decomposition study. The optimization constrains two shared changes of basis to be orthogonal. Inside the factorization, a separate invertible map can also scale and shear the internal coordinates. Its inverse appears in the paired factor, preserving the pre-quantization product while changing which values are rounded.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=7)

The authors compare direct quantization, singular value decomposition alone, fixed Hadamard transformations and the learned procedure. A separate sweep increases the rank of the correction and measures accuracy, memory overhead and decoding latency.

Table 2 measures ranks 32, 64, 128 and 256. The first two give WikiText perplexities of 11.3 and 10.5, followed by 9.4 and 9.3 at the higher ranks. Figure 6 and the accompanying text report the additional memory and latency attributable to the low-rank computation on the first hardware configuration.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=7)

Llama 3 8B W4A4 zero-shot accuracy rose from 41.7 to 61.1 with decomposition, 64.9 with fixed transforms and 70.9 with TwinQuant (Table 3). Raising rank from 128 to 256 added 0.2 points and raised memory and latency overheads from 4.9% and 4.3% to 9.9% and 8.7% (Table 2 and Figure 6).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26el/wang26el.pdf#page=7)

> “larger ranks beyond 128 are not cost-effective, since the extra computation and storage bring negligible quality gains.”

##### Our interpretation of the idea

A decomposition that captures more of the original matrix’s energy may leave a residual that is still difficult to round. Improving the coordinates of both parts can therefore have a different payoff from simply adding directions to the low-rank branch. The rank sweep places the small additional accuracy gain alongside the extra work needed for every prediction.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A low-rank side matrix can lose on both rate and quality

Reconstructing the residual should recover information missing from four-bit weights. In [LQER, ICML 2024, Tables 2–3](https://proceedings.mlr.press/v235/zhang24j.html), a scaled low-rank correction improves W4A8 LLaMA-7B from 6.17 to 5.89 perplexity against plain MXINT. But in the separate weight-only comparison across nine models, L²QER-INT costs 4.3 average weight bits for a mean perplexity penalty of 0.11. AWQ costs 4.1 for a penalty of 0.09. The paper’s arithmetic circuit area estimate favors L²QER-INT.

**Decision.** Price the side matrix against spending those bytes on the base grid. Measure the actual target device. The reported area estimates describe processing elements, so they cannot establish GPU latency.

### What must a repair layer be able to see?

[ResCom: Activation Residual Compensation for Large Language Model Quantization](https://openreview.net/pdf?id=KzeQR3Rqgi)

A four-bit matrix multiplication has just finished. Its inputs have already been rounded, so it would be convenient to reuse them for a small correction on the side. If the model makes a recurring mistake, we might learn to predict it from the rounded values during calibration and then subtract it each time the model runs. The difficulty is deciding how late in the calculation the correction can still get the information it needs.

Take a grid on which 0.8 and 1.2 both round to 1. Suppose the weight multiplying that input is 5. The rounded calculation gives 5 in both cases, but the two desired results are 4 and 6. One token needs a correction of −1 and the other needs +1. If everything else the correction sees is identical, even an arbitrarily large network must give the same answer for both. It could learn a useful average if, say, 0.8 was much more common. It could also use clues in other channels. What it cannot do is recover the missing distinction from the shared value of 1.

Just before the original activation is discarded, both numbers are available. Subtracting the rounded value from the original gives −0.2 or +0.2. This difference is the **rounding residual**. Multiplying it by 5 gives exactly the missing contribution to the output. The residual changes with every token, so we have to collect it when we process that token. Looking at a million examples during calibration cannot tell us which side of 1 the next input will land on.

For a whole layer, the exact version of this trick would require another multiplication by the full weight matrix. ResCom tries to get by with two much smaller multiplications. The first reduces the residual vector to 32 numbers. The second expands those numbers into a correction for every output channel. This is what rank 32 buys here. Thousands of output corrections can vary from token to token, but all have to be built from the same 32 numbers.

The authors fit those two matrices on 128 WikiText-2 windows of 2,048 tokens each. To get a target for the fit, they apply the same frozen SERQ layer to the original and rounded inputs and take the difference. Holding the weights fixed isolates the part of the error due to activation rounding. The fit can then reserve space for a small residual that the layer amplifies strongly, even if other residuals are larger at the input.

The most revealing experiment kept the target, fitting rule and rank fixed at the query, key, value and output projections in attention. The authors refitted the correction three times, changing only what it could observe at inference.

**Primary benchmark** · Perplexity · Recover next-token quality on WikiText-2 after both weights and activations have been compressed. Lower perplexity is better.

**Secondary checks** · Generalization to C4, MMLU knowledge and GSM8K arithmetic, along with the storage cost of the repair.

**Model and memory** · Llama-3-8B with four-bit weights and activations. The authors changed the input to the same rank-32 repair branch, keeping its capacity and location fixed.

| Input to the repair | WikiText-2 perplexity ↓ |
| --- | ---: |
| No repair | 7.7077 |
| Rounded activation | 8.327 |
| Original activation | 7.242 |
| Difference lost to rounding | 7.147 |

Feeding the repair only the rounded input made the model **worse than leaving it alone**. That outcome goes beyond what the rounding example proves. Failing to recover a distinction might simply have left perplexity unchanged. Here even increasing the rank from 8 to 256 took the rounded-input result from 8.210 to 8.417, while the residual-based result improved from 7.203 to 7.085. The same ordering held on Mistral-7B at rank 32, though the differences were smaller. Its perplexity started at 5.663, rose to 5.787 with the rounded input and fell to 5.617 with the residual.

The original, unrounded input is an important control. On Llama at rank 32 it recovered about **83% of the perplexity reduction** achieved by the residual. Why might the residual still help? In our example the desired correction climbs toward zero as the input approaches 1 from below, then becomes positive above 1. At the next rounding boundary it jumps back down. A linear map of the original input cannot trace that repeated rise and jump. Subtracting the rounded value performs that nonlinear step before the small matrices ever see the data.

**How should the model spend the extra memory?**

A simpler repair can keep the residuals of a few individual channels and restore their contributions directly. A good candidate is a channel that both loses a lot to rounding and has large weights connecting it to the outputs. The authors ranked channels by multiplying those two quantities in squared units. A reviewer noticed that this approach had already edged out the learned rank-32 matrices in the paper.

> “The evidence therefore supports **the usefulness of residual information** more strongly than the additional value of the particular low-rank construction”
>
> [Reviewer wXch · Official review](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=AZypvE58sO) · On what the repair branch learns

The authors went back to the storage calculation. Their original comparison counted coefficients, overlooking the fact that a list of selected channels has to store the channel numbers too. After charging for those indices, the channel repair came within 56 bytes of the **105.25 MiB** used by the FP32 rank-32 repair. Its perplexity was 7.1366, compared with 7.1465 for the learned matrices. The difference was statistically inconclusive. Four ways of fitting the matrices, including versions that omitted centering or the penalty on large coefficients, also landed within 0.007 perplexity of each other.

The authors narrowed their claim accordingly. There is good evidence here for taking the residual while it is available. Whether to combine it into 32 learned quantities or keep selected channels is still an engineering choice. The matrices have a predictable size and need no channel indices. Both designs need access to values that an implementation optimized for low-bit multiplication might otherwise discard immediately. The storage comparison alone cannot tell us how much time moving those values will cost.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=KzeQR3Rqgi) · [Input comparison](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=0vOFRsFNWw) · [Equal storage](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=4LeE7cxbKi)

## Future work

### Does a residual have a stable effective rank across domains?

QERA gives an optimum for a chosen input distribution. Fit separate corrections on code, dialogue and mathematics. Compare their principal angles, then evaluate every correction on every domain. A flat transfer curve despite large angles would mean that many subspaces are functionally interchangeable. Test whether a common subspace selected by worst-domain error can match separate corrections at a smaller total rank.

### Can a rank budget be assigned to paths through a block?

Two adjacent projections may each exhibit a large residual that the other already cancels. Compare allocating one rank at a time by a matrix’s own singular spectrum with allocating it by reduction in the final residual-stream error. Refit downstream corrections after each addition. On small blocks, enumerate allocations to separate poor scoring from a failure of greedy allocation itself.

### When is preserving a direction better than repairing it?

Structured Residual Reconstruction already splits the rank before and after quantization. The remaining question is whether one can predict the right split without trying every value. Measure how removing a leading singular direction changes the distribution of group maxima. A direction with moderate energy might improve many neighboring codes. Test whether this spillover predicts the best split beyond the singular values alone.

### Can a correction survive being quantized itself?

Most rank arguments assume that the two factors retain adequate precision. Insert an invertible change of basis between them and its inverse on the other side. The product is unchanged before rounding. Optimize this basis for factor quantization and test it against spending the same bytes on fewer, wider columns. A win confined to the calibration domain would suggest overfitting the representation of the repair.

### Which corrections can be absorbed into the original codes?

Given a fitted low-rank product, search a small neighborhood of each affected group’s legal codes and scales. Score candidates against the corrected output, then discard the product entirely. Compare with direct optimization of the same output objective from the original grid. If equally expensive direct search wins, the factorization offered no useful intermediate direction for a fixed-format model.

### Is a second correction using fresh information?

Align, Then Correct takes new statistics after applying its first solution. Run a second solve with old statistics, with fresh activations only and with both fresh activations and gradients. Give a one-pass fit the same total rank and observations. A benefit from fresh gradients only when the first step is large would motivate an adaptive rule based on the actual displacement of the output distribution.

### Can the error from rounded activations be predicted from their codes?

ResCom can directly observe a rounding residual during conversion. Ask how much of the same correction is recoverable from the code, scale and neighboring groups alone. Estimate the conditional residual on training inputs, then compute the unrecoverable conditional variance on fresh inputs. A large remaining variance in directions amplified by the weight matrix would set a limit on any predictor using those observables.

### Should different heads share the same correction directions?

A common input creates an opportunity to share a right factor across query, key and value projections. Compare a stacked factorization, separate factors and a shared subspace with private extensions. Match total scalar count. Compare attention outputs as well as projection errors. An apparent saving in rank may be an artifact of repairing the largest matrix at the expense of a small but sensitive head.

### How much covariance estimation does a low-rank repair need?

The exact activation-weighted optimum can be fragile when the number of independent examples is smaller than the input dimension. Estimate a shrinkage path from diagonal scaling to full covariance. Compare the rank order of candidate corrections on fresh documents. A useful stopping statistic is the stability of the selected subspace across resamples, especially when the residual spectrum has no clear gap.

### Can a frozen repair generalize across neighboring checkpoints?

Quantize two nearby checkpoints independently with identical settings, then exchange their corrections. Relate the loss to changes in scale boundaries, code assignments and activation subspaces. Repeat with shared scales to separate discretization jumps from changes in the underlying weights. If the right factors transfer but the left factors fail, one could reuse the expensive subspace estimate and only refit coordinates.
