# Mixed precision and sparse exceptions

## Core

- [HAWQ-V2 (2019)](https://arxiv.org/abs/1911.03852) — Replaced a largest-eigenvalue view of layer sensitivity with an average-curvature criterion and a Pareto search over precision assignments. This is the methodological precursor to Hessian-based allocation. A trace cannot encode the direction of a particular rounding error. · [Related code comparison](../../repository-walkthroughs/core/1911.03852.md)

- [OWQ (2023)](https://arxiv.org/abs/2306.02272v4) — Combines activation curvature with trial rounding error to select weight columns for high precision and leaves them available for compensation. It establishes a structured exception baseline. A difficult column can contain only a few genuinely costly entries. · [Repository walkthrough](../../repository-walkthroughs/core/2306.02272.md)

- [SpQR (2023)](https://arxiv.org/abs/2306.03078v1) — Retains expensive individual decisions while quantizing the dense remainder and compressing group statistics. It establishes the sparse alternative to whole-column protection. The grid-fitting exclusions and final exception set can differ, and both values and indices consume space. · [Repository walkthrough](../../repository-walkthroughs/128-SpQR.md)

- [SqueezeLLM (2023)](https://arxiv.org/abs/2306.07629v4) — Combines sensitivity-weighted nonuniform clustering with a sparse component for exceptional weights. It separates the flexibility of a learned dense representation from the value of explicit exceptions. Comparing the combined method alone cannot identify which purchase mattered. · [Repository walkthrough](../../repository-walkthroughs/119-SqueezeLLM.md)

## Methods

### Refine the sensitivity estimate

- [Augmenting Hessians with Inter-Layer Dependencies (2023)](https://arxiv.org/abs/2306.04879) — Augments layerwise curvature with information about dependencies across layers. This addresses rank errors from scoring each layer in isolation. Capturing enough interactions without measuring the full network remains difficult.

- [APTQ (2024)](https://arxiv.org/abs/2402.14866v2) — Incorporates nonlinear effects of attention outputs into a second-order analysis and uses Hessian trace for mixed precision. This extends projection-level scoring. A single aggregate still averages over very different heads and tokens.

- [CPTQuant (2024)](https://arxiv.org/abs/2412.03599v1) — Compares layer selection by canonical correlations, sensitivity to sparsity and Taylor approximations. These give alternatives to one Hessian-based ordering. A response to pruning or input perturbation need not predict the effect of replacing a particular quantizer.

- [GuidedQuant (2025)](https://arxiv.org/abs/2505.07004v4) — Uses squared downstream gradients to weight input moments for groups of outputs. This produces task-sensitive reconstructions for the allocator to compare. It requires gradient data and does not by itself decide how to distribute a global bit budget.

- [MixQuant (2026)](https://arxiv.org/abs/2607.23047v2) — Averages layer distortion over sampled upstream precision configurations and calibrates on allocator-generated plans. This addresses sensitivity changes caused by the prefix of the model. Broad averaging can miss a rare but consequential combination.

### Change the granularity of protection

- [AdaDim (2023)](https://arxiv.org/abs/2309.15531v4) — Compares input-oriented and output-oriented grouping by trial reconstruction. Regrouping can isolate outliers before assigning any extra precision. The winner under independent rounding may change after compensation.

- [SliM-LLM (2024)](https://arxiv.org/abs/2405.14917v2) — Allocates bits to groups using salience and also weights the quantizer fit within each group. This distinguishes the cost of protecting an entire group from the errors of its members. The two changes need separate controls.

- [CMPQ (2024)](https://arxiv.org/abs/2410.13056v4) — Uses activation distributions to assign channel precision and supports fractional average rates. This gives a finer allocation than a layer menu. The useful increments depend on which channels must share metadata.

- [ResQ (2024)](https://arxiv.org/abs/2412.14363v2) — Protects principal directions at higher precision and rotates within the complementary subspaces. This replaces selection of individual original channels with a learned boundary between subspaces. Strong activation variance can still be weakly relevant to the final loss.

### Optimize a model-wide allocation

- [CVXQ (2024)](https://arxiv.org/abs/2409.02026v2) — Formulates weight quantization under a target model size through convex optimization. It gives a continuous optimization perspective on allocating limited representation capacity. Its implications depend on how accurately the cost model describes the allowed encodings.

- [BAQ (2025)](https://arxiv.org/abs/2506.05664v1) — Derives an explicit distortion model from Hessian proxies and obtains a continuous bit-allocation rule with an equal-loss structure. The rule clarifies marginal tradeoffs. Integer formats and discontinuous exception costs can shift the optimum.

- [Q-Palette (2025)](https://arxiv.org/abs/2509.20214v2) — Expands fractional-rate choices and uses a multiple-choice knapsack objective. This connects representation design to global allocation. An exact solution of the additive surrogate can still select a poor combination of individually good formats.

- [EvoPress (2024)](https://arxiv.org/abs/2410.14649) — Searches complete compression profiles by evolution, including quantization and sparsification. Whole-profile evaluation can capture interactions lost by additive scores. Limited validation data constrain how many competing profiles can be distinguished reliably.

- [AMQ (2025)](https://arxiv.org/abs/2509.12019v1) — Prunes the configuration space, approximates quantization and updates a quality predictor during search. This reduces the number of fully evaluated configurations. The predictor can exclude a promising combination before it receives an accurate evaluation.

### Allocate with recovery in view

- [RampQ, ICLR submission (2027)](https://openreview.net/pdf?id=IQIVM8DEHx) — Scores candidate precisions after fitting low-rank corrections. This tests whether the residual that remains after repair changes the preferred allocation. Repeating the repair for every candidate is expensive. The submission was rejected and its comparisons merit independent replication.

- [AutoQRA (2026)](https://arxiv.org/abs/2602.22268) — Searches jointly for layer bit widths and adapter ranks under mixed-precision fine-tuning. It addresses a choice that a fixed PTQ allocation hands to the trainer. Predicting the final benefit from a short training run is a separate source of error.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p8)

[Pruning vs Quantization](../../../output/main-conference.html#paper-Q353) · [JSQ](../../../output/main-conference.html#paper-Q068) · [SqueezeLLM](../../../output/main-conference.html#paper-Q073) · [ResQ](../../../output/main-conference.html#paper-Q134) · [SKIM](../../../output/main-conference.html#paper-Q094) · [SLiM](../../../output/main-conference.html#paper-Q126) · [SliM-LLM](../../../output/main-conference.html#paper-Q109) · [CoCoQuant](../../../output/main-conference.html#paper-Q168) · [QTALE](../../../output/main-conference.html#paper-Q211) · [WaterSIC](../../../output/main-conference.html#paper-Q197)

### Manuscript studies

#### I.8.1 · Pruning vs Quantization: Which is Better?

**NeurIPS 2023 · #353** · Andrey Kuzmin, Markus Nagel, Mart van Baalen, Arash Behboodi, Tijmen Blankevoort

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/c48bc80aa5d3cbbdd712d1cc107b8319-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=1) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=7) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=10)

The authors start with a trained model and reduce its size in two ways. Magnitude pruning removes weights with small absolute values. Quantization-aware training keeps all the connections but evaluates the network with rounded weights during fine-tuning.

The quantization arm learns a step size for rounding along with the weights. The pruning arm increases the fraction of weights removed gradually as fine-tuning proceeds. Where the model has batch normalization, the authors re-estimate its running statistics after training in both arms. They also run a separate comparison on parts of individual layers before fine-tuning, measuring approximation error under a storage constraint.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=1) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=7) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=10)

Table 1 assigns both methods the same model-size budget and number of fine-tuning epochs. At the smallest budget the dense model uses two-bit weights. The pruning comparison uses a smaller number of surviving weights. The language-model evaluation measures next-token perplexity, and the image classification comparison measures accuracy.

The model comparison spans seven storage budgets corresponding to dense weights at eight through two bits. OPT-350M is fine-tuned on WikiText-103, with 14.8 perplexity before compression. The original ResNet-50 gives 76.1% accuracy on ImageNet. Lower perplexity and higher classification accuracy indicate better predictions on the two tasks.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=1) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=7) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=10)

At the 2-bit size budget and equal fine-tuning epochs, OPT-350M perplexity is 19.9 with QAT versus 101.4 with magnitude pruning. The same ranking reverses on ResNet-50 at this budget (72.3 vs 74.3 accuracy).

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=1)

> “Only in some scenarios with very high compression ratio, pruning might be beneficial from an accuracy standpoint.”

##### Our interpretation of the idea

We would choose between these strategies at a specified storage budget. At the same nominal two-bit budget, preserving every connection appears much more valuable for OPT than for ResNet-50. Changing the architecture also changes the task, so we cannot identify a language-specific mechanism. A latency budget would require a separate comparison of sparse and dense kernels.

#### I.8.2 · Compressing Large Language Models by Joint Sparsification and Quantization

**ICML 2024 · #068** · Jinyang Guo, Jianyu Wu, Zining Wang, Jiaheng Liu, Ge Yang, Yifu Ding, Ruihao Gong, Haotong Qin, Xianglong Liu

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf) · [Proceedings](https://proceedings.mlr.press/v235/guo24g.html) · [OpenReview](https://openreview.net/forum?id=sCGRhnuMUJ)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=4)

JSQ scores each candidate for pruning partly by asking how wide the range of output activations would be if that weight were zero. The method combines this quantity with the importance of the weight to the original computation, then searches for adjustments to the activations before quantization.

For each candidate weight the range term uses the difference between the largest and smallest output observed in the affected channel over calibration inputs. Activation editing has a separate setting for each layer. The authors encode these choices in a vector and use simulated annealing to search over it, evaluating the compressed model after applying a candidate set of edits.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=4)

The authors compare pruning alone, quantization alone, a sequence of the two existing methods and the joint procedure on LLaMA. They report estimated multiply-accumulates, model size, WikiText perplexity and accuracy on seven tasks.

The calibration set contains 128 C4 samples with input length 2,048. Each linear layer uses the same sparsity fraction within a configuration. Table 1 averages accuracy on PIQA, BoolQ, MMLU, HellaSwag, ARC-Easy, ARC-Challenge and WinoGrande. It lists theoretical multiply-accumulates and stored model size in separate columns alongside WikiText-2 perplexity.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=6)

At 3.24 trillion theoretical MACs for LLaMA-7B, SparseGPT alone gave WikiText perplexity 5,789.33. SparseGPT plus SmoothQuant gave 11.98 and JSQ 11.04, against 9.42 uncompressed (Table 1). The sparse-only model is listed at 1.8G versus 3.5G for the combined approaches.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/guo24g/guo24g.pdf#page=7)

> “Under high compression ratio, sparsity methods like Wanda and SparseGPT collapse under most of cases”

##### Our interpretation of the idea

A pruning rule may preserve the very largest contributions because deleting them would be costly. Keeping them can then force the rounded values around them onto a coarse grid. The comparison at equal operation count tests a deployment tradeoff with different memory requirements. The sequential and joint methods offer a closer comparison because their estimated sizes also match.

#### I.8.3 · SqueezeLLM: Dense-and-Sparse Quantization

**ICML 2024 · #073** · Sehoon Kim, Coleman Richard Charles Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf) · [Proceedings](https://proceedings.mlr.press/v235/kim24f.html) · [OpenReview](https://openreview.net/forum?id=0jpbpFia8m)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=1) · [pp. 4–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=4)

SqueezeLLM fits nonuniform rounding levels to the bulk of a layer’s weights, giving more influence to errors in weights that strongly affect the loss. It stores selected outliers and sensitive entries separately in a sparse matrix. Inference sums the dense and sparse matrix products.

The fit uses a Fisher information estimate to weight the squared error of each entry during clustering. A separate selection step extracts weights with unusually large magnitudes and entries whose sensitivity scores are especially high. The sparse component retains these entries in FP16 and records their locations. Removing them from the clustering problem also changes where the remaining representatives are placed.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=4) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6)

For the timing comparison the authors generate 128 tokens on an A6000 and record latency, peak memory and C4 perplexity. They report both grouped and ungrouped versions of GPTQ, including the cost of the permutation used for activation ordering.

Table 3 includes a dense-only SqueezeLLM condition, listed at 3.02 bits per weight, and a version with a sparse component at 3.24 bits. The grouped GPTQ row uses 3.25 bits on average. On the seven-billion-parameter model these three configurations use 2.9, 3.1 and 3.0 GB of peak memory respectively. The appendix separates the longer generation test.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=1) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6)

Generating 128 tokens with LLaMA-7B took 1.4 s for ungrouped three-bit GPTQ and 13.7 s with groups of 128 and activation ordering. C4 perplexity improved from 9.55 to 7.89. FP16 took 3.2 s and SqueezeLLM with 0.45% sparse weights took 1.7 s (Table 3).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=7)

> “GPTQ with activation ordering incurs a significant latency penalty as elements in the same channel are associated with different scaling factors”

##### Our interpretation of the idea

Reducing the bytes occupied by weights should help when generation spends most of its time reading memory. Grouping by importance can also scatter the locations of the scales needed for a single output. A kernel that has to look them up separately may lose more time than it saves. That cost depends on the layout and implementation.

#### I.8.4 · ResQ: Mixed-Precision Quantization of Large Language Models with Low-Rank Residuals

**ICML 2025 · #134** · Utkarsh Saxena, Sayeh Sharify, Kaushik Roy, Xin Wang

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf) · [Proceedings](https://proceedings.mlr.press/v267/saxena25b.html) · [OpenReview](https://openreview.net/forum?id=4qIP1sXcR1)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=4) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=6) · [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15)

ResQ uses principal component analysis to identify the directions in which activations vary most across examples. It assigns eight bits to the leading eighth of the dimensions and four to the rest. Within each of these two spaces it rotates coordinates so that a single large entry is spread among several channels without mixing the two precision levels.

The high-precision basis is chosen by maximizing the squared length of the calibration activations projected into a fixed number of directions. The authors order the eigenvectors of the activation covariance by eigenvalue and assign those with the largest eigenvalues to that basis. The remaining eigenvectors span its orthogonal complement. Applying an independent rotation within either part leaves its total squared projection unchanged.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=6) · [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15)

Two uniform four-bit baselines, SpinQuant and QuaRot, use learned and fixed rotations respectively. The authors run official implementations with GPTQ and report language modeling, commonsense and MMLU results. Their timing appendix lists four GPUs for SpinQuant’s rotation optimization.

ResQ estimates the projection matrices using 512 randomly selected WikiText samples. GPTQ uses 128 samples for weight calibration. Table 1 lists the high-precision fraction explicitly, giving ResQ an average of 4.5 bits for weights, activations and cached states. The two uniform rotation baselines each use four bits for all three.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=6) · [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15)

ResQ Table 1 uses GPTQ with four-bit weights, activations and KV. On Llama 3 8B, SpinQuant beat QuaRot on WikiText perplexity (7.4 vs 7.8) and MMLU (56.2 vs 53.2). At 70B the order reversed on both (6.2 vs 5.7 and 59.4 vs 65.3) and average zero-shot accuracy. Table 9 reports 101 vs 17 A100 GPU-minutes at 8B only.

##### From the paper  ·  [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15)

> “SpinQuant uses 4 GPUs to optimize rotation matrices.”

##### Our interpretation of the idea

Learning a rotation gives the optimizer freedom to tailor the basis to a particular model and calibration sample. The reversal across sizes makes the payoff hard to forecast from the smaller run. Repeating both rotations with the same calibration samples and several random initializations at each size would help distinguish a scale effect from sensitivity to the particular fit.

#### I.8.5 · SKIM: Any-bit Quantization Pushing The Limits of Post-Training Quantization

**ICML 2025 · #094** · Runsheng Bai, Bo Liu, Qiang Liu

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf) · [Proceedings](https://proceedings.mlr.press/v267/bai25c.html) · [OpenReview](https://openreview.net/forum?id=JpoDVFYx2w)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=4) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=6)

SKIM records the error of quantizing each weight channel at several precisions. A greedy procedure uses those errors to distribute the available bits. For each channel, weighted k-means then supplies as many representative values as its allocation permits, and a trainable scaling vector adjusts the resulting approximation.

Algorithm 2 starts with an all-ones vector shared across rows. Dividing the weights by this vector gives the coordinates used for clustering each row. With cluster membership fixed, the algorithm recomputes centroids from the scaled weights, substitutes the assigned centroid at every position and multiplies back by the vector. It differentiates the reconstruction error through these operations to update the vector before another possible grouping pass.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=4) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=6)

The authors calibrate on samples from C4 and evaluate LLaMA-7B and Llama 2 7B on both C4 and WikiText-2. Perplexity measures how well the model predicts the next token. Lower values indicate better prediction. WikiText-2 tests transfer to a corpus outside calibration.

Table 1 groups results by the average number of bits per weight. The fractional rates differ slightly across methods, so the authors list each rate next to its perplexity. For the lowest-rate SqueezeLLM comparison they combine the released code with their own functions because the release lacked a two-bit kernel.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=7)

For LLaMA-7B, SKIM reached WikiText perplexity 6.21 at three bits and 8.99 at 2.25 bits. At 2.23 bits the authors’ SqueezeLLM reproduction gave 11.32. C4 perplexities at the two lower rates were 11.00 and 15.69 respectively (Table 1).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bai25c/bai25c.pdf#page=1)

> “A greedy algorithm to solve approximately optimal bit allocation across weight channels”

##### Our interpretation of the idea

A fractional rate can conceal very different assignments. Spending the extra fraction on the most sensitive channels might rescue a model even when giving every channel the same width fails. Comparing nearby rates is useful, but a difference of a few hundredths of a bit can still affect which channel groups receive extra capacity.

#### I.8.6 · SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight Compression

**ICML 2025 · #126** · Mohammad Mozaffari, Amir Yazdanbakhsh, Maryam Mehri Dehnavi

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/mozaffari25a.html) · [OpenReview](https://openreview.net/forum?id=4UfRP8MopP)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=1) · [pp. 4–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=4) · [p. 26](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=26)

SLiM removes weights in a fixed sparsity pattern and rounds the surviving values. It approximates the difference between the original and compressed matrices with two thin factors whose product supplies a correction. An alternative way to reduce rounding error is to divide weights into small groups and give each its own scale, which the processor must load along with the weights.

SLiM computes the difference between the compressed and original weights and rescales it using the average calibration input for each coordinate. It shifts these averages to avoid division by zero. A truncated singular value decomposition then supplies two factors for the rescaled error. Multiplying the first factor by the inverse scales converts the correction back to the coordinates used by the layer.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=4) · [p. 26](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=26)

A separate timing experiment measures the cost of group quantization on feed-forward down projections from four Llama sizes. The appendix specifies four-bit weights and groups of 128 for its group quantization experiments.

Table 23 reports a separate speed factor for each matrix shape. The tested projections come from Llama 2 models with 7B, 13B and 70B parameters and Llama 3.1 with 405B parameters. The test times the matrix multiplication that loads the group parameters for dequantization, excluding a full generation loop.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=4) · [p. 26](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=26)

On an A100-40GB at batch 16, group quantization produced relative speed factors of 0.94–0.95 for Llama 2 7B through 70B and Llama 3.1 405B down projections (Table 23).

##### From the paper  ·  [p. 26](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=26)

> “using group quantization can lead to an additional overhead during matrix multiplication, since more parameters need to be loaded for dequantizing each group”

##### Our interpretation of the idea

A smaller group lets each scale follow the local weight range more closely. The number of scales that a kernel must load also grows as groups shrink. The timings establish the cost for one matrix operation. An inference comparison would also have to include the low-rank branch and any savings the hardware can realize from sparsity.

#### I.8.7 · SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models

**ICML 2025 · #109** · Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, Xiaojuan Qi

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf) · [Proceedings](https://proceedings.mlr.press/v267/huang25aa.html) · [OpenReview](https://openreview.net/forum?id=PO9bBEPNWy)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=4)

SliM-LLM estimates the importance of each weight using both its magnitude and the activations observed during calibration. It ranks groups by their average importance, gives some groups extra bits and takes bits from others. Within a group, the importance of individual weights also affects the choice of rounding grid.

The allocation search moves inward from the two ends of the sorted group list. At a target of two bits, each promotion to three bits comes with a demotion to one bit, and all intervening groups stay at two bits. To decide how many such exchanges to make, the method measures the Kullback–Leibler divergence between output distributions from the original and reconstructed weight blocks on calibration inputs.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=4)

On OPT models, the authors hold average bit width fixed and compare this allocation with random selection and a rule that takes bits from the first groups and gives them to the last. A separate Llama experiment compares complete quantization methods at two and three bits.

Figure 5 plots WikiText-2 perplexity for OPT models from 1.3B through 30B with GPTQ as the uniform reference. The second panel evaluates salience-based assignment and salience-based calibration separately and in combination. Table 1 uses the version with statistically determined quantizers. The authors report models with learnable quantizers separately in Table 2.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=5)

Random and position-based allocations sometimes increased OPT perplexity relative to uniform precision (Figure 5a). Llama 3 8B scored 5.75 on WikiText-2 in full precision. Three-bit GPTQ and SliM-LLM scored 8.19 and 7.16 respectively, rising to 210.00 and 39.66 at two bits. Two-bit SliM-LLM scored 9.46 on Llama 3 70B (Table 1).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=7)

> “random and head-tail mixed-precision allocation prove ineffective and even result in performance degradation”

##### Our interpretation of the idea

Giving an important group another bit can help only if the extra error in the group that pays for it is smaller. Position offers a cheap way to choose both groups, provided sensitivity follows their storage order. The OPT controls probe this premise more directly than a comparison of entire Llama quantizers, which also differ in how they calibrate values.

#### I.8.8 · CoCoQuant: Breaking the Bandwidth Wall via Co-Optimized Communication and Computation Quantization

**ICML 2026 · #168** · Haojie Duanmu, Jifeng Ding, Size Zheng, Xuegui Zheng, Jiangfei Duan, Xingcheng Zhang, Li-Wen Chang, Xin Liu, Dahua Lin

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/duanmu26a.html) · [OpenReview](https://openreview.net/forum?id=Bxyc3JZtAB)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=5) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=7)

When a model spans several GPUs, a layer can spend time both multiplying matrices locally and communicating intermediate results. CoCoQuant estimates those costs from hardware throughput and bandwidth and measures the sensitivity of each operation to reduced precision. Its allocation selects bit widths for both activities, arranging neighboring operations so the communication and computation can share a low-precision format.

The revised execution order moves elementwise operations into the part of the computation where each device still holds a shard. Immediately after the local sum, normalization and expert routing consume higher-precision accumulators. The system then compresses the results for the collective operation that gathers the shards. The next matrix multiplication accepts the gathered data in that format.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=7)

The authors benchmark eight RTX 4090s with weights, activations and communication at several precisions. In the eight-bit computation rows they change only the communication width. For the all-four-bit row they also switch to groups of 128.

End-to-end timings use vLLM, with the uniform communication baselines sharing fused kernels with CoCoQuant where applicable. The default granularity is per token for activations and per channel for weights. The accuracy average includes both LAMBADA variants, both ARC splits, HellaSwag, PIQA and WinoGrande. WikiText-2 perplexity is reported separately.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=7)

On Llama 4 Scout 109B, Table 2 reports 1.22× speed and WikiText-2 perplexity 457.96 for W4A4C16. W8A8C16 reached 1.14× and 8.02, W8A8C8 reached 1.67× and 8.03, and W4A4C4 with groups of 128 reached 2.45× and 18.44. Full-precision perplexity was 7.76.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/duanmu26a/duanmu26a.pdf#page=7)

> “Standard low-precision methods often lead to catastrophic failure on MoEs”

##### Our interpretation of the idea

Faster local products help little when devices spend most of their time waiting for one another. The eight-bit comparison is especially informative because lowering communication precision increases speed with nearly unchanged perplexity. The four-bit rows also change grouping, so the unexpectedly better perplexity with narrower communication could reflect an improved local quantizer.

#### I.8.9 · QTALE: Quantization-Robust Token-Adaptive Layer Execution for LLMs

**ICML 2026 · #211** · Kanghyun Noh, Jinheon Choi, Yulhwa Kim

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/noh26a.html) · [OpenReview](https://openreview.net/forum?id=HvBHq4Ycvn)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=4) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=13)

A token-dependent router assigns a probability to running each transformer layer. D-LLM and QTALE can skip layers when the probability falls below a threshold. QTALE adds an entropy term during training to encourage the router to explore different execution paths. Changing the threshold after training adjusts the fraction of layers that run. The authors use AWQ with groups of 128 for the three-bit and four-bit weight comparisons.

Each routing decision has two logits, one for bypass and one for execution. Training computes the entropy of their soft probabilities and averages it over layers. The paper tracks how often added Gumbel noise reverses the decision. For inference it searches thresholds above zero and up to 0.5 on calibration data, first over a coarse grid and then around the best candidate.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=4) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=13)

Table 1 compares full and learned layer execution at several weight precisions on Llama 3.1 8B. In a separate Llama 3.2 3B experiment, the authors vary the execution threshold after training and plot accuracy on ARC-Challenge, ARC-Easy, BoolQ and WinoGrande.

The diagnostic histograms use the first 200 ARC-Easy training examples and layers 20, 23 and 26 of the 8B model at epochs zero, three and six. The broader evaluation separately reports zero-shot task accuracy and perplexity on Alpaca and SAMSum. The latter two datasets contribute language-modeling scores only.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=4) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=6) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=13)

Table 1 lists Llama 3.1 8B average scores of 81.28 with all layers and 80.45 with D-LLM at 16 bits. At three bits these scores were 69.54 and 66.81, with 69.65 for QTALE. For this checkpoint the printed averages match the mean of the seven commonsense scores and MMLU together. In the separate Llama 3.2 3B sweep, executing more layers sometimes reduced D-LLM accuracy (Figure 9).

##### From the paper  ·  [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/noh26a/noh26a.pdf#page=13)

> “higher execution ratios do not consistently improve accuracy and can even degrade performance”

##### Our interpretation of the idea

Executing extra layers seems a natural way to recover capacity lost to quantization. But changing the threshold can send a token through combinations of layers that rarely occurred during training. The resulting computation may be less familiar even as it becomes more expensive. The threshold sweep tests this assumption independently of choosing a different bit width.

#### I.8.10 · WaterSIC: Information-Theoretically (Near) Optimal Linear Layer Quantization

**ICML 2026 · #197** · Egor Lifar, Semyon Savkin, Or Ordentlich, Yury Polyanskiy

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/lifar26a.html) · [OpenReview](https://openreview.net/forum?id=fCPgAHIciE)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=4) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=22) · [p. 30](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=30)

Each column of a linear layer multiplies one input feature. The impact of a rounding error therefore depends on the statistics of that feature and how it varies with other inputs. WaterSIC estimates those statistics from calibration text and divides an overall bit budget among columns. The paper studies the output error achieved for a given compressed length.

The basic algorithm works backward through the columns of a transformed target. For each column it rounds after dividing by the product of the chosen grid spacing and the corresponding diagonal entry of a triangular factor. It subtracts the resulting contribution from the target before processing the next column. PlainWaterSIC chooses spacings inversely proportional to those diagonal magnitudes and entropy-codes the resulting integers.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=4) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=22) · [p. 30](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=30)

The calibration sweep uses either WikiText-2 or RedPajama for a two-bit Llama model. Each starting point is then fine-tuned on WikiText-2, RedPajama or C4 using 1,189 sequences from the chosen corpus. Both test corpora are evaluated at a fixed sequence length of 2,048.

Table 15 includes an unadapted row for each calibration source and full-precision reference perplexities of 9.73 on WikiText-2 and 12.77 on C4. The same context length applies during calibration, fine-tuning and testing. The two unadapted C4 scores are 37.73 after WikiText-2 calibration and 30.33 after RedPajama calibration.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=1) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=22) · [p. 30](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=30)

With WaterSIC at two bits on Llama 3.2 1B, WikiText-2 calibration beat RedPajama on WikiText-2 perplexity before fine-tuning (16.19 vs 27.43). After the same WikiText-2 fine-tune, RedPajama calibration won (12.51 vs 13.59) and also gave lower C4 perplexity (17.73 vs 27.80). Table 15 fixes context at 2,048.

##### From the paper  ·  [p. 30](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=30)

> “the lowest W2 PPL of any configuration (12.51) is reached by calibrating on RedPajama and then finetuning on WikiText-2”

##### Our interpretation of the idea

Calibration chooses where capacity is available, while later training can improve how that capacity is used. Statistics from the intended test domain may give a favorable immediate score yet leave less flexibility to fit after compression. Comparing columns that received different rates under the two calibration sets could reveal which decisions persist after the same fine-tune.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Extra dimensions can spend the savings from a lower bit width

Pad with zeros before rotating to distribute outliers over more coordinates. For a width of 4,096, the payload of a three-bit vector catches a four-bit vector after roughly 1,365 extra coordinates. In [Gradual Binary Search and Dimension Expansion, preprint, Figure 2 and Table 1](https://arxiv.org/pdf/2504.13989#page=8), the three-bit Llama-3-8B curve is around 52% near that threshold. Even at 2,036 extra dimensions it reaches only about 55.5%. Ordinary four-bit QuaRot scores 59.97% and four-bit GBS scores 65.71%.

**Test.** The curve readings are approximate and the cutoff counts bits. Time packed kernels at matched quality before assuming expansion saves bandwidth. Padding, scales and the extra arithmetic can move the practical limit.

### Remembering the first three digits can still lose the answer

[Quantize, Evict, or Both? When Mixed KV-Cache Allocation Pays, and Why its Distortion Proxy Misleads](https://openreview.net/pdf?id=M33a4XnrZE)

The model was asked for 4929054. It answered 492. On another prompt it was asked for 9465170 and answered 946. When the target was 6022964 it got as far as 602296. These examples from the paper are worth staring at for a moment. Why would a model that had lost its place in a document of 128,000 tokens keep getting the beginnings of the numbers exactly right?

On this model a string of digits breaks into groups of up to three. The first number becomes 492, then 905, then 4. Getting as far as 492 means the answer stops at the first token boundary. Getting as far as 602296 means it stops at the second. A score that records only whether the whole answer was right would put both mistakes in the same column as copying the number from a completely different record.

**Why let the model spend a different number of bits on every token?**

Consider the choice facing someone who needs to fit a long document into a small attention cache. One option is to keep every position and store an imprecise key for each. Another is to discard most positions and keep good keys for the survivors. Either choice can look wasteful. If the document repeats the same disclaimer a hundred times, perhaps we can afford to forget most of it. If one sentence contains the only copy of an account number, perhaps its keys deserve more precision than we can afford to give the rest of the text.

SIEVE tries to make that decision at the level of an individual token. Giving a token zero bits amounts to dropping it. Giving it a few bits keeps an approximate key. Spending more can preserve a key whose distortion would change what a later query reads. The method can also choose different strategies for different attention heads. For example, a head that spreads its attention over many positions may benefit from keeping all of them. A head that repeatedly concentrates on a handful of places has more to gain from a mixed allocation.

To judge whether the allocation was good, we can compare what each attention head returns with what it would have returned from the intact cache. This is a serious attempt to measure the effect on the computation. It goes beyond comparing two arrays of stored numbers. An error in a key matters here to the extent that it changes the mixture of values the model actually uses.

**Primary benchmark** · Long context · In this part of the paper the model has to recover planted facts and track variables across a long prompt. The paper also studies how accurately individual attention heads reproduce their outputs.

**Secondary checks** · Compare the error in attention outputs with the final answers. Count incomplete identifiers separately from cases where the model retrieved the wrong item.

**Model and memory** · Llama-3.1-8B at 128K context. The table allows two bits per key element on average. Values, the last 32 prompt tokens and generated tokens stay uncompressed. Each method can require different amounts of extra storage for scales and indices.

| How keys are stored | Output error ↓ | Retrieval score ↑ |
| --- | ---: | ---: |
| Dense TurboQuant-MSE | 0.706 | 0.942 |
| OBCache-K with Ada-KV | 0.182 | 0.762 |
| SIEVE with routing | 0.094 | 0.442 |

The first and last rows almost look as though someone has exchanged a pair of columns. The dense method keeps every position. Its head-output error is more than seven times SIEVE’s, yet its retrieval score is half a point higher on a scale that tops out at one. The middle row matters too. A method that discards many positions still scores substantially better than SIEVE. Simply counting how many positions were kept would leave that comparison unexplained.

At this length the router assigned 99% of the model’s key–value heads to the mixed strategy. Given the measured head errors, it is easy to understand why. Suppose the key for the middle three digits of an identifier matters intensely during one step of an answer and barely matters anywhere else. Losing that key can make an almost invisible contribution to an average over heads and steps. For the person who needed all seven digits, it spoils the entire answer.

> “Token-level allocation can lead to **truncated multi-token answers**, which can be partially mitigated by smoothing token importance scores over neighboring positions.”
>
> [Reviewer hRRP · Official review](https://openreview.net/forum?id=M33a4XnrZE&noteId=VMo5QvM9b5) · On losing part of an answer

**What the wrong answers tell us**

The authors went back to 80 answers from the single-key and multi-key tasks. They pooled the two-bit and three-bit budgets for this part of the analysis. In **36% of SIEVE’s answers**, the first three digits were right but the complete number was wrong. That definition includes answers with a wrong ending. A stricter count that requires the output to be an exact, unfinished prefix still gives 23%. The dense method had no errors of the broader kind in this sample.

Now consider the other way to fail. The model can copy a perfectly good number that belongs to another entry. SIEVE did that on 4% of these examples. Several methods that discard positions did it much more often, even though they rarely truncated a number. Two systems can therefore earn similar exact-match scores while needing quite different repairs. One needs to distinguish the right entry from the other entries. The other has often located enough of the right entry to start copying it.

The paper points out a small implementation detail shared by the eviction methods that beat SIEVE here. Before they decide which positions to retain, they combine scores over seven neighboring positions. Imagine that 492 gets a high score and 905 gets a low one. If a position can inherit the maximum score in its neighborhood, the first token can protect the second. Scoring them independently affords the second token no such protection.

The authors tried pooling the scores before running the same mixed allocator. On Llama at 8K the fraction of truncated answers fell from 39% to 9%. At 32K it fell from 44% to 11%. That is unusually useful evidence because the proposed explanation predicts a particular kind of mistake should disappear, and the experiment counts exactly that mistake. The paper leaves the corresponding 128K test open. The shorter experiments used the mixed allocator directly, so their percentages also need to be kept separate from the routed 128K result above.

There is a cost to protecting neighbors indiscriminately. Two adjacent short records can lend each other high scores even when they refer to different things. A revealing next experiment would put the same identifiers first in widely spaced prose and then in consecutive rows of a table. Compare the authors’ seven-position rule with protecting only tokens in the same identifier, and with keeping every position at low precision. Count incomplete copies and wrong entries separately. If the boundary of the identifier matters, the two protection rules should diverge most sharply on the crowded table. Include the bytes needed to store those boundaries in the comparison.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=M33a4XnrZE) · [Finding F6 and Table 9](https://openreview.net/pdf?id=M33a4XnrZE)

## Future work

### Can an allocator know when it must simulate recovery?

RampQ already measures residuals after fitting corrections. Predict the change in ordering from one local update, the singular spectrum of the residual and the gap between candidate gains. Escalate only close decisions to a full repair. Compare with fitting all candidates, fitting none and random escalation at the same cost. Report lost quality relative to exhaustive allocation after final recovery. If ordering changes are rare, the simpler unrepaired allocation may be adequate.

### Which interactions are worth measuring?

MixQuant averages over upstream plans. EvoPress evaluates entire profiles. Explore a middle ground by estimating a sparse graph of pair effects. Prioritize pairs that alter the same documents, share a residual branch or compete near the budget boundary. On small networks, enumerate all feasible triples to measure the error left after pair corrections. If exact pair effects still fail, determine whether higher-order interactions concentrate around normalization or residual additions.

### When can whole columns beat arbitrary exceptions?

OWQ and SpQR provide two extreme shapes of protection. Derive a break-even condition in terms of how much avoidable loss concentrates in a column after charging its shared index. Fit a hybrid selector that can buy a whole column, a run of entries or isolated corrections. Compare with both extremes under the same total representation length. Shuffle exception locations while preserving individual scores to distinguish real spatial concentration from a better scoring rule.

### How much does an exception change the value of its neighbors?

SpQR excludes suspected outliers before fitting the group grid. The benefit of an exception can therefore come from improving every other code in its group. Measure this external effect by refitting with each candidate subset on small groups. Determine when gains satisfy diminishing returns and construct counterexamples around clipping transitions. Test a conditional greedy rule against exact subset search. Large violations would motivate joint set optimization over a few ambiguous groups.

### Is there a useful certificate for rounding continuous bit budgets?

BAQ offers a continuous allocation under a modeled distortion curve. Q-Palette supplies discrete alternatives. Build upper and lower envelopes from measured distortion points, including fixed costs for changing a format. Use their gap to certify when the rounded solution is sufficiently close to the optimum under the measured surrogate. Compare the certificate with exact dynamic programming on small menus and with measured end loss. A tight arithmetic bound may still expose a weak surrogate.

### How should a budget respond to distributional disagreement?

GuidedQuant can assign high sensitivity to an output on one task and almost none on another. Fit one allocation minimizing worst-case regret over a bounded set of domain mixtures. Include a protected minimum for rare capabilities and report its cost on the dominant workload. Compare with uniform precision, pooled calibration and separate per-domain optima. If worst-case protection depends on a handful of noisy gradients, repeat under resampling before interpreting the tradeoff as intrinsic.

### Can a subspace be selected for repairability?

ResQ protects high-variance directions. A competing principle is to protect directions that cannot be cheaply reconstructed by the low-bit complement. Learn a subspace from the residual left after an explicit quantization and compensation pass, then compare against PCA, activation-weighted error and random subspaces. Match dimension and transformation costs. Test on shifted input distributions. If the residual-based subspace changes radically between samples, stable variance directions may deserve priority despite lower calibration gains.

### When does a quality predictor need to abstain?

AMQ uses a learned proxy to narrow a vast discrete search. Train it to produce uncertainty intervals on pairwise gains, then spend exact evaluations only where competing feasible profiles overlap. Calibrate uncertainty on complete unseen layers and previously unseen format combinations. Compare with random audits and search using point estimates. A predictor can achieve low mean error while repeatedly rejecting the true winner, so report the best attainable quality among survivors at each stage.

### Can mixed precision preserve the value of later fine-tuning?

AutoQRA jointly chooses bit width and adapter rank for a specified task. Consider an earlier decision where the base model must be compressed before future tasks are known. Estimate how quantization changes the dominant update directions available to a fixed-rank adapter. Optimize average adaptation regret over diverse training tasks, then test new domains with the same adapter budget. Improvement only on known tasks would favor retaining several task-specific allocations over a universal one.

### Can sensitivity distinguish recoverable mistakes from irreversible ones?

HAWQ-V2 measures curvature and APTQ incorporates attention effects. Neither score directly asks whether a later block will repair a perturbed token. For each candidate replacement, follow matched hidden-state differences through successive residual blocks and estimate contraction conditional on the affected features. Use the predicted surviving component to reprice upgrades. Compare with direct final-loss swaps on held-out prompts. Reject the added complexity if contraction is predictable from the original layer score alone.
