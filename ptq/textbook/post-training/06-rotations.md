# Rotations and equivalent transformations

## Core

- [QuIP (2023)](https://arxiv.org/abs/2307.13304) — Connected randomized incoherence processing of weights and input curvature to error guarantees for adaptive rounding. It establishes why changing axes before encoding can matter. A two-sided matrix transformation still needs a way to coexist with the surrounding model. · [Repository walkthrough](../../repository-walkthroughs/059-QuIP.md)

- [SliceGPT (2024)](https://arxiv.org/abs/2401.15024) — Exposed computational invariance in transformers and used it to remove dimensions. The invariant rewrite is foundational for quantization because it identifies where bases can change without altering dense computation. Removing dimensions is a separate approximation. · [Repository walkthrough](../../repository-walkthroughs/core/2401.15024.md)

- [QuaRot (2024)](https://arxiv.org/abs/2404.00456v2) — Translated rotation invariance into a transformer graph with folded residual and value transforms plus online mixing at boundaries such as rotary attention and the gated MLP. Its placement rules give a deployment baseline. Some transforms still run on every token. · [Repository walkthrough](../../repository-walkthroughs/058-QuaRot.md)

- [SpinQuant (2024)](https://arxiv.org/abs/2405.16406v4) — Showed why a random rotation can be an unstable choice and optimized orthogonal matrices for the quantized network. This establishes a learned reference with a real calibration, memory and optimization cost. · [Partial implementation](../../repository-walkthroughs/192-SpinQuant.md)

## Methods

### Generalize the transformation family

- [AffineQuant (2024)](https://arxiv.org/abs/2403.12544v1) — Learns inverse-paired transformations beyond diagonal rescaling and gradually introduces off-diagonal freedom. General invertible changes can alter conditioning, so a successful optimization still needs a numerical equivalence check after folding.

- [FlatQuant (2024)](https://arxiv.org/abs/2410.09426v4) — Calibrates local affine maps with Kronecker structure and fused execution. It makes expressive per-layer transformations more practical while limiting the bases a given factorization can express.

- [SmoothRot (2025)](https://arxiv.org/abs/2506.05413v2) — Combines channelwise scaling with Hadamard mixing. Scaling can reduce the contribution of one exceptional coordinate before spreading it, but the compensating weight change can move the difficulty to a different operand.

- [Adaptive Layer-Wise Transformations (2025)](https://arxiv.org/abs/2511.17809v2) — Studies a choice of affine or orthogonal transforms by module and develops a cheaper weight-kurtosis rule. This relaxes a uniform transformation policy. A statistic predictive for one family of layers may fail on another.

### Control where mixing happens

- [DuQuant (2024)](https://arxiv.org/abs/2406.01721v3) — Uses outlier-directed block rotations, a zigzag channel permutation and a further rotation. It redistributes large features across local blocks, with the resulting quality tied to the measured outlier pattern.

- [PeRQ (2026)](https://arxiv.org/abs/2601.22347v2) — Balances activation mass across blocks before applying local rotations. The reordering addresses the limited reach of small transforms. The permutation must remain compatible with neighboring operations and their grouping constraints.

- [ButterflyQuant (2025)](https://arxiv.org/abs/2509.09679v3) — Learns angles in staged two-coordinate orthogonal transformations. The fixed connectivity keeps each stage cheap while bounding which channels can influence one another at a fixed depth.

- [ParoQuant (2025)](https://arxiv.org/abs/2511.10645v2) — Combines channel scaling with successive disjoint pair rotations inside weight groups. It aligns the transform with groupwise encoding. A feature cannot borrow range from outside the selected group without another operation.

- [MirrorQuant (2026)](https://arxiv.org/abs/2612.32221) — Uses short products of Householder reflections to reduce learned state relative to dense matrices. Each reflection can touch every channel. Short chains leave a large subspace unchanged.

- [RoPE-Aligned Q/K Rotations (2026)](https://arxiv.org/abs/2608.13365) — Characterizes the commuting single-head orthogonal maps under distinct rotary frequencies and solves a paired variance objective. Its negative comparison with full-head mixing shows the limits of optimizing this local surrogate.

### Choose a basis or a protected subspace

- [ResQ (2024)](https://arxiv.org/abs/2412.14363v2) — Identifies a principal activation subspace for higher precision and rotates within the resulting subspaces. This avoids mixing information across precision boundaries but introduces a rank choice and separate arithmetic paths.

- [ROSAQ (2025)](https://arxiv.org/abs/2506.13472v2) — Ranks projected directions by activation eigenvalue and retains a salient subset in FP16. The projected coordinates make structured protection possible. Their extra bytes can dominate a small nominal bit-width difference.

- [Activation-Guided Compensation and Orthogonal Residuals (2026)](https://arxiv.org/abs/2609.21450v1) — Separates activation error that a linear weight adjustment can repair from the component outside its reach. It gives rotation selection a target beyond peak suppression. Empirical residual estimates remain sample dependent.

### Lower the cost of fitting

- [DartQuant (2025)](https://arxiv.org/abs/2511.04063) — Calibrates activation distributions directly and uses a QR-based orthogonal optimization scheme. This avoids repeatedly optimizing a full task loss. A better marginal distribution can still give poor downstream error alignment.

- [ThinQuant (2026)](https://arxiv.org/abs/2609.36120) — Selects calibration points geometrically and reduces the rotation problem exactly on the selected span. The selection can lose directions. The algebraic reduction also leaves subsequent full-width weight quantization costs to be paid.

- [CafeQ (2025)](https://arxiv.org/abs/2511.19705) — Optimizes transformations and adaptive rounding with a proxy that needs no calibration set. The comparison with activation-based learning reveals which changes of coordinates can be inferred from the weights alone.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p6)

[QuIP](../../../output/main-conference.html#paper-Q327) · [DuQuant](../../../output/main-conference.html#paper-Q382) · [FrameQuant](../../../output/main-conference.html#paper-Q060) · [QuaRot](../../../output/main-conference.html#paper-Q388) · [DartQuant](../../../output/main-conference.html#paper-Q454) · [FlatQuant](../../../output/main-conference.html#paper-Q139) · [BRQ](../../../output/main-conference.html#paper-Q220) · [CAT](../../../output/main-conference.html#paper-Q170) · [FPTQuant](../../../output/main-conference.html#paper-Q227) · [LATMiX](../../../output/main-conference.html#paper-Q176) · [PeRQ](../../../output/main-conference.html#paper-Q219) · [ReSpinQuant](../../../output/main-conference.html#paper-Q187) · [WUSH](../../../output/main-conference.html#paper-Q155)

### Manuscript studies

#### I.6.1 · QuIP: 2-Bit Quantization of Large Language Models With Guarantees

**NeurIPS 2023 · #327** · Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher M De Sa

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=1) · [pp. 3–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=3) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8) · [pp. 21–22](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=21)

QuIP rescales and rotates a weight matrix and the associated curvature information before rounding. The rotation spreads large entries across coordinates. The LDLQ procedure then processes weights in sequence, using the rounding error from each decision to adjust the weights that follow. The usual version chooses the nearest available level after this adjustment.

LDLQ factors the curvature matrix into triangular factors and a diagonal matrix. The triangular coefficients determine how earlier column errors change the next column’s rounding input. In the incoherence preprocessing variant the authors first rescale columns and apply random orthogonal transformations to the weights, transforming the curvature matrix consistently. These operations precede the choice between nearest and randomized rounding.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=4) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8) · [pp. 21–22](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=21)

The authors replace nearest rounding inside LDLQ with stochastic rounding that preserves the input in expectation. They compare mean perplexity differences with and without the rotation procedure across OPT sizes and weight widths.

Table 15 uses OPT checkpoints of 125M, 350M, 1.3B and 2.7B parameters. Within each preprocessing block it reports four-, three- and two-bit runs. Each cell averages the difference in perplexity across three datasets, subtracting the nearest-rounding result from the stochastic result. The individual corpus scores are not listed in this table.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=1) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8) · [pp. 21–22](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=21)

Table 15 reports higher three-dataset mean perplexity for stochastic rounding in all 24 combinations of four OPT sizes, three widths and two preprocessing schemes. With incoherence processing on OPT-1.3B the excess averaged over WikiText-2, PTB and C4 is 0.79, 2.14 and 544.8 at four, three and two bits.

##### From the paper  ·  [p. 22](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=22)

> “unbiased rounding performs worse than biased (i.e. nearest) across OPT models 125m to 2.7b. Note the magnitude of the gap increases at lower bits.”

##### Our interpretation of the idea

Unbiasedness is appealing if errors will average away over many updates. A deployed checkpoint keeps one set of rounding decisions, and even symmetric disturbances can increase a curved loss. Occasionally choosing the more distant level introduces extra error for the later weights to absorb. I would inspect the distribution over repeated stochastic conversions at two bits, where a few poor outcomes could dominate a mean.

#### I.6.2 · DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs

**NeurIPS 2024 · #382** · Haokun Lin, Haobo Xu, Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun, Ying Wei

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9febda1c8344cc5f2d51713964864e93-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=8)

DuQuant rescales channels, mixes their coordinates within small blocks, redistributes channels across blocks by a permutation and rotates them again. The authors distinguish ordinary activation outliers from much larger spikes concentrated at the input to the feed-forward network’s down projection.

The first rotation operates inside separate blocks. The authors use the maximum magnitudes observed on calibration inputs to order the channels and then distribute them across blocks in a zigzag pattern. Successive passes through the blocks reverse direction. A second blockwise rotation acts on the new groups of neighbors. The corresponding weight transformations keep the linear operations equivalent before rounding.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=1) · [p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=5) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=7)

In the experiment on page 9 they retain smoothing but remove rotation and permutation at the down-projection inputs. A second run restricts the treatment of the ordinary outliers instead. Table 7 includes both runs and the full procedure at four bits for weights and activations.

Table 7 breaks out the 7B and 13B models and gives WikiText-2 and C4 columns for each. The authors use the down-projection input as the location of the massive spikes. The three rows distinguish which locations receive only smoothing and which still receive the two rotations and permutation. The figures below use WikiText-2.

##### Reported results  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=9)

For Llama 2 7B, Table 7 reports WikiText-2 perplexity 18.16 when the massive outliers receive smoothing alone, 10.88 when the ordinary outliers receive smoothing alone and 6.28 with the full procedure. The corresponding values on Llama 2 13B are 10.51, 7.87 and 5.42.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=1)

> “using specific outlier dimensions as prior knowledge, to redistribute outliers to adjacent channels by block-wise rotation”

##### Our interpretation of the idea

We would avoid ranking the two types of outliers by subtracting the rows of this table. The authors also change the transformations used to treat them. The joint procedure leaves much less error, but a clean estimate of interaction would keep every transformation fixed and vary only which coordinates were protected.

#### I.6.3 · FrameQuant: Flexible Low-Bit Quantization for Transformers

**ICML 2024 · #060** · Harshavardhan Adepu, Zhanpeng Zeng, Li Zhang, Vikas Singh

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf) · [Proceedings](https://proceedings.mlr.press/v235/adepu24a.html) · [OpenReview](https://openreview.net/forum?id=xPypr0kufs)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=1) · [pp. 3–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=3) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=7)

FrameQuant projects weights onto overlapping sets of coordinates called a fusion frame. It quantizes the projected values and combines them to represent the original linear map. The redundancy factor controls how many coordinates must be stored in addition to the bit width chosen for each coordinate.

For a linear layer the algorithm transforms both the incoming activations and the weight matrix. It computes the mean and standard deviation of the transformed weights and clips entries to a band extending two standard deviations on either side of the mean. A modified GPTQ procedure uses the transformed calibration inputs to round these weights. A final projection returns the resulting activations to the output space.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=3) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=7)

The authors report a one-bit trial with a redundancy factor of 1.8. Separately, they implement a block-structured transform with a fast projection and time inference against GPTQ on an A100.

The throughput implementation uses a block-diagonal construction and Hadamard-based random projections for the rotations. Table 7 covers Llama 2 at both seven and thirteen billion parameters. The larger model runs at 607.01 tokens per second with FrameQuant and 844.03 with GPTQ. The discussion of the one-bit attempt appears separately from this table.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=7)

The authors report the one-bit, 1.8× redundancy trial as unsuccessful without a model or score. On Llama 2 7B, the separate speed benchmark reports 974.20 tokens/s for FrameQuant and 1,425.07 for GPTQ (Table 7).

##### Further evidence  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=8)

Table 5 separates the price of redundancy from the comparison at a fixed width. On Llama 2 7B the 16-bit reference gives a WikiText-2 perplexity of 5.68. At two bits, QuIP gives 26.02 and FrameQuant 14.85. Allocating 2.2 bits to FrameQuant brings it to 8.48. For Llama 2 70B, the corresponding reference is 3.32 and FrameQuant moves from 5.50 to 4.67 as the budget increases.

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=9)

> “We performed experiments with redundancy of 1.8× with 1 bit per weight but were unsuccessful.”

##### Our interpretation of the idea

Extra coordinates give a coarse code more ways to approximate a weight vector. Once one-bit codes require twice the original number of coordinates, they already occupy the raw storage of ordinary two-bit codes. The unsuccessful trial leaves little room below that threshold, but without its score we cannot tell how close it came to a useful model.

#### I.6.4 · QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

**NeurIPS 2024 · #388** · Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=1) · [pp. 4–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=4)

QuaRot applies rotations to intermediate vectors and compensates in the surrounding weight matrices. The unrounded network computes the same function in the new coordinates. A large coordinate in the original representation contributes to many coordinates in the rotated one.

The method absorbs the learned scaling of the normalization layers into adjoining weight matrices. It can then change the basis of the residual stream by modifying those matrices ahead of inference. In the feed-forward branch a nonlinear gate lies between the projections. A Hadamard transform is applied to its output during inference and countered in the next projection. The implementation also rotates attention features before compressing the cache.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=8)

The authors quantize the rotated weights either by choosing the nearest representable value or by using GPTQ. GPTQ adjusts the remaining weights in response to errors made in earlier rounding decisions. The Llama 2 7B comparison includes both methods at four bits, nearest rounding at eight bits and the original FP16 checkpoint.

The four-bit configuration in the Llama comparison includes weights, intermediate activations and the key and value cache. The table distinguishes the versions using different weight-rounding procedures. The authors measure perplexity on held-out text with the same model size, and use the uncompressed 7B network to establish the FP16 reference.

##### Reported results  ·  [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=8)

After QuaRot on Llama 2 7B at four bits throughout, RTN gives WikiText-2 perplexity 8.37 versus 6.10 with GPTQ and 5.47 for FP16. The same RTN recipe gives 5.50 at eight bits.

##### From the paper  ·  [p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6)

> “a simple round-to-nearest (RTN) scheme can be applied instead of GPTQ, at the cost of some accuracy.”

##### Our interpretation of the idea

We would have expected rotation to make the cheap rounding rule more competitive once unusually large coordinates no longer dictate the range. The eight-bit result fits that intuition. The four-bit comparison is a reason to budget separately for the weight solver. It does not show how large the effect of rotation alone would be with a fixed solver.

#### I.6.5 · DartQuant: Efficient Rotational Distribution Calibration for LLM Quantization

**NeurIPS 2025 · #454** · YUANTIAN SHAO, Yuanteng Chen, Peisong Wang, Jianlin Yu, Jing Lin, yiwu yao, Zhihui Wei, Jian Cheng

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d40d7cbe7210f8a13ea0149eeae9c6de-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=4) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=8)

DartQuant collects activation vectors from calibration text and searches for a rotation that reduces the concentration of values near zero. Its Whip loss adds up the exponential of the negative absolute value of each rotated coordinate. A coordinate near zero contributes close to one. A large coordinate contributes very little. Minimizing the sum encourages small coordinates to grow in magnitude.

The optimizer updates an unconstrained matrix. At each step a QR decomposition supplies an orthogonal factor to rotate the saved activations. Orthogonality preserves vector length, so increasing the magnitude of some coordinates requires reducing others. The same saved vectors support repeated optimization steps before the fitted rotation is combined with the corresponding weight transformation.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=1) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=8)

They fit the rotation three times, using calibration text from WikiText-2, Penn Treebank and C4 in turn. Each resulting checkpoint is evaluated on all three corpora, including the two left out of its calibration run.

The experiment crosses the corpus used to fit the rotation with the corpus used to measure perplexity. Holding the test corpus fixed and moving between the calibration runs tests how much the fitted transformation varies with the source text. The original model supplies one uncompressed reference per evaluation corpus.

##### Reported results  ·  [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=8)

On Llama 2 7B, WikiText-2 perplexity is 5.92 after calibration on WikiText-2, 5.91 after Penn Treebank and 5.92 after C4. The uncompressed model scores 5.47. On Penn Treebank itself the three quantized scores range from 42.63 to 42.99.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=1)

> “constraining the distribution of the activations after rotation … reduces reliance on task-specific losses”

##### Our interpretation of the idea

We see little reason to spend the next calibration run choosing between these three corpora if the only objective is WikiText-2 perplexity on the 7B checkpoint. The full-precision gap is substantially larger than the observed spread. The corpora are all natural-language text. Code or specialized mathematical notation would be a more demanding transfer test.

#### I.6.6 · FlatQuant: Flatness Matters for LLM Quantization

**ICML 2025 · #139** · Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, Jun Yao

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf) · [Proceedings](https://proceedings.mlr.press/v267/sun25l.html) · [OpenReview](https://openreview.net/forum?id=uTz2Utym5n)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)

FlatQuant changes the coordinates of a layer’s inputs and applies the compensating change to its weights. The original product is preserved before rounding. To reduce the cost of the transformation, FlatQuant builds it from two smaller matrices. The method learns these matrices and clipping thresholds to reduce extremes on both sides. Once the coordinates are set, nearest rounding assigns each weight independently. GPTQ uses calibration inputs to adjust the unrounded weights as it goes, offsetting the effect of earlier choices.

The smaller matrices act along different axes. For a vector of length equal to the product of their dimensions, the implementation reshapes the vector into a rectangle, multiplies along its rows and columns, then flattens it again. This computes the action of a Kronecker product without forming the full square matrix. Each factor must be invertible to construct the paired transformation for the weights.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)

The default calibration uses 128 WikiText-2 samples of 2,048 tokens for 15 epochs. The authors report nearest rounding and GPTQ after both FlatQuant and QuaRot, keeping weights and activations at four bits and evaluating perplexity on two corpora.

The transform matrices start from a random initialization and are optimized with AdamW, a batch size of four and cosine learning-rate decay. The initial learning rate is 0.005 for the transformation and 0.05 for the clipping thresholds. The GPTQ update reuses the calibration data supplied to the transformation fit.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=9) · [p. 17](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=17)

Table 1 reports that replacing nearest rounding with GPTQ after FlatQuant on Llama 3 70B changed WikiText-2 perplexity from 3.78 to 3.77 and C4 from 7.86 to 7.93. After QuaRot those figures changed from 55.44 to 6.60 and 79.48 to 12.87.

##### From the paper  ·  [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)

> “FLATQUANT with RTN exhibits performance comparable to those with GPTQ but takes significantly less calibration time.”

##### Our interpretation of the idea

GPTQ can adjust later weights to counteract earlier rounding errors. A learned transform that has already made rounding benign leaves little for that correction to fix. The small change on the calibration corpus alongside a slight deterioration on C4 makes repeating the fit on different text especially informative. The prominent improvement after QuaRot could depend on its much poorer starting point.

#### I.6.7 · Block Rotation is All You Need for MXFP4 Quantization

**ICML 2026 · #220** · Yuantian Shao, Peisong Wang, Yuanteng Chen, Chang Xu, Zhihui Wei, Jian Cheng

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf) · [Proceedings](https://proceedings.mlr.press/v306/shao26g.html) · [OpenReview](https://openreview.net/forum?id=cyR2FtZzY1)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=9)

QuaRot mixes coordinates across a layer to spread large entries before quantization. In MXFP4 each small block shares a scale, while the numbers within a block use an unevenly spaced floating-point grid. The authors examine how procedures developed for integer formats transfer to this representation. They use two weight solvers, independent nearest rounding and GPTQ, which compensates for rounding decisions by adjusting the remaining weights.

The authors identify blocks containing at least one outlying coordinate and examine how the squared length of a vector is distributed among those blocks and ordinary blocks. A global orthogonal map preserves the squared length of the complete vector but can move energy between blocks. A block-diagonal orthogonal map also preserves the squared length inside each individual scale group when the boundaries coincide.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=9)

They compare unrotated and QuaRot models under nearest rounding and GPTQ. They also examine how global rotations change ordinary blocks and compare learned and random rotations confined to smaller blocks.

The initial model panel comprises Llama 2 7B and 13B, Llama 3 8B, Llama 3.2 1B and 3B, and Mistral 7B. The authors evaluate WikiText-2 and average zero-shot accuracy over PIQA, WinoGrande, OpenBookQA, ARC-Easy and ARC-Challenge. Their format comparison also includes a four-bit block integer baseline.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=3) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=9)

Across six models in Table 1, QuaRot with nearest rounding increased WikiText perplexity and reduced average zero-shot accuracy. On Llama 2 7B the changes were 7.08 to 13.09 and 57.26 to 50.32. QuaRot with GPTQ gave 6.29 and 58.35. On Llama 3 8B, learned and random block rotations scored 63.39 and 63.54 (Table 3).

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/shao26g/shao26g.pdf#page=4)

> “QuaRot, when combined with RTN, leads to catastrophic degradation … Even when integrated with GPTQ, performance gains remain inconsistent and limited.”

##### Our interpretation of the idea

A rotation can reduce a few very large values by distributing their energy into many otherwise quiet blocks. If those blocks now need larger scales, their accumulated errors may outweigh the benefit at the original extremes. The GPTQ comparison shows how a different weight solver can alter the outcome. A blanket recommendation about rotation would miss that interaction.

#### I.6.8 · Dissecting Quantization Error: A Concentration-Alignment Perspective

**ICML 2026 · #170** · Marco Federici, Boris Van Breugel, Paul N. Whatmough, Markus Nagel

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/federici26a.html) · [OpenReview](https://openreview.net/forum?id=7BoFyTPqMr)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=4) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=6)

A large variation in an input matters most when it points in a direction to which the layer’s weights respond strongly. The authors express the ratio of useful signal to rounding noise in terms of this alignment and the concentration of values in both operands. CAT estimates covariance from a small calibration sample and transforms groups of channels to adjust both properties.

The block version partitions the feature dimension and fits a dense change of coordinates inside each block. It combines these local operations with a Hadamard transform across blocks. Dividing the dimension into k equal blocks reduces the number of stored dense coefficients by a factor of k. The inverse coordinate change is applied on the weight side of the product.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=7)

They compare it without training against learned SpinQuant under both nearest rounding and GPTQ, reporting perplexity and six-task accuracy across four seeds.

All methods receive 128 DCLM-edu sequences of 2,048 tokens for calibration or fitting. Weights use symmetric ranges per channel, while activations and cached keys and values use dynamic asymmetric ranges per token. The authors estimate weight ranges with an exponent of 2.4 in the reconstruction criterion and evaluate WikiText-2 in 2,048-token sequences.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=7)

Under RTN on Qwen3 8B, trained SpinQuant gave better WikiText perplexity than untrained block CAT (10.14 vs 10.82), but worse six-task accuracy (65.26 vs 66.64). The ranking split held with GPTQ (9.94 vs 10.58 and 65.59 vs 67.14). Table 1 averages four seeds.

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/federici26a/federici26a.pdf#page=4)

> “some layers (such as down proj, o proj and v proj) display significantly worse alignment than the other layers”

##### Our interpretation of the idea

A transform that preserves the probabilities of common continuations can still alter small margins between possible answers. Seeing the same ranking split with two weight solvers makes it harder to attribute the split to one solver. The comparison also changes the family of transforms, so it gives limited evidence about whether training CAT itself would help.

#### I.6.9 · FPTQuant: Function-Preserving Transforms for LLM Quantization

**ICML 2026 · #227** · Boris Van Breugel, Yelysei Bondarenko, Paul N. Whatmough, Markus Nagel

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/van-breugel26a.html) · [OpenReview](https://openreview.net/forum?id=2jpCo5lnSZ)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=17)

An invertible change of coordinates on one side of a matrix product can be paired with a compensating transformation on the other side. FPTQuant uses this property to redistribute extreme values before rounding while preserving the original computation. It transforms queries and keys before their positional rotation, applies a separate transformation to values and adjusts scales for individual tokens.

The dynamic scale uses the magnitude of the residual entering a transformer block. The authors compute its reciprocal norm from the preceding scaled residual and the scale already applied there. This allows the factor to extend into the intermediate feedforward activations. Figure 2 follows the same unusually large token positions across the first two blocks before and after this rescaling.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=17)

The comparison starts with linear layers and cached states at low precision. A second setting adds queries and the output probabilities of softmax. The broadest setting includes every intermediate activation except the residual stream carried between layers.

The middle W4A4KV4 setting gives perplexities of 13.16 for SpinQuant, 12.30 for FlatQuant and 13.99 for FPTQuant. Table 1 repeats the same three coverage choices with eight-bit activations and cache entries. A separate sensitivity test quantizes one location at a time, averaging activation results over three seeds for selecting range-estimation sequences.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=17)

Table 1 keeps Llama 3.2 3B Instruct W4A4KV4 fixed but broadens activation coverage from linears and KV to all activations except the residual. WikiText perplexity rises from 12.71 to 20.13 for SpinQuant and 11.38 to 18.60 for FlatQuant. FPTQuant goes from 11.71 to 17.17, reversing its ordering with FlatQuant.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=7)

> “(i) Linears+KV is a popular setting and simplest … (iii) includes all activations except for the residual.”

##### Our interpretation of the idea

A four-bit label on cached keys and values leaves open how accurately the model computes attention probabilities and mixes those values. Keeping a sensitive intermediate at higher precision could favor a method that handles the remaining tensors well. The change in ranking as coverage expands makes the operator list essential when comparing nominally identical precision settings.

#### I.6.10 · LATMiX: Learnable Affine Transformations for Microscaling Quantization of LLMs

**ICML 2026 · #176** · Ofir Gordon, Lior Dikstein, Arnon Netzer, Idan Achituve, Hai Victor Habi

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf) · [Proceedings](https://proceedings.mlr.press/v306/gordon26b.html) · [OpenReview](https://openreview.net/forum?id=dayZnm0dgh)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=22) · [p. 26](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=26)

In MXFP4 a group of values shares a scale, so moving one large entry can change the rounding of its neighbors. LATMiX learns an invertible affine change of coordinates for the activations and a corresponding adjustment to the weights. Several training signals can guide the same transformation, depending on whether calibration targets reconstruction, agreement with a teacher or observed text.

LATMiX uses a factorized parameterization so that the reverse change of coordinates can be computed during optimization. In its LU version a fixed permutation precedes two triangular factors. The lower factor has a unit diagonal and the upper factor has a separately parameterized diagonal. The paper also describes a QR version that combines an orthogonal and a triangular factor.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=1) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=22) · [p. 26](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=26)

On WikiText-2 the authors fit the transformations using mean squared error, divergence from the original model’s predictions or cross-entropy on observed next tokens. They evaluate both held-out language modeling on the same corpus and zero-shot tasks outside it.

Table 8 evaluates both objectives based on token probabilities alongside the feature reconstruction baseline. For context, the unchanged FP16 models score 60.02 and 63.39 on the zero-shot average for Llama and Qwen respectively. Their corresponding WikiText-2 perplexities are 9.75 and 16.71.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=1) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=22) · [p. 26](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=26)

For Qwen3 1.7B MXFP4, changing from teacher KL to next-token cross-entropy on WikiText-2 moved perplexity from 15.11 to 13.42 and five-task zero-shot accuracy from 60.86 to 58.87. Llama 3.2 1B moved from 11.64 to 11.27 and from 56.89 to 56.19 respectively (Table 8).

##### From the paper  ·  [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=22)

> “using CE loss fits better when learning the transformations on the same dataset and task, but worse in zero-shot tasks.”

##### Our interpretation of the idea

An observed word gives a clear training signal but supplies little information about plausible alternatives. A full distribution from the original model can preserve distinctions between alternatives that matter in multiple-choice tests. The reversal across two small models makes calibration objective a practical choice about which behavior to preserve, even when the format and calibration text stay fixed.

#### I.6.11 · Pushing the Limits of Block Rotations in Post-Training Quantization

**ICML 2026 · #219** · Sai Sanjeet, Ian Colbert, Pablo Monteagudo-Lago, Giuseppe Franco, Yaman Umuroglu, Nicholas J. Fraser

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/sanjeet26a.html) · [OpenReview](https://openreview.net/forum?id=nvehxSdMqg)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=8) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=16)

A Hadamard rotation mixes coordinates by taking sums and differences. Applying it to short blocks reduces the amount of work, but the values in a block can spread only to other positions in that block. PeRQ measures activation magnitudes on calibration data and greedily permutes channels to balance the expected sum of absolute values across blocks before rotation.

MassDiff first computes a mean absolute activation for each channel across calibration examples. It visits channels in descending order of that statistic. For each channel the algorithm calculates the sum that would result from adding it to each block still open and picks the smallest. A block leaves the candidate list as soon as it reaches capacity. Concatenating the blocks defines the channel order.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=8) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=16)

The authors compare the same blockwise rotation with and without that rearrangement in two quantization pipelines. They add GSM8K generation to WikiText-2 perplexity and five zero-shot tasks for the INT4 Llama 3 experiment.

Table 10 pairs the two PeRQ variants with MR-Qronos and a modified SpinQuant implementation. The latter replaces SpinQuant’s full-vector online transform with blocks of 32 to match the permutation experiment. The five zero-shot columns are ARC-Challenge, ARC-Easy, PIQA, WinoGrande and HellaSwag. GSM8K has its own column.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=8) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=16)

In Table 10, the Llama 3 8B INT4 SpinQuant variant with online block Hadamard width 32 and no permutation scored 1.2 on GSM8K versus 45.9 after PeRQ permutation and 75.4 in BF16. The corresponding WikiText-2 perplexities were 11.6, 8.4 and 6.5.

##### From the paper  ·  [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=16)

> “the contrast is most pronounced on GSM8K, where MR-Qronos and the SpinQuant variant collapse to near-random”

##### Our interpretation of the idea

A rotation confined to 32 channels can only spread an outlier among those neighbors. Several large values placed together can exhaust the local range even if most other blocks have ample room. The result gives a reason to inspect grouping when adopting small, fast transforms. It leaves the performance of an unrestricted full-vector SpinQuant rotation open.

#### I.6.12 · ReSpinQuant: Efficient Layer-Wise LLM Quantization via Subspace Residual Rotation Approximation

**ICML 2026 · #187** · Suyoung Kim, Sunghyun Wee, Hyeonjin Kim, Kyomin Hwang, Hyunho Lee, Nojun Kwak

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf) · [Proceedings](https://proceedings.mlr.press/v306/kim26bv.html) · [OpenReview](https://openreview.net/forum?id=rS6SbpH6Ek)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=7)

A single rotation shared by all transformer layers can be folded into their weights before inference. If adjacent layers choose different rotations, the representation passed between them also needs a change of coordinates. ReSpinQuant folds the large rotations into the weights offline and approximates the remaining change in a smaller subspace during inference.

For neighboring layers, the authors subtract the identity from the exact transition matrix. The leading left singular vectors of this difference define the subspace where the bases disagree most. Projecting the original transition into that subspace can lose orthogonality. A second decomposition replaces the projected matrix by the product of its left and transposed right singular vectors, giving an orthogonal map there.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=6)

The accuracy comparison covers global and layerwise methods at three and four bits. A separate four-bit H100 benchmark measures prompt and decoding latency at sequence length 2,048 with a rank-32 residual rotation.

The authors use WikiText-2 for both calibration and perplexity evaluation. The accuracy average is based on BoolQ, PIQA, Social IQa, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA and LAMBADA. These task scores come from zero-shot evaluation, separate from the GPU latency measurements.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=7)

On Llama 3 8B W4A4, FlatQuant and SpinQuant gave similar WikiText-2 perplexity (7.73 vs 7.50). At W3A3 the gap grew to 133.52 vs 15.07 and nine-task accuracy fell to 33.81 vs 48.77 (Table 1). ReSpinQuant also slightly increased decode latency vs SpinQuant at all reported W4A4 batch sizes, e.g. 123.45 vs 120.38 ms at batch one on H100 (Table 3).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bv/kim26bv.pdf#page=8)

> “ReSpinQuant (rank r = 32) demonstrates comparable inference speed to the globally-rotated SpinQuant baseline across all batch sizes.”

##### Our interpretation of the idea

A transformation that keeps most values well inside a four-bit grid may still leave too little resolution at three bits. The large change in the relative performance of two baselines makes a four-bit ranking a weak basis for choosing a three-bit method. The timing table answers a separate question about the cost of keeping layers in different coordinate systems.

#### I.6.13 · WUSH: Near-Optimal Adaptive Transforms for LLM Quantization

**ICML 2026 · #155** · Jiale Chen, Vage Egiazarian, Roberto L. Castro, Torsten Hoefler, Dan Alistarh

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chen26z.html) · [OpenReview](https://openreview.net/forum?id=ZsECxUkbKB)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=5) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=7) · [p. 25](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=25)

Changing the coordinates of a layer’s activations requires a compensating change to the weights so that their product remains the same before rounding. WUSH estimates how large values typically are on both sides of the product. It uses these second moments to adapt a fixed Hadamard transform within blocks, allowing scaling as well as rotation.

In the single-operand derivation, the authors factor the input second moment into directions and squared scales. They minimize a bound involving both the transformed magnitudes and the norm of the inverse transform. The solution sets the new directional scales proportional to the square roots of the old ones. At inference a fused kernel applies a distinct dense matrix to each block and quantizes its output.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=8) · [p. 25](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=25)

In the Llama comparison the authors also apply nearest rounding with either the identity or a fixed Hadamard transform under two four-bit floating-point formats. They report MMLU with reasoning prompts, GSM8K, HellaSwag and WinoGrande separately, alongside complete rotation methods.

Table 2 uses the LM Evaluation Harness. Each format has an identity and a Hadamard row under direct rounding, plus a second pair using GPTQ error compensation. The authors compute recovery by dividing the four-task average by the BF16 average of 78.93.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=8) · [p. 25](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=25)

Table 2 reports Llama 3.1 8B Instruct W4A4. A Hadamard transform before RTN lowered four-task accuracy from 74.73 to 74.05 under NVFP4, but raised it from 69.32 to 70.45 under MXFP4. For MXFP4 the full QuaRot recipe fared worse still at 62.90.

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=9)

> “Our construction, WUSH, combines a fixed Hadamard backbone with a data-aware component derived from second-order statistics”

##### Our interpretation of the idea

A transform that shrinks an activation outlier also changes the weights it multiplies. Whether the exchange pays off depends on which values the format represents accurately after scaling. The identity and Hadamard rows give a relatively direct comparison. The much larger MXFP4 loss with the full QuaRot procedure cannot be assigned to the same isolated transform.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### The rotation that wins at 8B loses all three comparisons at 70B

[ResQ, ICML 2025, Tables 1 and 9](https://proceedings.mlr.press/v267/saxena25b.html) compares SpinQuant’s learned rotations with QuaRot’s fixed rotations using GPTQ and four-bit weights, activations and KV states. On Llama-3-8B, switching to SpinQuant lowers WikiText perplexity from 7.8 to 7.4 and raises zero-shot MMLU from 53.2 to 56.2. At 70B, perplexity rises from 5.7 to 6.2, MMLU drops from 65.3 to 59.4 and the commonsense mean falls from 67.6 to 65.7 after improving at 8B.

**Test.** The 8B cost rises from 17 to 101 A100 GPU-minutes. Before extrapolating that investment, rerun both rotations with identical calibration and quantization code at the target size. The published comparison changes complete pipelines.

### A small rotation cannot move energy outside its block

Rotating 32 channels at a time is cheaper than mixing the full width. In [PeRQ, ICML 2026, Tables 1–2](https://proceedings.mlr.press/v306/sanjeet26a.html), MR-GPTQ/BRQ on Llama-3-8B reaches WikiText-2 perplexity 7.4 and a five-task mean of 63.4 in MXFP4. With INT4 the same approach gives approximately 7,000 and 35.1. Learning block rotations with BRQ-Spin still gives about 5,000 and 34.8 in INT4.

**Diagnostic.** An orthogonal transformation preserves the squared norm within each block. If a few blocks carry most of the energy, training longer within those boundaries cannot redistribute it. Compare a fixed channel permutation before rotation with an equally expensive learned rotation, keeping the number format fixed.

## Future work

### Which graph symmetries leave the most room for quantization?

QuaRot provides a hand-designed assignment of bases to a decoder. Express the graph as variables on tensor edges with equality constraints at residual additions and restricted groups at nonlinearities. Characterize the dimension of the remaining symmetry group when embeddings are tied and query heads share keys. Optimize over a complete parameterization on small networks. If the additional degrees of freedom fail to improve distortion over a single residual basis, isolate the constraints that make them redundant.

### How much freedom remains at rotary position boundaries?

RoPE-Aligned Q/K Rotations limits exact single-head mixing for distinct frequencies. Real checkpoints can include repeated frequencies, a partial rotary subspace and groups of readers sharing a key. Characterize the joint transformations preserving every reader’s logits for these cases. Compare exact solutions with approximations constrained only over a finite position range. Measure the largest logit discrepancy at longer distances before rounding. A short-context win accompanied by growing dense discrepancy indicates a changed attention model.

### Which directions should fill an unobserved complement?

ThinQuant can solve a reduced problem on the observed span. Many full orthogonal maps can agree there while acting differently elsewhere. Fix the learned action and complete the basis using random directions, weight statistics or a minimax design over plausible missing inputs. Characterize which completions leave the transformed weights equally easy to round. Compare rare-domain loss at identical calibration outputs. If all completions agree, optimizing the complement is unnecessary for that model and format.

### Can an affine transformation be certified safe to fold?

AffineQuant and FlatQuant can produce mathematically equivalent maps whose finite-precision products differ. Develop a per-edge bound that combines the singular spectrum, inverse approximation, broadcast scale rounding and actual accumulator format. Optimize under a budget for dense discrepancy. Compare with a condition-number penalty and explicitly evaluate the unquantized graph after export. A useful bound must distinguish transformations with similar condition numbers but different errors on the input directions the layer receives.

### Which outliers should a permutation put in the same block?

PeRQ balances activation mass before local rotations. Two channels with identical marginal peaks can fire together, alternate or nearly cancel. Form groups from signed coactivation statistics and compare them with mass balancing and random permutations at identical transform width. Preserve the permutation on both gate and up branches and on the down projection. A remaining advantage for global mixing would indicate structure that even an informed local partition cannot capture.

### How many stages does a sparse rotation need?

ButterflyQuant and MirrorQuant impose different limits on information flow. After a fixed number of pair stages, each output depends on a bounded number of inputs. A short reflection chain touches all coordinates but fixes a large orthogonal complement. Derive worst-case lower bounds for spreading a set of concentrated directions under each constraint. Test the predicted hard cases at equal measured bandwidth. Real layers far below those bounds would motivate distribution-specific complexity measures.

### Which rotations help after the best possible compensation?

Activation-Guided Compensation and Orthogonal Residuals separates what a linear correction could repair. Use the irreducible component to screen bases before solving for weights. Compare rankings after unconstrained regression, after groupwise rounding and after the deployed error-feedback solver. Measure when the ranking reverses as bits decrease. A small continuous residual paired with poor discrete performance would justify adding a cost for how far the ideal correction lies from the available grid.

### Can one basis serve every operating precision?

SpinQuant optimizes for a particular simulated network. A single checkpoint can face several activation policies and cache formats. Learn a residual basis minimizing worst-case regret against separately trained bases, while allowing per-format scales. Compare with the same random basis across all policies and charge any additional learned parameters. If the achievable regret remains high, locate conflicting layers by allowing one basis change at a time.

### Does a learned rotation redirect errors away from sensitive outputs?

DartQuant emphasizes activation distributions, while SpinQuant allows downstream loss to guide the basis. Match the two methods on observed clipping, group peaks and total local error. Then estimate the effect of each residual on the next block by a Jacobian-vector product and verify it with a finite perturbation. If the propagated advantage disappears on held-out tasks or after cache rounding, the fitted sensitivity may be specific to the calibration trajectory.

### Can a basis remain useful through checkpoint updates?

QuaRot can fold a transform into frozen weights. Merging an adapter changes the pretrained matrix and may invalidate the chosen basis. Bound the change in group ranges and assignments from the update’s projection onto the rotated axes. Compare incremental repair of a few pair rotations with full retraining and unchanged weights in the old basis. Hold update norm fixed while varying its alignment with clipping boundaries. A useful trigger should predict when reuse fails before another calibration run.
