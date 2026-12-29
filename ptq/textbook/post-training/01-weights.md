# Weight-only quantization

## Core

- [AdaRound (2020)](https://arxiv.org/abs/2004.10568v2) — Makes the rounding decision itself a variable fitted on calibration activations. It explains why independent nearest weights can damage a layer even on a fixed grid. Its relaxed decisions need optimization and hardening. · [Related code comparison](../../repository-walkthroughs/core/2004.10568.md)

- [Optimal Brain Compression (2022)](https://arxiv.org/abs/2208.11580v2) — Derives the Optimal Brain Quantizer update for committing one weight and optimally moving the remaining continuous weights. This gives compensation a precise objective. Row-specific greedy orders make the solve expensive. · [Repository walkthrough](../../repository-walkthroughs/224-Optimal-Brain-Compression.md)

- [GPTQ (2022)](https://arxiv.org/abs/2210.17323v2) — Shares an elimination order across output rows, factors the inverse curvature once and delays trailing updates. It makes second-order weight fitting practical at language-model scale, while early discrete choices remain binding. · [Repository walkthrough](../../repository-walkthroughs/core/2210.17323.md)

- [AWQ (2023)](https://arxiv.org/abs/2306.00978v6) — Rescales channels using activation statistics and searches clipping bounds. Protecting salient columns by changing their units alters the grids shared with their neighbors. · [Repository walkthrough](../../repository-walkthroughs/core/2306.00978.md)

## Methods

### Improving the starting representation

- [QuIP (2023)](https://arxiv.org/abs/2307.13304) — Applies orthogonal transformations to spread concentrated weight and curvature directions before adaptive rounding. Its analysis clarifies why a favorable basis helps a quadratic solver. The chosen basis also changes which entries share a scale.

- [QuIP# (2024)](https://arxiv.org/abs/2402.04396v2) — Combines randomized Hadamard transforms with joint rounding of eight coordinates to structured codewords. This exploits the distribution induced by preprocessing, though final model quality also depends on optional fine-tuning.

- [OWQ (2023)](https://arxiv.org/abs/2306.02272v4) — Reserves sensitive input columns at high precision and compensates during reconstruction. Whole-column protection simplifies the exception set but can spend extra bits on insensitive entries.

- [SpQR (2023)](https://arxiv.org/abs/2306.03078v1) — Isolates individually costly weights and compresses group metadata. Fine-grained exceptions rescue difficult entries while introducing an additional sparse representation.

- [SqueezeLLM (2023)](https://arxiv.org/abs/2306.07629v4) — Fits nonuniform scalar centroids using sensitivity estimates and separates difficult values. Fitting centroids addresses uneven weight distributions while leaving correlated errors across coordinates largely unresolved.

- [MagR (2024)](https://arxiv.org/abs/2406.00800v2) — Penalizes maximum weight magnitude while preserving the sampled layer response before rounding. Weight changes that are cheap on the sample can become expensive on unseen directions.

- [Q2N (2025)](https://arxiv.org/abs/2506.11044v3) — Approximates a projection into weakly constrained input directions to reduce the visible component of quantization error. A small calibration null-space residual gives limited protection against a changed input population.

- [SINQ (2025)](https://arxiv.org/abs/2509.22944v4) — Normalizes both weight axes to estimate useful channel scaling without activations. This extends simple weight-only rounding to a data-free setting, with no direct evidence about deployment-specific channel frequencies.

- [HQQ, author report (2023)](https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models) — Alternates shrinkage of an auxiliary error with an update of the affine grid under a robust weight objective. This is a calibration-free comparator for search procedures that require activations.

### Revisiting integer assignments

- [QuantEase (2023)](https://arxiv.org/abs/2309.01885v2) — Updates discrete coordinates against the layer reconstruction objective and offers a variant retaining outliers. Repeated sweeps can reverse poor early choices but can still stop at a coordinate-wise minimum.

- [CDQuant (2024)](https://arxiv.org/abs/2406.17542v3) — Uses greedy coordinate descent for large language-model weight matrices. It changes which decisions receive further work while retaining dependence on the chosen reconstruction target.

- [DiscQuant (2025)](https://arxiv.org/abs/2501.06417v1) — Uses discrepancy theory to coordinate rounding with sample gradients. Its approximation guarantee relies on structure in the gradient space and permits some weights to remain unrounded.

- [ADMM-Q (2026)](https://arxiv.org/abs/2605.11222v2) — Separates a continuous reconstruction solve from enforcement of the quantization constraints. It can adjust many entries together, with convergence behavior tied to the splitting procedure and penalty.

- [ReQuant (2026)](https://arxiv.org/abs/2608.07019) — Starts from an existing quantized model and revisits codes on its frozen grid without backpropagation. Additional sweeps can improve a local fit while leaving a poor scale choice intact.

- [Distributionally Robust Quantization (2026)](https://arxiv.org/abs/2610.11226v1) — Refines integer codes against a constrained family of input distributions. This addresses overfitting to a single moment matrix but makes the uncertainty set a modeling decision.

### Joint scale and code optimization

- [LeanQuant (2024)](https://arxiv.org/abs/2407.10032) — Fits grids using the estimated cost of errors under inverse curvature. Outliers in that sensitivity can dominate an ordinary range fit. The selected levels remain tied to the calibration estimate.

- [JointQ (2026)](https://arxiv.org/abs/2611.20384) — Evaluates integer switches with a refitted scale and jointly updates group scales across a row. Accounting for group coupling leaves a discrete search and the final representation of the fitted scales.

- [Micro-Rotated GPTQ (2025)](https://arxiv.org/abs/2509.23202v3) — Combines local rotations, format-aware scale selection and compensation for microscaled FP4. The best treatment differs between power-of-two and fractional block scales.

- [Four Over Six (2025)](https://arxiv.org/abs/2512.02010v5) — Allows NVFP4 blocks to aim their maximum at four or six. It changes resolution near large entries cheaply, while testing a narrow family of possible scales.

- [H-Scale (2026)](https://arxiv.org/abs/2608.28113v1) — Searches legal E4M3 scales with input-energy weights for each NVFP4 group. The diagonal approximation allows independent searches but ignores cross-channel cancellation.

- [Schur Replay (2026)](https://arxiv.org/abs/2609.36654v1) — Replays compensation within candidate NVFP4 blocks and scores the error after continuous adjustment of later columns. A better immediate prediction still leaves the cost of their eventual discrete rounding uncertain.

- [FOCUS (2026)](https://arxiv.org/abs/2608.01847v1) — Relaxes the tie between the scale used to assign FP4 codes and the one used to decode them. Learned coefficients can vary within a stored block and disappear after fitting, at the expense of more variables to optimize on calibration data.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p1)

[k-bit scaling laws](../../../output/main-conference.html#paper-Q047) · [Quantization at Scale](../../../output/main-conference.html#paper-Q337) · [BiE](../../../output/main-conference.html#paper-Q093) · [MagR](../../../output/main-conference.html#paper-Q381) · [MLGPTQ](../../../output/main-conference.html#paper-Q372) · [BlockDialect](../../../output/main-conference.html#paper-Q110) · [GANQ](../../../output/main-conference.html#paper-Q148) · [GuidedQuant](../../../output/main-conference.html#paper-Q115) · [EntQuant](../../../output/main-conference.html#paper-Q214) · [INT vs. FP](../../../output/main-conference.html#paper-Q159) · [MixFP4](../../../output/main-conference.html#paper-Q262) · [NeUQI](../../../output/main-conference.html#paper-Q198) · [SINQ](../../../output/main-conference.html#paper-Q207)

### Manuscript studies

#### I.1.1 · The case for 4-bit precision: k-bit Inference Scaling Laws

**ICML 2023 · #047** · Tim Dettmers, Luke Zettlemoyer

[Paper](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf) · [Proceedings](https://proceedings.mlr.press/v202/dettmers23a.html) · [OpenReview](https://openreview.net/forum?id=i8tGb1ab1j)

##### What the paper does  ·  [p. 1](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=1) · [pp. 3–4](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=3) · [pp. 6–8](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=6)

At a fixed storage budget, spending twice as many bits on each weight leaves room for half as many weights. Dettmers and Zettlemoyer compare these choices across checkpoints ranging from 19 million to 176 billion parameters. They leave inputs at 16 bits and vary weight precision from three to eight bits. One part of the study asks how much of the loss at three bits comes from just a few hidden dimensions.

The authors call their selection rule proxy quantization. For each output unit of a linear layer, they measure the standard deviation of its incoming weights. They rank units by that spread, then keep the corresponding input columns of the next layer at higher precision. These statistics come from the checkpoint, so the rule needs no calibration examples. A separate choice sets how many neighboring weights share a scale when the remaining weights are rounded.

##### How the authors studied it  ·  [p. 1](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=1) · [p. 4](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=4) · [pp. 6–8](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=6)

The full sweep spans BLOOM, OPT, NeoX/Pythia and GPT-2. In the three-bit OPT and Pythia runs with selective protection, the authors preserve the highest-ranked 2% of dimensions at 16 bits and include that cost in the budget.

The zero-shot average includes LAMBADA, WinoGrande, HellaSwag and PIQA. Figure 4 plots the OPT and Pythia families separately with and without the selective rule. Figure 5 varies the use of local scales and reports LAMBADA accuracy against total stored bits. The accompanying comparison includes GPTQ configurations with blocks in addition to the unblocked reference.

##### Reported results  ·  [p. 1](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=1) · [pp. 6–8](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=6)

Keeping selected outlier units at higher precision stabilized three-bit OPT and Pythia, yet four-bit models still scaled better in zero-shot accuracy per stored bit (Figure 4). Three-bit GPTQ without blocks also trailed three-bit floating point with blocks of 64 and proxy quantization (Figure 5).

##### From the paper  ·  [p. 6](https://proceedings.mlr.press/v202/dettmers23a/dettmers23a.pdf#page=6)

> “However, despite this improvement, 4-bit precision still provides better scaling.”

##### Our interpretation of the idea

A small group of unusually influential channels can make very coarse rounding look worse than necessary. Protecting those channels is useful if the recovered quality exceeds what the same memory would buy elsewhere. Plotting total bits charges for that protection. Neither the group size nor the storage comparison determines how quickly a particular decoding kernel can use the representation.

#### I.1.2 · Intriguing Properties of Quantization at Scale

**NeurIPS 2023 · #337** · Arash Ahmadian, Saurabh Dash, Hongyu Chen, Bharat Venkitesh, Zhen Stephen Gou, Phil Blunsom, Ahmet Üstün, Sara Hooker

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6c0ff499edc529c7d8c9f05c7c0ccb82-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=1) · [pp. 4–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=4) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=10)

The paper examines whether language models trained with different numerical formats and optimization settings respond differently to a common post-training conversion. The authors vary floating-point precision, weight decay, dropout and gradient clipping during pretraining. They inspect the spread and rounding error of activations entering attention projections and measure changes in downstream task scores after conversion.

Each model learns next-token prediction on a mixture of Common Crawl and C4. AdamW keeps a full-precision copy of the parameters while the forward and backward passes use the chosen half-precision format. The authors cross FP16 and BF16 with weight decay values of 0.1 and 0.01. In separate experiments, they apply dropout to attention and feed-forward outputs immediately before the residual additions.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=1) · [pp. 4–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=4) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=10)

The study compares 6B decoder-only models trained for the same number of steps. The authors also carry selected settings into a 52B training run and evaluate the checkpoint with both eight-bit and four-bit weights.

Training uses batches of 256 and a cosine schedule with 1,500 warmup steps. The authors evaluate each checkpoint before and after conversion on eight zero-shot tests, including both COPA splits, HellaSwag, PIQA, StoryCloze, WinoGrande, Paralex and LAMBADA. The reported changes compare each converted checkpoint with its own unconverted scores.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=1) · [pp. 4–8](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=4) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=10)

At 6B and 75,000 pretraining steps with weight decay 0.01, Figure 3 reports mean relative change in task scores after INT8 PTQ of −1.73% after FP16 training and +0.77% after BF16. With selected training choices the 52B model averages +0.08% for INT8 weights and activations, yet loses 3.6% with column-wise INT4 weights.

##### From the paper  ·  [p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/6c0ff499edc529c7d8c9f05c7c0ccb82-Paper-Conference.pdf#page=6)

> “We observe that fp16 training consistently leads to models which are far more sensitive to post-training quantization.”

##### Our interpretation of the idea

A trend across unrelated checkpoints can mix the effect of model size with the training choices normally made at each size. The fixed-size comparison gives a reason to consider pretraining arithmetic when selecting a model for conversion. I would also compare absolute post-conversion scores across training runs. A small percentage loss can reflect a weaker starting checkpoint as well as greater robustness.

#### I.1.3 · BiE: Bi-Exponent Block Floating-Point for Large Language Models Quantization

**ICML 2024 · #093** · Lancheng Zou, Wenqian Zhao, Shuo Yin, Chen Bai, Qi Sun, Bei Yu

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf) · [Proceedings](https://proceedings.mlr.press/v235/zou24d.html) · [OpenReview](https://openreview.net/forum?id=DbyHDYslM7)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=5)

Ordinary block floating point chooses a single exponent from the largest value in a block, setting the scale for every other entry. BiE splits the block at a predetermined magnitude threshold. It stores separate shared exponents for ordinary entries and for values above that threshold.

Threshold selection uses the mean squared difference between tensors and their rounded versions. The search evaluates a subset of candidate thresholds and fits a Gaussian process with a Matérn kernel to the measured errors. An expected improvement criterion selects the next candidate. Each new measurement updates the fitted error surface, which guides subsequent choices of where to separate the two ranges.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=7)

The authors evaluate four OPT model sizes on WikiText-2. They compare conventional block floating point and BiE at three and four bits, and include SmoothQuant at six and eight bits.

Calibration uses 128 random samples from the Pile. Both block formats group 16 consecutive row elements for weights and activations. The stated three or four bits count mantissa precision, with five bits per shared exponent. Matrix multiplications use the simulated low-precision formats while operations such as softmax and layer normalization stay in FP16.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=7)

On OPT-66B, SmoothQuant's WikiText-2 perplexity rose from 9.62 at W8A8 to 3,383.21 at W6A6. At W4A4, block floating point reached 14.16 and BiE 9.82 (Table 2). W3A3 BiE still gave 32.41 against 9.12 FP16.

##### From the paper  ·  [p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zou24d/zou24d.pdf#page=2)

> “BiE uses a bi-shared exponent, one for the normal values part and the other for the outlier values part”

##### Our interpretation of the idea

An unusually large entry can force a single shared exponent to discard useful digits throughout its block. A second exponent could protect the smaller entries even when each receives few digits. The within-width comparison tests that benefit more directly than the comparison to SmoothQuant, where the scale metadata and arithmetic also change.

#### I.1.4 · MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization

**NeurIPS 2024 · #381** · Aozhong Zhang, Naigang Wang, Yanxia Deng, Xin Li, Zi Yang, Penghang Yin

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9a987c98a7f36cc83f9065df3ca4f9e0-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=4) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7)

MagR changes the weights of a trained layer before quantization. On a set of calibration examples it fits the outputs of the original layer while penalizing the largest absolute weight values. The resulting matrix becomes the input to a separate rounding algorithm.

For a column of weights the objective has two terms. The first measures the squared difference between the outputs produced by the old and new columns on the calibration inputs. The second charges for the absolute value of the largest entry in the new column. A proximal gradient step first follows the derivative of the output error and then applies the magnitude penalty. Several entries of the column can change during this second operation.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7)

The authors pair this preprocessing with a version of OPTQ and compare it with QuIP. The ungrouped experiment uses two-bit weights and 16-bit activations on three sizes of Llama 2. It measures next-token perplexity on WikiText-2 and C4.

The authors obtain calibration inputs by running examples through the layers they have already quantized. For per-channel quantization they set the penalty coefficient to 0.001. The ungrouped experiment uses a single scale along the relevant channel and evaluates the resulting checkpoint on WikiText-2 and C4. The paper also gives results with smaller groups.

##### Reported results  ·  [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7)

MagR+OPTQ† improves ungrouped W2A16 WikiText-2 perplexity over QuIP on Llama 2 7B (16.73 vs 27.13) and 70B (5.95 vs 6.33) but loses at 13B (11.14 vs 10.09). C4 shows the same intermediate reversal.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=1)

> “diminishes the maximum magnitude of the weights and smooths out outliers, while preserving the layer's output”

##### Our interpretation of the idea

A comparison of only the smallest and largest models would make MagR look consistently preferable. The middle model changes that decision on both corpora. We find the agreement across corpora worth keeping because it weakens a single-dataset explanation. Both corpora still use the same checkpoint, and the two pipelines also use different rounding methods.

#### I.1.5 · Efficient Multi-task LLM Quantization and Serving for Multiple LoRA Adapters

**NeurIPS 2024 · #372** · Yifei Xia, Fangcheng Fu, Wentao Zhang, Jiawei Jiang, Bin Cui

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/747dc7c6566c74eb9a663bcd8d057c78-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=1) · [pp. 4–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=4)

LoRA-Inlaid serves multiple tasks with separate low-rank adapters on one quantized language model. Each adapter adds a task-specific change to the same base weights. MLGPTQ calibrates one set of rounded base weights by comparing layer outputs before and after quantization across the different tasks.

The authors run the calibration inputs for each task through the model with that task’s adapter loaded. The inputs seen by a later layer thus include the effects of the adapter in earlier layers. For a shared weight matrix the authors compare the outputs made with the original and rounded weights while using the same adapter on both sides. They keep task-specific information during the computation and apply a maximum-based aggregation when choosing the correction.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=1) · [pp. 4–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=4)

The translation comparison includes nearest rounding and a version of GPTQ adapted to share the base weights across adapters. The authors evaluate the resulting model separately for each language, including Swahili.

The evaluation separates individual language pairs from summary and code-generation tasks. For each column the base weights are shared, and the task determines which adapter is active. The Swahili comparison takes three rows from the same four-bit table. The paper also reports a modified AWQ version, whose score in that column is 30.11.

##### Reported results  ·  [pp. 5–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=5)

In the four-bit translation experiment on p. 7, the Swahili scores are 28.94 for the modified GPTQ variant, 30.46 for nearest rounding and 31.20 for MLGPTQ.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/747dc7c6566c74eb9a663bcd8d057c78-Paper-Conference.pdf#page=1)

> “mainstream quantization methods would prevent the base LLM from being shared among tasks”

##### Our interpretation of the idea

We treat sharing as part of the question because the point of serving many adapters is to avoid replicating the large model. An individually merged checkpoint is a reasonable quality reference for one customer. It would make the memory comparison misleading for a service with many customers. The Swahili result concerns the shareable GPTQ variant specifically.

#### I.1.6 · BlockDialect: Block-wise Fine-grained Mixed Format Quantization for Energy-Efficient LLM Inference

**ICML 2025 · #110** · Wonsuk Jang, Thierry Tambe

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf) · [Proceedings](https://proceedings.mlr.press/v267/jang25c.html) · [OpenReview](https://openreview.net/forum?id=Y0yXuQtPn8)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=4) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=9)

BlockDialect offers several four-bit formats with different sets of representable values. For a block of activations the two-stage selector first uses the largest magnitude to narrow the choice to a pair of formats. It then counts how many entries fall in the range where each candidate has lower rounding error.

The preprocessing circuit derives a shared exponent from the block maximum. It aligns each mantissa to that exponent and truncates it to an intermediate number with three integer and two fractional bits. The extra fractional bit supports rounding. For the two candidate formats the authors tabulate where one has smaller error and reduce the resulting range tests to Boolean expressions over those five bits.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=4) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=9)

The authors implement two selection circuits in SystemVerilog and synthesize them with a 130 nm process. One tries 16 formats and compares the squared reconstruction errors. The other makes a two-stage decision in one pass using five-bit fixed-point values, logical operations and counts.

The comparison covers the format selection logic. The authors try to match latency across implementations and simplify the exhaustive circuit by replacing half-precision arithmetic with fixed-point operations and dropping low bits. They report the synthesized clock frequency and the number of clock cycles separately, alongside power and circuit area.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=4) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=9)

After fixed-point conversion and truncation, the squared-error selector reached 83.3 MHz and took eight cycles against a 100 MHz target. The two-stage selector reached 100 MHz in five cycles. The squared-error circuit occupied 9.32 times as much area and consumed 6.9 versus 0.7 mW (Table 7).

##### Further evidence  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=7)

Table 1 runs the same format at two different levels of coverage. For Llama 3 8B with a block size of 64, the 4.14-bit BlockDialect row gives WikiText-2 perplexity of 7.30 and mean accuracy of 71.51% when quantization covers linear products. Extending it to products between activations changes those values to 8.55 and 66.60%. FP16 gives 6.14 and 74.45%. Effective bits include the cost of representing the block scales or format identifiers.

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jang25c/jang25c.pdf#page=9)

> “MSE-based logic fails to meet timing at 100MHz (synthesized at 83.3MHz)”

##### Our interpretation of the idea

A search over formats is easy to justify when a weight block can be encoded once and reused. For activations the same work recurs as inputs arrive. A selector can consume enough time and chip area to offset the advantage of cheap multiplication. The synthesis measurements test that cost locally. Predicting application speed also requires knowing how selection overlaps with arithmetic.

#### I.1.7 · GANQ: GPU-Adaptive Non-Uniform Quantization for Large Language Models

**ICML 2025 · #148** · Pengxiang Zhao, Xiaoming Yuan

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf) · [Proceedings](https://proceedings.mlr.press/v267/zhao25ae.html) · [OpenReview](https://openreview.net/forum?id=pkKQGJ5d99)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=4) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=8)

GANQ learns a set of allowed weight values for each layer. Those values can be unevenly spaced, and a GPU lookup table maps the stored indices to values during multiplication. The paper also tests two ways of assigning weights to an evenly spaced grid. Direct rounding picks the closest level, while GPTQ uses calibration activations to adjust remaining weights as each choice is made.

For a fixed row of codebook values, the authors minimize error in the linear layer’s output on calibration inputs. A triangular factor of the input second-moment matrix gives an order for assigning the indices. The last weight takes its nearest code. Moving backward through the row, each subsequent decision includes the weighted residuals of the assignments already made.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=7)

Its WikiText-2 comparison includes two uniform-grid baselines with groups of 128 weights. The authors report direct nearest rounding and GPTQ for several Llama and OPT checkpoints at three and four bits, separately from GPU timing measurements.

Calibration draws sequences of 2,048 tokens from the first C4 shard, using 128 sequences for Llama and 32 for OPT. The separate generation benchmark uses one RTX 4090 and a batch size of one. The profiler records GPU time and peak memory during generation of 1,024 tokens.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=7)

GANQ Table 5 reports that on Llama 3 8B with groups of 128, GPTQ made WikiText-2 perplexity worse than RTN at both four bits (8.97 vs 6.73) and three (19.87 vs 12.07). On Llama 2 7B GPTQ narrowly beat RTN at both widths.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=7)

> “For weight-only quantization with outlier handling, we compare with GPTQ, OmniQuant, and AWQ … each using a group size of 128”

##### Our interpretation of the idea

Using calibration activations to compensate for a rounded weight helps only if the estimated relationships remain useful on evaluation text. A poor calibration fit is one possible explanation for the reversal between Llama generations. Matching clipping, column order and calibration samples across reruns would help distinguish that from an implementation detail specific to one checkpoint.

#### I.1.8 · GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance

**ICML 2025 · #115** · Jinuk Kim, Marwa El Halabi, Wonpyo Park, Clemens Js Schaefer, Deokjae Lee, Yeonhong Park, Jae W. Lee, Hyun Oh Song

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf) · [Proceedings](https://proceedings.mlr.press/v267/kim25d.html) · [OpenReview](https://openreview.net/forum?id=ZawsPjlIGu)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=3) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7)

GuidedQuant uses gradients of the final model loss to estimate how much different output features matter when rounding a layer’s weights. The authors apply the objective to scalar codes that represent individual weights and vector codes that use one dictionary index for a group of weights.

The procedure partitions consecutive output channels into groups. For each calibration position it averages the squared loss gradients over the channels in a group. These averages become diagonal weights in a matrix of input feature products, so a position with a high gradient contributes more to the reconstruction objective. The chosen layer quantizer receives a separate matrix for each group and uses it to encode the associated weights.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=3) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) · [p. 18](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=18)

The authors benchmark end-to-end Llama 2 inference at batch one on an RTX 4090. Their uniform scalar implementation uses LUT-GEMM, the nonuniform scalar implementation uses Any-Precision-LLM and the vector implementation uses QTIP.

The compiled PyTorch pipeline generates 100 tokens. Table 2 fuses the query, key and value projections and the up and gate projections for scalar kernels, while QTIP runs its projections separately. Appendix D.1 also times a fused QTIP implementation using dummy values. For 7B it gives 248 tokens per second at two bits and 176 at four bits.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=3) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7)

At batch one with Llama 2 7B, the two-bit vector kernel delivered 200 tokens/s versus 334 for uniform scalar and 347 for nonuniform scalar at 2.01 bits. At four bits the corresponding figures were 151, 214 and 209 tokens/s, with the nonuniform representation using 4.05 bits (Table 2).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=8)

> “non-uniform scalar quantization offers advantages in inference latency.”

##### Our interpretation of the idea

A vector code lets several weights share a single index and can exploit correlations among them. Those savings matter less if reconstructing a vector from its index stalls the arithmetic units. Each format uses its own decoding kernel here, so a breakdown of lookup, unpacking and multiplication time would help explain the observed throughput gap.

#### I.1.9 · Float8@2bits: Entropy Coding Enables Data-Free Model Compression

**ICML 2026 · #214** · Patrick Putzky, Martin Genzel, Mattes Mollenhauer, Sebastian Schulze, Thomas Wollmann, Stefan Dietzel

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/putzky26a.html) · [OpenReview](https://openreview.net/forum?id=15SdFmonYz)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5) · [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=19)

A fixed two-bit index permits four possible values. EntQuant starts with a larger set of floating-point values and gives common symbols shorter encodings. It adjusts how concentrated the distribution of weights is to meet an average storage target. At about two bits per weight the authors report roughly 35 distinct values in use, with the actual code length varying across symbols.

Each layer starts with scales determined by maximum absolute weights. An L-BFGS optimizer updates only the scales, using a straight-through estimate of derivatives through rounding. A penalty on the sum of absolute reconstructed weights encourages concentration near zero. The authors vary its coefficient to target different symbol entropies and examine the fraction of weights assigned exactly zero separately.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=6) · [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=19)

They report C4 perplexity and eight-task zero-shot accuracy for several Llama generations, including two 70B checkpoints.

Table 3 compares data-free methods on base models. HQQ has separate rows for groups of 16, 32 and 64 at nominal two-bit precision. The appendix examines how sparsity relates to measured entropy across the same EntQuant checkpoints and separates the contribution of zeros from the distribution of nonzero symbols.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=6) · [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=19)

In Table 3, lowering EntQuant from 2.1 to 1.7 effective bits on Llama 3.1 70B raised C4 perplexity from 9.92 to about 7,900 and reduced eight-task accuracy from 68.6 to 35.5. For Llama 2 70B, perplexity went from 6.47 to 8.43 and accuracy from 67.9 to 60.2.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=1)

> “Our method decouples numerical precision from storage cost via entropy coding”

##### Our interpretation of the idea

The entropy coder can recover the quantized symbols exactly. Quality can still collapse if reaching a lower rate requires forcing too much probability onto a few symbols before coding. A comparison of which layers change most between the two target rates would help explain why networks of the same nominal size tolerate this concentration so differently.

#### I.1.10 · INT vs. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats

**ICML 2026 · #159** · Mengzhao Chen, Meng Wu, Hui Jin, Zhihang Yuan, Jing Liu, Chaoyi Zhang, Yunshui Li, Jie Huang, Jin Ma, Zeyue Xue, Zhiheng Liu, Xingyan Bin, Ping Luo

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chen26fa.html) · [OpenReview](https://openreview.net/forum?id=1GIYHWO9S5)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=6)

The 256 codes of a signed eight-bit integer usually run from −128 to 127. Since zero occupies one code, the two sides of the range differ by one level. The paper examines the effect of that extra negative level on gradients during training, especially when many small groups each choose their own scale.

In the symmetric version the final clamp uses a lower bound equal to the negative of the upper bound. The most negative representable result then has the same magnitude as the most positive one even if the division used before rounding slightly exceeds the nominal range. The scale calculation still uses the maximum absolute input within each group.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=6)

The training comparison uses both the usual range and a symmetric range ending at −127. They set a group scale from its largest absolute value divided by 127. With BF16 arithmetic, rounding the scale can still send a negative extreme to the extra code. They vary group size from 256 to 32.

Figure 2 plots final training loss for group widths 256, 128, 64 and 32. Both integer curves retain a BF16 scale throughout this test, distinct from the exponent-only scale used in the standard microscaling format. A separate reference line gives the loss of BF16 training.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=6)

For a 145M model trained on 20B tokens using BF16 scales, Figure 2 shows a widening training penalty for the asymmetric range as groups shrink. The authors attribute this to gradient bias and report little effect in typical inference tests.

##### Further evidence  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=7) · [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=19)

In a separate inference test the authors cast pretrained weights and activations into each format and compare output probabilities on the reference model’s 25 highest-scoring tokens. Table 12 multiplies the mean KL divergence by a million. On Qwen3-235B-A22B, NVINT4 and NVFP4 give 9,702 and 9,238 before rotation. After a random Hadamard rotation the respective values are 3,931 and 5,786. The lower value switches from the floating-point format to the integer format.

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=4)

> “Finer-grained quantization suffers more because more values fall into the unique negative endpoint”

##### Our interpretation of the idea

A one-sided rounding error may be small on any single update. Repeated updates can accumulate a bias if the opposite extreme has no matching code. Smaller groups increase the fraction of values that set a local extreme. Recomputing the same scales in higher precision could test how much of the effect requires rounding the scale itself.

#### I.1.11 · MixFP4: Enhancing NVFP4 with Adaptive FP4/INT4 Block Representations

**ICML 2026 · #262** · Jiaxiang Zou, Yonghao Chen, Ruilong Wu, Xinyu Chen

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf) · [Proceedings](https://proceedings.mlr.press/v306/zou26d.html) · [OpenReview](https://openreview.net/forum?id=dSjVTpQyIk)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=7)

MixFP4 divides values into blocks and chooses one of two four-bit formats for each block. After the sign bit, E2M1 uses two bits for the exponent and one for the fraction. E1M2 reverses those allocations. MixFP4 records the choice in the sign bit of the shared block scale so the decoder can recover both the scale and the format.

For each block the method computes a candidate scale for each layout and runs quantization followed by reconstruction under both choices. It measures mean squared error against the input block and selects the layout with the smaller error. The implementation retains the two levels of scaling used by NVFP4, with an eight-bit floating-point scale per block and a 32-bit scale for the tensor.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=7)

The authors apply round-to-nearest quantization to five Transformer checkpoints and repeat the comparison with a random Hadamard transform. The same table includes integer and other floating-point block formats.

Table 3 pairs original and randomly transformed runs for Llama 3.2 1B, Llama 3.1 8B and Qwen3 at 4B, 8B and 14B. It reports word perplexity with BF16 references in both columns. The two Mamba models at the end of the table each have a single column.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=7)

In Table 3, adding a random Hadamard transform worsens WikiText perplexity on all five Transformer checkpoints with each of NVFP4, MixFP4 and Four-over-Six under round-to-nearest. On Qwen3-4B NVFP4 moves from 17.34 to 19.22 and MixFP4 from 17.42 to 18.60. NVINT4 improves from 18.88 to 18.11 on the same checkpoint.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zou26d/zou26d.pdf#page=7)

> “+RHT can substantially change the relative ranking of quantizers … MixFP4 remains competitive and frequently retains the best accuracy”

##### Our interpretation of the idea

Spreading a large coordinate over its neighbors can free many useful levels in an evenly spaced integer grid. A floating-point grid already has extra resolution near zero. Rotation can move a large population of small values away from those closely spaced levels. Inspecting the distribution of rounding distances before and after rotation would help test that explanation for the opposing trends.

#### I.1.12 · NeUQI: Near-Optimal Uniform Quantization Parameter Initialization for Low-Bit LLMs

**ICML 2026 · #198** · Li Lin, Xinyu Hu, Xiaojun Wan

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf) · [Proceedings](https://proceedings.mlr.press/v306/lin26l.html) · [OpenReview](https://openreview.net/forum?id=AnCy6IUr2V)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=1) · [pp. 3–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=3)

A uniform quantizer is specified by the distance between adjacent levels and the offset that places the grid relative to zero. The usual minimum and maximum rule fits the grid to the extremes of each group. NeUQI derives an offset for each candidate spacing, allowing it to search for an initialization by varying only one quantity.

For a linear layer the objective is the squared change in output, averaged over inputs. The resulting quadratic form weights errors within a row by the second moments of the input features. The search takes the min–max spacing as an upper bound and samples positive fractions of it at uniform intervals. Each candidate spacing is evaluated with its corresponding offset.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=6)

The authors compare channelwise two-bit methods on both WikiText-2 and C4. Alongside perplexity they report ARC-Challenge, ARC-Easy, HellaSwag, PIQA and WinoGrande accuracy and their average.

The two-bit table includes a row for MagR evaluated without the additional coordinate descent iterations used in its original procedure. Each corpus receives a separate perplexity, and the task average uses only the five accuracy columns. The paper reports each model size separately, including 7B and 13B Llama 2.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=8)

Table 2 shows that GPTAQ cut Llama 2 7B two-bit channelwise WikiText-2 perplexity from GPTQ’s 6,953 to 1,269 and C4 from 2,592 to 246. Five-task accuracy remained around 35% (35.08 vs 34.97). NeUQI reached 17.14, 17.50 and 47.24.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=1)

> “Our NeUQI simplifies the joint optimization of the scale and zero-point by deriving the zero-point for a given scale”

##### Our interpretation of the idea

With four available levels, covering a few extreme weights can leave most of the channel crowded onto one or two values. A better correction procedure may still lower perplexity by a large factor from a nearly unusable starting point. The five downstream tasks show whether that numerical recovery is large enough to change decisions between possible answers.

#### I.1.13 · SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights

**ICML 2026 · #207** · Lorenz K Muller, Philippe Bich, Jiawei Zhuang, Ahmet Çelik, Luca Benfenati, Lukas Cavigelli

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/muller26a.html) · [OpenReview](https://openreview.net/forum?id=XQjgmQ8P1n)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=7)

Each row of a weight matrix combines many input features, while a column contains the weights multiplying one feature. SINQ alternates rescaling rows and columns to balance their variances. It uses patterns in the trained weights to estimate which input channels typically carried large activations, so it can choose the additional column scales without collecting examples.

In the dual-scale representation, recovering a matrix entry involves a shifted integer, an output scale and a second scale indexed by the input channel. The second multiplication can move to the input vector before the matrix product. In that form the kernel uses ordinary shifted integer reconstruction and an additional elementwise input scaling operation for the entire layer.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=7)

In attention layers of Qwen3 1.7B the authors compare its reconstruction of the matrix and the resulting activations with a Hadamard transform followed by nearest rounding. They then measure language modeling at matched storage and repeat the comparison across model sizes.

The attention diagnostic also plots the relationship between average input magnitude and reciprocal column standard deviation, including a shuffled control. The default experiments use groups of 64, a batch size of eight and two scales plus a shift for SINQ. The reported memory includes activations.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=7)

Qwen3 1.7B attention layers had better weight reconstruction under Hadamard plus RTN but usually better activation reconstruction under SINQ. In Table 1 at three bits and 1.28 GB, WikiText-2 perplexity was 32.43 for RTN, 32.40 after Hadamard and 22.39 for SINQ. On Qwen3 32B, Hadamard reduced perplexity from 30.78 to 11.26.

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4)

> “In all cases Hadamard gives better matrix reconstruction, but SINQ better activation reconstruction in most cases.”

##### Our interpretation of the idea

A small error on a weight multiplying a large input can dominate the output of a layer. A method that improves many less influential weights could therefore win on matrix error and still lose on activation error. The stronger Hadamard result at 32B makes it important to repeat the layer-level diagnostic there before generalizing the smaller model’s explanation.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A better scale loses its advantage after rounding

If the inputs are correlated, choosing a grid to preserve layer outputs should beat fitting weights independently. In [AdaRound, ICML 2020, Table 6](https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf#page=7), that change takes four-bit ResNet-18 from 23.99% to 42.89% ImageNet accuracy with nearest rounding. With adaptive rounding the same comparison is 68.60% to 68.62%. The second gain is smaller than the variation across runs.

**Control.** Cross scale selection with rounding on the same checkpoint. Measure time to a target as well as the converged score. An easier starting point may save fitting time even when the final advantage disappears. This example comes from vision.

### Can a four-bit model need more memory than the original?

[TTQ: Activation-Aware Test-Time Quantization to Accelerate LLM Inference On The Fly](https://openreview.net/pdf?id=klXcnEEMjl)

Imagine choosing four-bit weights for a model that will spend the next few minutes completing a program. The calibration set you used last week contained mostly prose. Right now you have several hundred lines of exactly the code the model needs to continue. Could those lines tell you which weights you can afford to round aggressively?

To see why the input matters, take one weight in a linear layer. A rounding error of 0.01 changes its contribution to the output by 0.001 when the input is 0.1, and by 1 when the input is 100. A quantizer can spend more of its resolution on the channels where large inputs make errors expensive. AWQ usually estimates those channel statistics once, on a collection of examples chosen before deployment.

TTQ collects the statistics while reading each new prompt, a stage called prefill. It scales the weight columns according to the observed inputs, quantizes the scaled weights and accounts for the change of scale in the computation. The resulting low-bit weights stay fixed while the model generates the answer. A long answer gives the model many chances to reuse that work.

**What the prompt can tell you about the answer**

A fair prediction test has to hide the continuation from the quantizer. Even if attention prevents an early token from seeing a later one, a scale fitted to the entire sequence can carry information about later tokens back to the beginning. In a follow-up on SmolLM2-135M, the authors used only the observed prefix to prepare three-bit weights in groups of 32, then scored the unseen continuation on WikiText-2.

TTQ beat AWQ in eight of the nine combinations of prefix and continuation length. Hold the continuation at 128 tokens. With a 512-token prefix, perplexity fell from 24.65 to 23.47. With just 32 tokens to estimate the scales, it rose from 34.19 to 34.85. A short prompt may contain little evidence about what comes next. Even a long prompt can be misleading if the user pastes a page of code and asks for a plain-English explanation.

The accuracy case also depends on the precision. On the 1,319 GSM8K problems in Table 6, three-bit Phi-4-mini-instruct scored 59.36% with TTQ and 47.92% with AWQ. At four bits the scores were 75.97% and 74.83%, a difference of about one reported standard error for either score. This is where it matters how much the service pays for the extra fitting.

> “So against AWQ, TTQ **trades memory and speed for accuracy**.”
>
> [Reviewer NbnW · Official review](https://openreview.net/forum?id=klXcnEEMjl&noteId=7BkHrayxyx) · On the cost of fitting each prompt

**When the original and the four-bit copy have to fit at once**

**Primary benchmark** · Serving efficiency · Generate tokens quickly with fewer weight bits read per step. Include the time spent preparing the prompt when judging a whole request.

**Secondary checks** · Perplexity on WikiText-2, Penn Treebank and C4, plus GSM8K arithmetic accuracy. Lower perplexity means better prediction of the next token.

**Model and memory** · Qwen3-4B with four-bit weights for the measurements below. Peak memory was measured on 512 tokens. Request time was estimated for a 512-token prompt and a 128-token answer.

| Qwen3-4B | Peak memory | Request time, estimated |
| --- | ---: | ---: |
| Original BF16 | 7.73 GiB | — |
| AWQ, four bits | 2.67 GiB | 844.2 ms |
| TTQ, four bits | 10.40 GiB | 858.7 ms |

The memory arithmetic is almost visible in the table. The original Qwen3-4B model occupies 7.73 GiB at peak. The separately quantized AWQ model peaks at 2.67 GiB. TTQ needs access to the original weights to fit the next request, and it holds the newly quantized weights to decode the current one. The measured peak of 10.40 GiB is **3.9 times the AWQ peak**. A device with 8 GiB available could accommodate either baseline in this test and still run out of room preparing TTQ.

The time cost looks modest by comparison. The authors estimated the request times from measured prefill and decode rates on an RTX 5090. The difference is 14.5 milliseconds, about 1.7%. For a service handling several requests together, there is another question. A batch of prompts normally shares the same weight matrix. If each prompt has its own matrix, how much of that sharing survives?

These measurements come from three different model families. To decide whether to spend the extra memory, I would repeat the prefix-only quality test on the same checkpoint used for timing, then include a batch of unrelated prompts. One particularly useful comparison would share a single set of fitted scales across that batch. The result would tell us how much of the accuracy gain actually requires a private copy for every request.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=klXcnEEMjl) · [Quality test](https://openreview.net/forum?id=klXcnEEMjl&noteId=sZEpyLbv30) · [Peak memory](https://openreview.net/forum?id=klXcnEEMjl&noteId=YSU9xXi58p)

## Future work

### How much does an irreversible choice really cost?

GPTQ prices the current commitment assuming later entries remain free. Enumerate short rows on fixed grids and compute the difference between each conditional continuous minimum and the best attainable discrete completion. Learn a lower bound on this extra cost from feedback coefficients and distances to later thresholds. Use it to branch only at ambiguous decisions. Compare against equal-work ReQuant sweeps. If the bound is usually loose, a more accurate immediate cost may have little value.

### Can a few elimination orders capture most of the benefit of row-specific search?

Optimal Brain Quantization permits different orders per row. GPTQ shares one. Cluster rows by the locations of expensive trial rounding errors and assign a separate order to each cluster. Derive a bound on the increase in cumulative cost when the chosen order serves rows with dissimilar error profiles. Compare with randomly grouped rows and several global restarts using the same number of factorizations. Freeze physical scale groups so a changed partition cannot explain the gain.

### Can a solver decide which weights to revisit before seeing the answer?

QuantEase and ReQuant show that previous decisions can be revisited. On the first sweep, accumulate an upper bound on the saving available from any single remaining code edit using the current residual correlations. Update the bounds lazily after accepted edits. Check against a complete sweep and an equal-time random subset. Distinguish a bad selection rule from a problem with no useful remaining edits by measuring the full-sweep gain before tuning the rule.

### When must two codes move together?

CDQuant can stop where every single change increases loss. For a fixed grid, derive the pair improvement from two individual costs and the cross term in their errors. Build a sparse interaction graph whose omitted edges have provably insufficient magnitude to make a losing pair profitable. Compare with exhaustive pairs on narrow projections. If beneficial pairs disappear after JointQ refits scales, independent coding decisions may have been blamed for a scale constraint.

### Can calibration determine when to use a robust objective?

Distributionally Robust Quantization protects against an assumed family of activation distributions. Estimate separate uncertainty radii for leading activation directions and their weakly observed complement using disjoint document batches. Derive a worst-case update for this anisotropic family and compare with ordinary diagonal damping at matched reconstruction loss. Include a domain shift entirely outside the measured span. A guarantee confined to the observed subspace should explicitly fail on that control.

### What can weight normalization recover without activations?

SINQ estimates channel scales from weights. MagR and Q2N exploit directions where measured outputs change little. Construct networks with identical weight histograms but different alignments between those weights and the leading input directions. Ask which alignments can be inferred from adjacent weight products alone. Compare predictions with a tiny activation sample of matched fitting cost. A pair requiring incompatible scales despite identical proposed summaries gives a concrete limit on data-free fitting.

### Which apparent outliers disappear after a stronger solve?

OWQ and SpQR choose different granularities of protection. Estimate the value of preserving an entry or column after rerunning the rest of the solver, first with frozen scales and then with neighboring scales refitted. Predict the difference using the entry’s influence on the group range. If the benefit appears only after refitting, a better ordinary grid might replace an exception. Compare the final models at equal bytes including selectors and metadata.

### Can a continuous scale optimum certify a finite one?

JointQ couples group scales through input correlations. For fixed integer codes, bound the loss increase after restricting each scale to the deployed precision. Use the bound to select a neighborhood for exact discrete search. Rank-deficient calibration introduces a useful complication. Multiple continuous optima can round to different models. Compare independent nearest casts with movement along the solution set before conversion, then test the selected representation on independently captured activations.

### Which FP4 blocks actually need compensation replay?

Four Over Six proposes two inexpensive scale targets, H-Scale ranks nearby representable scales and Schur Replay simulates later updates. Derive a bound on how much the neglected interactions can change the ranking of two candidates. Escalate to replay only if the bound overlaps the observed score gap. Compare every skipped decision with full replay on sampled layers. A valuable certificate must cover enough blocks to repay its own computation and remain valid near clipping boundaries.

### How large is the value of changing a tensor-wide FP4 factor?

An NVFP4 tensor factor couples otherwise independent block scales. Under the diagonal H-Scale objective, compute each block’s minimum as a function of the outer factor over its legal local scales. Merge those curves on small projections and exploit the equivalence of doubling one factor and halving another wherever both remain representable. Compare with a fixed outer factor and stronger local search. Gains confined to subnormal blocks would suggest a targeted underflow policy.

### Do different optimization paths find functionally equivalent models?

ADMM-Q, GPTQ and coordinate descent can return different code matrices with nearly identical calibration error. Measure how much of each pairwise difference lies in weak input directions, then test its effect on held-out token margins. Construct a control with the same number and magnitude of changed codes but random locations. If solver differences remain unusually benign, characterize the family of interchangeable assignments and ask whether its least sensitive member can be selected without another full fit.
