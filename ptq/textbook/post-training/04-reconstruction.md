# Block reconstruction and error propagation

## Core

- [AdaRound (2020)](https://arxiv.org/abs/2004.10568v2) — Fits rounding decisions to the original model’s output using the inputs produced by an already compressed prefix. This establishes the asymmetric target. The quality of one intermediate activation still says little about later decisions. · [Related code comparison](../../repository-walkthroughs/core/2004.10568.md)

- [BRECQ (2021)](https://arxiv.org/abs/2102.05426v2) — Reconstructs several layers together and weights errors by squared loss derivatives. It makes the choice of reconstruction boundary and sensitivity metric explicit. Gradient weighting remains an approximation to downstream curvature. · [Repository walkthrough](../../repository-walkthroughs/core/2102.05426.md)

- [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861v1) — Applies layerwise knowledge distillation to large transformers and explores transfer without the original training set. It anchors the language-model setting, where teacher coverage and error propagation matter separately. · [Partial implementation](../../repository-walkthroughs/179-ZeroQuant.md)

## Methods

### Estimating which deviations matter

- [HAWQ (2019)](https://arxiv.org/abs/1905.03696) — Relates layer sensitivity to leading Hessian eigenvalues for precision assignment. A worst direction can be unrepresentative of the errors a quantizer actually produces.

- [HAWQ-V2 (2019)](https://arxiv.org/abs/1911.03852) — Uses average curvature through the Hessian trace to reduce dependence on a single eigenvalue. It still compresses a directional object into one layer score.

- [OWQ (2023)](https://arxiv.org/abs/2306.02272v4) — Combines input energy with trial rounding error to identify sensitive columns. It scores a perturbation in isolation, before accounting for how much other weights could compensate.

- [What Makes Quantization for Large Language Models Hard? (2024)](https://arxiv.org/abs/2403.06408v1) — Uses controlled perturbations of weights and activations to study failure mechanisms. Artificial noise may miss the correlations produced by a discrete solver.

- [GuidedQuant (2025)](https://arxiv.org/abs/2505.07004v4) — Builds row-specific reconstruction metrics from squared end-loss gradients and shares them across output groups. It retains within-row input correlations while approximating dependencies between outputs.

- [G²PTQ (2026)](https://arxiv.org/abs/2609.31009) — Combines gradient compensation, approximate curvature and trust-region scaling for broader objectives. Extra derivative evaluations make it important to identify where a refreshed estimate changes the selected codes.

### Fitting nonlinear units and changing the target

- [QDrop (2022)](https://arxiv.org/abs/2203.05740) — Randomly bypasses activation quantization during reconstruction to discourage solutions tied to a single error pattern. The artificial mixture can differ from the correlated errors produced by a fully quantized prefix.

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137v3) — Learns clipping and equivalent transformations against transformer block outputs. This reduces the number of adjustable variables relative to fully adapting the weights but couples many values through each learned parameter.

- [SignRound (2023)](https://arxiv.org/abs/2309.05516v5) — Uses signed gradient steps to optimize rounding and clipping in short reconstruction runs. The softened optimization path can still diverge from the final packed solution.

- [TesseraQ (2024)](https://arxiv.org/abs/2410.19103v1) — Progressively hardens rounding variables while fitting a block and its dequantization parameters. This limits a sudden soft-to-hard jump at the cost of choosing which decisions to freeze.

- [Sliced-Wasserstein Distribution Alignment (2026)](https://arxiv.org/abs/2601.07878v1) — Adds a distributional comparison of activations through one-dimensional projections. Marginal alignment can improve while the prediction for an individual token becomes worse.

- [Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching (2026)](https://arxiv.org/abs/2607.14630v1) — Propagates a running residual and aligns feature statistics across depth. Exact finite-difference propagation leaves the choice and weighting of statistical targets unresolved.

- [ReCast (2026)](https://arxiv.org/abs/2612.19368) — Shapes floating weights for a subsequent quantizer using a compressed prefix and token-balanced reconstruction. The result combines improved initialization with expensive additional optimization.

- [SARQC (2026)](https://arxiv.org/abs/2605.05693) — Adds a saliency-weighted penalty for departing from the original weights during calibration. It directly tests whether a lower reconstruction loss can conceal overfitting to the calibration set.

### Accounting for a changed prefix during sequential rounding

- [GPTAQ (2025)](https://arxiv.org/abs/2504.02692v3) — Introduces the mismatch between original and deployed activations into successive compensation updates. Breaking the residual into column contributions makes the update practical but raises questions about the reference after previous commitments.

- [Quantization Error Propagation (2025)](https://arxiv.org/abs/2504.09629v3) — Recenters the layer on a continuous least-squares correction and permits partial propagation. Scalar mixing controls the size of the correction while leaving weakly identified directions vulnerable to overfitting.

- [Qronos (2025)](https://arxiv.org/abs/2505.11695v3) — Alternates error correction and successive rounding while accounting for earlier layers and activation quantization. Constraints imposed by previously fixed codes still limit which inherited errors can be recovered.

- [First-Order Error Matters (2025)](https://arxiv.org/abs/2507.11017v2) — Approximates the nonzero gradient induced by movement from the original weights. This corrects a stationarity assumption, while the quality of the approximation can decay along a long sequence of updates.

- [CoreQ (2026)](https://arxiv.org/abs/2602.05902v3) — Uses mismatch geometry to choose a layer-dependent correction strength without a tuning sweep. A single coefficient treats distinct recoverable directions together.

- [ResComp (2026)](https://arxiv.org/abs/2604.07955) — Tracks the discrepancy between compensated and original weights within a layer. This keeps the teacher reference fixed more carefully while leaving the final discrete path order-dependent.

- [Why Does Post-Training Quantization Work? (2026)](https://arxiv.org/abs/2609.11716v1) — Studies cancellation between inherited and local errors and the geometry of the language-model head. These observations suggest when local repair might destroy useful cancellation, without identifying the best intervention.

### Spending a separate rank budget

- [ZeroQuant-V2 (2023)](https://arxiv.org/abs/2303.08302v3) — Adds a low-rank correction to approximate the residual left by quantized weights. The best correction to the weight matrix can waste rank on infrequent input directions.

- [LQER (2024)](https://arxiv.org/abs/2402.02446v3) — Shapes the quantization residual using activation information to make a low-rank correction more effective. Its scaling heuristic captures only part of the input geometry.

- [QERA (2024)](https://arxiv.org/abs/2410.06040v2) — Derives an activation-weighted closed-form residual approximation for a fixed quantized base. The optimum depends on an estimated second moment and changes when the base is refitted.

- [EoRA (2024)](https://arxiv.org/abs/2410.21271v6) — Uses an eigenspace derived from calibration inputs to fit low-rank corrections to compressed layers without gradient updates. A task-specific correction can favor the sampled task at the expense of directions important elsewhere.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p4)

[AdaQuant](../../../output/main-conference.html#paper-Q025) · [MREM](../../../output/main-conference.html#paper-Q306) · [Optimal Brain Compression](../../../output/main-conference.html#paper-Q307) · [FlexRound](../../../output/main-conference.html#paper-Q050) · [GPTAQ](../../../output/main-conference.html#paper-Q122) · [QEP](../../../output/main-conference.html#paper-Q457) · [CAT-Q](../../../output/main-conference.html#paper-Q229) · [STLA](../../../output/main-conference.html#paper-Q254) · [YAQA](../../../output/main-conference.html#paper-Q225)

### Manuscript studies

#### I.4.1 · Accurate Post Training Quantization With Small Calibration Sets

**ICML 2021 · #025** · Itay Hubara, Yury Nahshan, Yair Hanani, Ron Banner, Daniel Soudry

[Paper](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf) · [Proceedings](https://proceedings.mlr.press/v139/hubara21a.html)

##### What the paper does  ·  [p. 1](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=1) · [pp. 3–4](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=3) · [pp. 6–8](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=6)

AdaQuant fits individual quantized layers on calibration examples. An integer program then chooses a precision for each layer to maximize savings subject to a limit on the estimated increase in loss.

The layer fit compares outputs before and after conversion and can adjust offsets and biases as well as weights. In the sequential version the input to each fit already contains error from earlier layers. The allocation solver records a loss increment and a resource saving for each permitted choice of weight and input precision, then combines those quantities across selected layers.

##### How the authors studied it  ·  [p. 1](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=1) · [pp. 3–4](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=3) · [pp. 6–8](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=6)

The authors compare this joint allocation with two greedy rankings. One lowers precision first in the layers least sensitive to rounding. The other raises precision starting with the layers that contain the fewest parameters. One solver variant allows every integer width from two to eight bits alongside the original four-or-eight-bit setting.

Figure 4 measures model size as a fraction of the 32-bit original, so uniform eight-bit storage corresponds to 0.25 and uniform four-bit storage to 0.125. The paper plots ResNet-50, ResNet-18 and MobileNetV2 separately. On ResNet-50 an extra curve uses the allocation based on parameter count followed by sequential optimization of the chosen layers.

##### Reported results  ·  [p. 1](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=1) · [pp. 6–8](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=6)

The authors omit the greedy accuracy curve from the ResNet-50 plot because it performed poorly (Figure 4a). Ranking by compression and ranking by accuracy lead to different assignments.

##### Further evidence  ·  [p. 7](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=7)

The BERT-Base experiment quantizes both weights and activations to eight bits and measures the overlap between predicted and reference answers on SQuAD 1.1. Table 3 gives F1 scores of 87.83 for min–max, 88.35 for AdaQuant, 88.45 for sequential fitting and 88.70 for block-sequential fitting. Its full-precision row gives 88.81. The paragraph below the table calls 88.45 the AdaQuant result and gives 81.3 for full precision. The values here follow the labeled rows of the table.

##### From the paper  ·  [p. 7](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=7)

> “we removed the greedy accuracy plot as it yields far inferior results”

##### Our interpretation of the idea

A large layer offers many bytes of savings even when it is quite sensitive to rounding. Sorting by either sensitivity or size alone can miss combinations of smaller changes that cost less accuracy. Intermediate storage budgets offer the strongest test because the two extremes leave the solver few genuine choices. The omitted curve prevents a direct estimate of the largest claimed gap.

#### I.4.2 · Towards Efficient Post-training Quantization of Pre-trained Language Models

**NeurIPS 2022 · #306** · Haoli Bai, Lu Hou, Lifeng Shang, Xin Jiang, Irwin King, Michael R Lyu

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/096347b4efc264ae7f07742fea34af1f-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=1) · [pp. 4–8](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=4)

MREM divides a pretrained Transformer into modules. During calibration, the original model supplies intermediate outputs that the compressed modules are trained to reproduce. MREM-S fits modules sequentially. MREM-P trains modules in parallel using intermediate information supplied by the teacher. The authors use 2,000 optimization steps per module on GLUE.

In parallel training a module draws inputs from queues containing both the original and compressed outputs of its predecessor. The algorithm feeds the module a weighted average of these tensors. At one extreme it receives exactly the teacher’s representation. At the other it receives the output of the preceding compressed module. The authors vary this coefficient during training and fit each module on its own device.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=1) · [pp. 6–8](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=6)

The GLUE comparisons specify separate bit widths for weights, embeddings and activations. The BERT table includes BRECQ and QDrop results at the same widths and model size, alongside MREM variants with different allocations.

Table 3 uses the GLUE development splits and orders the widths as weights, embeddings and activations. It reports matched MNLI, QQP, QNLI, SST-2, CoLA, STS-B, MRPC and RTE, followed by their mean. The storage column counts the compressed model in megabytes. The uncompressed row occupies 418 MB.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=1) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=7)

With eight-bit weights, four-bit embeddings and four-bit activations at 61 MB, BRECQ averages 35.9 on GLUE against QDrop’s 72.3. On STS-B the scores are 6.4 and 81.9. MREM-S reaches 80.0 overall at 2/2/4 and 28 MB (Table 3).

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/096347b4efc264ae7f07742fea34af1f-Paper-Conference.pdf#page=1)

> “By partitioning the PLM into multiple modules, we minimize the reconstruction error incurred by quantization for each module.”

##### Our interpretation of the idea

The comparison I would investigate first is the large gap between reconstruction methods at identical storage. A compressed module fitted to clean inputs may encounter quite different activations once earlier modules have been rounded. Repeating the fits with identical calibration batches and switching only the source of those inputs would test this explanation. The smaller MREM configuration also changes which tensors receive the bits.

#### I.4.3 · Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning

**NeurIPS 2022 · #307** · Elias Frantar, Dan Alistarh

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1caf09c9f4e6b0150b06a07e77f2710c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=4) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=7) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=9)

Optimal Brain Quantization treats each layer as a separate reconstruction problem. Starting from a set of calibration inputs, the method estimates how much rounding each candidate weight would change the layer’s outputs. Curvature information determines both which weight to round next and how to adjust the remaining weights to compensate. The procedure repeats as the set of adjustable weights shrinks.

For each uncommitted weight the method squares the distance to its proposed rounded value and divides by the corresponding diagonal entry of the inverse Hessian. It chooses the smallest score. The associated column of the inverse determines how to distribute the signed error across remaining coordinates. An elimination step removes the newly fixed coordinate from the inverse used for subsequent decisions.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=4) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=9)

The authors compare this procedure with other reconstruction methods using asymmetric per-channel weight quantization on ResNet classifiers. The paper also evaluates pruning separately on BERT.

Table 4 applies asymmetric per-channel quantization to weights in all layers of ResNet18 and ResNet50. It labels methods separately according to whether they operate layer by layer and whether those layers are compressed independently. The two-bit columns report ImageNet top-one accuracy for the resulting networks.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=1) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=9)

At two-bit asymmetric per-channel weights on ResNet50, AdaQuant falls to 0.10% top-1. Independent OBQ preserves 70.71%, behind BRECQ at 72.41% and AdaRound at 71.58% (Table 4). On ResNet18 OBQ instead edges AdaRound 64.04 to 63.37.

##### Further evidence  ·  [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=8)

For question answering the comparison also varies the starting architecture. The authors use BERT-Base and separately trained six- and three-layer versions, calibrate on 1,024 random training examples and compare SQuAD F1. Figure 3c traces the tradeoff as layers receive different precisions and two of every four weights can be pruned. Its horizontal axis measures estimated bit-operation reduction. The measurements of elapsed CPU time in panel d concern ResNet50. They cannot be read as a measured speedup for BERT.

##### From the paper  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=9)

> “despite optimizing layers independently, OBQ achieves very similar (sometimes even slightly better) accuracies as existing non-independent methods for 4 and 3 bits.”

##### Our interpretation of the idea

Independent fitting lets a designer reuse a compressed layer across many candidate networks. The risk is that each candidate feeds it a different distribution of errors. I would compare independent and sequential calibration of the same rounding rule on both ResNets before attributing their different rankings to depth. The competitors also differ in how they choose values within a layer.

#### I.4.4 · FlexRound: Learnable Rounding based on Element-wise Division for Post-Training Quantization

**ICML 2023 · #050** · Jung Hyun Lee, Jeonghoon Kim, Se Jung Kwon, Dongsoo Lee

[Paper](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf) · [Proceedings](https://proceedings.mlr.press/v202/lee23h.html) · [OpenReview](https://openreview.net/forum?id=EPnzNJTYsb)

##### What the paper does  ·  [p. 1](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=1) · [pp. 3–6](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=3) · [pp. 8–9](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=8)

FlexRound learns both the spacing of a layer’s rounding grid and a separate divisor for each pretrained weight. Adjusting the divisor changes where that weight lands on the shared grid. The authors fit these parameters by minimizing the difference between the original and quantized outputs on calibration data.

A weight is divided by the product of the grid spacing and its learned adjustment before rounding. Only the common spacing scales the resulting integer back to a real value. The adjustment can include a factor shared within a channel. Under the straight-through approximation the derivative with respect to that adjustment contains the original weight, so two entries receiving the same output gradient can move differently.

##### How the authors studied it  ·  [p. 1](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=1) · [p. 3](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=3) · [pp. 5–6](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=5) · [pp. 8–9](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=8)

The authors compare FlexRound with AdaRound under QDrop, which randomly skips activation quantization during reconstruction. For the GLUE tests they quantize weights and input activations of attention and feed-forward sublayers to eight bits using asymmetric scales per tensor. Table 4 includes three GPT-Neo sizes and two BERT sizes.

For reconstruction the authors sample 1,024 examples and optimize for 20,000 iterations. They use a learning rate of 0.0002 for BERT and 0.0003 for GPT-Neo across tasks, keeping the randomly initialized final layer in full precision. The main table covers both MNLI splits, Quora Question Pairs and the Microsoft Research Paraphrase Corpus. The matched split uses examples from the training genres.

##### Reported results  ·  [p. 1](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=1) · [p. 5](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=5) · [pp. 8–9](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=8)

Matched MNLI accuracy on GPT-Neo-125M was 79.11% at full precision, 72.67% with AdaRound and 72.94% with FlexRound. FlexRound scored 84.53% versus 84.49% full precision on BERT-Base and 85.56% versus 85.12% on GPT-Neo-1.3B (Table 4).

##### Further evidence  ·  [p. 9](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=9)

For LLaMA-33B the authors use eight-bit asymmetric quantization throughout the attention and feedforward sublayers. Each weight channel has a separate scale, while all input activations in a tensor share one. In Table 7 the half-precision, QDrop with AdaRound and QDrop with FlexRound runs give WikiText-2 perplexities of 6.35, 10.39 and 6.82. Their WinoGrande accuracies are 72.93%, 57.93% and 72.53%. The order differs on OpenBookQA, where FlexRound scores 44.00% against 42.00% for half precision.

##### From the paper  ·  [p. 1](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=1)

> “FlexRound enables jointly learning a common quantization grid size as well as a different scale for each pre-trained weight.”

##### Our interpretation of the idea

A more flexible rounding rule could help when a few important weights need to move farther than their nearest grid points. Both approaches still operate under the same activation range constraint. A run that preserves the original activations would tell us whether both methods fail on the smaller decoder because the remaining error is outside the weights.

#### I.4.5 · GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration

**ICML 2025 · #122** · Yuhang Li, Ruokai Yin, Donghyun Lee, Shiting Xiao, Priyadarshini Panda

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf) · [Proceedings](https://proceedings.mlr.press/v267/li25dn.html) · [OpenReview](https://openreview.net/forum?id=QdELyl0FST)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=1) · [pp. 3–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=3) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=8)

GPTQ rounds weights in sequence and adjusts the remaining weights to limit the change in a layer’s output on calibration text. After earlier layers have been quantized, the input reaching the next layer has already changed. GPTAQ uses that altered input on the compressed side while taking its target output from a separate pass through the full-precision network.

The weight update has two contributions. One accounts for the error in the column just rounded. The other accounts for the difference between the inputs arriving from the original and compressed networks. A triangular factorization of the inverse input second-moment matrix lets the implementation reuse submatrices as columns are fixed. The authors also precompute a matrix for the part of the update associated with input drift.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=8)

Both GPTQ and GPTAQ run on a single A100 without fine-tuning. For Llama 3.1 405B the study measures WikiText-2 perplexity after quantizing weights and activations across 126 transformer blocks.

The default protocol uses 128 calibration samples, asymmetric scales per weight channel and per activation token, and an activation clipping ratio of 0.9. The GPTQ implementation quantizes weights before activations. GPTAQ quantizes activations first so their effect enters the weight update. Table 4 includes direct nearest rounding and an FP16 reference.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=8)

For Llama 3.1 405B W4A4, Table 4 reports perplexities of 17.4 for RTN, 5.82 for GPTQ and 3.48 for GPTAQ against 1.44 in FP16. Section 5.4 instead gives GPTAQ 4.32.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dn/li25dn.pdf#page=8)

> “Our GPTAQ achieves 4.32 perplexity.”

##### Our interpretation of the idea

A layer fitted to mimic its original behavior on already distorted inputs could faithfully propagate those distortions. With a deep stack, even a small correction at each stage might add up. The paper also claims a 2.3-point reduction relative to GPTQ. That arithmetic fits the table more closely than the prose, although it cannot establish which run was used.

#### I.4.6 · Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization

**NeurIPS 2025 · #457** · Yamato Arai, Yuma Ichikawa

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/df2034a516cbd617a96492cc476276c9-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8)

When a layer is rounded, its outputs become the inputs to the next layer. QEP measures the difference between those inputs and the ones produced by the original network. It passes a controlled fraction of the discrepancy into the objective used when fitting the next layer.

The authors run calibration inputs through the original prefix and the partially quantized prefix of the model. A layer therefore receives two versions of the input. One target measures only the error introduced by rounding that layer on its current input. The other also includes the difference inherited from the earlier layers. A coefficient controls how much of that inherited error the current approximation is asked to offset. The paper examines how the error grows through successive blocks.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8)

The authors combine QEP with nearest rounding and compare the result with plain nearest rounding and GPTQ. In Table 4 they evaluate every version on WikiText-2 but vary the text used for calibration among C4, Penn Treebank and WikiText-2.

Table 4 reports perplexity changes relative to a common nearest-rounding checkpoint. Each column names the calibration source, so only the final column uses the same corpus for fitting and evaluation. The figures below follow the GPTQ and QEP rows across those columns while keeping the test text fixed.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8)

For Llama 2 7B, the changes in WikiText-2 perplexity relative to nearest rounding are −0.25, +0.07 and −0.46 for GPTQ calibrated on C4, Penn Treebank and WikiText-2 respectively. The corresponding QEP plus nearest rounding changes are −0.33, −0.30 and −0.49. Negative values indicate lower perplexity.

##### From the paper  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=9)

> “GPTQ exhibits significant sensitivity to the calibration dataset … QEP-enhanced RTN consistently improves performance across all calibration datasets”

##### Our interpretation of the idea

A pilot calibrated on the same kind of text as the evaluation could make the extra GPTQ step look reliably worthwhile. We would include at least one mismatched calibration set because the direction of the difference changes on Penn Treebank. The 0.07 loss is small enough that repeating calibration draws is important before treating the reversal as stable.

#### I.4.7 · CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs

**ICML 2026 · #229** · Shigeng Wang, Chao Li, Yangyuxuan Kang, Jiawei Fan, Anbang Yao

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf) · [Proceedings](https://proceedings.mlr.press/v306/wang26dr.html) · [OpenReview](https://openreview.net/forum?id=9uZJLXt7fq)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=5)

Ternary compression replaces a weight with zero or one of two signed levels. The thresholds determine which weights disappear and which retain a nonzero contribution. CAT-Q learns factors that change both the distribution of weights and the thresholds. A smooth approximation to the discrete assignment lets the authors optimize those factors before committing to three levels.

Calibration starts at the identity mapping on the pretrained weights. In the first phase the method increases the sharpness of a differentiable approximation to the ternary rule. It then switches to discrete assignments and carries forward the gradients computed at the end of the smooth phase to update the three modulation factors. The default schedule uses 60 epochs on 512 samples.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=6)

The authors evaluate dense and mixture-of-experts language models across sizes. One comparison keeps activations at 16 bits and measures the change from each original Qwen3 checkpoint on five zero-shot tasks.

Table 1 labels the three-symbol representation as 1.58 bits per weight. The five columns are PIQA, ARC-Easy, ARC-Challenge, HellaSwag and WinoGrande. The expert-model rows include Ring-flash-2.0 with 100B total and 6.1B active parameters, in addition to the two Qwen3 mixtures. Each has its own 16-bit reference.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=6)

On five zero-shot tasks, ternary CAT-Q with 16-bit activations reduced dense Qwen3 32B accuracy from 76.43 to 71.19 but MoE Qwen3 30B-A3B from 72.64 to 62.55. Even Qwen3 235B-A22B fell from 79.59 to 69.09 (Table 1).

##### From the paper  ·  [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=6)

> “MoE models show greater quantization sensitivity compared to dense models of similar scale, likely due to their fewer activated parameters.”

##### Our interpretation of the idea

A dense model uses nearly all its weights for each token, while a routed model activates only a subset of experts. Two checkpoints with similar total storage can therefore have very different amounts of computation available to compensate for rounding. Comparing models with similar active parameter counts would help test whether routing itself adds sensitivity.

#### I.4.8 · STLA: Spatiotemporal Lookahead Alignment for Post-Training Quantization

**ICML 2026 · #254** · Zuqi Zhang, Chenghe Sun, Xiangyi Chu, Wei-Han Yu, Ka-Fai Un, Rui P. Martins, Pui-In Mak, Jiawei Xu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf) · [Proceedings](https://proceedings.mlr.press/v306/zhang26fg.html) · [OpenReview](https://openreview.net/forum?id=d3RFDLBw01)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=8)

Rounding a group of weights changes how much the unrounded weights must move to compensate. STLA uses curvature information to cluster interacting weights and interleaves learned rounding decisions with error compensation. Its reconstruction objective estimates how much of a candidate group’s error can be canceled by weights still available for adjustment.

The authors set the compensation cluster and quantization group to the same size. Once the rounding parameters for a cluster are selected, the method forms one vector of differences from the current weights. Blocks of the inverse curvature matrix encode relationships within that cluster and between it and the unprocessed weights. Multiplying by these blocks transfers the accumulated error in a single update to the remaining weights.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=7)

The authors compare several post-training methods with C4 calibration and the same weight grouping at two bits across OPT and Llama checkpoints.

The calibration set consists of 128 random segments of 2,048 tokens from the C4 training split. Table 4 reports perplexity on WikiText-2 and C4 for three OPT sizes, Llama 2 7B and Llama 3 8B. It includes an uncompressed reference for each model alongside the two-bit weight conversions.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=8)

With C4 calibration and groups of 256, two-bit WikiText-2 perplexity on OPT-6.7B is 21.73 for AWQ versus 36.55 for GPTQ. On Llama-2-7B it is 229,000 for AWQ, 30.10 for GPTQ and 10.02 for STLA. The FP16 Llama reference is 5.47 (Table 4).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=8)

> “Notably, for LLaMA2-7B on WikiText-2, STLA achieves a PPL of 10.02, which is significantly lower than the 30.10 recorded for GPTQ.”

##### Our interpretation of the idea

A rounding decision that looks inexpensive in isolation can exhaust the directions available to compensate for the next error. With only four values per weight there may be few remaining choices. The change in ranking across model families makes a layer-by-layer trace useful here. Does one particularly difficult layer account for most of the gap, or does the discrepancy grow gradually?

#### I.4.9 · Model-Preserving Adaptive Rounding

**ICML 2026 · #225** · Albert Tseng, Zhaofeng Sun, Christopher De Sa

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf) · [Proceedings](https://proceedings.mlr.press/v306/tseng26b.html) · [OpenReview](https://openreview.net/forum?id=PKFilPWjMI)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=5)

Each weight between two available levels can be rounded up or down. Adaptive rounding chooses between those possibilities using a model of the error each choice would introduce. YAQA approximates the curvature of the final output error with respect to the weights, incorporating the effect of subsequent layers into the decision made at the current layer.

The paper approximates a layer’s full curvature matrix by a product of smaller factors. Sketch A treats contributions from distinct tokens within a sequence as independent. Sketch B starts from an identity matrix and performs one power iteration to estimate the factors. It computes gradients by sequence and accumulates the statistics for the estimate in a single pass through the calibration data.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=6)

The authors compare a four-bit post-training version with a 4.5-bit Gemma model trained under quantization. They measure divergence from the original next-token distribution on WikiText-2, perplexity on two corpora and accuracy across five zero-shot tasks.

Table 3 includes both YAQA estimates, applied with INT4 and no further fine-tuning. The original BF16 checkpoint has WikiText-2 perplexity 7.85, C4 perplexity 8.61 and average accuracy 70.22. The accuracy columns cover ARC-Challenge, ARC-Easy, BoolQ, HellaSwag and PIQA. Divergence is measured only on WikiText-2.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=6)

On Gemma 3 12B Instruct, Table 3 gives WikiText-2 KL divergence of 0.056 for four-bit YAQA-B and 0.089 for 4.5-bit Google QAT. The corresponding perplexities were 7.94 and 7.56, and five-task mean accuracies were 69.90 and 70.83.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=8)

> “Despite being trained on the original model's outputs, the QAT model has a higher KL to the original model than YAQA.”

##### Our interpretation of the idea

The original model distributes probability over many plausible continuations. A compressed model can deviate from that distribution while assigning more probability to the word that actually appears. The reversal gives a concrete reason to decide whether matching the original or predicting observed text matters more. Different rates and training budgets prevent attributing it solely to the learning objective.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A correction that always helps at three bits can fail at two

Fit a weight correction for the input shift created by earlier layers. In [QEP, NeurIPS 2025, Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8), the correction improves WikiText-2 perplexity and mean three-task accuracy in all 20 three-bit comparisons across five models and four methods. At two bits it worsens perplexity in seven of fifteen RTN, GPTQ and AWQ comparisons. QuIP improves all five, including Llama-2-7B from 65.593 to 11.972. Nearest rounding on that model goes from 17,784 to 97,153.

**Test.** Replay the same inputs through the unrounded correction and the final quantized matrix. A useful continuous repair can vanish when projected onto a coarse grid. These counts share models and tasks.

### A repair can improve a layer and hurt the final answer

[TReQ: Refitting Output Transforms Without Requantizing Language Models](https://openreview.net/pdf?id=m6tf9gModK)

Imagine that a four-bit layer consistently adds a little of its second output channel to its first. The next layer will inherit the mistake on every token. If the second channel is still fairly accurate, there is a simple repair. Subtract a little of it from the first channel just after the multiplication. One correction coefficient can work for thousands of different inputs, and the packed weights can stay exactly where they are.

TReQ gives each group of 32 neighboring outputs a small matrix that can learn corrections of this kind. Each corrected channel can draw on any of the 32 values. That gives the repair more freedom than a scale, which can only turn one channel up or down. The authors chose 32 because the hardware could perform the extra mixing while finishing the matrix multiplication, before writing the outputs back to memory. They fit the matrices using the original model as a teacher, including targets such as the attention scores that determine how much each token draws on earlier tokens.

One way to test the repair is to take a conversation the method has never seen and record the inputs and outputs of every block in the original model. Now give each compressed block exactly the inputs its original counterpart received. Average the squared differences between the outputs. This test is unusually informative about an individual block because a failure in the first block cannot spoil the inputs to all the others.

On Qwen3-8B, TReQ reduced that error relative to WUSH in **all 36 blocks** under four-bit integer quantization (INT4). Even with MXFP4, a four-bit floating-point format in which groups of values share a scale, it improved 33 of 36 blocks. The average reductions were 32.22% and 6.61% respectively. With so many blocks improving on fresh data, it would be reasonable to expect the assembled model to make predictions closer to the teacher’s.

> “Despite lower block reconstruction MSE, MXFP4 and NVFP4 **sometimes show worse perplexity or downstream accuracy**.”
>
> [Reviewer PYqh · Official review](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) · On the difference between local and final error

**What changes when the blocks have to work together?**

To check that expectation, the authors compared the complete models on 32 conversations used for fitting and 32 fresh conversations from Tulu. The models saw the same token histories, so a different word generated early in a conversation could never explain a later disagreement. Inside each model, however, the compressed blocks now had to work with the outputs of their compressed predecessors. The table shows the change in disagreement with the teacher when moving from the full WUSH recipe to the full TReQ recipe, with Qwen3’s thinking mode disabled.

**Primary benchmark** · Output fidelity · Bring predictions closer to the original model. KL divergence measures how much the two models’ probabilities differ. Lower is better.

**Secondary checks** · WikiText-2 perplexity, task scores on MATH, MMLU, IFEval, HumanEval and HellaSwag, and the added time to process a prompt.

**Model and memory** · Qwen3-8B with four-bit activations and weights. The output maps use extra FP32 storage. Each comparison is against WUSH in the same number format.

| Change in divergence | Fitting conversations | New conversations |
| --- | ---: | ---: |
| INT4 | 32.58% lower | 36.53% lower |
| MXFP4 | 11.99% higher | 12.97% higher |

On new conversations INT4 divergence fell from 0.20716 to 0.13149. MXFP4 started much closer to the teacher, at 0.02527, and moved away to 0.02855. That distinction matters when choosing a model. Even after getting worse, MXFP4 was still closer to the teacher than the improved INT4 model. The negative result concerns the decision to apply TReQ within MXFP4.

The fitting column helps rule out a tempting explanation. If the maps had merely memorized their conversations, one might expect a benefit there that vanished on new text. For MXFP4, disagreement with the teacher increased even on familiar conversations. Consider a block that gets hundreds of output coordinates a little closer to the teacher while disturbing one direction that determines which prior token receives attention. Squared error could fall while the next block starts retrieving the wrong information. The experiments leave open whether this particular mechanism explains the observed reversal.

**What happens if the checkpoint is already built?**

The comparison above changes several things at once. During construction, TReQ can change the input transformations and round the weights again. Only after construction does the advertised ability to refit the output maps with frozen codes and scales apply. In a separate experiment, the authors started with one fixed Ministral-3-8B INT4 WUSH checkpoint. Leaving the output map at the identity gave 53.38% on MMLU. Fitting one scale per channel brought that to 55.60%. Allowing all 32 channels to mix reached 55.93%. Most of the observed accuracy gain was already available from scaling, although mixing did reduce held-out divergence further, from 0.38533 to 0.37289.

The distinction has a practical cost. With the added output maps the stored checkpoint grew from 4.110 to 4.230 bits per weight including scales and transforms. The 61.79% MMLU score for full TReQ came from rebuilding the model, with storage of 4.356 bits per weight. Someone with the original WUSH checkpoint who can afford only a refit should look to the 55.93% result.

A stronger starting checkpoint made the limit especially clear. The authors froze a four-bit FlatQuant version of Ministral and fitted additional output maps to reduce block error. On 32 independent conversations the mean per-layer squared error fell **7.28%**. Final divergence went from 0.04908 to 0.04972, and accuracy over 14,042 MMLU questions went from 74.23% to 74.29%. Neither endpoint showed a statistically detectable improvement. A validation procedure that evaluated only the individual layers on fresh text would have approved this repair. Running those same conversations through the assembled model gave no evidence that the extra computation bought better predictions.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=m6tf9gModK) · [Format comparison](https://openreview.net/forum?id=m6tf9gModK&noteId=kmCpcxvuzT) · [FlatQuant follow-up](https://openreview.net/forum?id=m6tf9gModK&noteId=rQ9My1BxYt) · [Fixed-checkpoint cost](https://openreview.net/forum?id=m6tf9gModK&noteId=5cNyw6SmTJ)

### A better layer fit can hurt predictions on the very same text

[When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization](https://openreview.net/pdf?id=Loi7z1kAY2)

One of the cheapest ways to improve a three-bit model would be to find a better arrangement of the eight values it already has. Suppose two inputs to a layer usually rise and fall together. Rounding both of their weights upward might add too much to the output every time those inputs are large. Rounding one weight down instead could cancel much of the error. A search over such changes can continue long after the first pass of quantization, and the resulting model would take exactly the same space to store.

There is a convenient way to decide whether to accept an edit. Run a batch of text through the original layer, save its outputs, and ask which set of codes comes closest to reproducing them. This is the layer reconstruction loss, usually measured by summing squared differences. You can try many edits without running the rest of the language model. If the winner subsequently struggles on an unfamiliar task, it is natural to wonder whether the batch of text was representative.

Figure 1a makes that explanation hard to sustain on its own. The authors started with a three-bit AWQ version of Llama-3.2-1B-Instruct. They picked one linear layer, changed its integer codes while keeping the scales, zero points and every other layer fixed, and evaluated the edited model on the very WikiText-2 passages used to choose the edit. Sixteen layers and two calibration samples gave 32 such comparisons. In **18 of the 32**, the edited layer came closer to the original layer’s output while the model became worse at predicting the words in those passages.

> “Figure 1(a), however, shows worsening model PPL **even on the same calibration examples**.”
>
> [Reviewer Qff3 · Official review](https://openreview.net/forum?id=Loi7z1kAY2&noteId=xRLHlCvefG) · On testing the same text

Here is how that can happen with just two output coordinates. Suppose the original rounding errors are 2 and 0. An edit changes them to 0 and 1, cutting the sum of squared errors from 4 to 1. Now suppose that the next layer uses the first coordinate once and the second with a multiplier of five. The error in that calculation has grown from 2 to 5. Every input in the experiment can stay exactly the same. The missing information is how the rest of the model uses the directions in which the errors occur.

The authors also tried fresh text. For each of the model’s 112 linear layers they found the best individual code change in each row of the weight matrix, ranked those changes by the reduction in reconstruction loss, and applied progressively larger fractions of the list. This yielded five versions of each layer, each tested separately in the original quantized model. All 560 versions improved the local fit. On held-out WikiText-2, **413 of 560** increased perplexity for AWQ. Repeating the experiment with GPTQ gave 264 of 560. These counts include five related edits to each layer, so they describe the behavior of this search quite specifically. They would be poor estimates of the odds that an arbitrary edit to another model will fail.

**Which local mistakes are worth avoiding?**

Return to the two inputs that usually move together. Two large weight errors with opposite signs may cancel almost perfectly while the inputs agree. On the rare occasion that one rises and the other falls, the errors add. There may be so few such examples in a calibration batch that the average reconstruction loss barely registers the risk.

DRQ asks how bad the reconstruction could get if the inputs varied a little more along the direction where the weight errors would do the most damage. It gives particular protection to directions that had little variation in the calibration data. A candidate with a slightly worse average fit can then win if it avoids a large error concentrated in one direction. The search still has no direct knowledge of the next layer’s multiplier of five in our example. It is a way to guard against one source of large errors, and its effect on the final model needs an independent test.

In a follow-up, the authors let each rule choose among the same five candidate edits per layer. They measured the change in the model’s average negative log probability of the actual next token, a quantity that increases whenever perplexity increases. Across the two quantizers and three sets of text, the reconstruction rule made that measure worse in five of six comparisons. The one small improvement was on AWQ’s own calibration text. DRQ improved all six averages, though by less than 0.001 natural log units per token in each case. Those measurements came from changing one layer at a time.

**From one edited layer to a complete model**

The more consequential test was to refine entire checkpoints. For each of five seeds the authors held the starting weights, grid, sampled inputs, search budget and reconstruction tolerance fixed across objectives. The DRQ row uses the same two settings throughout, so its results do not depend on picking a separate winner for each column.

**Primary benchmark** · Multitask accuracy · Improve the mean accuracy across PIQA, HellaSwag, MMLU, BoolQ, ARC-Challenge, ARC-Easy and WinoGrande at fixed precision.

**Secondary checks** · Perplexity on WikiText-2 and C4. The local reconstruction loss measures only the layer being edited. PPL is shorthand for perplexity.

**Model and memory** · Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct. Three-bit weights imply roughly 1.13 GB and 3 GB of codes before overhead. The comparison fixes the weight grid and uses 16-bit activations.

| Seven-task mean ↑ | 3B GPTQ | 3B AWQ | 8B GPTQ |
| --- | ---: | ---: | ---: |
| Before refinement | 55.83 | 61.69 | 68.46 |
| Layer error only | 55.65 | 61.39 | 68.36 |
| DRQ, fixed settings | 59.03 | 62.29 | 69.16 |

The losses from ordinary refinement are small, from 0.10 to 0.30 percentage points, and some measures improve. On the 3B GPTQ model, for example, C4 perplexity fell from 30.34 to 25.71 while WikiText-2 perplexity rose from 15.74 to 15.90 and accuracy slipped from 55.83% to 55.65%. Further search clearly had the power to change the model. Whether it helped depended on where the authors looked.

On that same checkpoint, adding a simple penalty on the sum of all squared weight errors brought accuracy to 56.63%. Penalizing the single worst direction, with the same allowance for changes in every input direction, reached 57.63%. Giving more protection to directions weakly represented in calibration reached 59.03%. A useful reason to run those intermediate comparisons is that almost any penalty might discourage the search from pushing a fortunate cancellation too far. Here there was a further gain from considering which cancellation was most fragile.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=Loi7z1kAY2) · [Figure 1](https://openreview.net/pdf?id=Loi7z1kAY2) · [Full models, Table Q1](https://openreview.net/forum?id=Loi7z1kAY2&noteId=PDR31367YH) · [Same-text follow-up](https://openreview.net/forum?id=Loi7z1kAY2&noteId=VPDY17IYgY)

## Future work

### Which inherited errors are recoverable after packing?

QEP projects the teacher residual onto the row space of deployed inputs. Compute that continuous ceiling, then measure the fraction attained by the best legal codes on small layers. Decompose the gap into constraints from the original grid, metadata precision and solver suboptimality. Repeat on fresh documents with the chosen correction frozen. A large ceiling on the calibration set can arise from interpolation alone, so compare with a control that shuffles residuals among matched positions.

### Should different residual directions propagate at different strengths?

CoreQ and QEP use scalar correction strengths. Estimate a shrinkage rule for each spectral band of the deployed input moment, using independent documents to separate repeatable residuals from noise. Compare with a scalar fit and ridge regression matched on the trace of their shrinkage operators. Concentrate a synthetic residual in one weak direction as a stress test. A rule that helps only when the mismatch follows the activation spectrum needs an explicit model of residual noise.

### Can a solver preserve the teacher exactly while updating only sufficient statistics?

GPTAQ decomposes the mismatch to reduce work. ResComp exposes the cost of changing the teacher inadvertently during that decomposition. Seek a recurrence for the remaining teacher cross moment under each committed code, including edits to previously committed groups. Compare every prefix against an explicit constrained least-squares solve on small layers. The theoretical challenge is to bound numerical drift without retaining token histories. A periodic exact reset supplies a control for accumulated roundoff.

### How much lookahead does a block really need?

BRECQ enlarges the fitted unit. [LAQuant](https://arxiv.org/abs/2605.08755) already trains with one additional teacher layer. Estimate how far a local perturbation remains visible by propagating a few trial errors through successive frozen blocks. Select the shortest boundary that preserves the ordering of candidate edits. Compare with a fixed extra layer at identical total forward work. If rankings stabilize only near the final logits, a local stopping criterion based on hidden-state norms is inadequate.

### When does a lower intermediate error destroy useful cancellation?

Why Does Post-Training Quantization Work? reports partial cancellation across layers. For a fixed prefix, construct two packed candidates with nearly equal local error and different alignment to the inherited residual. Measure how long the resulting difference survives, first with later weights frozen and then after recalibrating them. A reversal only after refitting would distinguish adaptivity in downstream solvers from cancellation already present in the pretrained network.

### Can sensitivity grouping retain the important cross-output directions?

GuidedQuant pools row metrics, while BRECQ uses a diagonal output weighting. Estimate a low-rank cross-output correction using randomized derivatives of the downstream logits. Fit the same set of discrete proposals under diagonal, grouped and corrected metrics at matched derivative cost. Include common shifts of every logit, which leave softmax probabilities unchanged. Failure to recognize such a null direction would identify lost coupling even when average prediction error looks small.

### Which first-order signal survives finite changes to a block?

FOEM approximates a gradient along the compensation path. G²PTQ makes richer derivatives accessible. Compare the two on a common library of legal edits, measuring predicted and realized loss changes at several edit sizes. Use exact teacher agreement as a control where the first derivative of teacher divergence vanishes. If labeled loss improves and teacher agreement deteriorates, separate genuine task adaptation from faithful reconstruction before calling the gradient a better sensitivity measure.

### Can matched distributions conceal a broken token mapping?

Sliced-Wasserstein alignment and feature-statistics matching can preserve a distribution while permuting which token receives which representation. Construct perturbations preserving the empirical distribution but disrupting paired residuals. Then estimate how much of that failure remains possible under feasible weight edits. Add a small set of token-conditioned constraints chosen by leverage and compare with random token anchors. A distributional objective is most useful if it improves previously unobserved contexts without sacrificing these paired guarantees.

### Should a low-rank correction repair local or inherited error?

QERA gives an optimal rank-limited correction for the local output under a fixed base. Derive the corresponding reduced-rank regression against the original teacher on deployed inputs, including singular input moments. Separate the subspaces needed for current rounding error and inherited drift. Compare one joint rank budget with a split across two consecutive layers. If the inherited component transfers poorly, restrict it using independently measured cross-document agreement.

### Can the next discrete projection be optimized inside a nonlinear channel search?

OmniQuant and TesseraQ fit entire blocks. For one gated feed-forward channel, propose legal gate and up rows, then solve for the nearest legal down weight per output conditioned on each resulting hidden signal. Compare with alternating one-projection edits and with selection by the best continuous down fit. Beating the continuous optimum along the old signal on unseen tokens would isolate a useful change of direction from a simple change in magnitude.

### Can reconstruction decide when a calibration example deserves less influence?

ReCast gives tokens more balanced influence. GuidedQuant increases the influence of large gradients. Estimate how each example changes the ranking of feasible edits after leaving its entire document out. Distinguish rare, repeatable predictions from isolated gradients by evaluating transfer to a second sample of the same task. A policy that removes unstable examples must beat both uniform and gradient weighting on rare prompts, since apparent instability can reflect inadequate coverage of a valuable capability.
