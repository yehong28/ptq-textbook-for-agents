# Training with quantized activations, attention and KV states

## Core

- [Q8BERT (2019)](https://arxiv.org/abs/1910.06188) — Quantization-aware fine-tuning simulates eight-bit weights and activations, estimates activation ranges from training statistics and propagates surrogate gradients. The activation range becomes part of the learned computation, with uncertain behavior on inputs unlike the training batches. · [Partial implementation](../../repository-walkthroughs/core/1910.06188.md)

- [TernaryBERT (2020)](https://arxiv.org/abs/2009.12812) — The student combines ternary weights with eight-bit activations and learns from hidden representations, attention scores and predictions. This establishes several places to supervise recovery. Matching every internal coordinate may constrain solutions unnecessarily. · [Repository walkthrough](../../repository-walkthroughs/core/2009.12812.md)

- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Teacher-generated sequences and soft targets support decoder recovery with quantized weights, activations and per-token keys and values. This separates training with rounded states from rounding a learned checkpoint once. Simulating all positions in parallel leaves history-dependent cache rules unresolved. · [Repository walkthrough](../../repository-walkthroughs/core/2305.17888.md)

## Methods

### What can recover while the original weights stay fixed?

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137) — This learned PTQ comparator optimizes clipping and equivalent transformations against block output error with activation rounding active in its joint configurations. It leaves the softmax output in higher precision and does not measure recovery of rounded probabilities.

- [SpinQuant (2024)](https://arxiv.org/abs/2405.16406) — Optimizing orthogonal transformations through quantized loss while freezing pretrained weights gives a restricted comparison for W4A4KV4 recovery. Its floating-point function is constrained, so any further benefit from changing weights can be tested separately.

- [SASQ (2025)](https://arxiv.org/abs/2512.14481) — Static Activation Scaling trains only activation quantization factors through simulated rounding. This isolates range adjustment from weight adaptation, leaving a question about rare states that fall outside a static training range.

### Joint adaptation with activation and cache rounding

- [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861) — Layer-by-layer distillation fits a quantized block to its full-precision counterpart using a common upstream input. This enables local recovery without labels. A later quantized prefix may supply different states.

- [Squat (2024)](https://arxiv.org/abs/2402.10787) — Entropy-guided and distribution-aligned distillation specifically target attention distortion in small language models. Similar query and key distributions alone cannot guarantee agreement on which tokens a given query selects.

- [Low-Rank Quantization-Aware Training for LLMs (2024)](https://arxiv.org/abs/2406.06385) — LR-QAT places low-rank updates inside weight quantization. Its weight-activation experiments also quantize the cache while excluding the softmax output. A low-rank update may have limited ability to correct errors that vary sharply with context.

- [Rotate, Clip, and Partition (2025)](https://arxiv.org/abs/2502.15779) — Rotation and clipping initialize a W2A4KV4 student whose nonuniform weight partitions and model weights learn together. The learned intervals address weight distortion while activations and cached states remain subject to their own grids.

- [ReQAT (2026)](https://arxiv.org/abs/2606.15682) — For FP4 reasoning recovery, Q-FIT jointly calibrates scaling before rotary embedding and shifts after it. Repeated traces and selective entropy minimization then target confident symbolic choices. These stages need separate controls to identify the source of recovery.

### When matching the forward state changes the learning rule

- [Attn-QAT (2026)](https://arxiv.org/abs/2603.00040) — The simulated forward pass quantizes queries, keys, values and unnormalized probability tiles. Matching the rounded score reconstruction in backward and revisiting softmax gradient identities address instability that appears with an ordinary high-precision backward pass.

- [TRACE (2026)](https://arxiv.org/abs/2610.07767) — During reinforcement learning, captured rollout rounding decisions guide training-side fake quantization for MoE models. The reported low-bit rollout also quantizes the KV cache. Matching local rounding choices leaves the effect of longer student histories to be measured.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t3)

[Jetfire](../../../output/main-conference.html#paper-Q085) · [FP4 training](../../../output/main-conference.html#paper-Q142) · [FP8 stability](../../../output/main-conference.html#paper-Q422) · [Quartet](../../../output/main-conference.html#paper-Q416) · [SageAttention3](../../../output/main-conference.html#paper-Q421) · [Training recovery](../../../output/main-conference.html#paper-Q432) · [µnit Scaling](../../../output/main-conference.html#paper-Q128) · [Attn-QAT](../../../output/main-conference.html#paper-Q252) · [FP8 safety margin](../../../output/main-conference.html#paper-Q169) · [Quartet II](../../../output/main-conference.html#paper-Q212) · [TetraJet-v2](../../../output/main-conference.html#paper-Q158)

### Manuscript studies

#### II.3.1 · Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization

**ICML 2024 · #085** · Haocheng Xi, Yuxiang Chen, Kang Zhao, Kai Jun Teh, Jianfei Chen, Jun Zhu

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf) · [Proceedings](https://proceedings.mlr.press/v235/xi24b.html) · [OpenReview](https://openreview.net/forum?id=ltzTHGFF5i)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=7)

Jetfire keeps intermediate data in eight-bit integer form as it passes between operations during transformer training. For a matrix of token features it divides both axes into blocks and assigns a scale to each square of 32 by 32 values. Other schemes use one scale per token or one for the entire tensor.

The implementation stores an INT8 matrix together with a much smaller FP16 matrix of scales. Tensor cores multiply integer tiles and return INT32 partial results. The associated input and weight scales restore each partial product’s magnitude before contributions from adjacent blocks are combined. The matrix multiplication kernel tiles the work at several levels so a processor can reuse values loaded for neighboring products.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=7)

The authors pretrain GPT-2 Base, Medium and Large on OpenWebText for 300,000, 200,000 and 120,000 steps respectively. They compare floating point, SwitchBack with per-token scales, per-tensor quantization and Jetfire using validation loss and GLUE scores after fine-tuning.

The GPT-2 training runs follow NanoGPT settings with a learning rate of 0.00015 and weight decay of 0.1. Table 4 pairs pretraining validation loss with mean accuracy after fine-tuning on GLUE over three seeds. The implementations differ in the operations they quantize. Jetfire also carries integer data through nonlinear layers, while the comparison methods restrict where they change precision.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=7)

For GPT-2 Base (124M), floating point and SwitchBack scored 78.50 and 78.15 on GLUE. For GPT-2 Large (774M) the scores were 83.01 and 78.74, with Jetfire at 82.94. Validation losses on GPT-2 Large were 2.5993 for floating point, 3.0512 for SwitchBack and 2.4696 for Jetfire (Table 4).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xi24b/xi24b.pdf#page=8)

> “SwitchBack has a degradation of 0.3% on GPT2-base, 1.8% on GPT2-medium, and 4.3% on GPT2-large.”

##### Our interpretation of the idea

One scale per token forces every channel in that token to accommodate its largest value. Smaller blocks can confine the loss of resolution to the region containing that extreme. A widening gap across the three models would be consistent with growing sensitivity, though both the length of training and the details of the implementations also vary.

#### II.3.2 · Optimizing Large Language Model Training Using FP4 Quantization

**ICML 2025 · #142** · Ruizhe Wang, Yeyun Gong, Xiao Liu, Guoshuai Zhao, Ziyue Yang, Baining Guo, Zheng-Jun Zha, Peng Cheng

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf) · [Proceedings](https://proceedings.mlr.press/v267/wang25ae.html) · [OpenReview](https://openreview.net/forum?id=uK7JArZEJM)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=1) · [pp. 4–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=4)

In the proposed FP4 training procedure, several values share a scale. An extreme activation can make that scale so large that many smaller entries round to zero. The authors identify the largest magnitudes by quantile, clamp them for the main product and account separately for the portion removed. For weights they develop a differentiable estimate of the rounding operation used during training.

The high-precision matrix contains the difference between the initial tensor and its clipped version. For the upper quantiles considered, the authors report that only about 0.2% to 2% of these differences are nonzero. The implementation adds a product involving this sparse residual to the FP4 product of the clipped tensor. Both products use the same underlying inputs on the other side.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=4) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=6)

The authors train a 1.3B Llama model with four-bit floating point on one side of a matrix multiplication and eight bits on the other. They repeat the activation experiment with several clamping thresholds and compensate for the removed outlier contribution. A separate comparison varies the granularity of scaling for both operands.

The smaller model uses a batch size of 256 in place of 2,048 in the main run. Figure 6 includes BF16 and two FP8 training implementations as references. The weight-only test varies the steepness of the gradient approximation while the activation-only test varies the clipping quantile.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=6) · [p. 17](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=17)

Figure 6 follows Llama 1.3B on a 10B-token DCLM schedule. Direct FP4 activation casting in W8A4 produced NaN training loss. W4A8 remained finite with a modest loss gap. Outlier clamping with compensation restored convergence in the activation experiment.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25ae/wang25ae.pdf#page=7)

> “directly quantizing activations in FP4 results in curve divergence, where the loss values turn into NaN (Not a Number)”

##### Our interpretation of the idea

A single exceptional activation can set a group’s scale so high that ordinary values round to zero. Which values are exceptional may change from batch to batch, making adaptation difficult. Swapping operand precision identifies where instability appears. Measuring the fraction of values rounded to zero before the first loss spike would test the proposed mechanism more directly.

#### II.3.3 · Towards Fully FP8 GEMM LLM Training at Scale

**NeurIPS 2025 · #422** · Alejandro Hernández Cano, Dhia Garbaya, Imanol Schlag, Martin Jaggi

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/51ffd0668534ac8db7b4d89fe21d5486-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=1) · [pp. 4–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=4)

The authors train several Transformer architectures with FP8 attention matrix products in both the forward and backward passes. They record the amount of training data each model processes before the loss diverges. The comparison includes several sizes of Llama 3 and OLMo2.

The first intervention concerns the gain parameters in the normalization of queries and keys. In the original architecture these parameters can change during training. The authors hold them fixed in the intermediate variant. FOG-opt retains the fixed gains and adds normalization after the operation. Alongside the overall loss the authors measure the distribution of values within individual tensors, including kurtosis, a statistic sensitive to extreme values.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=4) · [pp. 6–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=6)

Their FOG architectures change how the model controls large activations. In the 390M comparison the authors first freeze the gains used to normalize queries and keys, then add normalization after the operation. They track the loss and gradient norm through the learning-rate cooldown.

In Figure 2 the authors plot three 390M training runs across the same schedule. The cooldown begins around 42 billion tokens. They smooth gradient norms over 200 steps and show the spread over that window. Table 2 is a separate comparison of the amounts of training data processed by different existing architectures before divergence.

##### Reported results  ·  [p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=4) · [pp. 6–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=6)

Table 2 reports divergence at 0.7, 1.1 and 6.6 billion tokens for Llama 3 at 390M, 1.5B and 8B respectively. The OLMo2 runs at 390M and 1.5B diverge at 3.3 and 15.9 billion tokens. In Figure 2, freezing the gains alone delays divergence until the learning-rate cooldown. FOG-opt, which also uses post-normalization, completes that run.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf#page=7)

> “the tendency of larger models to diverge in later stages of training compared with similar but smaller models.”

##### Our interpretation of the idea

We would treat the length of the stability test as part of the claim. After two billion tokens the smaller Llama run would already have failed, while the same-size OLMo2 run could look successful for many billions more. Stopping the test then would favor OLMo2 for a reason that disappears later. The table measures failure times for particular runs, without estimating failure probabilities.

#### II.3.4 · Quartet: Native FP4 Training Can Be Optimal for Large Language Models

**NeurIPS 2025 · #416** · Roberto Castro, Andrei Panferov, Rush Tabesh, Oliver Sieberling, Jiale Chen, Mahdi Nikdan, Saleh Ashkboos, Dan Alistarh

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e11872d3bc9bfba34e1752fef87639c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=1) · [pp. 6–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=6)

Quartet uses four-bit floating-point arithmetic for the linear layers during language-model pretraining. The paper compares recipes for reducing precision during both the forward computation and the gradient calculation. Those experiments include an integer method, LSS-INT4, and another floating-point method, LUQ-FP4.

A linear layer involves a forward matrix multiplication and two more products in training, one for the gradient of the inputs and one for the gradient of the weights. The authors specify rounding and scaling for the operands of each product. They also use a block Hadamard transform that combines coordinates before rounding. The implementation uses a fixed matrix with 32 rows and columns for this operation and accumulates the transform in higher precision.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=6) · [pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=9)

Table 3 holds the 30-million-parameter Llama architecture and training setup fixed while changing the quantization scheme. The authors train on C4 for 25, 50, 100, 200 or 400 tokens per parameter. Comparing methods within a column gives validation loss at the same data budget.

The controls include integer and floating-point implementations of LUQ, two other FP4 methods and LSS-INT4, which samples gradients using leverage scores. The table distinguishes a high but finite loss from a run that produced an undefined numerical value, marked NaN. It also lists fitted efficiency coefficients for stable methods.

##### Reported results  ·  [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=6) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=10)

At 50 tokens per parameter, LSS-INT4 gives 3.40 validation loss and Quartet 3.38. LSS-INT4 reports NaN at all four other lengths. LUQ-FP4 goes from 4.81 at 25 tokens per parameter to 4.80 at 400. Quartet goes from 3.49 to 3.20.

##### Further evidence  ·  [p. 18](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=18)

The appendix compares the 7B model to a post-training baseline that combines QuaRot with GPTQ calibrated on 128 C4 training samples. The authors modify QuaRot to use fixed size-128 transforms on the value and output projections and grouped transforms on feedforward down projections. Table 7 reports C4 perplexities of 16.40 for BF16, 18.19 for this post-training comparison and 17.77 for Quartet. Both compressed entries use MXFP4.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=1)

> “current algorithms for training LLMs in FP4 precision face significant accuracy degradation and often rely on mixed-precision fallbacks.”

##### Our interpretation of the idea

A run at 50 tokens per parameter alone would put LSS-INT4 close to Quartet. Choosing that budget for a pilot would conceal how few LSS runs produced a usable loss. LUQ-FP4 presents a different problem. It stays finite, but feeding it sixteen times as much text buys very little at the endpoints. We would check both properties before extrapolating compute savings.

#### II.3.5 · SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training

**NeurIPS 2025 · #421** · Jintao Zhang, Jia wei, Haoxu Wang, Pengle Zhang, Xiaoming Xu, Haofeng Huang, Kai Jiang, Jianfei Chen, Jun Zhu

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4db397e0f760cc573c681e81a01a3dba-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=8)

The paper tests two implementations of low-precision attention. For inference the authors use four-bit floating point to compute the forward pass. For training their SageBwd implementation also computes gradients and uses eight-bit arithmetic for both passes.

The backward kernel reads the stored output, normalization values and quantized blocks of queries, keys and values from the forward pass. For each pair of blocks it recomputes attention probabilities from the query-key product and the saved normalization. It rounds the probabilities and incoming output gradients with separate scales. Their matrix product contributes to the value gradient. Further products propagate the change in attention scores back to the queries and keys.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=8)

The authors compare BF16 attention with eight-bit SageBwd in two training settings. For pretraining, Figure 8a follows Llama on FineWeb-Edu and plots training loss against the number of updates. For fine-tuning, the remaining panels follow Qwen2.5 and Llama 3.2 on four labeled tasks.

Table 3 evaluates the resulting models by task. It reports accuracy on GSM8K, MMLU and HellaSwag and F1 on DROP. Each precision setting is tested on Qwen2.5 at 1.5B and 3B parameters and on Llama 3.2 at 1B. The GSM8K comparison below uses the larger Qwen checkpoint.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=8)

After fine-tuning Qwen2.5 3B, the authors report a GSM8K score of 0.607 with SageBwd and 0.601 with BF16. During pretraining on FineWeb-Edu, they report slower convergence with SageBwd.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf#page=1)

> “8-bit attention achieves lossless performance in fine-tuning tasks but exhibits slower convergence in pretraining tasks.”

##### Our interpretation of the idea

The reassuring result on an already trained model could easily dominate a short pilot. We would want a training curve against elapsed time during pretraining. Slower improvement per step can still be worthwhile if the step is cheaper, but a forward-only speed measurement cannot tell us the cost of producing gradients.

#### II.3.6 · FP4 All the Way: Fully Quantized Training of LLMs

**NeurIPS 2025 · #432** · Brian Chmiel, Maxim Fishman, Ron Banner, Daniel Soudry

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8340b085045cf13f1f0b6c2c4cc0a89c-Abstract-Conference.html)

##### What the paper does  ·  [pp. 1–2](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=1) · [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=5) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=7)

The authors train a seven-billion-parameter Llama 2 model for one trillion tokens using FP4 matrix multiplications for the forward pass, the backward pass and the weight-gradient calculation. The rounding rule depends on both the operation and its input.

The authors use NVFP4 blocks of 16 values and store the block scales in an eight-bit floating-point format. They round the weights to nearest in the forward product and when propagating gradients to earlier activations. They also round forward activations to nearest. For the gradient of the weights, the same activations are rounded stochastically. The incoming gradients use stochastic rounding in both gradient products. The paper tests these operand choices individually on a smaller 350M model.

##### How the authors studied it  ·  [pp. 1–2](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=8)

For another 40 billion tokens they keep the forward matrix multiplication in FP4 and switch the backward and update matrix multiplications to BF16. Figure 6 shows the two stages of training. Table 3 gives a BF16 reference at each token count and reports perplexity and downstream task scores.

The authors record the state at one trillion tokens before beginning the higher-precision stage. The later BF16 comparison continues its own training for the same additional token count. The table includes both the mean across downstream tasks and separate Wiki and C4 perplexities. The figures below follow the Wiki and task-average columns across both stages.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=8)

At one trillion tokens, FP4 and BF16 give Wiki perplexities of 5.83 and 5.54, with average accuracy 44.46 and 45.63. After the additional 40 billion tokens, the FP4 route with higher-precision recovery and the continued BF16 route give 5.56 and 5.54, with accuracy 45.75 and 45.13.

##### From the paper  ·  [p. 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/8340b085045cf13f1f0b6c2c4cc0a89c-Paper-Conference.pdf#page=2)

> “at the end of the training, to apply a higher precision Quantization Aware Finetuning (QAF) to increase the signal-to-noise ratio”

##### Our interpretation of the idea

We would use the first comparison to judge the claim that FP4 can replace BF16 throughout pretraining. The later comparison is appropriate for a team willing to budget a recovery phase. Changing the precision near convergence may help because the final updates are small relative to rounding noise. Continuing in FP4 for the same extra tokens would help isolate that explanation.

#### II.3.7 · µnit Scaling: Simple and Scalable FP8 LLM Training

**ICML 2025 · #128** · Saaketh Narayan, Abhay Gupta, Mansheej Paul, Davis Blalock

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf) · [Proceedings](https://proceedings.mlr.press/v267/narayan25b.html) · [OpenReview](https://openreview.net/forum?id=qOLjAhxZgm)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=7)

FP8 can represent a much narrower range of magnitudes than BF16. One training approach tracks how large each tensor becomes and rescales it as training progresses. µnit Scaling builds scale factors into the transformer operations to keep typical magnitudes predictable without this dynamic tracking. A residual coefficient also controls how signal contributions combine across layers.

The attention analysis follows the variance of the output as a token gains more preceding positions to attend to. The architecture moves layer normalization to the end of each residual branch so that the attention or feed-forward result is normalized immediately before addition to the running representation. The paper also compares this placement with normalization at the branch entrance in a separate 100-layer convergence test.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=7)

The training sweep covers four model sizes from 1B to 13B parameters. At each size the authors run BF16 and FP8 with standard parameterization and with µnit Scaling. The 7B and 13B configurations use the same sequence length and batch size, with 32 and 40 layers respectively.

The two largest runs use 4,096-token sequences and batches of 2,048. Table 4 assigns 140.0B training tokens to the 7B model and 260.1B to the 13B model, approximately 19 tokens per parameter in each case. The standard FP8 runs use TransformerEngine. The loss curves and downstream evaluation are reported separately.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=7) · [p. 12](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=12)

Figure 7 reports repeated loss spikes and poor convergence for the 13B standard FP8 run. In Table 5 its HellaSwag score was 29.7 against 73.9 for BF16, after scores of 66.5 and 66.8 at 7B. At 13B µnit Scaling scored 74.3 with FP8 and 74.6 with BF16.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/narayan25b/narayan25b.pdf#page=8)

> “at the 13B scale, SP models trained in FP8 with TE experienced frequent loss spikes and did not properly converge.”

##### Our interpretation of the idea

A training recipe that tolerates typical tensor values may still fail on a rare excursion. The larger run also lasts nearly twice as many steps, giving such events more opportunities to occur. Comparing the first equal number of updates and recording which tensors first exceed their usable range could separate accumulated exposure from a change in the dynamics of a deeper network.

#### II.3.8 · Attn-QAT: 4-Bit Attention With Quantization-Aware Training

**ICML 2026 · #252** · Peiyuan Zhang, Matthew Noto, Wenxuan Tan, Chengquan Jiang, Will Lin, Wei Zhou, Hao Zhang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf) · [Proceedings](https://proceedings.mlr.press/v306/zhang26eq.html) · [OpenReview](https://openreview.net/forum?id=pqOlyvsmU3)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=7)

FlashAttention saves memory by recomputing attention probabilities during backpropagation. When the forward pass uses four-bit arithmetic, higher-precision recomputation can give different probabilities. The gradient calculation also uses an identity that assumes consistent precision across passes. Attn-QAT reproduces the forward pass’s rounding during recomputation and modifies the affected gradient calculation.

For each attention row, the derivative of softmax requires a scalar formed from probabilities and their gradients. The usual shortcut computes this scalar using the saved output. That output here used rounded probabilities. The authors compute an additional output tile from the unrounded FP32 softmax and the reduced-precision values. They use this tile in the shortcut to keep the scalar consistent with the softmax derivative.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=7)

The authors describe the behavior of a conventional BF16 backward kernel during video model tuning and measure the effect of attention training on language models continued on C4.

Figure 3 follows gradient norm and loss during Wan 2.1 1.3B adaptation. The language comparison starts from Qwen3-14B and Llama 3.1-70B. It includes BF16 attention, direct NVFP4 conversion and continued training with Attn-QAT. For language model evaluation the authors simulate NVFP4 rounding in the paged attention implementation in vLLM.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=7)

The FP4 forward pass combined with the BF16 FlashAttention backward kernel repeatedly produced exploding gradients in Wan 2.1 1.3B fine-tuning. The authors exclude this configuration from Table 2. On Qwen3-14B, Attn-QAT changes ARC-C from 0.5734 to 0.6084 and the lower-is-better WikiText score from 0.5763 to 0.5778, against 0.5700 for BF16 (Table 4).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=7)

> “a naive baseline that performs an FP4 forward pass while reusing FlashAttention's BF16 backward kernel consistently results in exploding gradients”

##### Our interpretation of the idea

Computing a gradient more accurately sounds desirable. The gradient is useful only to the extent that it describes the operation that produced the loss. Reconstructing slightly different attention probabilities can invalidate identities used to save work in the backward pass. The observed instability makes a strong case for checking this consistency directly. The video failure alone cannot establish how often a language model would diverge.

#### II.3.9 · Rank-Aware Spectral Bounds on Attention Logits for Stable Low-Precision Training

**ICML 2026 · #169** · Seyed Morteza Emadi

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/emadi26a.html) · [OpenReview](https://openreview.net/forum?id=JUM3VsJ4GO)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=5) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=9)

An FP8 attention implementation needs a scale for the dot products between queries and keys. Delayed scaling uses magnitudes observed in earlier computations. The proposed alternative estimates how strongly the learned query and key projections together can amplify an input. The authors use the spectral norm of their product to set a per-layer bound and test an automatically calibrated version.

The bound multiplies the spectral norm by the model dimension divided by the square root of the head dimension, then applies a coefficient calibrated for the model. Dividing that bound by 80% of 448, the largest E4M3 magnitude, yields the divisor for logits before softmax. Automatic calibration uses the 99.99th percentile of the observed ratios of logit magnitude to the unadjusted bound.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=5) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=9)

They fine-tune Llama 2 13B for 10,000 steps on 295 examples from 17 MMLU STEM subjects. A fixed conservative scale, delayed scaling and an automatically calibrated bound with a 100-step warmup are evaluated on 2,783 held-out examples.

The conservative run uses a coefficient of 0.03 and the automatic run uses 0.00046 after warmup. The authors track overflows and range utilization during optimization. All three runs reach training losses near 0.0112 before evaluation on the held-out multiple-choice questions.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=5) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=9)

Fine-tuning Llama 2 13B on 295 MMLU STEM examples, conservative spectral scaling avoided overflows but used 0.5% of FP8 range. Held-out accuracy was 28.7% vs 32.6% with delayed scaling despite similar training loss. Auto-calibration used 34.9% of the range with zero overflows and 32.7% accuracy (Table 5).

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/emadi26a/emadi26a.pdf#page=9)

> “Conservative spectral scaling achieves zero overflows but degrades accuracy by about 4 percentage points”

##### Our interpretation of the idea

A bound that covers nearly every exceptional score can leave ordinary values in a region where small differences disappear. Training loss on a small repeated sample may barely respond even if those distinctions matter for new questions. Comparing two settings with no overflows but very different use of the available range helps separate the cost of excessive caution from clipping.

#### II.3.10 · Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation

**ICML 2026 · #212** · Andrei Panferov, Erik Schultheis, Soroush Tabesh, Dan Alistarh

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/panferov26a.html) · [OpenReview](https://openreview.net/forum?id=CciWEZZDVb)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=4)

In NVFP4 a group of numbers shares a scale that sets the spacing of the available values. Four Over Six tries scale factors of four and six for each group and chooses the one giving lower mean squared error. Quartet II uses this deterministic rule for weights and activations in the forward pass and a separate estimator for gradients in the backward pass.

The native forward representation uses one E4M3 scale for each 16 values and a further FP32 scale shared across a tensor. For the backward estimator the algorithm applies randomized Hadamard transforms to groups of 128, then rounds to nearby FP4 values. It corrects each smaller group’s scale using a ratio of inner products and stochastically rounds the adjusted scale to FP8.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=4)

The authors test the Four Over Six scaling rule on Gaussian data under nearest rounding with groups of 16 values and square groups of 256. They also measure validation loss on C4 when both weights and activations are quantized.

The synthetic comparison expresses mean squared error on a common scale for nearest rounding, stochastic rounding and the corrected estimator. Figure 2 uses Llama 2 style models of 30M, 50M, 100M and 200M parameters. It plots loss relative to BF16 against the number of training tokens per parameter for each scale layout.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=4)

Table 1 reports mean squared error in thousandths. On standard Gaussian inputs, Four Over Six changed NVFP4 nearest-rounding error from 9.0 to 7.6 in those units for 1×16 groups. With 16×16 groups both entries were 12.4. In the forward-pass experiments, both configurations reduced the C4 validation loss gap to BF16 (Figure 2).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/panferov26a/panferov26a.pdf#page=7)

> “Native weight scales, however, show approximately double the improvement”

##### Our interpretation of the idea

A choice of scale that benefits a small group may have little room to improve a large one, where a few extremes constrain the shared range. The training comparison also changes activation quantization. Its improvement can coexist with essentially unchanged error for square blocks of weights, so that local measurement cannot settle whether the whole training procedure works.

#### II.3.11 · TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control

**ICML 2026 · #158** · Yuxiang Chen, Yifan Liu, Xiaoming Xu, Pengle Zhang, Michael Beyer, Martin Rapp, Jun Zhu, Jianfei Chen

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chen26cl.html) · [OpenReview](https://openreview.net/forum?id=7ZQhm5HnOA)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=7)

TetraJet-v2 trains a model with four-bit floating-point matrix operations while retaining more precise underlying weights. A weight near the boundary between adjacent codes can switch repeatedly even when its underlying value moves very little. The authors track both trajectories to identify oscillation and study several ways to suppress it late in training.

The detector accumulates movement in the underlying weight and in its quantized counterpart. A candidate changes bins repeatedly while traveling only a small distance in the underlying representation. For larger runs the authors track the 5% of weights nearest thresholds. Moving a selected master weight within its current bin leaves the quantized forward pass unchanged at the instant of reset.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=7)

The authors train OLMo2-150M with NVFP4 and outlier control. Late in training they test smoothing quantized weights, freezing oscillating weights at a running average, and penalizing distance from the quantization grid. OsciReset moves flagged weights to the centers of their current bins and leaves them trainable.

The paper records distributions of weights divided by their scales in the last attention projection at 12B, 60B and 100B tokens. The intervention study in Figure 4 holds the start of suppression fixed across strategies. Its comparison curve continues with the same outlier treatment and no additional oscillation control.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=7)

In Figure 4 suppression begins near 65B tokens of a 107B-token run. All three methods adapted from vision training worsened final validation performance relative to outlier control alone. OsciReset improved it. The paper gives curves without tabulated final values.

##### From the paper  ·  [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cl/chen26cl.pdf#page=5)

> “This is better than freezing, which results in these parameters never being updated in the future.”

##### Our interpretation of the idea

Repeated switching can signal noise near a boundary, but it can also accompany a genuine move toward an adjacent level. Freezing removes both possibilities. A one-time reset still allows later gradients to accumulate. Comparing how often flagged weights eventually settle in another bin would indicate how many useful transitions a permanent freeze might prevent.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### The model could predict prose again. Could it still find a code?

[Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation](https://openreview.net/pdf?id=FYmK6zNgGt)

Imagine a page of records that pairs each vault with an eight-digit code. You want the code for one particular vault. A model that has learned the format of the page can be very good at predicting the words “the code for vault” and very good at predicting that eight digits come next. The only part of the answer you care about is which eight digits. The other records on the page give it plenty of plausible ways to be wrong.

Each time the model reads a token it saves a key and a value. A later token supplies a query. How well the query matches each stored key determines how much of the corresponding value goes into the result. In the vault example, a useful attention head might give a large weight to the right record and very small weights to the decoys. The model has to preserve both the ability to find the record and enough of its contents to produce the answer.

KVLoRA starts from an appealing engineering constraint. Suppose a serving system already knows how to pack these keys and values into two bits per component. Changing the format could mean changing the code that writes the cache, reads it and computes attention. Could we teach the model to live with that format instead? A small trainable change to the projections that produce queries, keys and values lets the model adjust what it writes and how it looks things up. The rest of the weights stay fixed.

During training the student actually packs and reconstructs the cache. The same model with a floating-point cache supplies the predictions it should imitate. This gives the student a learning signal at many positions in ordinary text, without anyone having to write a collection of memory questions. If the student learns to compensate for the rounding errors there, we might hope the same adjustment will let it look up a vault code.

> “**near-floating perplexity does not restore long-context retrieval**, which argues against perplexity-only evaluation of KV-cache quantizers.”
>
> [Reviewer MwXB · Official review](https://openreview.net/forum?id=FYmK6zNgGt&noteId=Kr9qUeiKt4) · On the two-bit cache

**What does 99.8% recovery mean?**

**Primary benchmark** · Perplexity · Restore next-token prediction on held-out text while keeping the packed cache format fixed. Lower perplexity means better prediction.

**Secondary checks** · Exact retrieval of an eight-digit code among decoys. Each row compares the same 180 problems. The paper also evaluates other models and cache formats.

**Model and memory** · TinyLlama-1.1B. The weights stay in FP16. Only the cache uses two-bit keys and values in groups of 64. The rank-48 adapters trained on 20 million tokens of WikiText-103.

The authors varied the rank of the adapters, which controls how much freedom the projections have to change. They selected checkpoints by perplexity on validation text, then trained two more copies at the chosen rank. For the three-run check they used a fresh set of 180 retrieval problems. The target record could occur near the beginning, middle or end of a prompt of 512 to 1,536 tokens. The first eight-digit code the model produced had to match exactly. The calibration text contained no examples of this task.

| Cache used for prediction | Perplexity ↓ | Codes found out of 180 ↑ |
| --- | ---: | ---: |
| Floating point | 10.40 | 170 |
| Two bits, no adapter | 576.10 | 0 |
| Two bits, trained adapter | 11.40 | 11, 12 and 11 across three runs |

Read down the perplexity column first. Lower is better. The two-bit cache starts 565.70 points above the floating reference. Training removes 564.70 of those points. Dividing one number by the other gives the remarkable 99.8%. A system that started at 12.40 and ended at exactly the same 11.40 against the same reference would get credit for only 50% recovery. The difference between 99.8% and 50% in that example tells you how badly the system broke before anyone tried to fix it.

Now count correct answers. The best of the three runs regained **12 of the 170 lost answers**, about 7%. It is a real improvement over zero. As a way of finding the right record it remains almost unusable. Perplexity averages the surprise of the next token over a text corpus. The retrieval score gives an entire example zero credit for a single wrong digit. The two tests also use different material. A model can get steadily better on common patterns in prose while learning very little about choosing one arbitrary code in the presence of decoys.

**Did the adapter run out of capacity, or was the right record hard to locate?**

The first explanation suggests a straightforward escalation. Double the rank to 96 and let the model see 40 million tokens. The authors did that after review and obtained 9 correct answers out of 180. The run used a separate schedule and a different set of prompts, so the drop from 12 to 9 tells us little. What matters is that the much larger attempt also finished a long way from 170.

The more revealing experiment took the adapter out entirely. The authors compressed only one side of the cache at a time. This left the model with one intact part of the lookup process and one damaged part.

| Key precision | Value precision | Correct codes out of 180 |
| --- | ---: | ---: |
| Two bits | 16 bits | 0 |
| 16 bits | Two bits | 158 |

If the main difficulty were that a two-bit value had thrown away the contents of the answer, keeping the values at 16 bits should have helped. It did very little good to have a precise record available when the model could not reliably select it. Conversely, with precise keys the model could recover many answers even through heavily compressed values. This is good evidence about where to investigate the failure in TinyLlama. We would still need to examine attention scores to learn whether the correct position had dropped below a decoy or whether its information had been diluted across many positions.

There is an important positive result in the same paper. In a separate four-bit comparison, the floating cache got 171 correct and the packed cache already got 163. Three adapted models got 168, 169 and 167. Here the model could usually locate the right record before training began, and the adapter recovered several of the remaining mistakes.

**What an exact-match score leaves out**

There is a way to make this diagnosis sharper using the SIEVE study in the chapter on attention caches. Its authors counted how often an answer began with the right digits and how often it belonged to a different record. A zero on TinyLlama’s exact-match test conceals that distinction. Even the two-bit key run that got zero correct might have found the beginning of many codes. Before concluding that the model always looked in the wrong place, I would want to see those partial answers.

If I had to decide whether to keep training the two-bit system, I would first measure how often the correct record outranks its closest decoy. I would then compare an adapter trained to increase that margin with a cache that spends more bits on keys and fewer elsewhere. Both would have to fit the same measured byte budget. The 16-bit key experiment diagnoses where precision helps. It has yet to show how much of that benefit we can afford.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=FYmK6zNgGt) · [Tables 3–4](https://openreview.net/pdf?id=FYmK6zNgGt) · [Larger run and key test](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam)

## Future work

### How many trainable degrees of freedom does a rounded state require?

SASQ changes activation scales, SpinQuant changes coordinates and LR-QAT permits weight edits. Fit all three under a common simulated graph, starting from the same rounded model. Estimate the subspace of output errors reachable with each parameterization and ask whether the unexplained component predicts gains from full fine-tuning. Compare matched trainable parameter counts and held-out sequences. If the linear prediction fails specifically at frequent code crossings, model the discrete jumps before adding further adaptation parameters.

### When is teacher attention a misleading training target?

TernaryBERT and Squat provide supervision inside attention. Several attention distributions can generate the same output when the corresponding values are nearly redundant. Define a teacher discrepancy that penalizes changes only in directions surviving multiplication by values and the output projection. Compare with full score matching and final-logit distillation on identical teacher examples. Deliberately duplicate some values to create known equivalent attention patterns. Penalizing their harmless redistribution should confer no advantage on this control.

### Which cache transition must the backward pass reproduce?

LLM-QAT can simulate independent per-token writes in parallel. A [KIVI](https://arxiv.org/abs/2402.02750)-style buffer changes how earlier tokens are represented as later tokens arrive. Build a differentiable replay that exposes each query to the corresponding historical representation. Compare an exact sequence of transitions with a static cache and randomized transitions at equal mean precision. Block gradients through older writes in one arm. This distinguishes benefits of seeing the right forward state from benefits of assigning credit to its creation.

### Can an old key receive credit from a rare future read?

LR-QAT and ReQAT supervise the consequences of quantized caches over finite sequences. A key that matters only at long distance may receive almost no useful gradient in short recovery batches. Sample distant reads conditionally on the stored position and derive an importance-weighted gradient estimator for the target context distribution. Compare with complete backpropagation on shorter sequences where it is affordable. Check variance under rare retrieval. A small average bias can conceal large errors on the oldest keys.

### Can a surrogate preserve both probability mass and useful gradients?

Attn-QAT shows that conventional backward identities can break when probability tiles are rounded. On small heads, enumerate randomized rounding outcomes and differentiate the exact expected output loss. Compare gradients from matched score replay, a mass-preserving surrogate and an ordinary straight-through estimator. Hold the forward quantizer identical. Test flat attention and sharply peaked rows separately. If low-bias gradients train poorly, distinguish their variance from a loss of curvature information by equalizing the gradient noise.

### When does revisiting a reasoning trace teach the wrong confidence?

ReQAT targets low-entropy symbolic decisions. A teacher can also be confidently wrong, especially on a subtly changed premise. Generate paired traces differing in one premise that reverses a downstream operation. Compare confidence reinforcement, verified-only reinforcement and ordinary distillation with identical trace counts and repeated exposures. Measure both token accuracy and the ability to revise a wrong intermediate conclusion. A gain on familiar digits that disappears when notation changes would suggest memorized transitions.

### What should happen when training and rollout round different values?

TRACE aligns rounding on recorded trajectories. Separate a disagreement caused by distinct scale estimation from one caused by the input state already having diverged. Replay the same activation tensors through both quantizers, then hold the quantizer fixed and switch activation histories. Use those two effects to decide which layers receive rollout guidance. Compare with random layers at the same supervision budget. Better local code agreement without improved generated answers would weaken the case for direct code imitation.

### Can a student learn a distribution of cache formats?

LLM-QAT and Rotate, Clip, and Partition train for specific precision configurations. Train a single student under a distribution of key and value formats, sharing weights while allowing a small set of format-specific scale parameters. Test an unseen precision pair and a change of group axis, alongside separately trained students of equal total token exposure. If transfer occurs only between formats preserving the same ordering of score errors, characterize that ordering before expanding the training mixture.

### Does local recovery move error into a later layer?

ZeroQuant matches block outputs and OmniQuant can modify how a block receives its inputs. A correction that reduces current output error may also enlarge downstream activation ranges. Fit a penalty on the next block's expected clipping distortion while retaining the current reconstruction objective. Compare with one additional block of direct supervision and a simple range penalty. Evaluate downstream losses after refitting all scales. If gains vanish after that refit, the intervention primarily corrected stale calibration.

### Can we separate recovery of the original model from learning a new task?

LLM-QAT uses generated sequences and ReQAT uses reasoning traces. Cross the presence of simulated state quantization with the presence of teacher supervision, including floating-point training controls followed by the same export. Measure loss on the recovery domain, untouched general text and tasks sensitive to long-lived cache entries. Remove simulated rounding at evaluation as an additional diagnostic. An improvement shared equally by the floating-point control should be attributed to added supervision before claiming a better quantization procedure.
