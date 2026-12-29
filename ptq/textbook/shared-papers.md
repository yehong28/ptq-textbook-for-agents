# Papers in both books

[Post-Training Quantization](post-training/README.md) · [Quantization-Aware Training and Fine-Tuning](qat-finetuning/README.md)

30 sources appear in both outlines. Each entry gives the question the paper informs in each book.

## [AdaRound (2020)](https://arxiv.org/abs/2004.10568v2)

**[Book I · 1. Weight-only quantization](post-training/01-weights.md#core)** Makes the rounding decision itself a variable fitted on calibration activations. It explains why independent nearest weights can damage a layer even on a fixed grid. Its relaxed decisions need optimization and hardening.

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#core)** Fits rounding decisions to the original model’s output using the inputs produced by an already compressed prefix. This establishes the asymmetric target. The quality of one intermediate activation still says little about later decisions.

**[Book II · 1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#methods)** Learns a soft choice between neighboring codes in a post-training objective and pushes it toward a hard decision. It isolates assignment learning while keeping the underlying weights fixed.

## [BRECQ (2021)](https://arxiv.org/abs/2102.05426v2)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#core)** Reconstructs several layers together and weights errors by squared loss derivatives. It makes the choice of reconstruction boundary and sensitivity metric explicit. Gradient weighting remains an approximation to downstream curvature.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#core)** Optimizing a whole block allows layers to compensate for each other while retaining a local target. Its original experiments are in vision. The transferable idea is the boundary of the optimization problem.

## [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861v1)

**[Book I · 2. Activation quantization and outliers](post-training/02-activations.md#core)** Combines token-wise activation quantization with grouped weight quantization and optional layerwise distillation. This establishes a comparison that adapts to changing token ranges. A single unusual channel can still set an entire token’s scale.

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#core)** Applies layerwise knowledge distillation to large transformers and explores transfer without the original training set. It anchors the language-model setting, where teacher coverage and error propagation matter separately.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Layer-wise distillation supplies a local teacher target between pure reconstruction and a final language-model loss. It gives a way to study how much information must cross a block boundary.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#methods)** Layer-by-layer distillation fits a quantized block to its full-precision counterpart using a common upstream input. This enables local recovery without labels. A later quantized prefix may supply different states.

## [ZeroQuant-V2 (2023)](https://arxiv.org/abs/2303.08302v3)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Adds a low-rank correction to approximate the residual left by quantized weights. The best correction to the weight matrix can waste rank on infrequent input directions.

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#core)** Low-rank compensation keeps a compressed matrix and restores part of what its quantizer lost. The singular spectrum of the residual gives an explicit answer to how much squared weight error an additional rank can remove.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** The original low-rank compensation objective gives a simple initialization control. Compare its fixed repair with the same factors allowed to move during task training.

## [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888)

**[Book I · 11. KV-cache quantization](post-training/11-cache.md#methods)** Per-token rounding of keys and values enters the student training graph. This learned alternative to frozen-model calibration does not automatically simulate a cache whose earlier entries change precision as it grows.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Includes simulated quantization of weights, activations and cached states. These sources of error interact, so a run that changes them all needs individual and combined controls.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#core)** Teacher-generated sequences and soft targets support decoder recovery with quantized weights, activations and per-token keys and values. This separates training with rounded states from rounding a learned checkpoint once. Simulating all positions in parallel leaves history-dependent cache rules unresolved.

**[Book II · 5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#core)** Uses a pretrained language model to produce sequences and supervise a quantized student. The generator of the prefix and the source of its next-token target are two separate experimental choices.

## [OWQ (2023)](https://arxiv.org/abs/2306.02272v4)

**[Book I · 1. Weight-only quantization](post-training/01-weights.md#methods)** Reserves sensitive input columns at high precision and compensates during reconstruction. Whole-column protection simplifies the exception set but can spend extra bits on insensitive entries.

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Combines input energy with trial rounding error to identify sensitive columns. It scores a perturbation in isolation, before accounting for how much other weights could compensate.

**[Book I · 8. Mixed precision and sparse exceptions](post-training/08-mixed-precision.md#core)** Combines activation curvature with trial rounding error to select weight columns for high precision and leaves them available for compensation. It establishes a structured exception baseline. A difficult column can contain only a few genuinely costly entries.

**[Book II · 6. Fine-tuning a frozen quantized model](qat-finetuning/06-frozen.md#methods)** Weak column tuning updates the columns retained at higher precision during quantization. It links selection for avoiding initial damage with selection for later adaptation. The two rankings need not coincide.

## [OmniQuant (2023)](https://arxiv.org/abs/2308.13137v3)

**[Book I · 2. Activation quantization and outliers](post-training/02-activations.md#methods)** Optimizes equivalent channel transformations and clipping together under block reconstruction. The learned parameters can adapt to nonlinear interactions but may specialize to the calibration examples.

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Learns clipping and equivalent transformations against transformer block outputs. This reduces the number of adjustable variables relative to fully adapting the weights but couples many values through each learned parameter.

**[Book II · 1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#methods)** Fits two clipping strengths alongside equivalent transformations by block-level calibration. It provides a constrained comparison with end-to-end training because many weights respond to a few learned variables.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#core)** Shows what can be learned from a small reconstruction set with the pretrained weights held fixed. Optimizing clipping and equivalent transformations through simulated quantization gives a concrete reference for deciding when full weight updates are necessary.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#methods)** This learned PTQ comparator optimizes clipping and equivalent transformations against block output error with activation rounding active in its joint configurations. It leaves the softmax output in higher precision and does not measure recovery of rounded probabilities.

## [SignRound (2023)](https://arxiv.org/abs/2309.05516v5)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Uses signed gradient steps to optimize rounding and clipping in short reconstruction runs. The softened optimization path can still diverge from the final packed solution.

**[Book II · 1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#methods)** Applies signed gradients to rounding and clipping during short calibration runs. Removing gradient magnitude changes sensitivity to outliers as well as how much each coordinate moves.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Uses signed updates to optimize rounding. This is a restricted alternative to changing the underlying pretrained parameters and makes the role of the optimizer visible.

## [PB-LLM (2023)](https://arxiv.org/abs/2310.00034v2)

**[Book I · 9. Binary and ternary post-training quantization](post-training/09-binary.md#core)** Asks how much of a pretrained matrix can be binarized if a salient subset remains precise. Its compensated PTQ and retrained alternatives establish separate baselines. The retained fraction and its mask determine how close the representation comes to one bit.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#methods)** Preserves a salient subset while binarizing the rest and explores recovery with quantization-aware training. Retained values can carry substantial information, so compare with fully binary training at a matched representation budget.

## [LoftQ (2023)](https://arxiv.org/abs/2310.08659)

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#core)** The quantized matrix can change in response to its correction. Alternate the low-bit approximation and the low-rank approximation. The decomposition before task training is a PTQ algorithm in its own right.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#core)** Alternates quantization and low-rank approximation before training. The adapter begins with a nonzero job. It compensates for the difference between the original and quantized matrices.

**[Book II · 8. Merging updates into low-bit weights](qat-finetuning/08-merging.md#methods)** Jointly initializes the quantized matrix and low-rank correction. It lets us ask whether a decomposition that produces a good starting function also leaves room for a later merge.

## [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023)

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Its data-aware decomposition weights the approximation by a Fisher estimate. In a PTQ comparison, score the decomposed weights before updating any adapter so that optimization on task labels cannot mask a poor factorization.

**[Book II · 6. Fine-tuning a frozen quantized model](qat-finetuning/06-frozen.md#methods)** Freezes the quantized component of a joint decomposition and trains its low-rank component. Its initial function differs from a zero-update adapter on an independently rounded base.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#core)** Decomposes each matrix into a frozen quantized part and a trainable low-rank part. A data-aware version uses Fisher information. Its precision allocation raises the question of where the combined representation should spend its capacity.

## [AQLM (2024)](https://arxiv.org/abs/2401.06118v4)

**[Book I · 7. Vector and additive quantization](post-training/07-vectors.md#core)** Reconstructs each group by summing entries from several learned tables. Residual initialization, discrete beam search and continuous updates address the cost of fitting a huge joint dictionary. Its further block tuning makes the distinction between initial encoding and recovery essential.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#methods)** Represents weight groups by sums of selected vectors and tunes shared continuous parameters at block and model scope. Updating a shared vector can help one occurrence and damage many others.

## [LQER (2024)](https://arxiv.org/abs/2402.02446v3)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Shapes the quantization residual using activation information to make a low-rank correction more effective. Its scaling heuristic captures only part of the input geometry.

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Uses activation-derived rescaling to reshape the spectrum of the weight error. The rescaled residual may admit a much better truncated approximation at fixed rank.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Rescaling the error using activation statistics changes the spectrum seen by the initial decomposition. One can retain those factors as a fixed repair or let them compete for task capacity.

## [BiLLM (2024)](https://arxiv.org/abs/2402.04291v2)

**[Book I · 9. Binary and ternary post-training quantization](post-training/09-binary.md#core)** Uses a binary residual approximation for selected important weights and searches a split for ordinary weights. It establishes that different regions of one pretrained matrix may need different binary approximations. The partition and extra contributions must accompany the signs.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#methods)** Fits a second sign approximation to selected residuals and separates central and tail populations elsewhere. It supplies a post-training control for the gain from extra magnitudes before any gradient updates.

## [QuIP# (2024)](https://arxiv.org/abs/2402.04396v2)

**[Book I · 1. Weight-only quantization](post-training/01-weights.md#methods)** Combines randomized Hadamard transforms with joint rounding of eight coordinates to structured codewords. This exploits the distribution induced by preprocessing, though final model quality also depends on optional fine-tuning.

**[Book I · 7. Vector and additive quantization](post-training/07-vectors.md#core)** Combines randomized Hadamard preprocessing with a structured eight-dimensional lattice code and block error feedback. This provides a fixed-codebook alternative to fitting layer-specific vectors. The reported pipeline also tunes remaining parameters after compression, which can materially change the result.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#methods)** Adds fine-tuning to transformed vector quantization. It provides a comparison where recovery can adjust surrounding parameters even when discrete assignments are constrained.

## [OneBit (2024)](https://arxiv.org/abs/2402.11295)

**[Book I · 9. Binary and ternary post-training quantization](post-training/09-binary.md#methods)** Initializes a sign matrix with scale factors derived through matrix decomposition, then uses quantization-aware knowledge distillation from the original model. Its initial projection is a useful control for ARB-LLM. The distilled endpoint answers a more expensive recovery question.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#methods)** Uses a structured one-bit parameterization with matrix-decomposition initialization to convert pretrained models. Better starting fidelity can mask differences in later learning dynamics.

## [PV-Tuning (2024)](https://arxiv.org/abs/2405.14852v2)

**[Book I · 7. Vector and additive quantization](post-training/07-vectors.md#methods)** Alternates updates of shared values with updates to the discrete assignments of compressed parameters. It gives additive and vector codes a recovery route beyond a straight-through estimator. Its convergence conditions are restricted and its extra training data must be charged separately from the initial fit.

**[Book II · 1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#methods)** Separates continuous optimization from discrete reassignment during fine-tuning. This tests how much an explicitly evaluated code decision can improve on gradients copied through a projection.

**[Book II · 4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#core)** Alternates continuous parameter updates with discrete assignment updates in compressed models, including vector-quantized LMs. It establishes a distinct alternative to surrogate gradients through every code. Its convergence results cover restricted cases.

## [SpinQuant (2024)](https://arxiv.org/abs/2405.16406v4)

**[Book I · 6. Rotations and equivalent transformations](post-training/06-rotations.md#core)** Showed why a random rotation can be an unstable choice and optimized orthogonal matrices for the quantized network. This establishes a learned reference with a real calibration, memory and optimization cost.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Uses gradients to choose a rotation within an equivalence class of high-precision networks. Its trainable variables change the quantized representation without requiring an ordinary task update to every weight.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#methods)** Optimizing orthogonal transformations through quantized loss while freezing pretrained weights gives a restricted comparison for W4A4KV4 recovery. Its floating-point function is constrained, so any further benefit from changing weights can be tested separately.

## [QERA (2024)](https://arxiv.org/abs/2410.06040v2)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Derives an activation-weighted closed-form residual approximation for a fixed quantized base. The optimum depends on an estimated second moment and changes when the base is refitted.

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#core)** Formulates correction in terms of expected layer-output error. This gives a closed-form reference for comparing practical approximations that ignore input correlations or use cheaper scaling statistics.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#core)** Derives the optimal rank-constrained correction under an expected layer-output objective. The result gives a reference point for asking why a good initial correction might help or hinder subsequent adaptation.

## [TesseraQ (2024)](https://arxiv.org/abs/2410.19103v1)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Progressively hardens rounding variables while fitting a block and its dequantization parameters. This limits a sudden soft-to-hard jump at the cost of choosing which decisions to freeze.

**[Book II · 1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#methods)** Hardens subsets of rounding variables progressively during block reconstruction while refining scales. Later updates see some of the final discrete errors, but early commitments can constrain which corrections remain possible.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Progressively resolves soft rounding choices inside block optimization. The useful comparison is how quickly decisions can become irreversible without destabilizing the fit.

## [EoRA (2024)](https://arxiv.org/abs/2410.21271v6)

**[Book I · 4. Block reconstruction and error propagation](post-training/04-reconstruction.md#methods)** Uses an eigenspace derived from calibration inputs to fit low-rank corrections to compressed layers without gradient updates. A task-specific correction can favor the sampled task at the expense of directions important elsewhere.

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Builds an eigenspace-based correction using calibration activations and no subsequent task training. Check transfer across input distributions before treating an activation-weighted fit as a general repair.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Computes a correction in an activation eigenspace without task training. It provides an informative zero-update baseline for judging how much value the optimizer adds.

## [ODLRI (2025)](https://arxiv.org/abs/2506.02077)

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Initializes the low-rank component to represent activation-sensitive weights. This assigns the two components different roles before they compete to explain the same residual.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Gives activation-sensitive weights to the low-rank component. Evaluate how quickly the subsequent task gradient displaces these protected directions.

## [What Makes Low-Bit Quantization-Aware Training Work for Reasoning LLMs? (2026)](https://arxiv.org/abs/2601.14888)

**[Book I · 13. Quantization of reasoning models](post-training/13-reasoning.md#methods)** A broader study identifies distillation and a viable PTQ initialization as important ingredients for learned recovery. Comparisons should separate the initial quantizer from later supervised and reward-driven updates.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Examines PTQ initialization, objective and training-data choice for reasoning. A strong initialization can shift the amount of subsequent training needed to recover.

**[Book II · 5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#methods)** Studies initialization, distillation and reinforcement learning together. Compare improvements conditional on the quality of the starting student.

## [Preserve-Then-Quantize (2026)](https://arxiv.org/abs/2602.02001)

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Allocates some rank to the leading activation-scaled directions before quantization and reserves the rest for repair. The split itself becomes an optimization variable.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Splits the rank between preserving original directions and reconstructing the remaining error. The published compression objective supplies an initialization family whose value for later fine-tuning requires a separate test.

## [AutoQRA (2026)](https://arxiv.org/abs/2602.22268)

**[Book I · 8. Mixed precision and sparse exceptions](post-training/08-mixed-precision.md#methods)** Searches jointly for layer bit widths and adapter ranks under mixed-precision fine-tuning. It addresses a choice that a fixed PTQ allocation hands to the trainer. Predicting the final benefit from a short training run is a separate source of error.

**[Book II · 6. Fine-tuning a frozen quantized model](qat-finetuning/06-frozen.md#methods)** Treats post-adaptation performance as a distinct criterion from the initial quantization error. Test whether inexpensive allocation scores predict the ranking after a common training budget.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Searches allocations using information about fine-tuning outcomes. It gives a direct comparator for rules that allocate by reconstruction quality alone.

## [Attn-QAT (2026)](https://arxiv.org/abs/2603.00040)

**[Book I · 10. Quantizing attention scores and probabilities](post-training/10-attention.md#methods)** Matching low-precision score recomputation and revisiting the identities used in the backward pass address instability in FP4 attention training. This supplies a learned comparator for centering and probability correction at fixed precision.

**[Book II · 2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#methods)** Shows why recomputing a low-precision forward score in high precision during backward can change the gradient. The research problem is consistency of the derivative with the actual student.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#methods)** The simulated forward pass quantizes queries, keys, values and unnormalized probability tiles. Matching the rounded score reconstruction in backward and revisiting softmax gradient identities address instability that appears with an ordinary high-precision backward pass.

## [ReQAT (2026)](https://arxiv.org/abs/2606.15682)

**[Book I · 11. KV-cache quantization](post-training/11-cache.md#methods)** Joint calibration of pre-rotation scaling and post-rotation shifts initializes four-bit cache recovery in reasoning models. Matching these transformations before training separates what calibration achieves from what the student learns.

**[Book I · 13. Quantization of reasoning models](post-training/13-reasoning.md#methods)** Repeated reasoning traces, selective entropy minimization and calibrated cache transformations address four-bit errors at confident symbolic decisions. This gives a counterpoint to approaches centered on ambiguous choices or stopping.

**[Book II · 3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#methods)** For FP4 reasoning recovery, Q-FIT jointly calibrates scaling before rotary embedding and shifts after it. Repeated traces and selective entropy minimization then target confident symbolic choices. These stages need separate controls to identify the source of recovery.

**[Book II · 5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#methods)** Focuses on low-entropy symbolic decisions such as digits and operators. Repeated traces and selective entropy reduction give a competing strategy to uniform next-token supervision.

## [ScaleQ-1.58 and AYOT (2026)](https://arxiv.org/abs/2608.01078v1)

**[Book I · 3. Calibration data](post-training/03-calibration.md#methods)** Uses the original target’s solutions to domain problems during differentiable ternarization. The calibration loss now sees intermediate solution states. Its gains depend on the domain mixture, trace length and optimizer budget.

**[Book I · 9. Binary and ternary post-training quantization](post-training/09-binary.md#methods)** Applies CAT-Q to domain problems with solutions generated by the original target model. This brings intermediate reasoning states into the reconstruction objective. Improvements from the calibration distribution should be distinguished from a better ternary representation.

**[Book I · 13. Quantization of reasoning models](post-training/13-reasoning.md#methods)** ScaleQ-1.58 uses teacher-generated reasoning and final answers as calibration context for ternary quantization. It supplies a strong trace-aware comparator for methods that prioritize a particular step or decision.

**[Book II · 5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#methods)** Uses a model’s own solutions during differentiable compression. It supplies a bridge between task-aware calibration and training on full multi-step histories.

## [Train Where the Quantized Model Goes (2026)](https://arxiv.org/abs/2609.26708)

**[Book I · 13. Quantization of reasoning models](post-training/13-reasoning.md#methods)** On-policy distillation queries a frozen teacher on the low-bit student's own prefixes. This tackles exposure bias directly, but extra generated data and teacher supervision can explain part of the recovery.

**[Book II · 5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#methods)** Moves supervision onto trajectories visited by the compressed model. This directly addresses compounding mistakes that are nearly invisible when every prefix is taken from the original teacher.

## [Align, Then Correct (2026)](https://arxiv.org/abs/2610.08164)

**[Book I · 5. Low-rank error compensation](post-training/05-compensation.md#methods)** Aligns outputs under a Fisher-weighted asymmetric objective, then collects statistics again for a rank-constrained first-order correction. The second estimate measures an already changed model.

**[Book II · 7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#methods)** Uses new statistics after an initial correction. The two stages motivate measuring how much the adapter’s initial gradient field changes as upstream layers recover.
