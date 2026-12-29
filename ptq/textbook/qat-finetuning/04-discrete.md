# Training binary, ternary and vector-quantized models

## Core

- [BinaryConnect (2015)](https://arxiv.org/abs/1511.00363) — Separates binary weights used in propagation from the real parameters accumulating updates. This makes optimization possible before a sign flips and identifies a hidden state that a purely discrete learner would have to replace. · [Repository walkthrough](../../repository-walkthroughs/core/1511.00363.md)

- [BitNet (2023)](https://arxiv.org/abs/2310.11453) — Introduces BitLinear for training transformer language models with centered binary weights from initialization. Its normalization and activation choices are part of the learning recipe, complicating comparisons with rounding a pretrained network. · [Related code comparison](../../repository-walkthroughs/core/2310.11453.md)

- [BitNet b1.58 (2024)](https://arxiv.org/abs/2402.17764) — Adds zero to the weight alphabet through an absolute-mean scaling rule. This gives a native ternary training baseline. It leaves open how much comes from learning connectivity versus merely gaining a third level. · [Partial implementation](../../repository-walkthroughs/core/2402.17764.md)

- [PV-Tuning (2024)](https://arxiv.org/abs/2405.14852v2) — Alternates continuous parameter updates with discrete assignment updates in compressed models, including vector-quantized LMs. It establishes a distinct alternative to surrogate gradients through every code. Its convergence results cover restricted cases. · [Repository walkthrough](../../repository-walkthroughs/065-PV-Tuning.md)

## Methods

### How the alphabet becomes trainable

- [Binarized Neural Networks (2016)](https://arxiv.org/abs/1602.02830) — Extends binary training to activations as well as weights. Compressing both operands exposes gradient and representation errors that binary-weight training alone avoids.

- [XNOR-Net (2016)](https://arxiv.org/abs/1603.05279) — Couples signs to a fitted magnitude for filters and approximates the activation path separately. One shared magnitude still forces small and large weights to compromise.

- [Ternary Weight Networks (2016)](https://arxiv.org/abs/1605.04711) — Fits a scaled ternary approximation using a magnitude threshold. The resulting support can change during training, while local weight fidelity may poorly predict task loss.

- [Trained Ternary Quantization (2016)](https://arxiv.org/abs/1612.01064) — Learns distinct positive and negative magnitudes with ternary assignments. This relaxes sign symmetry but leaves the zero region and transition dynamics coupled to training.

### Binary and ternary transformer encoders

- [TernaryBERT (2020)](https://arxiv.org/abs/2009.12812) — Ternarizes a fine-tuned encoder with distillation, comparing approximation-based and loss-aware assignments at different granularities. This leaves a pretrained teacher and task-specific supervision in the training budget.

- [BinaryBERT (2020)](https://arxiv.org/abs/2012.15701) — Splits a smaller ternary network into an equivalent binary initialization before fine-tuning. It sidesteps a difficult binary start, but forces a choice between capacity in the precursor and width after splitting.

- [BiBERT (2022)](https://arxiv.org/abs/2203.06390) — Redesigns binary attention to retain information and matches optimization directions through distillation. These changes address distinct sources of error, so their combined gain cannot identify which is decisive.

- [BiT (2022)](https://arxiv.org/abs/2205.13016) — Combines two binary alphabets and learnable activation functions with staged distillation through progressively lower precisions. Each intermediate teacher adds training and another opportunity for the student to inherit mistakes.

### Native language-model training

- [Spectra (2024)](https://arxiv.org/abs/2407.12327) — Trains related floating-point and ternary models at several sizes and compares with post-training conversion. This makes the role of additional parameters visible, within a particular training-token regime.

- [BitNet a4.8 (2024)](https://arxiv.org/abs/2411.04965) — Combines activation quantization and sparsification to push selected activation paths toward four bits. Different paths receive different treatment, so weight precision alone cannot explain the result.

- [BitNet b1.58 2B4T Technical Report (2025)](https://arxiv.org/abs/2504.12285) — Documents a native ternary language model trained on four trillion tokens. It supplies a long-training reference while leaving architecture and corpus differences in cross-model comparisons.

- [Spectra 1.1 (2025)](https://arxiv.org/abs/2506.23025) — Extends the ternary scaling study to longer training runs. The resulting curves motivate separate analysis of parameter count, tokens and the gap to a matched floating model.

- [QuEST (2025)](https://arxiv.org/abs/2502.05003) — Combines transformed quantization and a trust-based gradient estimator to study simultaneous low-bit weights and activations. Its results entangle the representation with the optimization rule.

- [TernaryLM (2026)](https://arxiv.org/abs/2602.07374) — Studies adaptive layer scaling in native ternary training at a smaller model size. It provides a way to test departures from a single magnitude rule, with transfer to larger scales unresolved.

### Converting an existing checkpoint

- [PB-LLM (2023)](https://arxiv.org/abs/2310.00034v2) — Preserves a salient subset while binarizing the rest and explores recovery with quantization-aware training. Retained values can carry substantial information, so compare with fully binary training at a matched representation budget.

- [OneBit (2024)](https://arxiv.org/abs/2402.11295) — Uses a structured one-bit parameterization with matrix-decomposition initialization to convert pretrained models. Better starting fidelity can mask differences in later learning dynamics.

- [BitDistiller (2024)](https://arxiv.org/abs/2402.10631) — Combines asymmetric quantization and clipping with confidence-aware self-distillation below four bits. The teacher objective and the feasible alphabet both change.

- [BiLLM (2024)](https://arxiv.org/abs/2402.04291v2) — Fits a second sign approximation to selected residuals and separates central and tail populations elsewhere. It supplies a post-training control for the gain from extra magnitudes before any gradient updates.

- [ParetoQ (2025)](https://arxiv.org/abs/2502.02631) — Compares fine-tuning across binary through four-bit settings and examines how far parameters move from their starting point. The reported transition between regimes invites comparisons with native training.

- [BitNet Distillation (2025)](https://arxiv.org/abs/2510.13998) — Converts existing floating LMs into task-specific ternary students. Strong recovery on a target task leaves open how much unrelated pretrained capability survives.

### Training shared vector representations

- [AQLM (2024)](https://arxiv.org/abs/2401.06118v4) — Represents weight groups by sums of selected vectors and tunes shared continuous parameters at block and model scope. Updating a shared vector can help one occurrence and damage many others.

- [QuIP# (2024)](https://arxiv.org/abs/2402.04396v2) — Adds fine-tuning to transformed vector quantization. It provides a comparison where recovery can adjust surrounding parameters even when discrete assignments are constrained.

- [LC-QAT (2026)](https://arxiv.org/abs/2606.10531) — Learns an affine map over discrete vectors to connect a two-bit post-training initialization to end-to-end QAT. The linear structure limits what the learned table can represent.

- [SQuAT (2026)](https://arxiv.org/abs/2610.31412) — Studies vector QAT with separate direction and gain handling in language models. This makes the learning dynamics of vector shape and magnitude separately observable, with dependence on how the two gradients are coupled.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t4)

[Mixture of Scales](../../../output/main-conference.html#paper-Q395) · [OneBit](../../../output/main-conference.html#paper-Q373) · [QuEST](../../../output/main-conference.html#paper-Q130) · [1-Bit Wonder](../../../output/main-conference.html#paper-Q206) · [LC-PTQ and LC-QAT](../../../output/main-conference.html#paper-Q232) · [LittleBit-2](../../../output/main-conference.html#paper-Q190)

### Manuscript studies

#### II.4.1 · Mixture of Scales: Memory-Efficient Token-Adaptive Binarization for Large Language Models

**NeurIPS 2024 · #395** · Dongwon Jo, Taesu Kim, Yulhwa Kim, Jae-Joon Kim

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f89221edad5a6a4a54fcf247cb37cd62-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=1) · [pp. 3–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=3) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=7)

BinaryMoS uses the same matrix of binary signs for all tokens but stores several sets of scales for that matrix. A gating function computes a mixture of the scale vectors separately for each token. Each expert in the comparison supplies a set of scales while sharing the underlying signs.

The router multiplies a token’s incoming feature vector by a small learned matrix and normalizes the resulting scores with a softmax. The same scores weight two tables. One supplies a scale for each input coordinate and the other a scale for each output coordinate. The layer scales the incoming token, applies the shared sign matrix and rescales the result. Increasing the number of experts adds rows to the two tables and outputs to the router.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=7)

The authors hold the language model at 7B parameters and vary the number of experts from two to eight. This sweep uses one third of the data from the main training setup. It reports perplexity on WikiText-2 and mean accuracy on six tasks.

The authors test one, two, four and eight experts. They measure perplexity on WikiText-2 and C4. The task mean combines BoolQ, PIQA, HellaSwag, WinoGrande and the easy and challenge versions of ARC. The one-expert configuration gives a reference in which the router has only one set of scales to return.

##### Reported results  ·  [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=7)

For two, four and eight experts, WikiText-2 perplexities are 9.19, 8.92 and 9.17. The six-task mean accuracies are 50.64%, 50.61% and 49.38% respectively.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f89221edad5a6a4a54fcf247cb37cd62-Paper-Conference.pdf#page=1)

> “dynamically merging these experts for each token to adaptively generate scaling factors”

##### Our interpretation of the idea

Choosing four experts makes sense if the objective is WikiText perplexity. It looks less compelling if we care about the six downstream tasks, where two and four have almost the same average. Eight experts may be harder to fit with the reduced data. We would rerun that comparison with the complete training budget before treating four as an optimum.

#### II.4.2 · OneBit: Towards Extremely Low-bit Large Language Models

**NeurIPS 2024 · #373** · Yuzhuang Xu, Xu Han, Zonghan Yang, Shuo Wang, Qingfu Zhu, Zhiyuan Liu, Weidong Liu, Wanxiang Che

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a7a3f53faafc0161be0fcb57e5fa078-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=1) · [pp. 4–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=4) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=9)

OneBit replaces each dense weight matrix with a matrix of signs and two FP16 vectors that scale the inputs and outputs. The authors initialize this representation by decomposing the original weights. They then train it by distillation, using text generated by a teacher language model from randomly selected starting tokens.

The authors extract the signs of the original weight matrix and approximate its magnitudes with the outer product of two vectors. During a forward pass the model scales the input coordinates, multiplies by the sign matrix and scales the output coordinates. It can carry out those operations without first constructing a dense matrix of full-precision weights. Distillation then adjusts the initialized representation using the original model as a teacher.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=4) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=9)

The OPT-1.3B comparison evaluates the resulting checkpoint, the original model and an OmniQuant version on the same six downstream tasks.

The synthetic corpus is generated with Llama 7B. After the random starting token the authors take the highest-probability continuation for three to five tokens, then sample subsequent tokens until the end marker or length limit. The corpus has 132,000 entries of at most 2,048 tokens. The task comparison below uses an OPT student.

##### Reported results  ·  [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=9)

On OPT-1.3B, the reported six-task scores are 45.46 for OneBit, 44.13 for OmniQuant and 54.00 for the FP16 checkpoint.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/7a7a3f53faafc0161be0fcb57e5fa078-Paper-Conference.pdf#page=1)

> “an effective parameter initialization method based on matrix decomposition to improve the convergence speed”

##### Our interpretation of the idea

We would look first at the distance to the uncompressed checkpoint. A comparison with a particular low-bit competitor combines changes in training data, optimization and representation. A win there is compatible with a large loss for someone replacing the floating-point system. It leaves open what a matched distillation budget could recover for the other quantizer.

#### II.4.3 · QuEST: Stable Training of LLMs with 1-Bit Weights and Activations

**ICML 2025 · #130** · Andrei Panferov, Jiale Chen, Soroush Tabesh, Mahdi Nikdan, Dan Alistarh

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/panferov25a.html) · [OpenReview](https://openreview.net/forum?id=I0Ux2nAN6u)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=4)

QuEST quantizes the matrices used during training. A Hadamard transform mixes coordinates so that unusually large entries are spread across several values before rounding. Because a small change in a weight often leaves its rounded value unchanged, training uses an approximate gradient. QuEST restricts that gradient where the original and rounded values differ too much.

For each transformed coordinate, the backward pass compares the distance to the rounded value with a threshold determined by the chosen range and bit width. It passes the incoming gradient through coordinates inside the threshold and sets the others to zero. The gradient then returns through the inverse transform. Figure 2 compares the direction of the resulting gradient with that obtained using an ordinary straight-through estimator.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=5)

The authors train models on C4, fit validation loss against stored model bits, and repeat the precision sweep with activations kept at 16 bits. They also compare integer, floating-point and structured sparse formats at four bits.

All C4 runs use the Llama 2 tokenizer and AdamW with a cosine learning-rate schedule, 10% warmup and gradient clipping at 1.0. The authors tune the reference learning rate on a 50M FP16 model, scale it with non-embedding parameter count and reuse those rates for the QuEST runs.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=5) · [p. 16](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=16)

QuEST converged with one-bit weights and activations. Figures 3 and 4 put INT4 highest in fitted parameter efficiency for joint quantization, slightly ahead of FP4. Two-bit weights gave the best fitted tradeoff when activations stayed at 16 bits.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/panferov25a/panferov25a.pdf#page=7)

> “We observe that FP4 performs slightly worse than INT4.”

##### Our interpretation of the idea

A fixed storage budget buys roughly twice as many parameters each time weight precision halves. That trade can work when intermediate values remain accurate. If every layer also rounds its inputs to a tiny grid, the larger model may repeatedly discard information it needs to use those extra parameters. The estimated storage optimum leaves the separate question of kernel throughput open.

#### II.4.4 · 1-Bit Wonder: Improving QAT Performance in the Low-Bit Regime through K-Means Quantization

**ICML 2026 · #206** · Sohir Maskey, Constantin Eichenberg, Johannes Messner, Douglas Orr

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/maskey26a.html) · [OpenReview](https://openreview.net/forum?id=6EGpWhH2yx)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=6)

The paper studies how to use a fixed amount of weight memory during inference. At low precision an integer format restricts each group to evenly spaced values. A clustering procedure can instead learn representative values from the weights in that group. The authors incorporate this choice into training and trade the number of available values against the number of parameters.

The training schedule begins with 1,000 steps of BF16 mixed precision before the forward pass uses quantized weights. Both large models then use the nonlinear k-means format. At a given width the stored integer selects a cluster representative, so even a one-bit assignment can use two representative values determined by the group’s weight distribution.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=6)

The memory comparison pairs a 4B model with 16-bit weights against larger models trained with four-bit and one-bit cluster assignments. The evaluation includes code generation, instruction following and arithmetic. A separate format experiment examines stability with a uniform one-bit integer representation.

The 4B reference trains on 150B tokens and occupies about 7.8 GB in inference weights. The authors keep the training recipe and data mixture equivalent across sizes. The curriculum combines filtered web and code data with FineMath examples, followed by a short instruction-tuning stage on the Tulu 3 mixture.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=8)

Table 1 compares memory-matched models. The 31B one-bit model beat 12B four-bit on HumanEval Instruct (42.68 vs 35.98) yet lost on five-shot GSM8K (45.26 vs 48.52) and IFEval (62.70 vs 63.45). Separately, the authors observed frequent early NaNs in one-bit integer training before adding mean subtraction.

##### From the paper  ·  [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/maskey26a/maskey26a.pdf#page=3)

> “For the 1-bit format, we observe severe optimization instabilities that frequently lead to NaNs early in training.”

##### Our interpretation of the idea

A storage budget can be spent on more parameters or on more distinctions per parameter. The preferred exchange depends on which behavior matters and leaves the larger model’s computational cost open. The early instability of integer training also needs to be kept separate from the downstream results, since the large one-bit model uses learned levels.

#### II.4.5 · LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization

**ICML 2026 · #232** · Haoyu Wang, Xingyu Yu, Haiyan Zhao, Fengxiang Wang, Xu Han

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf) · [Proceedings](https://proceedings.mlr.press/v306/wang26kc.html) · [OpenReview](https://openreview.net/forum?id=CYNip2SNsg)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=7) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=9)

Vector quantization represents a group of weights with one of several possible vectors. Selecting a codebook entry is a discrete operation that complicates gradient updates. LC-QAT constructs its vectors through a learned affine transformation of discrete coordinates. This lets the authors initialize the two-bit representation after pretraining and adjust its parameters during end-to-end training without an explicit lookup in the forward pass.

The forward pass rounds a matrix of continuous proxy weights and clips its entries to the representable integers, zero through three for two bits. Adjacent columns supply a group of integer coordinates. The learned map converts the group to the weights used in the matrix multiplication. Backpropagation uses an approximate derivative through the rounding operation to update the continuous proxies.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=9)

The Qwen3 8B experiment measures immediate accuracy from three starting points, LC-PTQ, GPTQ and random initialization. On a separate 1.7B model the authors start from LC-PTQ and compare PV-Tuning with end-to-end training, reporting individual task scores and a six-task mean.

The authors use 1,024 RedPajama examples to estimate the curvature statistics for the LDLQ initialization. Both ablation tables report ARC-Challenge, ARC-Easy, BoolQ, HellaSwag, PIQA and WinoGrande. Table 4 compares the initial representations directly. Table 5 includes the unchanged LC-PTQ checkpoint alongside the two methods of further optimization.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=7) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=9)

For Qwen3 8B the six-task mean was 37.53 with GPTQ initialization, below random initialization at 39.51 and below LC-PTQ at 67.95 (Table 4). These are starting points. In the separate 1.7B training comparison, PV-Tuning improved mean accuracy from 52.40 to 55.35 but lowered BoolQ from 67.46 to 57.43. End-to-end LC-QAT reached 59.75 and 70.43 (Table 5).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=7)

> “Table 4 confirms that a high-quality PTQ initialization is essential for data-efficient 2-bit QAT.”

##### Our interpretation of the idea

A poor starting representation can consume much of a short tuning run simply recovering basic predictions. The initialization scores show how much recovery might be needed, but establishing that cost requires following each starting point through training at the same model size. The smaller model’s BoolQ result also shows that a higher task average can hide a large local regression.

#### II.4.6 · LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment

**ICML 2026 · #190** · Banseok Lee, Youngmin Kim

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf) · [Proceedings](https://proceedings.mlr.press/v306/lee26y.html) · [OpenReview](https://openreview.net/forum?id=9TMdlXCn79)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=5) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=7)

A matrix written as a product of two thin factors can be rotated in its internal coordinates without changing the product, provided the second factor compensates for the first. LittleBit-2 uses this freedom to redistribute unusually large entries before reducing the factors to binary values. It fits the factors together through repeated updates.

After an initial random rotation, the authors stack the two latent factors vertically so a single orthogonal matrix acts on both. They choose this matrix to bring rows of the stack close to binary vectors. Applying the same orthogonal map to both factors cancels in the unrounded product because the second factor is transposed during reconstruction.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=6)

The authors compare this method with the original LittleBit across Llama sizes. They report WikiText-2 perplexity and five-task zero-shot accuracy alongside memory for transformer blocks alone and for the entire model including embeddings and the output head.

Perplexity is evaluated in sequences of 2,048 tokens. The five-task average combines HellaSwag, ARC-Easy, ARC-Challenge, PIQA and WinoGrande. The memory columns count the fixed embedding and output matrices only in the total, so the same table also shows how much remains outside the compressed blocks at 0.1 bit per parameter.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=7)

At one bit, LittleBit improved Llama 2 WikiText-2 perplexity from 9.08 at 7B to 8.18 at 13B while five-task accuracy fell from 52.81 to 51.49. LittleBit-2 rose from 55.79 to 60.53 at matching nominal widths (Table 1).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26y/lee26y.pdf#page=7)

> “We observe a scaling anomaly in the baseline LittleBit, where Llama-2 13B underperforms Llama-2 7B on zeroshot tasks”

##### Our interpretation of the idea

The same underlying matrix can have factors with very different concentrations of large entries. A larger checkpoint might therefore be easier to compress for next-token prediction yet lose directions useful for answering questions. Comparing the two methods within each size helps gauge what the compression recipe can change. The size comparison alone cannot identify a cause.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A head start almost disappeared after training

[RoleQ: Role-Aligned Scales for Converting Language Models to Ternary](https://openreview.net/pdf?id=QsD8PLNCMA)

A better way to group ternary weights could buy accuracy without spending another bit on each weight. That promise looks especially attractive if the grouping rule works just by inspecting the architecture. RoleQ offers such a rule. The question is how much of its advantage survives once both models get a chance to learn from their mistakes.

Each ternary code says whether a weight is positive, negative or zero. A shared number called a scale supplies the size of every nonzero weight in its group. The choice of who shares that number can decide whether a small but useful signal survives.

Imagine two neurons writing into the same two coordinates of a transformer’s running representation. The first adds 0.1 to one coordinate and subtracts 0.1 from the other. The second adds 2 to both. Give each output coordinate one scale and it has to serve both 0.1 and 2. A scale near 2 rounds the first neuron’s contribution away. Give each neuron its own scale and this particular pair of signals can be represented exactly, with the same two scales.

RoleQ applies that reasoning to the two jobs a neuron does. When the neuron reads from the running representation, its incoming weights occupy a row of the matrix. When it writes back, its outgoing weights occupy a column. The usual per-output-channel rule (per-OC) already keeps the incoming weights together. The interesting change is to group the outgoing weights by column too. The example shows why this can help. Whether actual trained weights have the right pattern is an empirical question.

**Primary benchmark** · Perplexity · Reduce WikiText-2 perplexity at the same stored weight budget. Compare the placements both before and after scale distillation.

**Secondary checks** · Check knowledge on five-shot MMLU and average zero-shot accuracy on PIQA, ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, BoolQ and OpenBookQA.

**Model and memory** · Qwen3-8B-Base with one ternary plane. Both methods use about 1.59 bits per weight, roughly 1.59 GB at 8B before other storage costs. Both get the same rotation recipe and training budget.

**What can still change after the zeros are fixed?**

The reviewer asked for both placements to go through the full conversion procedure. That matters because the authors also rotate the coordinates before rounding and then train the compressed model to imitate the original. To isolate the value of placement, the ordinary grouping needs both opportunities.

The training step, called scale distillation or SD, leaves every ternary code fixed. Only the scales and the gains in the normalization layers can move. Together these amount to about 0.024% of the parameters in the 8B model’s transformer body. The authors ran 400 updates on 3,200 passages of 512 tokens each, using the original model’s next-token probabilities as targets. This stage took about two hours on one A100.

| Scale placement | Perplexity before ↓ | After SD ↓ | MMLU after SD ↑ |
| --- | ---: | ---: | ---: |
| Per output channel | 28.53 | 11.48 | 48.91% |
| RoleQ | 22.42 | 11.33 | 47.59% |

The initial 6.11-point perplexity advantage shrank to **0.15 points**. A scale fitted to one weight vector has a narrow job. During distillation the scale can change in response to the mistakes of the complete model, including errors made by other layers. A group can therefore become more useful even though none of its zeros can turn back into nonzero weights.

> “Under the full pipeline at 8B, **RoleQ and per-OC tie after SD** (per-OC is even ahead on MMLU)”
>
> [Reviewer B8BY · Follow-up](https://openreview.net/forum?id=QsD8PLNCMA&noteId=W8gfRzEdLM) · On the comparison after distillation

The reviewer’s tie is a judgment about the size of the remaining differences. After training, the seven-task average slightly favored RoleQ, 60.33% to 59.94%. MMLU went the other way. Across just two RoleQ seeds, MMLU ranged from 44.9% to 50.3%, enough to put the 48.91% from the ordinary grouping comfortably inside that range.

The distinction is easiest to see alongside QUASAR. In that experiment the training code can change which weights share a code at every step. Here a weight that started at zero stays at zero. A great deal of the damage from an awkward grouping can nevertheless be repaired by adjusting the sizes of the surviving weights. We would miss that if we stopped the comparison as soon as the weights were first rounded.

There are still two reasons to care about placement. The authors report that at 14B the advantage survived distillation on all three measures. And at 8B the results leave a practical question unanswered. If the goal is to reach a specified quality quickly, how many updates does each grouping need? Saving intermediate checkpoints would tell us whether that large initial lead buys any time on the GPU.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=QsD8PLNCMA) · [Matched comparisons](https://openreview.net/forum?id=QsD8PLNCMA&noteId=rRZfWKdecV) · [Scale and seed comparisons](https://openreview.net/forum?id=QsD8PLNCMA&noteId=qwknxCD5X1)

## Future work

### When should a floating model commit to a ternary alphabet?

Spectra compares native training with conversion, and ParetoQ studies recovery from pretrained weights. Start several branches of a common training run at logarithmically spaced token counts and switch each branch permanently to ternary weights. Keep total tokens, initialization and data order paired. Measure both the immediate loss jump and the time to regain the floating trajectory. A persistent gap after matching recovery length would support path dependence beyond a shortage of adaptation tokens.

### Are learned zeros valuable because of their locations?

BitNet b1.58 permits exact zeros. Preserve each row’s zero count and sign counts while exchanging near-threshold zeros and nonzeros. Match changes in decoded weight norm and local output error before comparing downstream losses. Then allow equal recovery runs with either the old or exchanged support frozen. If the exchanged support recovers just as well, apparent sensitivity to the original pattern may reflect transient co-adaptation rather than an indispensable connectivity structure.

### How much learning takes place beneath an unchanged sign?

BinaryConnect stores information in continuous magnitudes even when the forward weights appear stationary. At a checkpoint, randomize within-cell distances while preserving every deployed value. Cross that intervention with keeping or resetting optimizer moments. Measure the timing and usefulness of subsequent sign flips on identical batches. If preserving distance ranks suffices, test a learner with only a few states of latent magnitude per sign against the full continuous reference.

### Can a model choose where a third level belongs?

Trained Ternary Quantization gives the positive and negative levels separate magnitudes. Compare a movable zero region with an asymmetric pair of nonzero levels under the same number of learned scale parameters. Derive the local condition under which increasing sparsity improves a downstream loss after scale refitting. Include a model with fixed support but learned magnitudes. An advantage conditional on support movement would distinguish connectivity learning from better amplitude resolution.

### Does native ternary training need more dimensions or more examples?

Spectra 1.1 expands the token range over which scaling can be measured. Cross width, depth and token count while holding the vocabulary, embedding policy and data mixture fixed. Fit separate predictive curves at equal parameter count and equal total encoded information, then reserve an entire size for extrapolation. If widening helps only when the embedding table grows too, the gain may belong to a dense component outside the proposed ternary scaling law.

### Can a binary student inherit general knowledge without inheriting teacher margins?

BitDistiller uses confidence-aware distributions, and BitNet Distillation targets downstream tasks. Decompose a teacher target into the winning class, its margin and the remaining conditional distribution. Transfer each component independently under identical token and update budgets. Compare unseen-task calibration and rare continuations alongside in-domain accuracy. A student that preserves the winning choice while collapsing alternative probabilities would expose information lost by a purely top-choice teaching policy.

### Which shared codewords receive conflicting gradients?

In AQLM, changing one vector affects every group using it. Measure the alignment of per-occurrence gradients before summing them, then split codewords with persistent disagreement and merge redundant ones to keep the table size fixed. Compare with frequency-based splits and random reassignment at the same number of changed indices. A conflict measure that predicts training progress but fails on fresh documents may be modeling a temporary minibatch imbalance.

### Can discrete index changes be made without disrupting the continuous optimizer?

PV-Tuning changes assignments while also fitting continuous parameters. A code swap alters which occurrences contribute to each codeword’s momentum. Derive a transport rule that moves the corresponding share of the optimizer state with the reassigned occurrences. Compare with untouched and reset states under identical forced swaps, then allow the learners to choose swaps. A benefit only in forced experiments would suggest that assignment selection already avoids damaging state transitions.

### Does vector structure help before or after the first gradient step?

LC-QAT restricts the vector table through an affine map, while QuIP# and AQLM provide different forms of sharing. Initialize flexible and constrained tables to exactly the same decoded weights. Match trainable degrees of freedom by freezing an equal-dimensional random subspace in the flexible table. Compare the span of achievable output corrections and held-out progress. If the constrained map wins only from its own initialization, the primary gain lies in construction.

### Should assignments and gains change on different time scales?

SQuAT separates vector direction from gain. Compare frequent gain updates with infrequent reassignment against the reverse schedule, keeping the total number of each operation fixed by redistributing them across training phases. Track whether gain drift makes old assignments stale or stabilizes them. Freeze gains temporarily near an assignment change as a causal test. The important outcome is lower loss after hard projection, since softer intermediate assignments can hide an unstable codebook.

### Can several sign planes learn complementary features?

BiLLM uses a second residual sign plane for selected weights. Train two planes jointly from the same post-training start and constrain either their decoded correlation or their output-gradient correlation. Compare against sequential residual fitting and a ternary student matched on total representational bits. Remove each plane in turn and measure whether the damaged tasks differ. If decorrelation improves the local approximation but both planes still serve identical outputs, the constraint has failed to induce functional specialization.
