# Fine-tuning a frozen quantized model

## Core

- [LoRA (2021)](https://arxiv.org/abs/2106.09685) — A frozen pretrained matrix and a trainable low-rank update can represent task adaptation together. The unquantized experiment supplies the reference needed to separate loss from freezing weights and loss from quantizing them. · [Repository walkthrough](../../repository-walkthroughs/core/2106.09685.md)

- [AlphaTuning (2022)](https://arxiv.org/abs/2210.03858) — A binary decomposition gives another way to freeze most of a compressed model. Change the coefficients of fixed sign matrices to learn a downstream task. The representation itself determines which updates are possible. · [Related code comparison](../../repository-walkthroughs/core/2210.03858.md)

- [QLoRA (2023)](https://arxiv.org/abs/2305.14314) — Backpropagates through a frozen four-bit model to train adapters. NF4, quantized scale metadata and the placement of adapters enter the comparison with ordinary low-rank fine-tuning. · [Repository walkthrough](../../repository-walkthroughs/211-QLoRA.md)

## Methods

### Decide which part of a compressed model to train

- [PEQA (2023)](https://arxiv.org/abs/2305.14152) — Adapts scaling factors while retaining quantized weights. This is a useful comparison when the desired change mostly alters the strength of features already present.

- [OWQ (2023)](https://arxiv.org/abs/2306.02272) — Weak column tuning updates the columns retained at higher precision during quantization. It links selection for avoiding initial damage with selection for later adaptation. The two rankings need not coincide.

- [Quantized Side Tuning (2024)](https://arxiv.org/abs/2401.07159) — Trains an auxiliary network from the frozen model’s hidden states. This separates the value of modifying intermediate computations from the value of reading them out differently.

- [DoRA (2024)](https://arxiv.org/abs/2402.09353) — Separates changes in magnitude from changes in direction. With a quantized base, the magnitude term offers a control for errors that can already be corrected by rescaling.

- [SALTQ (2026)](https://arxiv.org/abs/2612.24385) — Motivates choosing trainable columns by activation energy and giving other groups only a shared offset. Its argument for overlap between repair and task adaptation makes a testable prediction about which columns to keep trainable.

### Adapt in the presence of base-model error

- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Freezes the quantized component of a joint decomposition and trains its low-rank component. Its initial function differs from a zero-update adapter on an independently rounded base.

- [IR-QLoRA (2024)](https://arxiv.org/abs/2402.05445) — Changes the quantization calibration and the connection used by the low-rank path. Compare each change separately before attributing a gain to the capacity of the adapter.

- [QuAILoRA (2024)](https://arxiv.org/abs/2410.14713) — Reduces initial quantization error before downstream updates. The relevant comparison is how much of that initial advantage survives data-rich fine-tuning.

- [LowRA (2025)](https://arxiv.org/abs/2502.08141) — Revisits quantization mappings, thresholds and precision assignment at very low rates. It tests how much original information an adapter needs in the frozen component.

### Spend the capacity unevenly

- [QR-Adaptor (2025)](https://arxiv.org/abs/2505.03802) — Searches layer-specific bit width and rank together. A wider base can preserve a feature that a narrow adapter would otherwise spend its capacity rebuilding.

- [AutoQRA (2026)](https://arxiv.org/abs/2602.22268) — Treats post-adaptation performance as a distinct criterion from the initial quantization error. Test whether inexpensive allocation scores predict the ranking after a common training budget.

- [Scale-QLoRA (2026)](https://arxiv.org/abs/2609.04526) — Adapts the block-scale plane of an already quantized release while keeping its element codes. It addresses a different information setting from methods that require the original unquantized weights.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t6)

[PEQA](../../../output/main-conference.html#paper-Q338) · [QLoRA](../../../output/main-conference.html#paper-Q330) · [IR-QLoRA](../../../output/main-conference.html#paper-Q080) · [FALQON](../../../output/main-conference.html#paper-Q445) · [Safety after adapter tuning](../../../output/main-conference.html#paper-Q245)

### Manuscript studies

#### II.6.1 · Memory-Efficient Fine-Tuning of Compressed Large Language Models via sub-4-bit Integer Quantization

**NeurIPS 2023 · #338** · Jeonghoon Kim, Jung Hyun Lee, Sungdong Kim, Joonsuk Park, Kang Min Yoo, Se Jung Kwon, Dongsoo Lee

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7183f4fc87598f6c6e947b96714acbd6-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=4) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=7) · [pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=9)

PEQA adapts an already compressed language model by training the scale factors that convert its integer codes into weights. Each scale multiplies the codes in its group. Updating that scale changes all the group’s nonzero weights together while leaving their integer assignments fixed. The task-specific parameters are the learned scales.

The initial conversion divides each weight by its scale, rounds it, adds a zero point and clips to the available integer range. After subtracting that zero point, the resulting array supplies fixed coefficients for adaptation. A gradient update changes the multiplier on those coefficients. The method can consequently store a separate vector of scales for each downstream task and share the integer array between them.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=7) · [pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=9)

The authors quantize LLaMA and Llama 2 by rounding to the nearest level, then tune the scales on Alpaca. Table 7 compares five-shot MMLU scores with the original and untuned compressed models and breaks down results into four subject groups.

The instruction-tuning run follows the Alpaca training recipe. The original LLaMA series uses ungrouped rounding, while the Llama 2 series uses groups of 256 at all three sizes. Within the 70B comparison, Table 7 lists 35.3 GB for both rounded and adapted models and 138.0 GB for the original checkpoint.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=7) · [pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=9)

At four bits with groups of 256, Llama 2 70B scores 67.0 before PEQA and 67.5 afterward versus 69.1 in full precision. Humanities moves from 63.7 to 73.9, STEM from 55.9 to 55.3, social sciences from 78.4 to 77.8 and other from 71.6 to 68.2. The 7B mean moves from 43.2 to 48.1 (Table 7).

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/7183f4fc87598f6c6e947b96714acbd6-Paper-Conference.pdf#page=1)

> “By updating solely the quantization scales, PEQA can be directly applied to quantized LLMs, ensuring seamless task transitions.”

##### Our interpretation of the idea

Changing a scale moves many weights together, so this inexpensive adaptation can favor some tasks at the expense of others. The shift toward humanities at 70B deserves a separate check against ordinary Alpaca tuning. If a model with freely adjustable weights showed the same pattern, the mixture of instruction examples could explain more of it than the shared scales.

#### II.6.2 · QLoRA: Efficient Finetuning of Quantized LLMs

**NeurIPS 2023 · #330** · Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=4) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=8) · [pp. 17–19](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=17)

QLoRA stores the pretrained model in four bits and keeps its weights fixed during adaptation. For selected matrices, the method trains a pair of smaller matrices whose product supplies a low-rank update. The paper also introduces NormalFloat levels designed for approximately normal weights and double quantization, which compresses the scales used to decode the weights.

The first pass encodes blocks of 64 weights with a shared scale. The second pass stores those scales as eight-bit floating-point values in groups of 256 with a further scale per group. At computation time, the layer decodes the scales and then the weights into BF16. Its output adds the product through the two BF16 adapter matrices. Backpropagation carries gradients through the frozen base to earlier adapters.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=1) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=6) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=8) · [pp. 17–19](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=17)

On Alpaca the authors vary where they place those additions in LLaMA-7B and tune a reference model with full 16-bit updates. A separate experiment compares number formats, including four-bit NormalFloat with quantized scales, across tuning datasets and model sizes using MMLU.

Figure 5 scores the generated Alpaca responses with RougeL and plots separate seeds as individual points. It includes both the Stanford settings and the authors’ revised full-tuning settings. Table 3 uses adapters throughout and reports five-shot MMLU accuracy for each combination of four model sizes, two instruction datasets and three numerical formats.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=1) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=6) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=8) · [pp. 17–19](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=17)

The LLaMA-7B Alpaca experiment in Figure 5 reports that restricting adapters to attention or feed-forward layers misses the improved 16-bit reference. In the separate MMLU comparison, NF4 with double quantization averages 53.1 versus BF16’s 53.0, but trails 59.2 to 60.5 on 33B FLAN v2 and leads 63.9 to 62.5 on 65B FLAN v2 (Table 3).

##### From the paper  ·  [p. 19](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=19)

> “Using LoRA on all transformer layers is critical to match 16-bit performance.”

##### Our interpretation of the idea

Adapters confined to attention might be enough if the main change needed is which tokens influence one another. Wider placement also lets the model change how each token is transformed. I would hold the total trainable parameter count fixed by raising the rank in the restricted placements. That would test whether the location of the updates explains the gap beyond added capacity.

#### II.6.3 · Accurate LoRA-Finetuning Quantization of LLMs via Information Retention

**ICML 2024 · #080** · Haotong Qin, Xudong Ma, Xingyu Zheng, Xiaoyang Li, Yang Zhang, Shouda Liu, Jie Luo, Xianglong Liu, Michele Magno

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf) · [Proceedings](https://proceedings.mlr.press/v235/qin24b.html) · [OpenReview](https://openreview.net/forum?id=jQ92egz5Ym)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=4)

IR-QLoRA changes both the compressed base model and the trainable low-rank adapter. It calibrates blocks of weights by searching for an offset that increases the entropy of their quantized values. The adapter uses fixed grouping and repetition operations to carry input features through the low-rank transformation.

Calibration starts the offset search at the median weight in each block. Inside the adapter the authors group the incoming features using the greatest common divisor of the input width and the adapter rank. They average groups and repeat the resulting values to match the width of the first projection. The second projection uses a corresponding expansion. Learned scalar coefficients control the contribution of these fixed transformations.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=1) · [pp. 4–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=4)

The authors evaluate several LLaMA sizes on MMLU. Tables 1 and 2 place the original 16-bit checkpoint and a four-bit model without adaptation beside several adapter methods trained on Alpaca and Flan v2.

The MMLU evaluation supplies five demonstrations per question. The tables give accuracy in humanities, science and engineering, social science and other subjects beside the overall score. The Alpaca and Flan v2 comparisons include QLoRA, QA-LoRA and PEQA. The separate four-bit and full-precision references are evaluated without the corresponding instruction tuning.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=6)

On LLaMA-30B the four-bit NormalFloat model scored 57.3% on MMLU versus 58.2% for the original model. QLoRA scored 57.7% after Alpaca and 60.0% after Flan v2. IR-QLoRA scored 58.2% and 60.8% respectively.

##### From the paper  ·  [p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=2)

> “4-bit LLaMA-30B with finetuned LoRA even fails to achieve the accuracy of the original counterpart without finetuning”

##### Our interpretation of the idea

The adapter has to learn useful instruction behavior while compensating for changes caused by rounding. Its gain over the compressed checkpoint measures the combined effect. Comparing with the original model asks whether the gain is large enough to recover the initial loss. Changing the training collection shows how contingent that answer is on the examples available.

#### II.6.4 · FALQON: Accelerating LoRA Fine-tuning with Low-Bit Floating-Point Arithmetic

**NeurIPS 2025 · #445** · Kanghyun Choi, Hyeyoon Lee, Sunjong Park, Dain Kwon, Jinho Lee

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b295b3a940706f431076c86b78907757-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=1) · [pp. 5–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=5)

In low-rank adaptation a small trainable update changes the output of a much larger weight matrix. FALQON merges the update into an FP8 backbone during fine-tuning. The authors reorganize the forward and backward calculations and use a row-wise proxy for updating the quantized matrix.

The merged weight contains the product of the two adapter factors. If the optimizer changes one factor, the change to the merged weight is the product of that increment with the other factor. The authors maintain a buffer of optimizer increments for the factor they call B. They use these accumulated changes to update rows of the stored backbone, while the forward calculation reads the merged weight directly.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=7)

The authors train on Alpaca with a common Llama 7B backbone. For each adapter method they report how many parameters are trainable, the duration of a training step and the resulting MMLU score. The trainable parameter count varies across the methods.

The experiments cover 7B and 13B models and instruction data from Alpaca and OASST1. The results below keep the 7B checkpoint and Alpaca dataset fixed. The authors list time per optimization step and the number of parameters updated for each run. They evaluate the resulting checkpoints on MMLU after fine-tuning.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=8)

On Llama 7B with Alpaca, FALQON trains 80M parameters at 1.80 seconds per step and scores 0.3491 on MMLU. QLoRA trains 160M at 5.45 seconds and scores 0.3272. QA-LoRA trains 89M at 9.44 seconds and scores 0.3548.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/b295b3a940706f431076c86b78907757-Paper-Conference.pdf#page=1)

> “directly merging LoRA adapters into an FP8-quantized backbone during finetuning”

##### Our interpretation of the idea

For a fixed training window we would first ask how many updates fit. For a target accuracy we would instead ask how long it takes to reach that target. The fastest method in this table does not give the highest accuracy, and the trainable sizes differ. Without learning curves, a time-per-step advantage cannot settle the second question.

#### II.6.5 · Toward Safe Quantization-Aware Fine-tuning: Understanding and Mitigating Safety Alignment Degradation

**ICML 2026 · #245** · Yuning Yang, Guowei Peng, Xiurui Xie, Minrui Jiang, Shuang Liang, Guisong Liu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf) · [Proceedings](https://proceedings.mlr.press/v306/yang26bg.html) · [OpenReview](https://openreview.net/forum?id=vF2Xhg2s31)

##### What the paper does  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=5)

The paper studies how converting a language model and then adapting it to a task affects the model’s responses to harmful prompts. ExSQF incorporates the weight approximation error and a matrix describing safety-related changes into the initialization of a low-rank adapter. After task training, the authors use the safety information again to recalibrate the adapter.

The authors collect layer outputs from a small set of unsafe requests paired with safe responses. A singular value decomposition identifies the leading directions in these outputs. Under the assumption that these directions carry safety-related behavior, ExSQF builds a projection onto their orthogonal complement. The final refinement applies that projection selectively to the adapter associated with the output linear layer.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=5)

The authors mix sentiment classification data with varying fractions of harmful examples. They compare task accuracy and harmful-response scores for several four-bit adaptation methods and adapters trained at higher precision.

The principal experiments use Llama-3-8B-Instruct. Table 1 holds the SST5 mixture at 1,000 examples and varies the proportion across five levels (0.10, 0.15, 0.20, 0.25 and 0.30). Task performance is top-one test accuracy. A separate Beaver-Dam-7B evaluator scores the fraction of responses to unseen requests classified as unsafe.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=3) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=6)

Across the SST5 mixtures in Table 1 with 1,000 samples, 4-bit QLoRA averages 52.6 accuracy versus 53.5 for 16-bit LoRA, while harmful score rises from 44.1 to 52.3. Four-bit LoftQ scores 29.7 and safety-aware ExSQF 14.4 on the latter metric.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bg/yang26bg.pdf#page=1)

> “an initial safety shift followed by a distorted optimization path”

##### Our interpretation of the idea

Accuracy on the new task says little about behavior on requests outside it. The variation among four-bit methods makes the training path especially interesting. Measuring the same safety prompts immediately after conversion, after adapter initialization and at intervals during training would show when the different recipes begin to diverge. The deliberately contaminated mixtures limit how broadly that result could be applied.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### An adapter that restores general knowledge can fail at specialization

Restrict updates to a grid so they merge without extra rounding. In [LoTA-QAF, NeurIPS 2025, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=7), the method beats GPTQ with 16-bit LoRA on all twelve five-shot MMLU comparisons after Alpaca tuning. With separate task-specific tuning it wins just two of 36 comparisons across GSM8K, SQL and ViGGO. At two bits on Qwen2.5-14B, the MMLU advantage is 47.80 versus 42.66, while SQL falls to 62.80 versus 80.60.

**Decision.** Compare both methods against the intended deployment. A separate floating adapter affords additional capacity and costs extra bytes. Test recovery of old skills separately from acquisition of new ones.

## Future work

### Are quantization-sensitive columns also the best ones to train?

OWQ supplies candidate columns and SALTQ predicts substantial overlap. Test when that overlap breaks under a task shift. Rank the same columns independently by damage from quantization and by projected task-gradient energy. Compare the intersection, each exclusive subset and random columns under identical trainable counts. If the task ranking wins even when its initial reconstruction is worse, the best columns to preserve and the best columns to adapt should be chosen separately.

### When can a scale update replace a low-rank update?

For each weight group, project a task gradient onto the direction of its frozen codes. This estimates the fraction of the first update available to PEQA. Track that fraction across training and compare matched-parameter scale, low-rank and combined adapters. A strong initial projection followed by collapse would motivate switching parameterizations partway through adaptation. Test the switching rule on tasks excluded when fitting it.

### Can an adapter correct a feature that the base has erased?

Construct pairs of inputs that produce distinguishable hidden states in the original model and nearly identical states after quantization. Place an adapter before or after the first observed collapse. Compare with side tuning that can read both states. If only the earlier adapter succeeds, the limiting factor is where information is lost. Increasing the rank of a later correction may have no effect.

### What does the frozen model contribute to the backward pass?

A frozen matrix still transforms gradients flowing to preceding adapters. In a controlled training run keep the quantized forward path fixed but substitute the original transpose in selected backward products. Compare the update direction and final held-out loss with the actual quantized derivative. Improvement could identify layers where the distorted gradient matters independently of the forward residual. It would also require checking the bias introduced by that substitute derivative.

### Does the preferred base format depend on the task’s adaptation rank?

Train identical rank sweeps on uniform four-bit, NF4 and lower-bit mixed bases matched by actual storage where possible. Compare the rank needed to recover each base’s own quantization loss before comparing additional task gains. A format might preserve the initial output well while concentrating remaining damage in directions expensive to adapt. Test whether residual singular spectra predict reversals as rank grows.

### Can one set of frozen weights support unrelated tasks equally well?

Fix the base and vary only the trainable components for translation, code and instruction following. Fit the base precision map to one task, to a mixture and to the worst predicted loss. Evaluate a held-out task with an identical adapter budget. A mixed allocation that looks good on average could systematically burden a rare task with repairing its most important projection.

### Are many narrow adapters better than a few wide ones?

Redistribute the same number of adapter parameters over all linear layers, attention only and a small set selected by gradient disagreement between original and quantized models. Match the total update norm at initialization. Compare both accuracy and effective rank of the learned changes. If most columns collapse into a few directions, the nominal rank budget overstates what training actually used.

### Can partially labeled data reveal how much capacity goes to repair?

Run an unlabeled phase that matches the original model before introducing task labels. Track the overlap between the resulting adapter’s directions and those learned by ordinary supervised fine-tuning. Preserve, reinitialize or freeze the shared directions at the transition. This intervention distinguishes an initialization advantage from a persistent need to use the adapter for repair. Include a same-duration task-only control.

### What survives replacement of the quantized base?

Train several adapters on one compressed checkpoint. Requantize the original checkpoint with a stronger method, then keep the adapters unchanged. Measure the regression per task and fit one shared correction for the old-to-new difference. Evaluate on adapters excluded from that fit. Improvement on held-out adapters would indicate a reusable repair. Failure confined to deeper layers would point to task-specific changes in hidden states.

### When is scale-only fine-tuning enough for a native low-bit release?

Starting with a checkpoint that provides codes and rounded scales alone, compare native scale updates with low-rank corrections using the same number of stored trainable values. On a separate model for which the original weights are available, add an oracle initialized from the true quantization residual. The gap to this oracle measures the value of access to the discarded weights and distinguishes it from the expressive limits of the scale parameterization.
