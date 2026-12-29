# Fine-tuning a frozen quantized model

## Core

- [LoRA (2021)](https://arxiv.org/abs/2106.09685) — A frozen pretrained matrix and a trainable low-rank update can represent task adaptation together. The unquantized experiment supplies the reference needed to separate loss from freezing weights and loss from quantizing them.
- [AlphaTuning (2022)](https://arxiv.org/abs/2210.03858) — A binary decomposition gives another way to freeze most of a compressed model. Change the coefficients of fixed sign matrices to learn a downstream task. The representation itself determines which updates are possible.
- [QLoRA (2023)](https://arxiv.org/abs/2305.14314) — Backpropagates through a frozen four-bit model to train adapters. NF4, quantized scale metadata and the placement of adapters enter the comparison with ordinary low-rank fine-tuning.

## Methods

### Decide which part of a compressed model to train

- [PEQA (2023)](https://arxiv.org/abs/2305.14152) — Adapts scaling factors while retaining quantized weights. This is a useful comparison when the desired change mostly alters the strength of features already present.
- [OWQ (2023)](https://arxiv.org/abs/2306.02272) — Weak column tuning updates the columns retained at higher precision during quantization. It links selection for avoiding initial damage with selection for later adaptation. The two rankings need not coincide.
- [Quantized Side Tuning (2024)](https://arxiv.org/abs/2401.07159) — Trains an auxiliary network from the frozen model’s hidden states. This separates the value of modifying intermediate computations from the value of reading them out differently.
- [DoRA (2024)](https://arxiv.org/abs/2402.09353) — Separates changes in magnitude from changes in direction. With a quantized base, the magnitude term offers a control for errors that can already be corrected by rescaling.

### Adapt in the presence of base-model error

- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Freezes the quantized component of a joint decomposition and trains its low-rank component. Its initial function differs from a zero-update adapter on an independently rounded base.
- [IR-QLoRA (2024)](https://arxiv.org/abs/2402.05445) — Changes the quantization calibration and the connection used by the low-rank path. Compare each change separately before attributing a gain to the capacity of the adapter.
- [QuAILoRA (2024)](https://arxiv.org/abs/2410.14713) — Reduces initial quantization error before downstream updates. The relevant comparison is how much of that initial advantage survives data-rich fine-tuning.
- [LowRA (2025)](https://arxiv.org/abs/2502.08141) — Revisits quantization mappings, thresholds and precision assignment at very low rates. It tests how much original information an adapter needs in the frozen component.

### Spend the capacity unevenly

- [QR-Adaptor (2025)](https://arxiv.org/abs/2505.03802) — Searches layer-specific bit width and rank together. A wider base can preserve a feature that a narrow adapter would otherwise spend its capacity rebuilding.
- [AutoQRA (2026)](https://arxiv.org/abs/2602.22268) — Treats post-adaptation performance as a distinct criterion from the initial quantization error. Test whether inexpensive allocation scores predict the ranking after a common training budget.
- [Scale-QLoRA (2026)](https://arxiv.org/abs/2609.04526) — Adapts the block-scale plane of an already quantized release while keeping its element codes. It addresses a different information setting from methods that require the original unquantized weights.

## Future work

### Are quantization-sensitive columns also the best ones to train?

OWQ provides a concrete set of candidate columns. Rank the same columns independently by damage from quantization and by projected task-gradient energy. Compare the intersection, each exclusive subset and random columns under identical trainable counts. If the task ranking wins even when its initial reconstruction is worse, the best columns to preserve and the best columns to adapt should be chosen separately.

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
