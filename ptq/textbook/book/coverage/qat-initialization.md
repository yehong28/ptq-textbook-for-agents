# Adapter initialization and rank allocation

## Core

- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — Alternates quantization and low-rank approximation before training. The adapter begins with a nonzero job. It compensates for the difference between the original and quantized matrices.
- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Decomposes each matrix into a frozen quantized part and a trainable low-rank part. A data-aware version uses Fisher information. Its precision allocation raises the question of where the combined representation should spend its capacity.
- [QERA (2024)](https://arxiv.org/abs/2410.06040) — Derives the optimal rank-constrained correction under an expected layer-output objective. The result gives a reference point for asking why a good initial correction might help or hinder subsequent adaptation.

## Methods

### Decide what the adapter should represent at initialization

- [ZeroQuant-V2 (2023)](https://arxiv.org/abs/2303.08302) — The original low-rank compensation objective gives a simple initialization control. Compare its fixed repair with the same factors allowed to move during task training.
- [PiSSA (2024)](https://arxiv.org/abs/2404.02948) — Starts the trainable branch in the leading singular directions of the original weight and leaves a residual in the frozen branch. Quantizing that residual poses a different problem from approximating the error after quantization.
- [QuAILoRA (2024)](https://arxiv.org/abs/2410.14713) — Focuses on reducing the initial error of a quantized LoRA model. Its initial objective and the final task loss should be recorded separately.
- [ODLRI (2025)](https://arxiv.org/abs/2506.02077) — Gives activation-sensitive weights to the low-rank component. Evaluate how quickly the subsequent task gradient displaces these protected directions.
- [Preserve-Then-Quantize (2026)](https://arxiv.org/abs/2602.02001) — Splits the rank between preserving original directions and reconstructing the remaining error. The published compression objective supplies an initialization family whose value for later fine-tuning requires a separate test.

### Choose a metric for repair

- [LQER (2024)](https://arxiv.org/abs/2402.02446) — Rescaling the error using activation statistics changes the spectrum seen by the initial decomposition. One can retain those factors as a fixed repair or let them compete for task capacity.
- [EoRA (2024)](https://arxiv.org/abs/2410.21271) — Computes a correction in an activation eigenspace without task training. It provides an informative zero-update baseline for judging how much value the optimizer adds.
- [Align, Then Correct (2026)](https://arxiv.org/abs/2610.08164) — Uses new statistics after an initial correction. The two stages motivate measuring how much the adapter’s initial gradient field changes as upstream layers recover.

### Trade a bit of precision for more rank

- [LowRA (2025)](https://arxiv.org/abs/2502.08141) — Changes the underlying quantization mapping at very low rates. Include it when checking whether apparently insufficient adaptation rank is a consequence of a particularly poor base approximation.
- [QR-Adaptor (2025)](https://arxiv.org/abs/2505.03802) — Allocates width and rank jointly across layers. Its motivating trade is between preserving existing knowledge and retaining enough capacity to learn a new task.
- [AutoQRA (2026)](https://arxiv.org/abs/2602.22268) — Searches allocations using information about fine-tuning outcomes. It gives a direct comparator for rules that allocate by reconstruction quality alone.

## Future work

### Should a repair direction be free to move during adaptation?

Start every run from precisely the same LoftQ function. Freeze the repair, release it immediately or release one direction at a time according to the new task gradient. Compare under equal total rank and again under equal trainable rank. The two comparisons separate preservation of a useful correction from the regularization effect of training fewer variables.

### Can the first few gradients predict whether repair will help?

On a pilot set, estimate principal angles between the leading output residuals and the earliest task updates on the original uncompressed model. Predict whether a zero start, a repair start or a principal-weight start wins. Reserve complete task families for validation. A useful diagnostic should survive replacing the costly reference gradients with gradients from the compressed base.

### Does an identical starting function hide different optimization problems?

For any invertible matrix in the adapter’s rank space, transform the two factors inversely. The initial product is identical, but ordinary factor gradients change. Compare balanced singular-value splitting, asymmetric splitting and random well-conditioned transformations. If their learning curves diverge at fixed initial loss, attributing a gain to a better quantized reconstruction alone is insufficient.

### Can a rank budget rotate between layers as the task changes?

QR-Adaptor and AutoQRA choose how much rank each layer receives. Instead, move a rank unit when a direction becomes redundant, preserving the current function as closely as possible. Measure the immediate damage of moving it separately from subsequent recovery. Compare with a static allocation selected using the same pilot data and a random migration schedule with the same number of transfers.

### Which error directions should be deliberately left unrepaired?

A new task may require discarding behavior the original model had. Estimate the alignment between a proposed repair and the initial supervised update. Exclude repair components that strongly oppose that update, replacing them with lower-energy alternatives. Compare on the target task and preserved general capabilities. A target-only gain accompanied by disproportionate forgetting would require an explicit retention constraint.

### Do initial factors survive because they are useful or because they are hard to change?

After training, remove individual initial singular directions from the learned product and measure task loss. Then train a second adapter with those directions initially unavailable. Agreement between the drop test and the retraining comparison would support a genuine dependence. Large disagreement could indicate optimization path dependence or alternative solutions that a single ablation misses.

### What can be initialized without the original weights?

LoftQ and residual-based corrections normally use the original matrix. Given only codes, scales and a small unlabeled corpus, estimate a distribution over latent values consistent with each code. Compare its expected residual directions with the true directions on checkpoints where both versions exist. If the true residual is unpredictable but its output subspace is stable, initializing the subspace alone may still help.

### Is a task’s effective adaptation rank a property of its labels?

Hold input documents fixed and construct tasks that require extraction, classification and generation from the same passages. Measure rank-response curves from identical starting decompositions. A change in preferred rank despite matched input covariances would challenge allocation methods based only on activation spectra. Then test whether a small number of labeled gradients accounts for the difference.

### Can the data used for initialization hurt sample efficiency?

Hold the total number of available examples fixed. Spend different fractions estimating a data-aware QERA or LQ-LoRA initialization and training the resulting adapter. Include a run that reuses the initialization examples for training. Evaluate across data sizes. The best decomposition with plentiful calibration data may be a poor choice when the same examples are needed to estimate a task gradient.

### Which combinations of bit width and rank are genuinely redundant?

Map a small layer’s attainable task updates for several widths and ranks. Look for configurations that match initial loss, storage and local gradient span yet diverge after training. If the divergence follows how often the frozen base erases rare features, an allocation search needs information about tail inputs in addition to the usual mean reconstruction and trainable rank.
