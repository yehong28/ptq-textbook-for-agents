# Adapter initialization and rank allocation

## Core

- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — Alternates quantization and low-rank approximation before training. The adapter begins with a nonzero job. It compensates for the difference between the original and quantized matrices. · [Repository walkthrough](../../repository-walkthroughs/196-LoftQ.md)

- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Decomposes each matrix into a frozen quantized part and a trainable low-rank part. A data-aware version uses Fisher information. Its precision allocation raises the question of where the combined representation should spend its capacity. · [Repository walkthrough](../../repository-walkthroughs/079-LQ-LoRA.md)

- [QERA (2024)](https://arxiv.org/abs/2410.06040) — Derives the optimal rank-constrained correction under an expected layer-output objective. The result gives a reference point for asking why a good initial correction might help or hinder subsequent adaptation. · [Repository walkthrough](../../preview-eight-new-prompt/QERA.md)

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

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t7)

[LowRA](../../../output/main-conference.html#paper-Q149) · [AutoQRA](../../../output/main-conference.html#paper-Q261) · [ProjQ](../../../output/main-conference.html#paper-Q249)

### Manuscript studies

#### II.7.1 · LowRA: Accurate and Efficient LoRA Fine-Tuning of LLMs under 2 Bits

**ICML 2025 · #149** · Zikai Zhou, Qizheng Zhang, Hermann Kumbong, Kunle Olukotun

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf) · [Proceedings](https://proceedings.mlr.press/v267/zhou25ak.html) · [OpenReview](https://openreview.net/forum?id=Fm0nDMKBwC)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=4) · [p. 17](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=17)

LowRA combines a compressed weight matrix with a trainable correction represented by two thin matrices. Their product has limited rank, which restricts how many independent directions it can change. The method chooses quantization thresholds, mappings and bit widths for the compressed weights. The initialization study also varies which part of the original matrix the correction represents before fine-tuning.

At initialization, the matrix supplied to the quantizer is the original weight minus any component already assigned to the adapter. After this matrix is rounded, subtracting the rounded weights from the original defines a new target for the adapter. Its leading singular directions provide the low-rank approximation. The methods differ in whether an adapter is already present when rounding occurs for the first time.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=4) · [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=7)

PiSSA first sets aside directions from a singular value decomposition. LoftQ alternates between quantization and fitting the remaining error for five iterations. The authors evaluate the initialized models immediately on WikiText-2 at two precisions and two model sizes.

The initialization table crosses 7B and 13B checkpoints with two and four bits per base parameter. The four-bit measurements include a 13B comparison of 5.05 for PiSSA and 4.79 for LoftQ. The downstream fine-tuning evaluation separately covers conversations on OpenAssistant and summarization on XSum and CNN/DailyMail.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=7)

LowRA Table 1 compares PiSSA with five-step LoftQ initialization. On Llama 7B WikiText-2 at four bits, perplexity was 5.53 vs 5.26. At two bits it was 1,919.63 vs 8.63. The 13B pair reached 1,825.68 vs 7.27 at two bits.

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhou25ak/zhou25ak.pdf#page=4)

> “PiSSA fails to achieve reasonable task performance at lower bit ranges.”

##### Our interpretation of the idea

The directions carrying the greatest energy in a weight matrix need not be the directions most damaged by rounding. At two bits the residual error may consume most of an adapter’s capacity before task learning begins. Tracking both initial perplexity and the number of training steps to a common target would show how persistent that disadvantage is.

#### II.7.2 · AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning

**ICML 2026 · #261** · Changhai Zhou, Shiyang Zhang, Yuhua Zhou, Qian Qiao, Jun Gao, Cheng Jin, Kaizhou Qin, Weizhong Zhang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf) · [Proceedings](https://proceedings.mlr.press/v306/zhou26bm.html) · [OpenReview](https://openreview.net/forum?id=EB8MHApOav)

##### What the paper does  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5)

A low-rank adapter and the frozen weights it modifies both occupy memory. AutoQRA assigns each layer a weight precision and an adapter rank under one memory limit. An evolutionary search generates combinations of the two choices. The authors evaluate selected candidates partially, use a predictor to screen alternatives and refine the search in selected regions.

The predictor learns from candidates evaluated at both a shorter training budget and the final budget. Its inputs include the partial score, log memory use and features of the proposed allocation. The authors use a regression loss that reduces the influence of large residuals. Until enough paired observations exist, candidates advance by their measured partial scores. Final selection uses measured scores at the full budget.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=7)

The authors compare their final allocations with methods that choose precision and adapter capacity separately. They also plot calibration perplexity against accuracy after tuning.

Figure 1 plots distinct feasible assignments of width and rank and compares their ordering before and after tuning. The main table covers Llama 3.1 8B, Llama 3.2 3B and Qwen2.5 at 7B and 3B. It reports mean accuracy alongside average weight precision, average adapter rank and total memory.

##### Reported results  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=7)

Figure 1 reports rank reversals and a correlation of ρ = 0.46 between calibration perplexity and post-tuning accuracy across feasible bit-width and rank allocations. Table 1 gives Llama-3.1-8B 69.83% at 13.08 GB with joint search versus 67.75% at 14.45 GB with AMQ plus LoRA.

##### From the paper  ·  [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=3)

> “The moderate correlation (ρ=0.46) and frequent rank reversals indicate that static proxies cannot reliably identify configurations where learnable adapters compensate for quantization noise.”

##### Our interpretation of the idea

The key assumption behind a sequential search is that the model with the smallest initial damage will be easiest to adapt. An adapter can instead repair a larger error concentrated in a few directions. To isolate that possibility, hold the rank budget and training steps fixed, then tune the highest- and lowest-ranked candidates under the same allocation of memory.

#### II.7.3 · ProjQ: Project-and-Quantize for Adapter-Aware LLM Compression

**ICML 2026 · #249** · Wenya Yu, Chao Zhang, Li Wang, Samson Lasaulce, Merouane Abdelkader Debbah

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf) · [Proceedings](https://proceedings.mlr.press/v306/yu26bs.html) · [OpenReview](https://openreview.net/forum?id=wqhWZhfaWK)

##### What the paper does  ·  [pp. 1–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=8)

A low-rank adapter can change a layer’s output in a limited set of directions. ProjQ estimates such a subspace from the layer’s output error and updates the quantized weights to reduce the error outside it. The procedure alternates these steps, then initializes the adapter to compensate for the part of the error that remains inside the selected subspace.

The residual used for subspace selection is the difference between original and rounded weights multiplied by calibration activations. The authors take a truncated singular value decomposition of that product and build a projection from its leading right singular vectors. Holding the projection fixed, they remove the corresponding directions from the calibration inputs and solve the next discrete weight update on these projected inputs.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=8)

The authors compare the resulting adapted checkpoints with QLoRA and LoftQ after fine-tuning on language modeling, reasoning and arithmetic tasks.

Table 2 separates the fine-tuning runs by task, bit width and checkpoint. Its model columns pair Llama 2 at 7B and 13B with Qwen2.5-Instruct at 7B and 14B. The language modeling rows report perplexity, while the common-sense and GSM8K rows report percentage scores.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=8)

Shaping weight error for LoRA improves three-bit Llama-2-7B WikiText-2 perplexity to 5.69 from 6.13 with QLoRA and 6.20 with LoftQ. After task-specific tuning, the same ranking reverses on GSM8K, where ProjQ scores 35.18% against 36.03% and 37.68%. Table 2 also shows ProjQ leading on Qwen2.5-7B-Instruct math.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=8)

> “the covariance-aware adapter initialization in Lemma 4.2 can more effectively cancel the shaped error.”

##### Our interpretation of the idea

A rank-limited adapter has to repair the effects of rounding and learn a new task with the same small set of directions. Concentrating the rounding error could help if the directions needed for repair also serve the task. A useful test would measure the overlap between the error subspace and the updates learned by an uncompressed model on each task.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Can calibration perplexity choose a good adapter rank?

A natural shortcut ranks bit widths and adapter ranks by calibration perplexity, then fine-tunes the winner. [AutoQRA, ICML 2026, Figure 1 and Table 6](https://proceedings.mlr.press/v306/zhou26bm.html) reports a correlation of only 0.46 between its static measure and post-training accuracy, with frequent changes of order. Finer optimization also has a price. On Qwen2.5-3B, going from layer-level to tensor-level allocation raises the mean from 66.33 to 66.72 and search time from 55 minutes to 3.6 hours. Average bits and rank also change.

**Test.** Keep several candidates with similar initial perplexity but different rank placements. Measure how often short training recovers the final winner before trusting either selection rule.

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
