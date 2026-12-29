# Earlier combined manuscript

The active tables of contents are [Post-Training Quantization](../post-training/README.md) and [Quantization-Aware Training and Fine-Tuning](../qat-finetuning/README.md). The chapter numbering and section labels below belong to a prior draft.

## Numerical foundations

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [1. Scalar quantization](01-scalar.md) | [Integer grids, scales and zero points](01-scalar.md#core) | [Clipping, AWQ, GPTQ, H-Scale](01-scalar.md#methods) | [Questions](01-scalar.md#future-work) |
| [2. Floating point and microscaling](02-formats.md) | [Floating-point range and tensor scales](02-formats.md#core) | [FP8, MXFP4, NVFP4, MR-GPTQ](02-formats.md#methods) | [Questions](02-formats.md#future-work) |
| [3. Quantization error and sensitivity](03-error.md) | [Weight, output and task loss](03-error.md#core) | [AdaRound, BRECQ, GuidedQuant, OWQ](03-error.md#methods) | [Questions](03-error.md#future-work) |

## Post-training quantization

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [4. Weight-only quantization](04-weights.md) | [Independent rounding and input statistics](04-weights.md#core) | [Optimal Brain Quantization, GPTQ](04-weights.md#methods) | [Questions](04-weights.md#future-work) |
| [5. Activation quantization and outliers](05-activations.md) | [Channel ranges and equivalent rescaling](05-activations.md#core) | [AWQ, SmoothQuant, LLM.int8()](05-activations.md#methods) | [Questions](05-activations.md#future-work) |
| [6. Cross-layer error and reconstruction](06-reconstruction.md) | [Fit a layer on the inputs it will receive](06-reconstruction.md#core) | [QEP, GPTAQ, BRECQ, OmniQuant](06-reconstruction.md#methods) | [Questions](06-reconstruction.md#future-work) |
| [7. Calibration data](07-calibration.md) | [Random windows and weighted samples](07-calibration.md#core) | [Self-calibration, CoverCal, FragCal-DC](07-calibration.md#methods) | [Questions](07-calibration.md#future-work) |

## Alternative weight representations

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [8. Rotations in transformers](08-rotations.md) | [An orthogonal change of basis](08-rotations.md#core) | [QuaRot, SpinQuant, online transforms](08-rotations.md#methods) | [Questions](08-rotations.md#future-work) |
| [9. Vector and additive quantization](09-vectors.md) | [Nearest vectors and table fitting](09-vectors.md#core) | [VPTQ, AQLM, QuIP#](09-vectors.md#methods) | [Questions](09-vectors.md#future-work) |
| [10. Mixed precision and sparse exceptions](10-allocation.md) | [Allocate a fixed budget across groups](10-allocation.md#core) | [OWQ, SpQR, Q-Palette](10-allocation.md#methods) | [Questions](10-allocation.md#future-work) |
| [11. Binary and ternary networks](11-binary.md) | [Sign projection and optimal zero selection](11-binary.md#core) | [XNOR-Net, BiLLM, BitNet b1.58](11-binary.md#methods) | [Questions](11-binary.md#future-work) |

## Transformer components

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [12. Attention arithmetic](12-attention.md) | [Quantizing the two attention products](12-attention.md#core) | [SageAttention and its successors](12-attention.md#methods) | [Questions](12-attention.md#future-work) |
| [13. KV-cache quantization](13-cache.md) | [Append keys and values at low precision](13-cache.md#core) | [KIVI, KVQuant, positional rotations](13-cache.md#methods) | [Questions](13-cache.md#future-work) |
| [14. Mixture-of-experts quantization](14-experts.md) | [Uniform expert precision and routing](14-experts.md#core) | [MoEQuant, EAQuant, AlphaQ](14-experts.md#methods) | [Questions](14-experts.md#future-work) |

## Training and adaptation

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [15. Quantization-aware training](15-qat.md) | [Simulated quantization and gradients](15-qat.md#core) | [OmniQuant, LLM-QAT, distillation](15-qat.md#methods) | [Questions](15-qat.md#future-work) |
| [16. Low-precision training](16-training.md) | [Update error and memory accounting](16-training.md#core) | [Mixed precision, FP8, 8-bit optimizers](16-training.md#methods) | [Questions](16-training.md#future-work) |
| [17. Fine-tuning quantized models](17-adapters.md) | [A frozen base with a trainable residual](17-adapters.md#core) | [LoRA, QLoRA, LoftQ](17-adapters.md#methods) | [Questions](17-adapters.md#future-work) |

## Inference and evaluation

| Chapter | Core | Methods | Future work |
| --- | --- | --- | --- |
| [18. Inference kernels and serving](18-kernels.md) | [Packed products and memory traffic](18-kernels.md#core) | [QServe, fusion and runtime dispatch](18-kernels.md#methods) | [Questions](18-kernels.md#future-work) |
| [19. Quantizing reasoning models](19-reasoning.md) | [Token errors and branching trajectories](19-reasoning.md#core) | [ScaleQ and trajectory calibration](19-reasoning.md#methods) | [Questions](19-reasoning.md#future-work) |
| [20. Evaluation and reliability](20-evaluation.md) | [Paired decisions and token scoring](20-evaluation.md#core) | [Artifact screening, rebuilds and uncertainty](20-evaluation.md#methods) | [Questions](20-evaluation.md#future-work) |

## Research questions

**[1. Scalar quantization](01-scalar.md#future-work)** How far should a scale search look? When do group correlations pay for a joint fit?

**[2. Floating point and microscaling](02-formats.md#future-work)** Can a scale choice survive a change of input? How much joint search is worth doing?

**[3. Quantization error and sensitivity](03-error.md#future-work)** Can a cheap curvature estimate rank real edits? Which columns deserve protection after compensation?

**[4. Weight-only quantization](04-weights.md#future-work)** When should a grid be refreshed? Can a shared order anticipate future error?

**[5. Activation quantization and outliers](05-activations.md#future-work)** Do exceptional channels travel with a prompt? How much does a shared scale cost?

**[6. Cross-layer error and reconstruction](06-reconstruction.md#future-work)** Which inherited errors transfer? Can one channel coordinate three projections?

**[7. Calibration data](07-calibration.md#future-work)** How much benefit comes from the prompt template? Which statistics justify collecting another batch?

**[8. Rotations in transformers](08-rotations.md#future-work)** Why does a learned rotation win? How much mixing can a shard afford?

**[9. Vector and additive quantization](09-vectors.md#future-work)** Which layers can share a table? Can a refit anticipate its own feedback?

**[10. Mixed precision and sparse exceptions](10-allocation.md#future-work)** Which interactions deserve a second evaluation? Is the shape of the error worth modeling?

**[11. Binary and ternary networks](11-binary.md#future-work)** Are the zeros in a trained model replaceable? When does a second sign plane beat a smaller group?

**[12. Attention arithmetic](12-attention.md#future-work)** Does a masked suffix change the prefix? Which small weights need more precision?

**[13. KV-cache quantization](13-cache.md#future-work)** Does the age of an error matter? Can range drift be fixed without rewriting history?

**[14. Mixture-of-experts quantization](14-experts.md#future-work)** Which routing changes actually harm the output? Should an expert’s precision follow its busiest neighbor?

**[15. Quantization-aware training](15-qat.md#future-work)** Which code changes deserve a gradient? Should the teacher visit student mistakes?

**[16. Low-precision training](16-training.md#future-work)** Can an optimizer identify which state needs protection? Can scale prediction anticipate a rare spike?

**[17. Fine-tuning quantized models](17-adapters.md#future-work)** Should the adapter repair the base or learn the task? Can several adapters share one better base?

**[18. Inference kernels and serving](18-kernels.md#future-work)** Where should fusion stop? Can scheduling erase a kernel gain?

**[19. Quantizing reasoning models](19-reasoning.md#future-work)** Can calibration cover a wrong turn? When does checking the answer pay?

**[20. Evaluation and reliability](20-evaluation.md#future-work)** Can a short screen detect a small regression? Why did the model think longer?

## Experiments

[Can fewer rejected refits give a worse result?](pilots/representation.md)

[A cache can choose the right scale one page late](pilots/systems.md)

Example programs (workspace file `ptq/textbook/book/lab`) · [Original research drafts](../README.md)
