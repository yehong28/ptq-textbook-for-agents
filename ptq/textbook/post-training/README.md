# Post-Training Quantization

**14 chapters · 128 conference papers · 262 core and methods sources · 27 negative results · 149 research questions**

[Search the contents](../../../output/post-training.html) · [Papers in both books](../shared-papers.md) · [Quantization-Aware Training and Fine-Tuning](../qat-finetuning/README.md)

[Negative results in this book](../../../output/post-training.html#negatives) · [Cases from both books](../negative-results.md)

The **Core** lists proposed seminal papers. **Methods** follows later branches of the literature. **Negative results** traces promising ideas to the conditions where the evidence changes. Each case links its own sources. **Future work** suggests experiments and competing explanations. An entry does not establish novelty.

## Quantizing a pretrained model

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [1. Weight-only quantization](01-weights.md) | [AdaRound, OBC, GPTQ, AWQ](01-weights.md#core) | [22 papers](01-weights.md#methods) | [13 studies](01-weights.md#conference-papers) | [2](01-weights.md#negative-results) | [11 questions](01-weights.md#future-work) |
| [2. Activation quantization and outliers](02-activations.md) | [ZeroQuant, LLM.int8(), SmoothQuant](02-activations.md#core) | [21 papers](02-activations.md#methods) | [9 studies](02-activations.md#conference-papers) | [2](02-activations.md#negative-results) | [11 questions](02-activations.md#future-work) |
| [3. Calibration data](03-calibration.md) | [GPTQ, Williams & Aletras, Self-calibration](03-calibration.md#core) | [16 papers](03-calibration.md#methods) | [2 studies](03-calibration.md#conference-papers) | [2](03-calibration.md#negative-results) | [11 questions](03-calibration.md#future-work) |

## Error correction

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [4. Block reconstruction and error propagation](04-reconstruction.md) | [AdaRound, BRECQ, ZeroQuant](04-reconstruction.md#core) | [25 papers](04-reconstruction.md#methods) | [9 studies](04-reconstruction.md#conference-papers) | [3](04-reconstruction.md#negative-results) | [11 questions](04-reconstruction.md#future-work) |
| [5. Low-rank error compensation](05-compensation.md) | [ZeroQuant-V2, LoftQ, QERA](05-compensation.md#core) | [10 papers](05-compensation.md#methods) | [6 studies](05-compensation.md#conference-papers) | [2](05-compensation.md#negative-results) | [10 questions](05-compensation.md#future-work) |

## Weight representations

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [6. Rotations and equivalent transformations](06-rotations.md) | [QuIP, SliceGPT, QuaRot, SpinQuant](06-rotations.md#core) | [16 papers](06-rotations.md#methods) | [13 studies](06-rotations.md#conference-papers) | [2](06-rotations.md#negative-results) | [10 questions](06-rotations.md#future-work) |
| [7. Vector and additive quantization](07-vectors.md) | [AQLM, QuIP#, GPTVQ](07-vectors.md#core) | [11 papers](07-vectors.md#methods) | [13 studies](07-vectors.md#conference-papers) | [2](07-vectors.md#negative-results) | [10 questions](07-vectors.md#future-work) |
| [8. Mixed precision and sparse exceptions](08-mixed-precision.md) | [HAWQ-V2, OWQ, SpQR, SqueezeLLM](08-mixed-precision.md#core) | [16 papers](08-mixed-precision.md#methods) | [10 studies](08-mixed-precision.md#conference-papers) | [2](08-mixed-precision.md#negative-results) | [10 questions](08-mixed-precision.md#future-work) |
| [9. Binary and ternary post-training quantization](09-binary.md) | [PB-LLM, BiLLM, PT²-LLM](09-binary.md#core) | [12 papers](09-binary.md#methods) | [7 studies](09-binary.md#conference-papers) | [1](09-binary.md#negative-results) | [10 questions](09-binary.md#future-work) |

## Transformer components

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [10. Quantizing attention scores and probabilities](10-attention.md) | [PTQ4ViT, FQ-ViT, Softmax bias correction, SageAttention](10-attention.md#core) | [15 papers](10-attention.md#methods) | [4 studies](10-attention.md#conference-papers) | [1](10-attention.md#negative-results) | [11 questions](10-attention.md#future-work) |
| [11. KV-cache quantization](11-cache.md) | [KVQuant, KIVI, GEAR, QJL](11-cache.md#core) | [24 papers](11-cache.md#methods) | [24 studies](11-cache.md#conference-papers) | [2](11-cache.md#negative-results) | [11 questions](11-cache.md#future-work) |
| [12. Mixture-of-experts quantization](12-experts.md) | [QMoE, QuantMoE-Bench, MC-MoE, MoEQuant](12-experts.md#core) | [19 papers](12-experts.md#methods) | [4 studies](12-experts.md#conference-papers) | [2](12-experts.md#negative-results) | [11 questions](12-experts.md#future-work) |

## Reasoning and evaluation

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [13. Quantization of reasoning models](13-reasoning.md) | [Quantization Hurts Reasoning?, Quantization Meets Reasoning, Quantized Reasoning Models Think Longer](13-reasoning.md#core) | [16 papers](13-reasoning.md#methods) | [6 studies](13-reasoning.md#conference-papers) | [2](13-reasoning.md#negative-results) | [11 questions](13-reasoning.md#future-work) |
| [14. Evaluation, generalization and reliability](14-evaluation.md) | [Evaluating Quantized LLMs, Quantization Strategies, Accuracy Is Not All You Need, Multilingual LLMs](14-evaluation.md#core) | [21 papers](14-evaluation.md#methods) | [8 studies](14-evaluation.md#conference-papers) | [2](14-evaluation.md#negative-results) | [11 questions](14-evaluation.md#future-work) |

## Research questions by chapter

[Open the complete list](questions.md) · [Browse the source register](sources.csv)

**[1. Weight-only quantization](01-weights.md#future-work)** How much does an irreversible choice really cost?

**[2. Activation quantization and outliers](02-activations.md#future-work)** Is a large feature carrying input information or a nearly constant bias?

**[3. Calibration data](03-calibration.md#future-work)** Can a calibration set preserve the ranking of quantizers?

**[4. Block reconstruction and error propagation](04-reconstruction.md#future-work)** Which inherited errors are recoverable after packing?

**[5. Low-rank error compensation](05-compensation.md#future-work)** Does a residual have a stable effective rank across domains?

**[6. Rotations and equivalent transformations](06-rotations.md#future-work)** Which graph symmetries leave the most room for quantization?

**[7. Vector and additive quantization](07-vectors.md#future-work)** How far can a table travel between layers?

**[8. Mixed precision and sparse exceptions](08-mixed-precision.md#future-work)** Can an allocator know when it must simulate recovery?

**[9. Binary and ternary post-training quantization](09-binary.md#future-work)** Is zero valuable because it removes a weight or because it recenters the others?

**[10. Quantizing attention scores and probabilities](10-attention.md#future-work)** Can a quantizer guarantee prefix invariance?

**[11. KV-cache quantization](11-cache.md#future-work)** Can a cache preserve the queries it has yet to see?

**[12. Mixture-of-experts quantization](12-experts.md#future-work)** When do two expert upgrades reverse each other's value?

**[13. Quantization of reasoning models](13-reasoning.md#future-work)** Can rounding preserve the decision to continue and later stop?

**[14. Evaluation, generalization and reliability](14-evaluation.md#future-work)** Can a proxy choose among plausible quantizers of one checkpoint?

## Scope of the outline

The counts refer to planned topics and readings. A paper can appear in several chapters when it answers different questions. Years generally follow the first preprint. A recent preprint is a research lead, not evidence of consensus.
