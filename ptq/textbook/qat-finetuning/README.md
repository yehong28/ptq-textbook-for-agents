# Quantization-Aware Training and Fine-Tuning

**9 chapters · 37 conference papers · 115 core and methods sources · 13 negative results · 92 research questions**

[Search the contents](../../../output/qat-finetuning.html) · [Papers in both books](../shared-papers.md) · [Post-Training Quantization](../post-training/README.md)

[Negative results in this book](../../../output/qat-finetuning.html#negatives) · [Cases from both books](../negative-results.md)

The **Core** lists proposed seminal papers. **Methods** follows later branches of the literature. **Negative results** traces promising ideas to the conditions where the evidence changes. Each case links its own sources. **Future work** suggests experiments and competing explanations. An entry does not establish novelty.

## Quantization-aware training

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [1. Learning scales, clipping and rounding](01-gradients.md) | [Bengio et al. on the STE, PACT, LSQ, QuEST](01-gradients.md#core) | [21 papers](01-gradients.md#methods) | [1 studies](01-gradients.md#conference-papers) | [2](01-gradients.md#negative-results) | [11 questions](01-gradients.md#future-work) |
| [2. From block reconstruction to end-to-end QAT](02-reconstruction.md) | [BRECQ, OmniQuant, EfficientQAT](02-reconstruction.md#core) | [13 papers](02-reconstruction.md#methods) | [4 studies](02-reconstruction.md#conference-papers) | [2](02-reconstruction.md#negative-results) | [10 questions](02-reconstruction.md#future-work) |
| [3. Training with quantized activations, attention and KV states](03-attention.md) | [Q8BERT, TernaryBERT, LLM-QAT](03-attention.md#core) | [10 papers](03-attention.md#methods) | [11 studies](03-attention.md#conference-papers) | [1](03-attention.md#negative-results) | [10 questions](03-attention.md#future-work) |
| [4. Training binary, ternary and vector-quantized models](04-discrete.md) | [BinaryConnect, BitNet, BitNet b1.58, PV-Tuning](04-discrete.md#core) | [24 papers](04-discrete.md#methods) | [6 studies](04-discrete.md#conference-papers) | [1](04-discrete.md#negative-results) | [11 questions](04-discrete.md#future-work) |
| [5. Distillation, generated data and reasoning](05-distillation.md) | [Hinton et al. on distillation, LLM-QAT, BitDistiller](05-distillation.md#core) | [12 papers](05-distillation.md#methods) | [3 studies](05-distillation.md#conference-papers) | [1](05-distillation.md#negative-results) | [10 questions](05-distillation.md#future-work) |

## Fine-tuning quantized models

| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |
| --- | --- | ---: | ---: | ---: | ---: |
| [6. Fine-tuning a frozen quantized model](06-frozen.md) | [LoRA, AlphaTuning, QLoRA](06-frozen.md#core) | [12 papers](06-frozen.md#methods) | [5 studies](06-frozen.md#conference-papers) | [1](06-frozen.md#negative-results) | [10 questions](06-frozen.md#future-work) |
| [7. Adapter initialization and rank allocation](07-initialization.md) | [LoftQ, LQ-LoRA, QERA](07-initialization.md#core) | [11 papers](07-initialization.md#methods) | [3 studies](07-initialization.md#conference-papers) | [1](07-initialization.md#negative-results) | [10 questions](07-initialization.md#future-work) |
| [8. Merging updates into low-bit weights](08-merging.md) | [QA-LoRA, L4Q, LR-QAT](08-merging.md#core) | [10 papers](08-merging.md#methods) | [3 studies](08-merging.md#conference-papers) | [1](08-merging.md#negative-results) | [10 questions](08-merging.md#future-work) |
| [9. Updating quantized parameters directly](09-direct.md) | [BinaryConnect, QFT, Direct quantized training](09-direct.md#core) | [10 papers](09-direct.md#methods) | [1 studies](09-direct.md#conference-papers) | [3](09-direct.md#negative-results) | [10 questions](09-direct.md#future-work) |

## Research questions by chapter

[Open the complete list](questions.md) · [Browse the source register](sources.csv)

**[1. Learning scales, clipping and rounding](01-gradients.md#future-work)** Which objective should a surrogate approximate at a threshold?

**[2. From block reconstruction to end-to-end QAT](02-reconstruction.md#future-work)** Which projections need a global loss after block fitting?

**[3. Training with quantized activations, attention and KV states](03-attention.md#future-work)** How many trainable degrees of freedom does a rounded state require?

**[4. Training binary, ternary and vector-quantized models](04-discrete.md#future-work)** When should a floating model commit to a ternary alphabet?

**[5. Distillation, generated data and reasoning](05-distillation.md#future-work)** Which disagreements require a live teacher?

**[6. Fine-tuning a frozen quantized model](06-frozen.md#future-work)** Are quantization-sensitive columns also the best ones to train?

**[7. Adapter initialization and rank allocation](07-initialization.md#future-work)** Should a repair direction be free to move during adaptation?

**[8. Merging updates into low-bit weights](08-merging.md#future-work)** Which task updates can a given decoder absorb exactly?

**[9. Updating quantized parameters directly](09-direct.md#future-work)** What part of the missing update deserves a memory?

## Scope of the outline

The counts refer to planned topics and readings. A paper can appear in several chapters when it answers different questions. Years generally follow the first preprint. A recent preprint is a research lead, not evidence of consensus.
