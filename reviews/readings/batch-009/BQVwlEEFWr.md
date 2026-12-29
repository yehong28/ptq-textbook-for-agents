# Compression Hypercube — A Unified Framework for Pruning, Quantization, and Distillation

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=BQVwlEEFWr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BQVwlEEFWr) · [Chair](https://openreview.net/forum?id=BQVwlEEFWr&noteId=kamJXtYNEa) · [Reject](https://openreview.net/forum?id=BQVwlEEFWr&noteId=jvabN2P1Fr)

## Test the interaction on a single outcome

The authors organize model compression along five dimensions covering operator, severity, recovery objective, checkpoint state and data. They ask when distillation helps more than supervised fine-tuning (SFT), and whether a checkpoint’s curvature and adjacent-layer similarity predict a good choice. The comparison includes eight paired base and instruction-tuned checkpoints and additional tests up to 14B (pp. 2–4).

Tables 5 and 15 (pp. 7, 24) invite a striking inference. Distillation wins after removing half the weights with Wanda, while SFT wins after removing half the layers. But Table 5 compares objectives at 1,000 C4 samples in a separate batch, while Table 15 compares best results over budgets using default forward KL. Its unstructured rows are for **75%** sparsity. The paper itself calls for a matched rerun (p. 18).

## The rerun changes the question

[1ePS](https://openreview.net/forum?id=BQVwlEEFWr&noteId=FzpSZ8VcBj) sees potential novelty in a genuine reversal, requests matched objectives, budgets and tuning, and flags the predictor’s missing operator identity and table order. The [reply](https://openreview.net/forum?id=BQVwlEEFWr&noteId=VkLhKOxJFG) compares cross-entropy and forward KL under the same LoRA and ten million SlimPajama tokens. The Gemma-2B results show why [1ePS remains unconvinced](https://openreview.net/forum?id=BQVwlEEFWr&noteId=epvZWNCoFh).

| Outcome on Gemma | Wanda SFT | Wanda KD | Depth SFT | Depth KD |
|---|---:|---:|---:|---:|
| Perplexity ↓ | 14.42 | 17.06 | 50.77 | 60.97 |
| IFEval ↑ | 0.176 | 0.309 | 0.124 | 0.131 |
| WinoGrande ↑ | 0.658 | 0.670 | 0.524 | 0.509 |

On the first two outcomes the gap changes size but keeps its sign. Only the last row among these three shows a crossover. Estimate that interaction with paired uncertainty before claiming it generalizes.

[fHcH](https://openreview.net/forum?id=BQVwlEEFWr&noteId=naW9Az7t8r) asks for generative tests, consistent beginning-of-sequence handling and larger models. The [authors](https://openreview.net/forum?id=BQVwlEEFWr&noteId=hMRnObqH6S) identify duplicated beginning tokens in the evaluation harness. The manuscript separately describes missing beginning tokens in Gemma perplexity evaluation (p. 19). The [corrected Llama Wanda runs](https://openreview.net/forum?id=BQVwlEEFWr&noteId=KVR8XeVgjm) favor SFT on perplexity and KD on HellaSwag and ARC. [fHcH maintains rejection](https://openreview.net/forum?id=BQVwlEEFWr&noteId=mrWHTsaPBc). A shared preprocessing error need not cancel in comparisons.

In the same reply Qwen2.5-14B SFT fails after both pruning types. Check the units before inferring a scaling law. Five million tokens divided by fourteen billion total parameters gives **0.00036 tokens per parameter**. The authors and [chair](https://openreview.net/forum?id=BQVwlEEFWr&noteId=kamJXtYNEa) report 0.36. A trainable-parameter denominator would require a separate count. The 14B run also changes family, teacher precision and recovery budget.

## Predict the decision the paper claims to improve

[TuJe](https://openreview.net/forum?id=BQVwlEEFWr&noteId=3KDk3LhzMc) asks how the framework selects layers or recovery objectives. Appendix F.5 (p. 26) shows that subtracting two candidate scores removes every additive checkpoint feature. The [new predictor](https://openreview.net/forum?id=BQVwlEEFWr&noteId=oUPKdXhPz6) improves Kendall rank correlation from 0.816 with method labels to 0.917 with interactions. Top-choice regret stays at 0.043. [TuJe](https://openreview.net/forum?id=BQVwlEEFWr&noteId=hMJJ38Numu) credits the controls but still sees no link between the diagnostics and recovery. The local single-block bound assumes a fixed incoming state (p. 4). Even the estimated interaction between pruning and quantization has the wrong sign in three of four tests (p. 27). The chair values the comparative study but recommends rejection. A better test would predict the sign and size of the recovery gap on held-out families, with operator labels alone as the benchmark.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1ePS](https://openreview.net/forum?id=BQVwlEEFWr&noteId=FzpSZ8VcBj) | 70 | substantive | Identifies missing operator identity in the predictor and revisits whether matched tuning supports a genuine reversal. |
| [fHcH](https://openreview.net/forum?id=BQVwlEEFWr&noteId=naW9Az7t8r) | 70 | substantive | Asks about start-token handling and revisits the claims after duplicated tokens are identified. A concrete evaluator check. |
| [TuJe](https://openreview.net/forum?id=BQVwlEEFWr&noteId=3KDk3LhzMc) | 70 | substantive | Questions how the framework changes an actual selection and returns to the link between proposed properties and measured behavior. |

<!-- checked pages=1-27 reviews=all discussion=all -->
