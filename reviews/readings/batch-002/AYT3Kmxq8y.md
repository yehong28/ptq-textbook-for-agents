# Calibration Timing and Model Sensitivity in Rotated KV-Cache Quantization

Coverage | Paper: pp. 1–11, all extracted text including references | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · AYT3Kmxq8y](https://openreview.net/pdf?id=AYT3Kmxq8y) · [Reject](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=tovZjJcODG)

## An apparent need for local scales dissolves in two steps

The authors ask whether spatially local scales are essential for a rotated uniform KV cache. They deliberately study a controlled implementation. [§§3–4, pp. 2–3](https://openreview.net/pdf?id=AYT3Kmxq8y#page=3) rotate in FP32, quantize once at write, invert and retain FP16 entries without eviction. Dense logits supply a reference at the same post-prefill targets. The first target still uses the common unquantized prefill prediction. [Equation 4, p. 6](https://openreview.net/pdf?id=AYT3Kmxq8y#page=6) pools negative log likelihood over scored tokens before exponentiating.

In [Table 1, p. 4](https://openreview.net/pdf?id=AYT3Kmxq8y#page=4), four-bit symmetric Llama perplexity is 19.5195 globally and 6.5198 grouped. Three things differ. Global parameters were frozen after prefill. Groups are refitted at each write. And each group of 32 pays for additional metadata. Even the original symmetry contrast changes the number of levels from 15 to 16.

[§5, pp. 4–5](https://openreview.net/pdf?id=AYT3Kmxq8y#page=4) crosses timing with spatial sharing at equal levels. For an even symmetric grid, exact zero is usually lost. [Tables 4–5, pp. 7–8](https://openreview.net/pdf?id=AYT3Kmxq8y#page=7) give the frozen follow-up. On Llama WikiText, seed a, four-bit symmetric, going from frozen global to per-write global changes 25,480.902 to 7.552. Further grouping changes 7.552 to 7.484. Dense is 7.404. On Qwen even the grouped per-write result in that cell is 8,404.180. A clean eight-bit control and one-window cache and rotation roundtrips narrow the failure. They do not establish its cause. Four windows per source, reused across rotations, limit generality. The SQuAD contexts and WikiText both come from Wikipedia.

## Three reviewers asked for different missing links

- [FzB7](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=ciaQyqXBiI) liked the factorial design and metadata accounting but questioned presentation, novelty and practical relevance of perplexity. The [authors](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=j92JUO9A6P) supplied actual generation on 50 SQuAD and 50 GSM8K items per model across five configurations. These are 1,000 model outputs on 100 items. Llama's asymmetric global timing change raises QA exact match from 68% to 88% and math accuracy from 10% to 84%. The 384-token math cap is hit 47 versus 4 times out of 50. Retaining capped runs is important. [FzB7 maintained the negative rating](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=QibrLLISHf) without explaining which concern remained.
- [yCMU](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=Sdzlbk149d) also wanted the theoretical diagnostics mapped to actual inputs, a rotation control, layer and K/V localization, a common storage budget, established systems and long reasoning runs. The [reply](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=ZUtOyRIz9j) reports mean Qwen local attention total variation of 0.0970 versus 0.00615 for four- versus eight-bit keys. This uses fixed dense trajectories. [Proposition 2, p. 2](https://openreview.net/pdf?id=AYT3Kmxq8y#page=2) gives an upper bound that can saturate at one. The diagnostic adds evidence about actual perturbations, leaving downstream amplification unresolved. [yCMU explicitly retained concerns](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=61tU6GPd1M) about KIVI or KVQuant, newer models, longer decoding and presentation.
- [o3a1](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=It0B3IHzCo) valued the careful limits and asked about outliers, costs and prefix length. The [reply](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=FJvbHYdoYh) reports Qwen rotated K-only at 1,284.31 versus V-only 7.37 and dense 7.3912 on one window. The same separation appears without rotation. For Llama, increasing prefix length from 128 to 512 while scoring identical positions reduces frozen global asymmetric perplexity from 164.54 to 48.78. Per-write stays near 6. Measured simulation memory barely moves and the GSM8K simulation takes longer than dense.

## Spend the saved metadata

The [common-ceiling comparison](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=FJvbHYdoYh) is the second step. Symmetric Llama global four-bit costs 4.03125 modeled bits and gives 5.8866. Grouped four-bit costs 5 and gives 5.8541. Global five-bit at 5.03125 gives **5.8146** on the same two windows. The order reverses when the baseline can spend the budget. This is a shared ceiling with slight slack and no packed-kernel measurement.

The [chair](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=t4JfzDEfQD) credited the interventions while withholding generality. Preserve both comparisons in the textbook. First hold the payload fixed and identify the timing effect. Then let each rival spend the total bytes, preserving the actual precision and sharing choices of the systems one hopes to influence.

Additional thread records · [Area Chair 2ULD 7](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=g7srAqU2UU)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FzB7](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=ciaQyqXBiI) | 60 | mixed | Asks what perplexity predicts for generation. Presentation concerns and an unexplained score hold provide weaker evidence. |
| [yCMU](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=Sdzlbk149d) | 70 | substantive | Connects analytic quantities to measured inputs and requests separate K and V interventions with equal storage. Revisits clarity after the reply. |
| [o3a1](https://openreview.net/forum?id=AYT3Kmxq8y&noteId=It0B3IHzCo) | 60 | substantive | Links outliers and prefix length to calibration sensitivity. The decisive localization numbers come from the authors. |

<!-- checked pages=1-11 reviews=all discussion=all -->
