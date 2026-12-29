# ESPTQ — Post-Training Ternarization of Weights and KV Cache for Eliminating Per-Element Multiplications

Coverage | Paper: pp. 1–43, all extracted text including references and appendices A–J. Some figure text and table columns are interleaved in extraction | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lJj9QgYW2w](https://openreview.net/pdf?id=lJj9QgYW2w) · [Reject](https://openreview.net/forum?id=lJj9QgYW2w&noteId=pqUFIBgS3l)

## Three different meanings of efficiency

The authors ask whether the same ternary arithmetic can handle linear layers **and** attention, including writing new cache entries. [Eqs. 1–2, pp. 3–4](https://openreview.net/pdf?id=lJj9QgYW2w#page=3) use a group-local butterfly rotation and a second ternary plane at 0.65 times the first scale. For weights, spend that plane where reduction in activation-weighted squared error justifies its estimated code length. GPTQ compensation and [two-stage calibration, pp. 24–25](https://openreview.net/pdf?id=lJj9QgYW2w#page=24) follow. For KV, [Eqs. 3–4, p. 6](https://openreview.net/pdf?id=lJj9QgYW2w#page=6) use both planes densely with static offsets and value scales. The common key offset cancels in softmax. This lets scaling occur after accumulation.

- **Arithmetic.** [Appendices B and F](https://openreview.net/pdf?id=lJj9QgYW2w#page=30) count general multiplications in specified reductions. Two per 128 terms on weights, one per head dimension on query–key scores and one per attended length on the value side meet the stated bound when dimensions and lengths suffice. The latter ratio exceeds the bound before 64 tokens. Rotation, unpacking and other operations need separate accounts.
- **Storage.** The 1.58 figure describes a ternary alphabet. [Tables H5–H6, pp. 36–37](https://openreview.net/pdf?id=lJj9QgYW2w#page=36) give 2.644 serialized bits per LLaMA-2-7B weight at 12% second-plane assignment versus 5.458 for the tested TWLA code, including metadata under the authors' zlib accounting. [Table D1, p. 23](https://openreview.net/pdf?id=lJj9QgYW2w#page=23) explicitly shows that changing the coding convention can reverse a size comparison with group placement. KV uses fixed-length packing, about 3.28 bits at head dimension 128.
- **Execution.** [Appendix J, pp. 42–43](https://openreview.net/pdf?id=lJj9QgYW2w#page=42) acknowledges reconstructing floating-point values for evaluation. Counting smaller files and fewer general multiplications cannot settle how fast a real request runs.

## Three reviews that changed the interpretation

[SmKP](https://openreview.net/forum?id=lJj9QgYW2w&noteId=WSk5LOulsr) asked for a controlled KV baseline, longer contexts, isolated selection, the correct rotation orientation and evaluation from the serialized representation. [The reply](https://openreview.net/forum?id=lJj9QgYW2w&noteId=X2kudGnnEE) closes a concrete fidelity gap. Reloading FP16 angles from disk preserved both perplexities to four decimals. All 10,624 packed tensors across 166 windows matched. Correcting the inverse-rotation term barely changed WikiText-2 but lost 1.05 zero-shot points once. Matching code and batch made the KV penalty larger than [Table 2, p. 9](https://openreview.net/pdf?id=lJj9QgYW2w#page=9), from 6.6558 to 7.1834 perplexity and 61.30 to 57.74 zero-shot. At 4,096 tokens the perplexity penalty grew to 12.07%. In-house three-bit integer KV fared worse and four-bit better, with identical weights but possible code drift. Long-context tasks remain open.

[18Pu](https://openreview.net/forum?id=lJj9QgYW2w&noteId=0p9gR5ZfRh) appreciated the shared arithmetic and asked which innovation mattered, especially since the rotated distribution stays unimodal. [The reply](https://openreview.net/forum?id=lJj9QgYW2w&noteId=O6Bw08wrPb) gives WikiText-2 perplexity 12.8277 without rotation, 6.7080 with fixed Hadamard and 6.6558 with the learned default. At nearly matched stored bits the code-length term beats gain alone by 0.23% in perplexity but trails 61.39 versus 61.33 on zero-shot accuracy. Diagonal weighting permits independent choices. Richer Hessian information helps perplexity without reliable accuracy gains. This revises the impression from older [design experiments, pp. 41–42](https://openreview.net/pdf?id=lJj9QgYW2w#page=41). Preparation took 2.46 hours for weights and another 2.10 for KV. The requested optimized kernel comparisons remain missing.

[hmwV](https://openreview.net/forum?id=lJj9QgYW2w&noteId=cX9dvm7L4n) wanted demanding generation, larger models, MoE, QAT and actual speed. [The authors](https://openreview.net/forum?id=lJj9QgYW2w&noteId=Diz5Awd6nA) report verified Qwen2.5-7B MATH500 at 19.20% weight-only versus 27.80% for a roughly half-bit larger GPTQ and 51.20% full precision. ParetoQ wins zero-shot at fewer bits on five smaller models with retraining. MoE and 30B remain untested. On LLaMA-2-7B at batch one, FP16 delivered 37.75 tokens/s, weight-only 4.83 and combined 2.80. A single synthesized inner product suggests possible hardware savings, outside the measured GPU result.

## What survives

[The chair](https://openreview.net/forum?id=lJj9QgYW2w&noteId=snRp29FcNN) credited the storage and arithmetic result and judged the speed and accuracy trade-off insufficient. Preserve the positive control. Reconstruct from the shipped artifact alone, then check every cache tensor consumed by evaluation. That test succeeded here alongside a severe runtime loss. A format can reproduce its predictions exactly while failing the service target.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [SmKP](https://openreview.net/forum?id=lJj9QgYW2w&noteId=WSk5LOulsr) | 70 | substantive | Traces the rotation orientation and asks for actual serialized inference with isolated selection. Checks two implementation assumptions directly. |
| [18Pu](https://openreview.net/forum?id=lJj9QgYW2w&noteId=0p9gR5ZfRh) | 60 | substantive | Questions the value of each innovation given the unimodal rotated distribution. No independent task test. |
| [hmwV](https://openreview.net/forum?id=lJj9QgYW2w&noteId=cX9dvm7L4n) | 50 | substantive | Asks for actual speed and harder generation. These are useful endpoints but offer little evidence about process. |

<!-- checked pages=1-43 reviews=all discussion=all -->
