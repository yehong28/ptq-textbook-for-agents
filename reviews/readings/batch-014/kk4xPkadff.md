# Shift-Accumulate Attention — Multiplier-Free Query-Key Products for Transformer Decoding

Coverage | Paper: pp. 1–13, all extracted text including references and appendices. The rebuttal and follow-ups discussed by the chair are absent from the archive | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · kk4xPkadff](https://openreview.net/pdf?id=kk4xPkadff) · [Reject](https://openreview.net/forum?id=kk4xPkadff&noteId=bEmJE9Wypf)

## Which arithmetic is exact?

ShiftAtten stores each key with a scale and signed powers of two. The INT8 query terms can be shifted, signed and accumulated before applying shared factors. [Equations 2–6, pp. 3–4](https://openreview.net/pdf?id=kk4xPkadff#page=3) reserve enough fractional bits F to make every score shift nonnegative. A k-bit mantissa requires F at least E + k and as many as k extra shifts. This gives exact integer reduction for the quantized operands within accumulator range. It leaves operand error and final scaling.

The optional attention–value path is a different claim. [Equation 11](https://openreview.net/pdf?id=kk4xPkadff#page=4) would require at least 21 fractional bits on the measured tensors, while the tile’s INT32 bound allows at most 17. At 16, truncating right shifts affect 5.4% of retained terms carrying 0.06% of attention mass. [Appendix C](https://openreview.net/pdf?id=kk4xPkadff#page=13) reports perplexity rising from 9.303 to 9.450 for PoT-4 with negligible speed change. This option is disabled by default.

## Separate the parts of the headline

At head width 64 the four-bit key path with eight-bit values requests 101 bytes per token per head versus 256 for FP16. [§6.2 and Table 5](https://openreview.net/pdf?id=kk4xPkadff#page=7) decompose the 4.60× attention throughput at batch 8 and 32k tokens into 2.53× fewer requested bytes and 1.81× higher achieved bandwidth. At that same shape the matched INT8 kernel reaches 5.29×. At batch 32 and 32k the pair is 4.28× versus 4.94×. The 6.51× estimate at the latter shape uses an unbuilt packed shift instruction. [Table 3](https://openreview.net/pdf?id=kk4xPkadff#page=6) predicts only parity with INT8 for the eight-bit shift code. [Table 6](https://openreview.net/pdf?id=kk4xPkadff#page=9) shows how full-model weight traffic changes the result. At batch one PoT-4 decodes 183 tokens/s against FP16’s 203, while the reported batch-64 rates are 5,131 and 4,198.

## What the reviews add

[KhCM](https://openreview.net/forum?id=kk4xPkadff&noteId=uvpc3rNkyq) credited the code family and hardware proposal but wanted a common resident-memory budget against other cache formats and attention policies, with larger decoders and interference costs. Some comparisons are already measured on the RTX 4090. The hypothetical instruction uses an analytical projection and has no measured scheduling behavior.

[EsVF](https://openreview.net/forum?id=kk4xPkadff&noteId=v0jSMHSqPj) pressed for a clearer derivation and positioning beyond binary shift attention, comparable rotations, optimized INT4 or MXFP4 kernels and evidence for cheaper hardware. Disassembly [on p. 5](https://openreview.net/pdf?id=kk4xPkadff#page=5) counts real instructions. Profiling can identify present stalls. Neither establishes the area, energy or sustainable throughput of a proposed unit.

[2xJ5](https://openreview.net/forum?id=kk4xPkadff&noteId=9Z2uhyMkGe) found the arithmetic and decomposition compelling but identified the most economical transfer test. On TinyLlama, [Table 4](https://openreview.net/pdf?id=kk4xPkadff#page=7) ranks PoT-4 behind INT4 in score error and top-eight overlap while task accuracy favors PoT-4. Those same proxies cannot validate a task win on the wider 8B model. Score it with the reference implementation before porting the fast kernel. The reviewer also requested missing divergence, per-layer spread, shift truncation effects and rotation cost. The truncation described above is downstream of score formation. For width 128 and F = 10 even a conservative bound of 128 × 127 × 2¹¹ fits INT32, which leaves kernel feasibility open.

An arithmetic cross-check changes one objection. Both §6.4 and 2xJ5 associate 61.61% with rotated PoT-M4. Averaging the four printed task values in [Table 6](https://openreview.net/pdf?id=kk4xPkadff#page=9) gives **61.61% plain** and **61.275% rotated**. Perplexity 7.896 belongs to the rotated row at 170 tokens/s versus 7.904 at 182 plain. The reported combination mixes rows.

## Verdict and reusable test

The [chair](https://openreview.net/forum?id=kk4xPkadff&noteId=8ySlSYdYw4) says the wider reference evaluation put INT4 ahead on perplexity and all four tasks at equal storage, and the authors repositioned PoT-4 as an ablation. The archived thread contains no author or follow-up notes to verify those results directly. The supported contribution is the arithmetic and implementation analysis. Require a single operating point to deliver the claimed quality, speed and footprint together, and test cross-model task quality first when the proposed proxy has already reversed a ranking.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [KhCM](https://openreview.net/forum?id=kk4xPkadff&noteId=uvpc3rNkyq) | 60 | substantive | Identifies resident memory as a common unit across otherwise different policies. Limited process evidence. |
| [EsVF](https://openreview.net/forum?id=kk4xPkadff&noteId=v0jSMHSqPj) | 60 | substantive | Connects the arithmetic claim to the available hardware alternatives without checking an implementation. |
| [2xJ5](https://openreview.net/forum?id=kk4xPkadff&noteId=9Z2uhyMkGe) | 70 | substantive | Uses the ordering on TinyLlama to select a particularly informative transfer test. |

<!-- checked pages=1-13 reviews=all discussion=all -->
