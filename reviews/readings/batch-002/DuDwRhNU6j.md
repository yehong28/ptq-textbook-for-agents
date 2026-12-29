# DUALQUANT — Dual-Scale Calibration-Free Weight-and-Activation Quantization for LLMs

Coverage | Paper: pp. 1–25, all extracted text including references | Reviews: 3/3 | Discussion: 5/5 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · DuDwRhNU6j](https://openreview.net/pdf?id=DuDwRhNU6j) · [Reject](https://openreview.net/forum?id=DuDwRhNU6j&noteId=y0KsbgNSkM)

## Why weight-only information could help activation quantization

[Equations 1–5, pp. 3–5](https://openreview.net/pdf?id=DuDwRhNU6j#page=3) separate two roles for row and column scales. A scale controls how weights land on the quantization grid and how codes reconstruct the original matrix. DualQuant alternates a projected least-squares update at fixed codes with requantization. Factoring the column correction out of the reconstructed matrix puts the inverse column scale on the input before its own quantizer. This identity explains how to deploy the scale. It leaves an empirical question about whether weight-derived scales suppress the right input channels.

[Table 4, p. 9](https://openreview.net/pdf?id=DuDwRhNU6j#page=9) gives Llama-3.1-8B NVFP4 perplexities of 9.04, 8.27, 7.79 and 6.83 for no scales, row-only, column-only and both. That experiment changes weight quality too. [Appendix E, Table 6, p. 19](https://openreview.net/pdf?id=DuDwRhNU6j#page=19) fixes quantized weights and reports +0.33 dB mean activation SQNR on block zero, from +0.06 for down to +0.81 for key. Table 5 shows much closer agreement with SmoothQuant in its weight-derived limit than in its activation-derived limit. [Tables 3, 11–12, pp. 9 and 25](https://openreview.net/pdf?id=DuDwRhNU6j#page=25) establish a real INT4 path with 224 packed linears, an 82-token prompt and 100 generated tokens. The 2.46× best throughput gain over BF16 occurs at batch-16 prefill, where memory reduction is 2.53×.

## What review repaired

- [Js8N](https://openreview.net/forum?id=DuDwRhNU6j&noteId=KLLKKMr4p6) asked when the empirical link fails, whether scale optimization counts as calibration, whether QuaRot alone paid for KV quantization, and what competing packed paths cost. [The response](https://openreview.net/forum?id=DuDwRhNU6j&noteId=eZsB08QMrN) clarifies that no calibration examples are needed and all methods retain 16-bit attention and caches. In packed NVFP4 batch-16 prefill, DualQuant, SmoothQuant and AWQ+ reach 36,118, 36,134 and 36,352 tokens/s. Throughput is similar. [Js8N maintained weak acceptance](https://openreview.net/forum?id=DuDwRhNU6j&noteId=S0ze7GuIR3) while retaining the scope concern. [The authors](https://openreview.net/forum?id=DuDwRhNU6j&noteId=XlO0z2ZTJO) predict larger gains for persistent channel-aligned extremes than for token-specific spikes. A projection-level association alone cannot establish this boundary.
- [ZxxV](https://openreview.net/forum?id=DuDwRhNU6j&noteId=aZODhJIoFl) caught a logical gap in [Theorem 1 and Appendix C, pp. 16–17](https://openreview.net/pdf?id=DuDwRhNU6j#page=16). A frozen-code term involving an inverse scale stays finite as that scale grows. Nonzero rows also do not imply nonzero columns. Near-zero code change is weaker than exact stabilization. [The response](https://openreview.net/forum?id=DuDwRhNU6j&noteId=z3TzPgDy7l) reports a replacement finite-state proof for fixed grids and conditional conclusions for adaptive grids, the actual implementation. For the latter, require unchanged codes at both requantizations and distinguish stationarity for the frozen objective. The revised proof is described in the thread. The reviewer also questioned short contexts and weak extensions. The answer adds native NVFP4 and long generation, though generation length alone does not test long-prompt retrieval. [Appendix D, p. 18](https://openreview.net/pdf?id=DuDwRhNU6j#page=18) describes SINQ+ projection both after optimization and after each iteration. Treat its collapse as implementation-specific.
- [Rz6P](https://openreview.net/forum?id=DuDwRhNU6j&noteId=5JVqOil26x) asked for reasoning, code, BF16 references, ModelOpt, native deployment and offline costs. [The reply](https://openreview.net/forum?id=DuDwRhNU6j&noteId=8UMVh3iv1C) gives non-thinking Qwen3-14B results including a loss on MXFP4 AIME24, 20.0 against RTN 26.7 and BF16 33.3. Offline preparation plus optimization excluding loading and packing takes 41.0 seconds versus 60.3 for SmoothQuant and 375.2 for AWQ+. These calibrated timings use 128 × 512 tokens, unlike [Appendix F's 256 × 8,192](https://openreview.net/pdf?id=DuDwRhNU6j#page=20). Within ModelOpt the WikiText-2 margin is 0.02 on Qwen3-14B and 0.39 on Llama-3.1-8B. Do not mix these with the other backend's results.

The [chair](https://openreview.net/forum?id=DuDwRhNU6j&noteId=aC7BNcJwDW) credited the additions but judged the advantage and activation mechanism insufficiently established. Keep the practical benefit of needing no input samples. Test the explanation by preserving each token’s values while randomly reassigning the extreme channels across tokens. Compare static scaling with identity under the same reconstructed weight operator, undo the coordinate change before scoring error, and record whether the gain disappears as persistence falls.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Js8N](https://openreview.net/forum?id=DuDwRhNU6j&noteId=KLLKKMr4p6) | 70 | substantive | Separates scale fitting and cache precision from the advertised comparison and responds specifically to evidence on applicability. |
| [ZxxV](https://openreview.net/forum?id=DuDwRhNU6j&noteId=aZODhJIoFl) | 70 | substantive | Checks a large-scale limit in the theorem against the frozen-code expression. The inverse term supplies a concrete countercheck. |
| [Rz6P](https://openreview.net/forum?id=DuDwRhNU6j&noteId=5JVqOil26x) | 60 | substantive | Requests a reference precision, deployment and offline cost alongside reasoning tests. Limited evidence of an independent check. |

<!-- checked pages=1-25 reviews=all discussion=all -->
