# SQ-format — A Unified Sparse-Quantized Hardware-friendly Data Format for Large Language Models

Coverage | Paper: pp. 1–17, all extracted text including references, through Appendix F in revised text. Some table columns and plot labels scrambled | Reviews: 4/4 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · MPybJCVrgc](https://openreview.net/pdf?id=MPybJCVrgc) · [Reject](https://openreview.net/forum?id=MPybJCVrgc&noteId=PkKvJgf133)

## Which configuration owns the speedup?

SQ-format assigns a fixed number of high-precision entries per bank of one operand. Weights use a dense low-bit array with reserved markers and a packed high-bit side array. Activations can instead be divided into two disjoint streams using a fixed channel mask learned from activation and weight statistics [pp. 3–5](https://openreview.net/pdf?id=MPybJCVrgc#page=3). These have different bit costs. With 8/4 precision and a quarter high, the weight format uses 4 + 8/4 = 6 payload bits per element, the activation split 4 × 0.75 + 8 × 0.25 = 5 [p. 6](https://openreview.net/pdf?id=MPybJCVrgc#page=6). Scales and physical alignment remain separate.

[Table 1, p. 7](https://openreview.net/pdf?id=MPybJCVrgc#page=7) labels activation results as simulated dynamic selection. Current GPU prefill times apply to static selection. The weight path requires new hardware. A configuration can be excellent on one axis and supply no measurement on the other.

## What each reviewer elicited

- [CDnV, 2](https://openreview.net/forum?id=MPybJCVrgc&noteId=lgWEYZhXvZ) asked for a paired frontier, distinction from SpQR and QUIK, both operands, and smaller-bank behavior. [Structured quotas and synthesis](https://openreview.net/forum?id=MPybJCVrgc&noteId=EcP9SGff31), [static prefill](https://openreview.net/forum?id=MPybJCVrgc&noteId=M7vE1DlhLT) and [control-flow discussion](https://openreview.net/forum?id=MPybJCVrgc&noteId=DwCL99fTuD) establish a plausible scheduling distinction and explain why two masks complicate routing. Finer scales may explain smaller-bank wins. The most generative question remains open. Why spend precision on a sensitive value already exactly representable? Measure the drop in weighted error from upgrading each candidate, including the effect on the remaining low-bit scale. Compare selected sets against importance-only ranking at identical quotas.
- [3cJk, 4](https://openreview.net/forum?id=MPybJCVrgc&noteId=usZNlQ1493) challenged SpinQuant reproduction, missing code, memory, latency and floating-point support. [Baseline and profiling response](https://openreview.net/forum?id=MPybJCVrgc&noteId=Xk1BfjWFAb) hypothesizes raw versus normalized accuracy for OBQA 56.4 versus 44.4. Recompute both on the same predictions. [FP8/FP4 DeepSeek-R1](https://openreview.net/forum?id=MPybJCVrgc&noteId=dzz4brUPjC) broadens accuracy evidence. The [reviewer retained 4](https://openreview.net/forum?id=MPybJCVrgc&noteId=Bq8wa66ouR). The [second response](https://openreview.net/forum?id=MPybJCVrgc&noteId=BJ3LHqbRHa) specifies bank size 64, still without GPU model and workload shape.
- [Bt9D, 6](https://openreview.net/forum?id=MPybJCVrgc&noteId=qCaWkzi2Dc) asked about extreme precision, masks, deployment and portability. [Lower-bit tests and calibration](https://openreview.net/forum?id=MPybJCVrgc&noteId=w8qnu9tgYZ) show failure at some INT2 settings and relative stability across sample counts. [Static masks](https://openreview.net/forum?id=MPybJCVrgc&noteId=jjS7sdRXUw) cost a reported 5.94 MB on Llama-3-70B. A mapping argument leaves non-GPU speed open.
- [eKea, 4](https://openreview.net/forum?id=MPybJCVrgc&noteId=kPJe7QyqjQ) sought the distinction from unstructured isolation, bank scaling, overhead and robustness to distribution shifts. [Layout explanation](https://openreview.net/forum?id=MPybJCVrgc&noteId=6oqlkvsz8u), [gather profile and silicon area](https://openreview.net/forum?id=MPybJCVrgc&noteId=zmApORYHHs) and [calibration timing](https://openreview.net/forum?id=MPybJCVrgc&noteId=NJeUMXB464) address different claims. A 35.8% area saving in [Table 9, p. 16](https://openreview.net/pdf?id=MPybJCVrgc#page=16) is a synthesis result for a particular unit. It supplies no energy measurement. Recalibrating 70B in 48 minutes leaves frozen-mask transfer untested.

## A reproducible audit

For Llama-3-70B at sparsity 0.75, [Table 10, p. 17](https://openreview.net/pdf?id=MPybJCVrgc#page=17) reports 608 to 389 seconds, about 1.56×. At that bank size, [Table 2, p. 8](https://openreview.net/pdf?id=MPybJCVrgc#page=8) gives static GSM8k 76.49 and AGIEval 43.10, mean 59.80. The [response’s paired row](https://openreview.net/forum?id=MPybJCVrgc&noteId=BJ3LHqbRHa) instead reports 61.08. Ask for the precise checkpoint, selection rule and averaging script behind each point. Even the response trades some accuracy for speed relative to W4A8. An intermediate operating point can be useful without dominating either endpoint. Report decode separately. The [revision](https://openreview.net/forum?id=MPybJCVrgc&noteId=SVYajvkpTB) and [summary](https://openreview.net/forum?id=MPybJCVrgc&noteId=4Ewaw1fNEv) emphasize implementation evidence. The [chair](https://openreview.net/forum?id=MPybJCVrgc&noteId=vx8vD3Asrh) still centered novelty. [Appendix F](https://openreview.net/pdf?id=MPybJCVrgc#page=17) discloses LLM polishing of manuscript prose.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer CDnV](https://openreview.net/forum?id=MPybJCVrgc&noteId=lgWEYZhXvZ) | 70 | substantive | Proposes a specific counterexample to sensitivity-only allocation and requests the matched frontier. Gives no direct baseline implementation test. |
| [Reviewer 3cJk](https://openreview.net/forum?id=MPybJCVrgc&noteId=usZNlQ1493) | 60 | mixed | Checks baseline consistency and follows up on speedup configuration. Prefers copying prior numbers without establishing metric equivalence. |
| [Reviewer Bt9D](https://openreview.net/forum?id=MPybJCVrgc&noteId=qCaWkzi2Dc) | 50 | mixed | Flags mask cost and portability. Overlooks existing low-bit exploration and supplies no targeted benchmark. |
| [Reviewer eKea](https://openreview.net/forum?id=MPybJCVrgc&noteId=kPJe7QyqjQ) | 60 | substantive | Distinguishes fixed bank layout from outlier isolation and asks for domain shift and bandwidth. Does not specify a concrete transfer pair. |

<!-- checked pages=1-17 reviews=all discussion=all -->
