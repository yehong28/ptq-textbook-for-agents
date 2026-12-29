# MINE — Entropy-coded Memory-efficient Inference for Large Language Models

Coverage | Paper: pp. 1–19, all extracted text including references and Appendix A. Revised appendices cited in discussion are unavailable in this copy | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · qZ9ZyaD9zO](https://openreview.net/pdf?id=qZ9ZyaD9zO) · [Reject](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=t4t65apVgu)

## What is being accelerated?

MINE asks if entropy decoding can pay for itself when every generated token loads the weights again at batch one. It preserves the supplied checkpoint's encoded values, which may already be severely quantized. [Figures 1–2, pp. 2–4](https://openreview.net/pdf?id=qZ9ZyaD9zO#page=2) separate tuning from serving. A GPU warp decodes a tile into a fused matrix-vector product. Frequent values use tables, rare ones can enter a sparse correction stream, and chunks staged in shared memory limit costly synchronized fetches. [§4.2, pp. 5–6](https://openreview.net/pdf?id=qZ9ZyaD9zO#page=5) measures cold-cache kernels, keeps native fallbacks on the frontier and uses a multiple-choice knapsack over launches under a **weight** budget. KV cache, activations and prefill buffers still need space.

[§6 and Figure 3, pp. 7–9](https://openreview.net/pdf?id=qZ9ZyaD9zO#page=7) compare 19 Llama 3.1 8B checkpoints. For EntQuant 2.1 the fastest selection uses 2.24 bits per decoder weight on the 4060 Ti but 3.43 on the 5090. Peak gains against other ways to serve that checkpoint are 2.52× and 1.48×. [Appendix A, pp. 17–18](https://openreview.net/pdf?id=qZ9ZyaD9zO#page=17) shows what those numbers exclude. The timer differences 64- and 128-token generations after a 512-token prompt. Only the fastest selections were evaluated, and the budget script was optional. Tuning took 14.3–262.3 minutes, excluding the shared output head.

## Which parts can take credit?

[P7sV](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=iStDiea6F0) wanted the increment over dtANS and ZipServ, controlled kernel ablations, larger models and realistic requests. The [reply](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=nLZpWCzxij) reports that tuned column slicing gave the biggest improvement. Buffering and sparse escapes entered together, so the individual effects remain entangled. On Qwen3.8-27B the reported 5090 speedups are 1.87× for EntQuant 2.1 and only 1.02× for FP8. The authors chose a size where an uncompressed comparator fits. Extrapolating mixed requests from two rates leaves varying context lengths untested.

[3dYu](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=t9ykqbLM8M) asked for actual budget curves, fallback use, output-head contribution, compression ratios, larger batches and an estimate of how much competing engines themselves cost. The [response](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=rBHLltX09e) attributes 3–11% more throughput to output-head compression and reports at least 12% gains from MINE kernels on certain format/card pairs. Three competing codecs achieve 0.17–0.86× their own uncompressed stacks, even though the underlying stacks differ. Larger batches still materialize layers before GEMM. [The original BF16 prefill comparison](https://openreview.net/pdf?id=qZ9ZyaD9zO#page=8) reaches 94% of vLLM throughput on the 5090.

[pA9r](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=wh8evugyIp) credited the BF16 fit and speed results and reproducibility, then used the disclosures to reconstruct median gains near 1.11× and 1.06× among comparable checkpoints. The reviewer asked for same-build controls, per-launch usage, a formal predictor and budget objective, measured trade-offs, direct dtANS ablation and numerical checks because accumulation and activation precision can differ. [The authors](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=oTlfBs54Tn) report a slightly slower fallback-only build, budget predictions within 0.6% and 2.3%, and BF16 perplexity 7.37 for both engines with 99.9% versus 100% agreement against the reference. That supports similar behavior while allowing token differences. They updated maxima to 2.53× and 1.59× and restricted comparable two-bit speed to the 4060 Ti. The revised tables are described in replies, outside the archived PDF.

[pA9r's follow-up](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=mm7JgQrKpy) acknowledges several fixes and leans toward keeping the score. The [chair](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=bXo3qWLML2) cites limited novelty.

## Transfer to PTQ

A kernel selector can win while avoiding its own kernel. Give the baseline the same selector and change one candidate at a time. Record launch and byte shares, incremental throughput, achieved memory and actual output quality. Keep separate the questions of serving an existing checkpoint faster and choosing the best checkpoint under a quality floor.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [P7sV](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=iStDiea6F0) | 60 | substantive | Identifies competing kernel implementations and requests isolation of the new components. |
| [pA9r](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=wh8evugyIp) | 80 | substantive | Reconstructs two medians from comparable checkpoints and returns to the remaining issues in discussion. |
| [3dYu](https://openreview.net/forum?id=qZ9ZyaD9zO&noteId=t9ykqbLM8M) | 60 | substantive | Connects the fallback, output head and competing engine overhead to the measured memory budget. |

<!-- checked pages=1-19 reviews=all discussion=all -->
