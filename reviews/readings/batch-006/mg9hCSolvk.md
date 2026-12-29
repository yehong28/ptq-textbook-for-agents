# D-Quant — Driftable Entropy Coding for KV Cache Quantization

Coverage | Paper: pp. 1–15, all extracted text including references and appendices. No author rebuttal text is archived | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mg9hCSolvk](https://openreview.net/pdf?id=mg9hCSolvk) · [Reject](https://openreview.net/forum?id=mg9hCSolvk&noteId=8gnnvIO61F)

## Separate the alphabet, the container and the service

A wider alphabet can improve reconstruction at a fixed *average* rate when its most frequent symbols are cheap. A GPU attention kernel also wants to know where token t begins. [§§3–4](https://openreview.net/pdf?id=mg9hCSolvk#page=4) use Hadamard rotation and key mean removal to make a shared probability model plausible. Each token’s keys and values get separate fixed-size containers. If nearest assignments cost too much, increase a penalty on symbol length so a few values move to cheaper alternatives. [Algorithm 1](https://openreview.net/pdf?id=mg9hCSolvk#page=13) bisects in log space, refits the affine grid, rounds its parameters to FP16, then repeats assignment. The decoding kernel consumes levels inside the contraction.

This permits eight key and six value levels with 331- and 231-byte payloads over 1,024 values per role [§5.1](https://openreview.net/pdf?id=mg9hCSolvk#page=7). The two containers alone cost about 2.20 bits per value. A complete comparison also needs affine metadata, windowed key means, alignment and the recent BF16 region. [Fig. 6](https://openreview.net/pdf?id=mg9hCSolvk#page=15) finds roughly 0.75% of key symbols and 5% of value symbols change on the sampled layers. Small average changes leave open the worst-case fit of a stream.

## What each reviewer wanted the comparison to prove

- [E5Kc](https://openreview.net/forum?id=mg9hCSolvk&noteId=A9lSChBYIF) valued the algorithm and actual kernels but identified a missing test of their central justification. Compare the same entropy coder with variable and fixed-size records, then compare decoding throughput to KIVI or a similar compressed method. The [reported 563.6 versus 159.5 tokens/s](https://openreview.net/pdf?id=mg9hCSolvk#page=9) are at each system's own largest batch. That supports an aggregate capacity benefit under memory pressure. The authors also report slower small-batch decoding.
- [FBiD](https://openreview.net/forum?id=mg9hCSolvk&noteId=iGpVvbj767) found the analytic model persuasive, particularly the small excess coding rates, but wanted the other end of the pipeline. Measure prefill encoding, incremental cost versus affine INT2 and time to first token at 64K and 128K. Clarify adaptation to grouped or shared keys. The [kernel](https://openreview.net/pdf?id=mg9hCSolvk#page=7) encodes across stored KV heads. Holding query count fixed while reducing KV heads changes how many symbols amortize each stream’s overhead.
- [Jwh6](https://openreview.net/forum?id=mg9hCSolvk&noteId=POYh4J9jTf) praised [Appendix B](https://openreview.net/pdf?id=mg9hCSolvk#page=14), which holds preprocessing, grouping, refitting and nominal storage fixed. On 27 documents per model, the fixed-width comparator loses every paired KL comparison. Its geometric mean ratios are 2.26 and 2.00. That tests representation value against a six/three-level alternative. It does not isolate the regular layout. The reviewer requested positioning against TurboQuant and KVComp, actual rANS length accounting, overflow handling and stages timed. The [pseudocode](https://openreview.net/pdf?id=mg9hCSolvk#page=13) subtracts a state overhead from capacity and checks ideal log lengths. It leaves the concrete state, byte renormalization margin and fallback underspecified.

## What the archive establishes

The [chair](https://openreview.net/forum?id=mg9hCSolvk&noteId=aS0wo4KsaY) reports rebuttal experiments on prefill, a matched-rate OScaR comparison, variable-length coding and distinctions from prior work. The [Jwh6 follow-up](https://openreview.net/forum?id=mg9hCSolvk&noteId=JAZ0rTNhzr) acknowledges clarification but holds at 2 over equal-quality deployment value. The archive contains no author response text, so these reports cannot establish specific timings, numerical effects or overflow guarantees here.

## A reusable test

For layout alone, first encode **the same drifted symbols** in either padded slots or concatenated streams with offsets and replay the same queries. This fixes distortion while measuring addressing, wasted capacity and decoder time. Next permit variable lengths without drift, charge all offset bytes and measure quality regained. Finally tune a fused fixed-width baseline to the same quality on held-out documents and compare throughput under one memory and latency budget. A matched-byte win can survive even if the matched-quality speed claim fails.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [E5Kc](https://openreview.net/forum?id=mg9hCSolvk&noteId=A9lSChBYIF) | 70 | substantive | Fixes the entropy coder to isolate the benefit of changing drift. This targets the proposed mechanism directly. |
| [FBiD](https://openreview.net/forum?id=mg9hCSolvk&noteId=iGpVvbj767) | 60 | substantive | Separates the rate model from prefill encoding and incremental execution. No independent performance measurement. |
| [Jwh6](https://openreview.net/forum?id=mg9hCSolvk&noteId=POYh4J9jTf) | 70 | substantive | Credits the matched appendix control and revisits whether quality remains matched when judging practical speed. |

<!-- checked pages=1-15 reviews=all discussion=all -->
