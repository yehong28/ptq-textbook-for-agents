# BitLadder — Bit-Level Selective Loading of the KV Cache for Efficient Long-Context LLM Inference

Coverage | Paper: pp. 1–20, all extracted text including references and appendices. The rebuttal mentioned by the chair is absent from the archived notes | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · jdbTopkRnn](https://openreview.net/pdf?id=jdbTopkRnn) · [Reject](https://openreview.net/forum?id=jdbTopkRnn&noteId=cDZa2tUugr)

## What the system buys by keeping more than it reads

[Figure 2, p. 3](https://openreview.net/pdf?id=jdbTopkRnn#page=3) motivates graded loading. Some queries redistribute considerable attention mass in a single step. A skipped token may need full stored precision later. [Algorithm 1 and §§3.2–3.4, pp. 4–7](https://openreview.net/pdf?id=jdbTopkRnn#page=4) store every element at eight bits. A four-bit quantized mean key summarizes each 16-token block. Query heads sharing a KV head average their proxy distributions. Three cumulative mass thresholds assign whole blocks 8, 4, 2 or 0 loaded bits. This is a reversible decision at each step.

Two parts of the contribution can stand independently of the ranking rule. [Appendix B, pp. 14–16](https://openreview.net/pdf?id=jdbTopkRnn#page=15) explains how equal-width bins, saturation at the upper endpoint and midpoint reconstruction make right-shifting exactly match encoding directly at the lower width. Averaging the parent **bin centers** gives the coarse center. This does not establish unbiased error for a nonuniform population. [Appendix C, pp. 16–18](https://openreview.net/pdf?id=jdbTopkRnn#page=17) maps the 2+2+4 planes to GPU operand fragments, reducing the counted shifts and Boolean instructions from 64 to 18 per 16 four-bit elements. The system implements selective reads without repeatedly recoding old entries.

## Three different ways to lose the comparison

The archive contains three reviews, the chair report and decision. The chair describes a rebuttal missing from the archive. All added experiments and rebuttal numbers below are **chair-reported**, with no direct author text available to verify protocols.

- [33Sg](https://openreview.net/forum?id=jdbTopkRnn&noteId=0l9Aanx1HK) credited the actual implementation and latency breakdown. They asked when a low-bit block mean or an average across query heads underspends on an important block, how sensitivity changes with thresholds and whether larger architectures preserve speed. [Table 2, p. 8](https://openreview.net/pdf?id=jdbTopkRnn#page=8) varies summary bits and block size. That is a useful stress test. It leaves open which errors matter. [The chair](https://openreview.net/forum?id=jdbTopkRnn&noteId=id1kCaSZHi) mentions added allocation errors, grouped-head overlap analysis and an 80B MoE. Average error alone cannot price a rare, severe miss. Compare exact per-head, exact shared-block and estimated shared-block assignments at the same number of bytes. Measure output changes from repairing a missed block by demoting an equal-cost donor.
- [vMs9](https://openreview.net/forum?id=jdbTopkRnn&noteId=B1z4eIHWrc) liked the synthesis of sparsity and quantization but asked for KIVI, Twilight, INT4 and alternative four-bit formats, plus prefill costs. The [chair](https://openreview.net/forum?id=jdbTopkRnn&noteId=id1kCaSZHi) reports added LongBench-v2 tests with the first three. Standard INT4 scores **30.40 versus 26.40** on DeepSeek-R1-Distill-Llama-8B and does especially well on code repositories. This changes the quality comparison. Without paired traffic and latency it cannot establish whether INT4 dominates the entire trade-off.
- [dwyT](https://openreview.net/forum?id=jdbTopkRnn&noteId=xGKuBl5oDj) requested a needle-retrieval test, more quantizers and time to first token. They also raised RDKV and adaptivekv. [The chair](https://openreview.net/forum?id=jdbTopkRnn&noteId=id1kCaSZHi) confirms added retrieval evaluation and leaves differentiation in question. A meaningful priority check would compare whether earlier methods can re-promote previously skipped entries without re-encoding, then separate this capability from the packing contribution. The record supplies no prefill timing or decisive priority comparison.

## What to carry into another systems paper

[Figure 7, p. 9](https://openreview.net/pdf?id=jdbTopkRnn#page=9) ties approximately 3× attention and 1.3× time-per-output-token speedups at roughly 2.3 payload bits to MRCR requests of at least 32K tokens. [Table 1, p. 7](https://openreview.net/pdf?id=jdbTopkRnn#page=7) shows different operating points. Qwen reasoning averages 61.41 versus dense 70.99. Preserve that distinction when reporting accuracy parity. [Appendix A, pp. 13–14](https://openreview.net/pdf?id=jdbTopkRnn#page=14) excludes metadata and summary reads from payload, with summaries alone adding 0.125 bits per cached element for full blocks. Report stored bytes, physical bytes read, prefill time and decoding time separately. Given extra prefill cost Δ and per-token saving δ, requests need more than Δ/δ generated tokens to win on latency when δ is positive. This is the missing comparison for short answers to long prompts.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [33Sg](https://openreview.net/forum?id=jdbTopkRnn&noteId=0l9Aanx1HK) | 70 | substantive | Traces information lost by averaging across heads and asks for an exact-attention allocation to measure the consequence. |
| [vMs9](https://openreview.net/forum?id=jdbTopkRnn&noteId=B1z4eIHWrc) | 60 | substantive | Identifies relevant sparse and cache competitors and asks for prefill cost. The response is limited to chair reporting here. |
| [dwyT](https://openreview.net/forum?id=jdbTopkRnn&noteId=xGKuBl5oDj) | 50 | substantive | Requests concrete retrieval and first-token measurements, though the list alone gives little evidence of independent verification. |

<!-- checked pages=1-20 reviews=all discussion=all -->
