# EntroPack — Fast and Accurate Entropy-Coded Weight Compression at Arbitrary Bitrates

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and three reviewer follow-ups, chair report and decision. The 20-page archive contains the original evaluation. Revised tables are available only to the extent described in the notes

[Manuscript](https://openreview.net/pdf?id=WNTHArc3s0#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=WNTHArc3s0) · [Chair](https://openreview.net/forum?id=WNTHArc3s0&noteId=Q48LkbiiPb) · [Reject](https://openreview.net/forum?id=WNTHArc3s0&noteId=ishht3u1h0)

## Three different meanings of fast

EntroPack aims to hit storage budgets between fixed-width choices without activation calibration. It normalizes rows, quantizes eight weights jointly on the E₈ lattice, exploits a parity constraint and codes coordinates conditional on which of two lattice subsets a point occupies. It estimates stored size on sampled rows before encoding the full tensor. Independent tiles allow parallel entropy decoding, numerical reconstruction and rescaling in a single GPU kernel. The following matrix multiply still reads a materialized dense tensor (pp. 3–7, 19–20).

On Z-Image-Turbo the original implementation converts linear weights in 3.5 seconds versus 33.2 for HRTN, 34.2 for HyperQuant and 0.1 for NF4. At 4.02 stored bits per weight, its weight error is 7.18% versus NF4’s 9.41% at 4.50 bits. But denoising takes 544.7 ms per step versus 518.2 for NF4 and 505.7 for BF16 (Table 1, p. 9). Encoding a checkpoint, reconstructing a layer and completing a request impose different costs.

## What changed when reviewers asked for attribution

[1LBL](https://openreview.net/forum?id=WNTHArc3s0&noteId=IjBvF8YvW0) requests exact coding during rate search, component ablations, documented samples, broader models and comparisons grouped by achieved rate. The [revised implementation](https://openreview.net/forum?id=WNTHArc3s0&noteId=wbhXVs34vp) changes the timing baseline. In the [new ablation](https://openreview.net/forum?id=WNTHArc3s0&noteId=JNcUkQrFkT), full coding costs 6.18 seconds at 4.0000 bits, estimated full-matrix search 2.74 at 4.0178 and sampled estimation 1.12 at 4.0237. Optional row refinement trims error from 7.1834% to 7.0668% at the same rate but takes 8.14 seconds. The [state-size argument](https://openreview.net/forum?id=WNTHArc3s0&noteId=cibfS8oytY) bounds retained information under a model. It offers no hard guarantee of meeting an actual byte cap. [1LBL raises soundness to 3 and overall to 2](https://openreview.net/forum?id=WNTHArc3s0&noteId=JWey6Li2cz), still questioning complexity and transferable insight. The [authors defend the combined gains](https://openreview.net/forum?id=WNTHArc3s0&noteId=RPO2yG9HDA).

[Zx6n](https://openreview.net/forum?id=WNTHArc3s0&noteId=M2QJz80mBL) asks for matched rates, peak memory including dense buffers, fusion controls and perceptual evaluation beyond six matched image pairs (p. 13). The [reply](https://openreview.net/forum?id=WNTHArc3s0&noteId=fm9uvwsQBv) reports rematched entropy baselines, around threefold faster reconstruction from fusion and broader quality tests. [Zx6n moves to weak accept](https://openreview.net/forum?id=WNTHArc3s0&noteId=lvSxAMiQk2). [KE6U](https://openreview.net/forum?id=WNTHArc3s0&noteId=G7YNHn985s) also requests task outcomes and challenges the eight-position decode timing, which assumes full draft acceptance yet rises from 155.1 to 272.8 ms (pp. 9, 14). The [authors](https://openreview.net/forum?id=WNTHArc3s0&noteId=HpQSUvmp96) report 6,472 generated images per evaluation row and new language tasks. Their [latency breakdown](https://openreview.net/forum?id=WNTHArc3s0&noteId=5VQQbtNaSC) estimates roughly 104 ms of weight reconstruction per Qwen forward pass at four bits. [KE6U keeps the rating](https://openreview.net/forum?id=WNTHArc3s0&noteId=fthpC3foES).

## Separate what each component buys

The [chair](https://openreview.net/forum?id=WNTHArc3s0&noteId=Q48LkbiiPb) credits two upward moves but recommends [rejection](https://openreview.net/forum?id=WNTHArc3s0&noteId=ishht3u1h0). The strongest claims concern compression fidelity and coding speed in workloads with enough computation to share reconstruction costs. The chair’s doubts about small accuracy effects should be applied component by component. At fixed lattice points parity reduction saves 0.13 bits and conditional tables just 0.01 on the four-bit reference layer (Table 4, p. 15). At nearly equal achieved rate, dropping parity reduction instead raises error from 7.18% to 7.82% in the revised comparison. Both experiments are useful. One prices the code for a given reconstruction. The other asks how much quality the saved space can buy. Search should then be judged by conversion time and budget misses, fusion by throughput and reuse, and the complete method by task quality at the deployment limit.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1LBL](https://openreview.net/forum?id=WNTHArc3s0&noteId=IjBvF8YvW0) | 70 | substantive | Separates achieved coding rate from the target and revisits how much general knowledge the corrected evaluation establishes. |
| [Zx6n](https://openreview.net/forum?id=WNTHArc3s0&noteId=M2QJz80mBL) | 70 | substantive | Checks dense-buffer overhead and matched rate, then revises the evaluation after more perceptual evidence. |
| [KE6U](https://openreview.net/forum?id=WNTHArc3s0&noteId=G7YNHn985s) | 70 | substantive | Identifies a full-acceptance assumption in the eight-position timing and asks for downstream outcomes. The acknowledgment itself is brief. |

<!-- checked pages=1-20 reviews=all discussion=all -->
