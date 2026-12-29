# JoLT — Near-Lossless KV Cache Compression via Joint Rank-Bit Allocation

Coverage | Paper: pp. 1–21, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · EpP44Vczot](https://openreview.net/pdf?id=EpP44Vczot) · [Reject](https://openreview.net/forum?id=EpP44Vczot&noteId=kpg3Ukro9c)

## Which freedom buys quality?

A precomputed attention cache can spend each byte in two ways. Store structure shared by many tokens in higher rank factors, or represent what they miss with a few more bits per element. JoLT asks whether a common budget can let different layer groups, keys and values make different choices. [Section 3, pp. 3–5](https://openreview.net/pdf?id=EpP44Vczot#page=3) groups layers by overlap between successive pre-RoPE key subspaces. Partial Tucker reduces token and feature dimensions, preserving head and layer indices. A rotation makes the residual more amenable to scalar quantization. One FP32 scale per row adds 32/d bits per element. At head dimension 128 even a four-bit residual alone costs 4.25 bits, already over a 4× BF16 target.

[Equations 1–4](https://openreview.net/pdf?id=EpP44Vczot#page=4) price the discarded Frobenius energy times a fitted bit-dependent error. A shared Lagrange multiplier sets the price of bytes. The two ranks interact in the core size, so the per-cell search is greedy. A richer menu can lower this approximate objective while damaging model outputs. FlashJoLT further limits the token rank in a randomized decomposition of the completed prefill. Newly decoded tokens form a dense tail.

[Tables 1–2, p. 7](https://openreview.net/pdf?id=EpP44Vczot#page=7) show a narrow win. Exact JoLT has very small perplexity drift at 2–3× across five models, with different corpora or seed counts in some rows. In the 150-chunk Mistral comparison at 3×, exact and FlashJoLT drift by 0.04% and 0.38%. At 4× exact drifts by 5.65% against 0.28% for TurboQuant at 3.82×. [Tables 7–10](https://openreview.net/pdf?id=EpP44Vczot#page=16) add reasoning and retrieval. A 3× Mistral GSM8K difference of −1.21 points with an interval from −2.65 to +0.15 allows a meaningful loss. The four-task 64K RULER score of 90.87 versus 90.97 is encouraging. Keep this separate from the different score series reported in discussion.

## Three tests prompted by review

* [5B4F](https://openreview.net/forum?id=EpP44Vczot&noteId=EAJ84heh1r) valued the residual ablation and fused implementation but identified the missing control. [Tables 11–13](https://openreview.net/pdf?id=EpP44Vczot#page=18) compare sharing a budget between K and V against giving each its own. Both can adapt ranks **and** bits. Freeze residual precision while keeping rank selection adaptive. In the [reply](https://openreview.net/forum?id=EpP44Vczot&noteId=ANg2edJg2Z), fixed two-bit loses at 3× (6.685 versus 6.539 perplexity) yet wins at 4× (6.719 versus 6.940) and 5×. The solver often drops the key residual entirely. Excluding zero from the menu reportedly wins at 4–5× and ties at 3×. That is a repair motivated by these outcomes, still needing a held-out test. The reply also distinguishes peak and resident memory, reporting close to target resident savings at 32K.
* [RjYB](https://openreview.net/forum?id=EpP44Vczot&noteId=h1Vz7HV0Jp) challenged the speed comparison, modified baselines in [Appendix E](https://openreview.net/pdf?id=EpP44Vczot#page=19), narrow competitive range and global prefill dependence. The [response](https://openreview.net/forum?id=EpP44Vczot&noteId=mNPBFzy87n) restores released Palu with latent quantization. JoLT ties at 2×, leads at 3× and loses at 4×. The authors withdraw the larger claim and make no claim against published ReCalKV. Int8 and FP8 already match 2× quality. [Section 4.5](https://openreview.net/pdf?id=EpP44Vczot#page=9) mixes a one-layer 7.5–65.9× slowdown with an end-to-end path including compression and repeated dense reconstruction. Whole-model fused 32K decode in the reply takes 1.8× and 2.9× dense time. RoPE requires rebuilding keys per tile. Loading once and rebuilding for dense decode changes the economics. Estimated reuse thresholds for 2× and 3× are 15 and 12 versus recomputing prefill, 62 and 30 versus loading dense caches.
* [PU3B](https://openreview.net/forum?id=EpP44Vczot&noteId=AxP9w5ZwMr) wanted accuracy against actual alternatives, eviction and saturated serving. The [response](https://openreview.net/forum?id=EpP44Vczot&noteId=O7wx2qMWas) adds LongBench and RULER comparisons. At 64K near 4×, JoLT scores 88.7 versus 89.3 dense and 84.6 int4. At equal stored bytes KVzip wins the 2× and 3× RULER comparison, potentially by discarding distractors. No LongBench eviction run is supplied. Fitting 45 or 62 sequences instead of 23 at 8K coincides with aggregate throughput falling from 192 to 50 or 43 tokens/s. The [revision inventory](https://openreview.net/forum?id=EpP44Vczot&noteId=lrqv0cTzMg) extends beyond the archived manuscript. The [chair](https://openreview.net/forum?id=EpP44Vczot&noteId=XWug70ew2J) credits the corrections while treating the resulting serving niche as a substantial restriction.

## A transferable diagnostic

[Appendix A, p. 14](https://openreview.net/pdf?id=EpP44Vczot#page=14) contains a second intervention. At 4× on LLaMA-2-13B, exact decomposition costs 26.47% perplexity drift, FlashJoLT 14.21%, and **exact with the same rank cap** 14.46%. The cap moves bytes from key factors to residuals despite similar rounded reconstruction errors. Before celebrating a better optimizer, force its cheaper rival's constraint on it. Record which cells change, key-logit error and final quality at matched bytes. A constrained win challenges the allocation proxy while preserving the case for a hybrid representation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PU3B](https://openreview.net/forum?id=EpP44Vczot&noteId=AxP9w5ZwMr) | 60 | substantive | Asks whether the method beats eviction and existing alternatives under saturated serving. No reproduced run. |
| [5B4F](https://openreview.net/forum?id=EpP44Vczot&noteId=EAJ84heh1r) | 70 | substantive | Notices that comparing a shared K/V budget with one-sided allocations leaves the residual intervention unidentified. |
| [RjYB](https://openreview.net/forum?id=EpP44Vczot&noteId=h1Vz7HV0Jp) | 70 | substantive | Spots modified competitors in the appendix and the reliance on the entire prefill. Both alter what the speed comparison establishes. |

<!-- checked pages=1-21 reviews=all discussion=all -->
