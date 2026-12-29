# μ-Zero · Zero-anchored log companding for KV cache quantization

Coverage | Paper: pp. 1–32, all extracted text including appendices and references. Figures read through captions, labels and surrounding text | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CQDc2CcjFm](https://openreview.net/pdf?id=CQDc2CcjFm) · [Accept](https://openreview.net/forum?id=CQDc2CcjFm&noteId=3r0euZzC1O)

## Why change the spacing of cache values?

The authors want an online quantizer that leaves the packed scalar cache and its per-group minimum and scale in place. [Figures 1–2 and §§3.1–3.2, pp. 4–5](https://openreview.net/pdf?id=CQDc2CcjFm#page=4) give two reasons to spend more codes near zero. A typical Qwen3-8B key group occupies seven of sixteen uniform bins at the stated 1% threshold. Query–key products also cancel. The median ratio of the absolute dot product to the sum of absolute terms was 0.18. A small absolute error can then change the sign of the logit.

[Equations 4–11, pp. 6–7](https://openreview.net/pdf?id=CQDc2CcjFm#page=6) split the integer range at the code for zero and compress magnitudes on either side using a logarithm before rounding. The choice of shape α controls a real trade-off. [Appendix C.4, pp. 18–19](https://openreview.net/pdf?id=CQDc2CcjFm#page=18) gives about 1.82 times the near-zero resolution at α = 2 and [p. 22](https://openreview.net/pdf?id=CQDc2CcjFm#page=22) gives about 1.65 times the tail step. Exact reconstruction of real zero assumes the group interval contains zero. For an entirely positive group Eq. 6 clips the anchor to the lower endpoint and Eq. 10 reconstructs the minimum there.

[Table 1, p. 8](https://openreview.net/pdf?id=CQDc2CcjFm#page=8) reports two-bit HumanEval pass@1 rising from 42.50% with KIVI to 50.67% on Qwen3-8B. [Table 13, p. 28](https://openreview.net/pdf?id=CQDc2CcjFm#page=28) shows why KIVI is a useful storage control. On the measured Llama configuration both two-bit caches cost 2.93 bits per value after overhead. Neither finding requires a large contribution from adaptation.

## How the three reviews changed the interpretation

**[YzE7](https://openreview.net/forum?id=CQDc2CcjFm&noteId=FL1M7XP7hQ)** liked the two-bit results and asked whether α actually changes, what the lookup kernel buys, whether problem-level uncertainty permits an AIME claim, and what happens to outliers and attention sinks.

- [The fixed-α comparison](https://openreview.net/forum?id=CQDc2CcjFm&noteId=5Q3MsI0iIw) found that 97.77% of two-bit RULER key choices and all value choices stayed at 2. Adaptive selection added 1.41 points with a paired 95% interval of 0.04 to 2.82. Four-bit promotion was more frequent but the gain was unresolved. The reply describes 2 as an initialization, whereas [§4.4, p. 7](https://openreview.net/pdf?id=CQDc2CcjFm#page=7) says the default two- and four-bit settings retain 2. The new trials establish what the tested policy did. They cannot retroactively identify every original run.
- [Table 16, p. 30](https://openreview.net/pdf?id=CQDc2CcjFm#page=30) shows faster query–key and slower attention–value operations. [Matched driver measurements](https://openreview.net/forum?id=CQDc2CcjFm&noteId=dly9pCySzS) retained a speed advantage but also identified different tiling, reuse and layouts. The deployed paths differ in more than the mathematical quantizer.
- [Table 10, p. 26](https://openreview.net/pdf?id=CQDc2CcjFm#page=26) reports marginal intervals on 30 AIME problems under a 16k output limit. [The new analysis](https://openreview.net/forum?id=CQDc2CcjFm&noteId=8lF18vZqCF) resampled whole problems under a **38,912-token** cap. After adjustment for seven contrasts, the three-bit advantage over TurboQuant remained positive at 0.56 to 14.17 points. The two-bit interval versus KIVI touched zero. The change in generation budget means this is a new evaluation.
- [Four-bit replay](https://openreview.net/forum?id=CQDc2CcjFm&noteId=akp3wBf9nX) found Qwen key-tail squared error 2.355 times the affine control while joint attention-output error fell to 0.697 times that control. At α = 16 the output ratio rose to 1.264. Eight prompts per model establish a useful stress test with limited coverage.

**[bxxe](https://openreview.net/forum?id=CQDc2CcjFm&noteId=V879FPgte4)** asked for the closest logarithmic baseline and a contemporary serving engine. [The composition experiment](https://openreview.net/forum?id=CQDc2CcjFm&noteId=QOf8zO2r2P) clarifies the distinction. LogQuant chooses *which tokens* retain precision. Substituting μ-Zero for its scalar rule improved two-bit RULER-16k by 7.17 points on Qwen and 29.77 on Llama. [The vLLM run](https://openreview.net/forum?id=CQDc2CcjFm&noteId=CTiqqll455) fixed persistent cache state at 12 GiB and varied admission. At 32k input and 16 clients, two-bit μ-Zero served more output tokens per second than BF16 but its 95th percentile time per output token was 218.17 versus 27.44 ms. Capacity, aggregate throughput and individual waiting time answer different questions.

**[ozpk](https://openreview.net/forum?id=CQDc2CcjFm&noteId=mpgZ1hZ4mK)** challenged missing baselines, the scope of the ranking, threshold selection, timing, values, an inequality, supported widths and uncertainty. [Expanded comparisons](https://openreview.net/forum?id=CQDc2CcjFm&noteId=vgAouom5Lj) include a small loss to LogQuant on two-bit Llama GSM8K and no WKVQuant implementation. [The authors](https://openreview.net/forum?id=CQDc2CcjFm&noteId=X7uGQOc1HQ) identify WikiText development data for threshold selection, leaving a distinction between a frozen design and adaptation on the current prompt. [Value-only replay](https://openreview.net/forum?id=CQDc2CcjFm&noteId=MivkIuhlCW) fixes attention and isolates aggregation error, consistent with [Eqs. 38–41, p. 20](https://openreview.net/pdf?id=CQDc2CcjFm#page=20). [The clarification](https://openreview.net/forum?id=CQDc2CcjFm&noteId=4eCXEAeZ1c) distinguishes algebraic bit widths from released support, which skipped five and six bits. [The reviewer withdrew two objections](https://openreview.net/forum?id=CQDc2CcjFm&noteId=V7FPJIFz2p). Table 2 contains no three-bit KIVI column, and the expression in Appendix C.3 has α divided by 1 + α on the left.

## What belongs in the textbook

The [chair](https://openreview.net/forum?id=CQDc2CcjFm&noteId=T2DonxqkAa) valued the deployable format, low-bit gains and convergent reviews. Keep the lesson in the demand chapter about resampling independent problems and add the generation cap whenever comparing runs. More broadly, a large relative logit error near zero can arise from a small denominator alone. Test whether it changes the **differences between logits** and the resulting value mixture. [Appendix B, p. 16](https://openreview.net/pdf?id=CQDc2CcjFm#page=16) reports a 38% local output-error reduction under a one-group intervention. That is stronger evidence for the quantizer than counting sign flips, while still leaving the specific role of cancellation open.

Additional thread records · [Authors 14](https://openreview.net/forum?id=CQDc2CcjFm&noteId=qRhu2L6z97) · [Authors 16](https://openreview.net/forum?id=CQDc2CcjFm&noteId=YW0wLWYr75) · [Authors 17](https://openreview.net/forum?id=CQDc2CcjFm&noteId=xfTzd8KjiA) · [Authors 18](https://openreview.net/forum?id=CQDc2CcjFm&noteId=s3oGDHk2Sm)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [YzE7](https://openreview.net/forum?id=CQDc2CcjFm&noteId=FL1M7XP7hQ) | 60 | substantive | Asks whether the parameter actually moves and connects uncertainty to the number of benchmark problems. |
| [bxxe](https://openreview.net/forum?id=CQDc2CcjFm&noteId=V879FPgte4) | 60 | substantive | Identifies the closest logarithmic competitor and a modern serving comparison. The measured impact comes from the response. |
| [ozpk](https://openreview.net/forum?id=CQDc2CcjFm&noteId=mpgZ1hZ4mK) | 70 | substantive | Cross-checks the inequality and supported widths alongside the timing claim and updates after the clarifications. |

<!-- checked pages=1-32 reviews=all discussion=all -->
