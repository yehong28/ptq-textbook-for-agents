# ROKI: RoPE-Aware KV Cache Quantization via Isofrequency Grouping
Coverage | Paper: archived extracted text pp. 1–27 of 27 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=sUzaZTsvLQ) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=JNrcUNoQDR)

## Buy a symmetry by changing the position encoding

[Sections 2–3](https://openreview.net/pdf?id=sUzaZTsvLQ#page=3) start with the obstruction. Pair rotation preserves a large key pair's norm. Shrinking that pair reciprocally enlarges its query and amplifies residual error. Group nearby low-frequency pairs under an outlier seed frequency and the exact orthogonal symmetry of that modified operator expands from m independent angles to a unitary group with m² degrees of freedom, as derived in [Appendix D](https://openreview.net/pdf?id=sUzaZTsvLQ#page=23). Changing frequencies itself perturbs relative phase in proportion to distance. The reference in Equation 5 remains the native model so both costs count.

[Appendix F and Algorithm 1](https://openreview.net/pdf?id=sUzaZTsvLQ#page=25) use greedy random unitary trials from 2K to 128K, then learn rotations, rank transformed pairs by mean squared QK contribution, permute frequencies consistently into K2/4 blocks and learn reciprocal scales. V is 3-bit. [Table 10](https://openreview.net/pdf?id=sUzaZTsvLQ#page=18) fixes native layer inputs and excludes permutation. Qwen3-8B quantized error reductions shrink from 21.46% at 2K to 10.59% at 128K. [Table 13](https://openreview.net/pdf?id=sUzaZTsvLQ#page=20) isolates tying in FP16, nearly unchanged perplexity despite measurable error. The [p.10 disclosure](https://openreview.net/pdf?id=sUzaZTsvLQ#page=10) includes AI-assisted ideation, experimental design brainstorming, math review, literature search and drafting, with author verification.

## The architecture check changes the claim

- [vZu2](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=F3XEBGTOSN) noticed that Equation 23 skips learned per-head Q/K RMSNorm on Qwen3. Moving a general scaled transform ahead of the denominator changes the denominator. The [reply](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=tzmQbbAqlp) preserves original projection norms, composing gains and transformations **inside the RMSNorm kernel**. Across 36 layers the measured increase was 1.30 μs. Direct projection folding applies on Llama. The requested missing cell in [Table 5](https://openreview.net/pdf?id=sUzaZTsvLQ#page=8) also matters. Pair-wise plus permutation gives 7.35 PPL, beating ICE alone at 7.36. ICE plus permutation reaches 7.31 and reduces MSE 15.78% vs matched permutation.
- [aNmx](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=MTX99WFjgW) wanted positional testing at the length where reported benefits narrow and timing for closest alternatives. The [answer](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=d8zkT5RWZ6) extends Qwen retrieval to 128K. Native and tied-only accuracy both average 70%, full ROKI scores 60%, KIVI 53.3%, Block-GTQ 43.3%. Equality of aggregates leaves possible insertion-depth differences. Revised Figure 11 is outside the archived [Figure 10](https://openreview.net/pdf?id=sUzaZTsvLQ#page=24) evidence.
- [D5dx](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=q6WUQHkF05) requested preparation time by stage and larger batches. [Authors](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=0xnEBt7wxP) give 55m03s to 2h18m18s on eight 3090s, excluding reference generation. At 16K and batch eight, ROKI takes 41.71 ms per step vs 41.58 FPTQuant and 41.74 QServe. At 128K batch one their 40.01 ms/token differs slightly from [Figure 4 text](https://openreview.net/pdf?id=sUzaZTsvLQ#page=9) at 40.52. Both runs support speed relative to selected implementations.

The [rebuttal summary](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=hoWEBPsW5U) now describes integration into existing operations. The [chair](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=tXqhTSSosE) reports vZu2 raised the score and calls for scoped timing and matched memory. [Table 16](https://openreview.net/pdf?id=sUzaZTsvLQ#page=27) puts ROKI at 3.549 effective bits with 128 recent FP16 tokens vs 3.423 Block-GTQ and 4.047 KIVI. Teach the extra symmetry as a quality lever within a fast execution class. The 4.22× comparison cannot identify the latency effect of tying.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [D5dx](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=q6WUQHkF05) | 60 | substantive | Identifies two excluded foldable baselines and demands timing by preparation stage. Reference generation remains outside totals. |
| [vZu2](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=F3XEBGTOSN) | 70 | substantive | Traces an omitted normalization operation through folding and identifies the missing permutation control. Chair reports a reassessment. |
| [aNmx](https://openreview.net/forum?id=sUzaZTsvLQ&noteId=MTX99WFjgW) | 60 | substantive | Connects narrowing relative error to missing task evidence at 128K. Retrieval addresses only one positional behavior. |

<!-- checked pages=1-27 reviews=all discussion=all -->
