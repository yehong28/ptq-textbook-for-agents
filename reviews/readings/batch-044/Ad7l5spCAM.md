# Post-Training Quantization via Residual Truncation and Zero Suppression for Diffusion Models

Coverage | Paper: pp. 1–15, all extracted text including references, through Appendix D and Tables 7–8. Referenced Appendix F is absent. Figure 4 bar heights are unavailable as extracted text | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · Ad7l5spCAM](https://openreview.net/pdf?id=Ad7l5spCAM) · [Reject](https://openreview.net/forum?id=Ad7l5spCAM&noteId=aPq8vi5XYn)

## Which part of the arithmetic is new?

QuaRTZ aims to retain fine texture by giving small diffusion activations more precision while preserving the rough magnitude of outliers. For the symmetric case in [Appendix A, pp. 11–12](https://openreview.net/pdf?id=Ad7l5spCAM#page=11), let j be the rounded INT8 index. Take the bit length of the bitwise OR of subgroup magnitudes. Subtract three and clamp below at zero to get the shift f. The OR and the maximum have the same highest set bit. Each magnitude becomes floor(|j| / 2^f), with sign retained. The reconstructed grid spacing is s₈ × 2^f. [Section 3, pp. 3–4](https://openreview.net/pdf?id=Ad7l5spCAM#page=3).

This is a shared power-of-two multiplier on a linear grid. It does not imply identical assignments to a one-step nearest quantizer. With s₈ = 1 and a group maximum of 31, f = 2. Truncation gives 28 for 31, while rounding to the nearest representable multiple of four with the same saturated top code also gives 28. At 23 the same operators give 20 and 24. Compare both grid and assignment. [Equation 1, p. 3](https://openreview.net/pdf?id=Ad7l5spCAM#page=3) also needs its signed clamp reconciled with the zero-point convention.

## The reviewer who kept simplifying the comparator

* [dbzA](https://openreview.net/forum?id=Ad7l5spCAM&noteId=r6gTno43Su) starts positive and asks what is measured against SVDQuant and power-of-two block formats. The [initial defense](https://openreview.net/forum?id=Ad7l5spCAM&noteId=OfcV1rhR3I) emphasizes integer compression and [adds MMLU evidence](https://openreview.net/forum?id=Ad7l5spCAM&noteId=X6p89bjxUv), 53.02 versus SpinQuant 52.28 at W4A4KV4. The [first follow-up](https://openreview.net/forum?id=Ad7l5spCAM&noteId=GM5Y1qMcYl) asks for a matched dynamic subgroup baseline. The [reply](https://openreview.net/forum?id=Ad7l5spCAM&noteId=zd6fYAPZ1C) supplies the linear grid above, distinguishes NF4 from NVFP4 and acknowledges separate kernels. In a [second follow-up](https://openreview.net/forum?id=Ad7l5spCAM&noteId=rB4Z1tqn8M) the reviewer grants the edge deployment advantage, then proposes keeping the same upstream scale and applying local power-of-two INT4. The [last answer](https://openreview.net/forum?id=Ad7l5spCAM&noteId=8FVSHzUcEP) still conflates power-of-two scaling of integers with logarithmic within-block spacing. It acknowledges no native FP4 timings. The [author summary](https://openreview.net/forum?id=Ad7l5spCAM&noteId=Sq43QqyqAn) overstates agreement. The [chair](https://openreview.net/forum?id=Ad7l5spCAM&noteId=8FvCJ8QVn7) recognizes the unresolved follow-ups.
* [SESg](https://openreview.net/forum?id=Ad7l5spCAM&noteId=gsTGjIOw4U) asks for encoding, decoding and direct system costs. The [reply](https://openreview.net/forum?id=Ad7l5spCAM&noteId=Vh8LaKJWKG) points to [Table 1, p. 5](https://openreview.net/pdf?id=Ad7l5spCAM#page=5) and [Figure 4, p. 6](https://openreview.net/pdf?id=Ad7l5spCAM#page=6). Table 1 gives 0.0153–0.6900 ms of overhead across shapes, without paired GEMM denominators. Figure 4's caption says single-step latency. One flag byte per 16 entries costs another 0.5 bits per activation before ordinary scales.
* [ZhN3](https://openreview.net/forum?id=Ad7l5spCAM&noteId=wVC0PhVoGe) identifies shared microexponents and distinguishes GPU measurements from accelerator estimates. The [answer](https://openreview.net/forum?id=Ad7l5spCAM&noteId=mra1iXp6ir) separates them and confirms the left shift, but the claimed percentage still needs a matched timing pair. [Tables 7–8, p. 15](https://openreview.net/pdf?id=Ad7l5spCAM#page=15) use an A6000 and Python reference despite the summary grouping them with 4090 measurements.
* [7YGF](https://openreview.net/forum?id=Ad7l5spCAM&noteId=E5z68q4Puv) flags PixArt, clarity, FP4 and execution. The [answer](https://openreview.net/forum?id=Ad7l5spCAM&noteId=nP8nsXheKo) attributes varying success to 4 versus 10 steps, whereas [p. 8](https://openreview.net/pdf?id=Ad7l5spCAM#page=8) gives PixArt 25. [Table 4, p. 7](https://openreview.net/pdf?id=Ad7l5spCAM#page=7) gives FLUX FID 6.98 versus SVDQuant 7.07 on one evaluation, but PixArt 27.89 versus 16.1. Vary steps within one checkpoint before crediting horizon.

## A counterexample before any image generation

[Theorem 1, p. 4](https://openreview.net/pdf?id=Ad7l5spCAM#page=4) claims lower actual error. Appendix A compares upper bounds. On its fixed grids s₈ = 1, s₄ = 16, put one value uniformly in [31.45, 31.49] and fifteen near zero in [−0.01, 0.01] per group. Only 1/16 of the mass has |j| ≥ 8. Both methods map the small values to zero. QuaRTZ maps the large value to 28 and direct INT4 to 32, so QuaRTZ has strictly greater absolute error. Separately, the scalar proof misses shared truncation. One 64 can force fifteen 7s to zero. Keep the empirical method, drop guaranteed dominance and measure distortion against the distribution of **group maxima**.

[Page 14](https://openreview.net/pdf?id=Ad7l5spCAM#page=14) reports ChatGPT language editing by authors. Page 6 references Appendix F, absent from this extraction.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer dbzA](https://openreview.net/forum?id=Ad7l5spCAM&noteId=r6gTno43Su) | 80 | substantive | Constructs a concrete scaling comparison, grants the hardware distinction and twice refines the comparator. Exact assignment equivalence needs a rounding convention. |
| [Reviewer SESg](https://openreview.net/forum?id=Ad7l5spCAM&noteId=gsTGjIOw4U) | 50 | mixed | Requests stage costs and deployment comparisons with clear utility, but does not check their denominators. |
| [Reviewer ZhN3](https://openreview.net/forum?id=Ad7l5spCAM&noteId=wVC0PhVoGe) | 70 | substantive | Identifies a specific microexponent precedent and the accumulator shift. Does not test the proof. |
| [Reviewer 7YGF](https://openreview.net/forum?id=Ad7l5spCAM&noteId=E5z68q4Puv) | 60 | substantive | Identifies a model-specific loss and the need for a modern hardware baseline. Does not pin down group granularity. |

<!-- checked pages=1-15 reviews=all discussion=all -->
