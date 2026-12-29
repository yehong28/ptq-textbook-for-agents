# Rethinking the Quantization Error Lifecycle in LLMs

Coverage | Paper: pp. 1–30, all extracted text including references and appendices. Some symbols and table axes are difficult to recover | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · AWj9yXEzcr](https://openreview.net/pdf?id=AWj9yXEzcr) · [Reject](https://openreview.net/forum?id=AWj9yXEzcr&noteId=5k91B6W2fY)

## A favorable panel and an independent rejection

CARE-Q asks whether the code assigned to a weight should depend on the residual left after the best possible correction to future columns. [Equations 3–10, pp. 3–4](https://openreview.net/pdf?id=AWj9yXEzcr#page=3) fix the current working state, quantize one column and optimize the remaining weights continuously. [Appendix A.1, p. 13](https://openreview.net/pdf?id=AWj9yXEzcr#page=13) projects away the span of the future inputs. For current input component u orthogonal to that span and residual R, the shifted nearest-code target is w − s*, where s* = −Ru/‖u‖². Full active row rank ensures a nonzero denominator.

The important ambiguity is **which state the argument describes**. After exact least-squares refitting of all remaining columns the residual is orthogonal to them. The next shift vanishes. A practical approximate update can leave a nonzero shift. GPTQ's current column already incorporates previous compensation.

[Equations 15–23, pp. 5–6](https://openreview.net/pdf?id=AWj9yXEzcr#page=5) precompute Γ from the mismatch between full and quantized inputs and an inverse-Gram Cholesky factor. DiCR shifts the adjacent-code decision by βg times the original column. ODPP combines two propagation terms with coefficient ρ on the second. [Equation 72, p. 16](https://openreview.net/pdf?id=AWj9yXEzcr#page=16) isolates **−g times the working column** in just one component of s*. Omitted cross terms and state errors can change its sign. A learned sign is an empirical choice.

## Why the reviewers liked it

[Tables 1–2, pp. 7–8](https://openreview.net/pdf?id=AWj9yXEzcr#page=7) show strong results under matched transformations. On Llama3-8B FlatQuant per-channel W2A16, WikiText perplexity goes from GPTAQ's 18.3 to 14.7. The advantage over GPTQ includes changes already in GPTAQ. [Table 17, p. 27](https://openreview.net/pdf?id=AWj9yXEzcr#page=27) starts at GPTAQ and isolates the additions. WikiText goes from 18.33 to 17.26 with ODPP, 15.54 with DiCR and 14.72 with both. [Table 11, p. 24](https://openreview.net/pdf?id=AWj9yXEzcr#page=24) reveals exceptions to downstream complementarity, including Qwen3-8B W2A4KV4 per-channel at 55.8 without DiCR versus 54.9 with it.

- [JXqT](https://openreview.net/forum?id=AWj9yXEzcr&noteId=Jp0wt5HdlR) liked the intervention but questioned the ranking when future columns must themselves be quantized. The [authors](https://openreview.net/forum?id=AWj9yXEzcr&noteId=2Lo9vlcJsI) acknowledge possible reversals and report no consistent success from costlier lookahead, without supplying that ablation. [JXqT retained support](https://openreview.net/forum?id=AWj9yXEzcr&noteId=KIfb1PHtPR).
- [7TeT](https://openreview.net/forum?id=AWj9yXEzcr&noteId=LaRXd8mHHr) objected to notation, missing large-model costs and the use of post-update block weights for deferred propagation in [Algorithm 1, p. 6](https://openreview.net/pdf?id=AWj9yXEzcr#page=6). The [implementation reply](https://openreview.net/forum?id=AWj9yXEzcr&noteId=vDUObWolp8) acknowledges a numerical approximation. [Large-model measurements](https://openreview.net/forum?id=AWj9yXEzcr&noteId=8WXrI7bt6x) put Llama3-70B at 136 minutes and 71.9 GB, or 209 minutes and 32.0 GB with CPU offload. These cover quantization only. [Appendix C.15, p. 30](https://openreview.net/pdf?id=AWj9yXEzcr#page=30) explains why the saved format can stay unchanged.
- [fcHA](https://openreview.net/forum?id=AWj9yXEzcr&noteId=ZLfopLNJUg) identified the zero-shift condition, the sign problem, missing Qronos and least-squares GPTQ, the wrong ablation reference, single-seed results and unclear data separation. [Diagnostics](https://openreview.net/forum?id=AWj9yXEzcr&noteId=rbK7WbAIFk) show nonzero shifts under CARE-Q with correlations of 0.210–0.504 in six modules. The [sign test](https://openreview.net/forum?id=AWj9yXEzcr&noteId=EhMMMY0VKP) is stronger evidence of empirical usefulness. On Llama3-8B W2A4KV4 per-channel, C4 perplexity at β = −0.3, 0 and +0.3 is 45.86, 33.37 and 29.30 respectively. [Matched comparisons](https://openreview.net/forum?id=AWj9yXEzcr&noteId=dWGRFXgsyC) give lower C4 and higher task means than both added rivals in all twelve W2A4KV4 settings. [Five seeds on one model](https://openreview.net/forum?id=AWj9yXEzcr&noteId=PBNJ65iOhI) support gains and clarify training versus evaluation splits. [fcHA explicitly raised the rating to 3](https://openreview.net/forum?id=AWj9yXEzcr&noteId=AEZQLC8FTS).

## What the vote missed

The [chair](https://openreview.net/forum?id=AWj9yXEzcr&noteId=M7Q1eUm1RV) rejected despite final ratings of 4, 3 and 3. [Appendix C.1, p. 19](https://openreview.net/pdf?id=AWj9yXEzcr#page=19) explicitly shares coefficients across activation precision. The chair reports conflicting Qwen3 script values, a 0.25 multiplier missing from Equation 22 and a bit-dependent normalization absent from Equation 18. These are the chair’s code observations, independently unverified here. [Tables 13–16, p. 26](https://openreview.net/pdf?id=AWj9yXEzcr#page=26) show severe failure in one corner. Their printed ρ and β axes also appear reversed relative to the stated chosen pair and Table 17. Publish the effective settings alongside the exported models and charge for search.

The missing experiment is already specified by [Appendix B, pp. 17–18](https://openreview.net/pdf?id=AWj9yXEzcr#page=17). Freeze identical states, compute the restricted ideal decision and compare both RTN and DiCR on the same candidate pair. Report corrections and newly introduced errors weighted by twice the projected input energy times grid spacing times distance to the boundary. Correlation can improve while these decisions deteriorate. Then complete discrete quantization from both branches on a sample to test the second gap JXqT identified.

Additional thread records · [Authors 13](https://openreview.net/forum?id=AWj9yXEzcr&noteId=z7u0xEnBGI) · [Authors 14](https://openreview.net/forum?id=AWj9yXEzcr&noteId=7zKIk4sDJE)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fcHA](https://openreview.net/forum?id=AWj9yXEzcr&noteId=ZLfopLNJUg) | 80 | substantive | Checks the zero-shift case and sign, catches the ablation reference and updates after receiving the Qronos comparison and explanation. |
| [7TeT](https://openreview.net/forum?id=AWj9yXEzcr&noteId=LaRXd8mHHr) | 70 | substantive | Traces which version of a block the deferred update uses. The implementation reply makes the discrepancy testable. |
| [JXqT](https://openreview.net/forum?id=AWj9yXEzcr&noteId=Jp0wt5HdlR) | 70 | substantive | Notes how rounding future columns could reverse a ranking based on continuous compensation. The follow-up accepts the explanation without a measured reversal rate. |

<!-- checked pages=1-30 reviews=all discussion=all -->
