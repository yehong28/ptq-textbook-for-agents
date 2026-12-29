# PrismQuant — Optimal Null-Space Rotations for Grouped Quantizers

Coverage | Paper: pp. 1–37, all extracted text including references, with extracted labels and captions for surface plots on pp. 35–37 | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · VXb6iC5X71](https://openreview.net/pdf?id=VXb6iC5X71) · [Accept](https://openreview.net/forum?id=VXb6iC5X71&noteId=nvioZBVxjh)

## Remove the advertised mechanism while keeping the favorable geometry

A shared shift within a group changes its affine quantizer offset without widening its range. [Equations 1–6, pp. 4–5](https://openreview.net/pdf?id=VXb6iC5X71#page=4) use that property to select targets for dominant directions of the uncentered activation second moment. Orthogonal alignment maximizes energy projected into the chosen targets. [The compact realization, pp. 6–7](https://openreview.net/pdf?id=VXb6iC5X71#page=6) uses Householder factors and a block Hadamard, leaving a small correction online where the gate prevents complete weight folding. The transformation remains full rank. [Appendices B–C, pp. 20–26](https://openreview.net/pdf?id=VXb6iC5X71#page=20) separate an ideal range bound from a prediction that assumes comparable residual shape. [Table 12, p. 28](https://openreview.net/pdf?id=VXb6iC5X71#page=28) shows why this matters. At full rank the median absolute prediction error reaches 18.1% at Qwen3-4B down inputs. Optimizing a bound need not minimize realized perplexity.

[Table 1, p. 8](https://openreview.net/pdf?id=VXb6iC5X71#page=8) reports three seeds. On 70B, rank eight beats maximum rank, 3.85 versus 3.89 perplexity and 72.46 versus 71.97 average accuracy. On 8B even maximum rank barely moves the matched Hadamard accuracy, 65.37 to 65.43. [Table 6, p. 16](https://openreview.net/pdf?id=VXb6iC5X71#page=16) trades finer groups against more represented directions at the same activation bits. This is a useful budget comparison with two factors changing. [The authors disclose AI use, p. 10](https://openreview.net/pdf?id=VXb6iC5X71#page=10) for drafting, figures and editing.

## Four distinct requests

- [NeUz](https://openreview.net/forum?id=VXb6iC5X71&noteId=9OOqmcvIzz) noticed nearly equal gains without any offset. [Table 9, p. 19](https://openreview.net/pdf?id=VXb6iC5X71#page=19) already moves anchors to a nonconstant Walsh column in the same group. [The new 8B experiment](https://openreview.net/forum?id=VXb6iC5X71&noteId=6sSAa9OjNt) keeps magnitudes flat and localized. With offsets this move costs 0.028 of 0.069 perplexity improvement. Without offsets the two targets differ by 0.003. Thus a real offset effect can coexist with most of the benefit surviving its removal. The experiment leaves flattening and localization bundled. The moved direction retains energy in the group, while its projection onto the constant direction changes. [Authors reaffirmed the narrower claim](https://openreview.net/forum?id=VXb6iC5X71&noteId=sltRNJY8Np).
- [gL7s](https://openreview.net/forum?id=VXb6iC5X71&noteId=Kw34uHThkA) questioned conceptual distance from OffQ and joint deployment. [Authors](https://openreview.net/forum?id=VXb6iC5X71&noteId=28kmbazULT) contrast the all-token estimator with extreme-token selection. [Table 7, p. 17](https://openreview.net/pdf?id=VXb6iC5X71#page=17) changes this choice inside the proposed construction. On 8B the captured fraction drops from 0.324 to 0.152 yet about three quarters of the gain survives. This isolates an estimator choice, with no complete matched OffQ reproduction.
- [sDQh](https://openreview.net/forum?id=VXb6iC5X71&noteId=075EJx7ygy) wanted FlatQuant including inference. [The reply](https://openreview.net/forum?id=VXb6iC5X71&noteId=xDig3YpMDr) reports 6.99 perplexity and 16.75 tokens/s on one real group-128 asymmetric checkpoint versus FlatQuant 7.14 and 9.74 tokens/s, with slower prefill at 317 versus 302 ms. Weight rounding, training and activation metadata differ. The 1.22× FP16-relative Graph result still belongs to a different symmetric backend. [Table 13 and scope, pp. 32–33](https://openreview.net/pdf?id=VXb6iC5X71#page=32) used random weights and recorded conversion failures. Retiming with real weights changes only one of those conditions.
- [Hdp7](https://openreview.net/forum?id=VXb6iC5X71&noteId=8iPzMPgQua) sought reasons for omitted DuQuant and individual task losses. [Authors](https://openreview.net/forum?id=VXb6iC5X71&noteId=eCxwK9qI0A) attribute baseline selection to prior tables, add official-repository runs, and estimate six of seven losses below one task standard error. This limits inference from isolated wins. The mixed pipelines and post hoc choice of rank by mean preclude treating that check as a paired significance test.

[The chair](https://openreview.net/forum?id=VXb6iC5X71&noteId=bTGLVqUrnr) recommends a poster before [acceptance](https://openreview.net/forum?id=VXb6iC5X71&noteId=nvioZBVxjh), referring to two remaining questions. No new reviewer questions after the [replies and revision summary](https://openreview.net/forum?id=VXb6iC5X71&noteId=BbQNW3Q9O6) appear in the archive. Retain the targeted intervention and the new eager deployment row. Keep the symmetric timing claim separate.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer NeUz](https://openreview.net/forum?id=VXb6iC5X71&noteId=9OOqmcvIzz) | 70 | substantive | Contrasts the symmetric result with the defining explanation and checks the timing configuration. No later appraisal of the attributed share. |
| [Reviewer sDQh](https://openreview.net/forum?id=VXb6iC5X71&noteId=075EJx7ygy) | 60 | substantive | Chooses FlatQuant for its optimized runtime as well as accuracy and asks for a single loaded model. No control proposed for differing metadata. |
| [Reviewer Hdp7](https://openreview.net/forum?id=VXb6iC5X71&noteId=8iPzMPgQua) | 50 | mixed | Calls out a missing named competitor and individual reversals but offers little diagnostic argument or statistical test. |
| [Reviewer gL7s](https://openreview.net/forum?id=VXb6iC5X71&noteId=Kw34uHThkA) | 60 | substantive | Reconstructs the conceptual overlap with OffQ while distinguishing the estimator and execution. Does not inspect how much of the gain survives. |

Additional thread records · [Authors 10](https://openreview.net/forum?id=VXb6iC5X71&noteId=obuzvNGlTr)

<!-- checked pages=1-37 reviews=all discussion=all -->
