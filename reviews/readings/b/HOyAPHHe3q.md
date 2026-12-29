# What Does Key Quantization Actually Change in a Delta Rule? The Step Size.

Coverage | Paper: pp. 1–37, all extracted text including proofs, references, tables and kernel pseudocode. Earlier rebuttal tables mentioned by the authors are absent from the archive | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · HOyAPHHe3q](https://openreview.net/pdf?id=HOyAPHHe3q) · [Reject](https://openreview.net/forum?id=HOyAPHHe3q&noteId=KFuWOYAWnQ)

## What the correction guarantees

A delta-rule recurrent layer expects a unit key. Quantizing it **after** normalization changes its squared norm to s. [Sections 3.1–3.2, pp. 3–4](https://openreview.net/pdf?id=HOyAPHHe3q#page=3) evaluate the residual on the received key before and after an update. Its multiplier is 1 − βs, where β is the learned update size. A model limited to β < 1 is unlikely to overshoot with the measured key errors. A model allowed up to β = 2 can turn a near reflection into amplification. The [worked example, p. 20](https://openreview.net/pdf?id=HOyAPHHe3q#page=20) uses β = 1.973 and s = 1.041, changing −0.973 to approximately −1.054. NormFix divides β by s for nonzero keys. This is classical normalized least mean squares applied where the kernel consumes the data.

Three downstream implications require separate evidence.

- [Theorem 3, p. 4](https://openreview.net/pdf?id=HOyAPHHe3q#page=4) predicts how often βs exceeds 2 under independence. The exact expectation combines a separately measured tail function with the observed norm distribution. [Table 15, p. 26](https://openreview.net/pdf?id=HOyAPHHe3q#page=26) gets 3.17% against 3.40% at INT4 on P1 and 0.70% against 0.57% at FP8. The closing response compresses this into a density-times-mean approximation. [Appendix A.4, p. 17](https://openreview.net/pdf?id=HOyAPHHe3q#page=17) explicitly reserves that approximation for finer grids.
- [Theorem 4, pp. 5–6](https://openreview.net/pdf?id=HOyAPHHe3q#page=5) bounds propagation of **carried** state error. Expansion requires α(βs − 1) > 1, with decay α. If α = 0.5 and βs = 2.1, the local residual grows 10% while the largest transition singular value is only 0.55. Fresh errors still enter each step.
- [Proposition 5 and Appendix A.6, p. 18](https://openreview.net/pdf?id=HOyAPHHe3q#page=18) show key renormalization and NormFix have identical erase terms. Their write magnitudes differ by 1/√s. Both recover the trained multiplier on their respective keys. The algebra cannot choose between them.

## What the reviewers needed

**[r94K](https://openreview.net/forum?id=HOyAPHHe3q&noteId=WYeWBCt5vH)** credited the measurement and low correction overhead. The reviewer asked how often this placement occurs in deployed hybrids, whether the gains transfer beyond the 340M main models, why NormFix beats key renormalization and how much damage W4 alone causes. [Table 23, p. 30](https://openreview.net/pdf?id=HOyAPHHe3q#page=30) shows a near-zero **increment** from NormFix where normalization comes last. It gives no absolute ranking of those deployments. The [closing response](https://openreview.net/forum?id=HOyAPHHe3q&noteId=P1oBFbWTwJ) reports class II gains of 3.69–3.91 points over normalizing afterward and recovery of 80.7% of the INT4-key RULER loss on a class I Qwen3-Next hybrid. The underlying comparison tables are unavailable here. The BF16 reference in [Table 1, p. 7](https://openreview.net/pdf?id=HOyAPHHe3q#page=7) changes more than key precision.

**[2MhC](https://openreview.net/forum?id=HOyAPHHe3q&noteId=SorKHdrR6S)** judged the diagnosis more distinctive than the correction. The review sought simpler notation, a reason to prefer this write scaling and a fused scalar implementation of the competing repair. The latter matters. [Table 32, p. 36](https://openreview.net/pdf?id=HOyAPHHe3q#page=36) charges the vector baseline extra traffic, giving 7.4% versus 3.6% overhead. The [response](https://openreview.net/forum?id=HOyAPHHe3q&noteId=P1oBFbWTwJ) reports 4.0% versus 3.6% after fusion. It attributes the quality gap to per-step scaling surviving output RMS normalization and reports reduced scale-free output error. [2MhC accepted the timing control and clearer theorem](https://openreview.net/forum?id=HOyAPHHe3q&noteId=MoSbZX51v1) while retaining the novelty objection.

**[TRmJ](https://openreview.net/forum?id=HOyAPHHe3q&noteId=iAQwNq27aW)** asked for precision throughout the recurrence, prefill and decode economics, clearer exposition and an explanation of why predicting an easily counted event matters. The sharpest request was to repair only expansive transitions. [Table 2, p. 8](https://openreview.net/pdf?id=HOyAPHHe3q#page=8) retains 89.1% of the parity and permutation-task gain by repairing all overshoots. This mixes locally harmful writes with amplification of carried error. The [authors mention a split](https://openreview.net/forum?id=HOyAPHHe3q&noteId=P1oBFbWTwJ) but give no figures for it in this archive.

## How to use the rejection

The [chair](https://openreview.net/forum?id=HOyAPHHe3q&noteId=dj2hQRSC7e) credited the technical response but reported that BF16 keys remained faster and more accurate in the relevant comparison. Attribute that to the chair. The surviving official review requests the comparison and the archive lacks its detailed results. Keep the textbook's deployment test. Compare W4 with untouched keys, keys quantized before normalization, and low-bit keys with each fused repair. Price key storage against total live state, prefill and decode separately. If the best repaired point remains dominated, preserve the diagnosis as a test of kernel assumptions and withdraw the deployment recommendation.

Additional thread records · [Area Chair CsJw 4](https://openreview.net/forum?id=HOyAPHHe3q&noteId=kD0svFNyU2)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [r94K](https://openreview.net/forum?id=HOyAPHHe3q&noteId=WYeWBCt5vH) | 60 | substantive | Asks how often the assumed placement actually occurs in deployed hybrids. The public record does not settle that frequency. |
| [2MhC](https://openreview.net/forum?id=HOyAPHHe3q&noteId=SorKHdrR6S) | 70 | substantive | Evaluates the diagnosis separately from the proposed write correction and maintains that distinction after the reply. |
| [TRmJ](https://openreview.net/forum?id=HOyAPHHe3q&noteId=iAQwNq27aW) | 60 | substantive | Traces precision through the recurrence and asks how prefill and decoding alter the economics of correction. |

<!-- checked pages=1-37 reviews=all discussion=all -->
