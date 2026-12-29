# Never Evict Always Taper — A Static Logarithmic Bit-Width Schedule for KV Cache Quantization

Coverage | Paper: pp. 1–17, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lgfSKz6HSS](https://openreview.net/pdf?id=lgfSKz6HSS) · [Reject](https://openreview.net/forum?id=lgfSKz6HSS&noteId=YnjEUL4qtP)

## A useful principle meets two different schedules

An old item can have low average value and still determine one future answer. The authors separate two goals. Given fixed importances and distortion proportional to 4 raised to minus the bit width above a prescribed floor, [Theorem 3.1 and Corollary 3.2](https://openreview.net/pdf?id=lgfSKz6HSS#page=3) assign half a bit more per doubling of importance away from clipping. For a power law in age, rounded interior bands widen geometrically [Appendix A.2](https://openreview.net/pdf?id=lgfSKz6HSS#page=13). Separately, [Theorem 3.5](https://openreview.net/pdf?id=lgfSKz6HSS#page=4) preserves the best key for a fixed query if every score error is below half its margin. Expected MSE cannot supply the required worst-case error. The deletion argument assumes the remaining state carries no information about the payload. Even a correct top key can accompany wrong values.

[Definition 4.1](https://openreview.net/pdf?id=lgfSKz6HSS#page=5) actually divides the unprotected region into equal bands. An entry can only move down the ladder, bounding its number of rewrites. This still leaves a sweep of all targets every 16 steps and repeated compression of reconstructed vectors [Algorithm 1](https://openreview.net/pdf?id=lgfSKz6HSS#page=17). The [accumulation proof](https://openreview.net/pdf?id=lgfSKz6HSS#page=16) explicitly needs per-step bounds and distinguishes errors relative to the original from those relative to the current reconstruction. A one-pass codec result alone is insufficient.

## What the reviewers could verify

- [5ZJM](https://openreview.net/forum?id=lgfSKz6HSS&noteId=ilzqqF5eEe) appreciated the candid limitations but found broken presentation, weak connection to the theory, unjustified schedule parameters, short retrieval contexts and no real memory or speed evidence. The [floor sweep](https://openreview.net/pdf?id=lgfSKz6HSS#page=8) does test a parameter, and the missing link is why this particular ladder or band geometry wins. The reviewer mentions RULER, whereas [§6.1](https://openreview.net/pdf?id=lgfSKz6HSS#page=7) reports NIAH up to 16K. The abstract also mentions language modeling but Table 1 offers retrieval and math.
- [VVnc](https://openreview.net/forum?id=lgfSKz6HSS&noteId=gLWiYjyBmc) acknowledged the simplicity and GPT-OSS results but found inconsistent accounting, poorly understood eviction failures, no PM-KVQ or schedule controls and no implementation costs. The arithmetic is independently testable. For the stated 4-bit method the K ladder runs 6 to 4 and V runs 4 to 2, yielding midpoint sum 8. [Appendix B.2](https://openreview.net/pdf?id=lgfSKz6HSS#page=17) instead lists 9. For TurboTaper-3 it lists 6.5. One FP16 scale per 32 coordinates for each role adds 1 to the sum, so that specification alone costs at least 7.5/32 or 0.234375, above the 0.219 reported for the distill. Using the main text's 6 instead of 6.5 yields 0.21875 before other overhead. A configuration discrepancy can explain the direction. A run manifest is needed to settle which ladder and extras were used.
- [b6n9](https://openreview.net/forum?id=lgfSKz6HSS&noteId=Lgz95jfekj) valued floor sensitivity but questioned the untested age law and margin certificate, tiny subsets and absent uncertainty. KIVI often competes at similar storage, and stronger mixed-precision methods are missing. Most informative is the [R1-Qwen comparison](https://openreview.net/pdf?id=lgfSKz6HSS#page=8). At nominal three bits, switching to the rotated version takes retrieval from 0.511 to 0.072 and AIME24 from 0.488 to 0.013. Several codec details change. First compare each codec quantized once directly to the final width against replay of the same width transitions on the same saved vectors. Check scale, clipping and rotation consistency before blaming progressive error.

The [chair](https://openreview.net/forum?id=lgfSKz6HSS&noteId=G7u0kZCRFb) confirms unanimous rejection without rebuttal. [§7 and reproducibility statement](https://openreview.net/pdf?id=lgfSKz6HSS#page=9) acknowledge missing run records and simulated storage. Near-zero eviction scores under generation-cap repetition call for an implementation check.

## What survives

Treat a schedule suggested by theory as one candidate. At equal total bytes and a fixed codec compare the derived integer schedule, the deployed simplification, uniform allocation and a shuffled assignment preserving the bit histogram. Log per-age sensitivity and the fraction of queries satisfying the margin condition. If shuffling ties, the bit mix may help while the age hypothesis loses its evidence.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5ZJM](https://openreview.net/forum?id=lgfSKz6HSS&noteId=ilzqqF5eEe) | 60 | mixed | Schedule choices and the retrieval horizon affect the claim. The presentation objections add less substantive evidence. |
| [VVnc](https://openreview.net/forum?id=lgfSKz6HSS&noteId=gLWiYjyBmc) | 60 | substantive | Checks the accounting and asks whether schedule controls or a stronger eviction comparison could explain the result. |
| [b6n9](https://openreview.net/forum?id=lgfSKz6HSS&noteId=Lgz95jfekj) | 70 | substantive | Separates empirical floor sensitivity from testing the age law and certificate and locates a competitive alternative at similar storage. |

<!-- checked pages=1-17 reviews=all discussion=all -->
