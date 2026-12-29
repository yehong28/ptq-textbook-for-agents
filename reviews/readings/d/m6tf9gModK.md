# TReQ · Does the improvement survive changing the starting point?

[ICLR 2027 paper](https://openreview.net/pdf?id=m6tf9gModK#page=1) · [Chair](https://openreview.net/forum?id=m6tf9gModK&noteId=6PYkbKuMl2) · [Rejected](https://openreview.net/forum?id=m6tf9gModK&noteId=8suV8SlF4h) · [Local reconstruction and task quality](../../contrarian.md)

## What stays frozen, and when

The paper asks whether a correction can operate on the existing low-precision product, avoiding another pass over the layer input. For a fixed product Z, a learned block of 32 × 32 coefficients mixes neighboring output channels. [Appendix A, p. 13](https://openreview.net/pdf?id=m6tf9gModK#page=13) makes a precise continuous comparison. Once the best diagonal fit is removed, the extra reduction in squared weight error is the energy of the residual projected onto the other available directions in the block span. Rounding, regularization and validation change the deployed comparison. The larger feasible set alone cannot predict a better model.

There are two procedures. [§3.2](https://openreview.net/pdf?id=m6tf9gModK#page=4) initializes both transforms, requantizes during input updates and again after selecting a candidate, then fits the output while the codes stay fixed. [§3.3](https://openreview.net/pdf?id=m6tf9gModK#page=5) fits Q and K to causal scores, V to context, and O and down to the original outputs. Attention requires coupled fits. An 8,192-variable normal matrix can take 256 MiB per head before workspace. [Appendix A.3](https://openreview.net/pdf?id=m6tf9gModK#page=16) also changes the Qwen3 treatment to handle head normalization. Blocks can begin with cached BF16 inputs while their internal projections see earlier replacements. Thus local held-out error omits the changed input distribution from preceding quantized blocks.

The second procedure begins from a finished checkpoint and **only** refits outputs. Even appending identity matrices introduces rounding. The [matched control](https://openreview.net/pdf?id=m6tf9gModK#page=24) uses exactly the same rounded path with those matrices left at identity. On Ministral INT4, held-out KL is 0.41490 for native WUSH, 0.41369 with identity, and 0.37798 after the paper's refit, an 8.63% drop relative to identity. The rebuttal reports a further experiment with a different endpoint, 0.37289. Do not attach the manuscript's interval or percentage to the new pair. The archive does not explain the difference.

## Three reviewers, one new experiment reported three times

* [z2dQ](https://openreview.net/forum?id=m6tf9gModK&noteId=lpd2K2Gt6r) wanted the update sequence, each component, an external baseline and diagonal scaling at the same checkpoint. The [reply](https://openreview.net/forum?id=m6tf9gModK&noteId=rQ9My1BxYt) clarifies the freeze boundary and reports a cumulative layer-12 ablation. Adding four construction rounds worsened held-out error from 11.507 to 11.579 in units of 0.001. Adding attention refitting later took it from 10.485 to 8.404. These are increments in one order on one block. The [reviewer](https://openreview.net/forum?id=m6tf9gModK&noteId=eANAsyFlTD) kept the score on novelty grounds.
* [k7oR](https://openreview.net/forum?id=m6tf9gModK&noteId=JWZuZO6H0K) credited the possibility of repairing existing checkpoints and asked about overfitting, complexity, the timing control and an output-only path. The [reply](https://openreview.net/forum?id=m6tf9gModK&noteId=kmCpcxvuzT) points back to the existing test, adds a three-way timing comparison and varies regularization on one layer. At 2,048 or more total tokens the full MXFP4 prefill path costs 3.1–8.4% over quantize-only, versus 0.7–1.2% for just adding the output map to the input path. The two numbers answer different questions. Qwen3 MXFP4 KL worsens on both fit and held-out inputs. A split-specific overfit story is insufficient. [k7oR](https://openreview.net/forum?id=m6tf9gModK&noteId=uPzIEGM0wW) retained concerns about complexity and FP4 consistency.
* [PYqh](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) valued the INT4 gains, but pressed for stronger competitors, cost, component isolation, lower precision and decode performance. The [reply](https://openreview.net/forum?id=m6tf9gModK&noteId=5cNyw6SmTJ) gives 0.22 GH200 GPU-hours to construct the Ministral WUSH checkpoint and another 2.12 to refit it, excluding shared collection. Compact storage rises from 4.110 to 4.230 bits per projection weight. The full construction is 4.356. [Appendix B.7](https://openreview.net/pdf?id=m6tf9gModK#page=25) counts 19 bits per TF32 value, distinct from FP32 containers. Width 32 is a hardware choice, without a width sweep. The [reviewer](https://openreview.net/forum?id=m6tf9gModK&noteId=pmm0DMD2CZ) found the new evidence weakened the case for a practical advantage.

| Rebuttal comparison on Ministral | Held-out KL ↓ | MMLU ↑ |
|---|---:|---:|
| WUSH with identity | 0.41369 | 53.38 |
| WUSH with fitted diagonal | 0.38533 | 55.60 |
| WUSH with fitted block | 0.37289 | 55.93 |
| FlatQuant | 0.04908 | 74.23 |
| FlatQuant with fitted block | 0.04972 | 74.29 |

Diagonal scaling captures roughly 70% of the KL reduction and 87% of the MMLU point gain relative to identity. The residual MMLU difference is 0.33 points, without a paired interval in the reply. Full TReQ scores 61.79. On FlatQuant the authors used a gradient-based block fit, reducing held-out per-layer MSE by 7.28% without a statistically detected gain at either model endpoint. Both the initial checkpoint **and the fitting procedure** changed. This establishes a failure of local improvement to guarantee end-to-end improvement. It does not isolate the cause. The chair singled out this comparison.

## What to test elsewhere

Distinguish transferring to new examples, transferring to a stronger starting model and transferring to the actual runtime. All three matter independently. [Table 16](https://openreview.net/pdf?id=m6tf9gModK#page=29) shows MXFP4 MSE improvements on 97 of 102 blocks, but on Qwen3 the mean improvement of 6.61% is three times the median of 2.05%. [Appendix B.8](https://openreview.net/pdf?id=m6tf9gModK#page=28) reports tiny local discrepancies yet only 62.5% top-token agreement between GPU reference and native execution on 64 random tokens. Even CPU versus GPU reference gives 62.5%. That is a diagnostic with an important control, not task performance. Native MXFP4 prefill and isolated W4A8 decode timings do not price full INT4 generation.

For a new correction, compare identity, the smallest plausible correction and the full correction on both a weak and strong checkpoint. Keep the fitting algorithm fixed when testing checkpoint dependence. Test at the boundary where the original component is actually consumed, such as after attention, then repeat on the native execution path. A correction may be valuable for an installed checkpoint even if replacing the entire checkpoint is better when that is feasible.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [z2dQ](https://openreview.net/forum?id=m6tf9gModK&noteId=lpd2K2Gt6r) | 70 | substantive | Requests diagonal scaling at the same checkpoint and maintains a novelty reservation after new evidence. |
| [k7oR](https://openreview.net/forum?id=m6tf9gModK&noteId=JWZuZO6H0K) | 70 | substantive | Tests the output-only alternative and distinguishes the practical repair use case from uneven results across FP4 formats. |
| [PYqh](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) | 70 | substantive | Presses for component isolation, then assesses residual mixing against the new diagonal baseline. |

<!-- checked pages=1-31 reviews=all discussion=all -->
