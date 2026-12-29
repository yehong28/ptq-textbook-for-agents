# BitMoE — Post-Training Binarization for MoE-based Large Language Models

Coverage | Paper: pp. 1–38, all extracted text including references and appendices. Only one author follow-up is archived. Detailed rebuttals and later table versions described by PRjS are unavailable here | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · eTic76nLQW](https://openreview.net/pdf?id=eTic76nLQW) · [Accept](https://openreview.net/forum?id=eTic76nLQW&noteId=mTaekB6RA0)

## What changes when expert errors interact?

BitMoE retains every expert. The calibration order matters. It first fits a binary router to preserve teacher margins between selected and rejected experts on actual student inputs. It freezes those routing weights, jointly refines INT8 shared factors and scaled binary expert factors against the aggregate output, then buys selected 16-column residual groups. Each addition is scored after optionally refitting and requantizing the existing shared down projection [Algorithms 1–5, pp. 25–27](https://openreview.net/pdf?id=eTic76nLQW#page=25). The search pays for occupied bits. Unused record space still counts toward serialized storage [Eqs. 52–56, p. 22](https://openreview.net/pdf?id=eTic76nLQW#page=22).

Two unusually informative tests survive scrutiny. With the target, variables and update limits fixed, dropping the cross-expert error terms in both optimization and acceptance changes Qwen3-30B-A3B perplexity from 12.26 to 13.05 [Table 7, p. 31](https://openreview.net/pdf?id=eTic76nLQW#page=31). With fixed capacity, a one-time ranking, refreshed gains and refreshed gains with readaptation give 12.94, 12.61 and 12.26 [Table 9, p. 33](https://openreview.net/pdf?id=eTic76nLQW#page=33). Both experiments allow downstream choices to change. The second unpacks which part of sequential allocation helps. None proves a global optimum. [Eq. 36, p. 19](https://openreview.net/pdf?id=eTic76nLQW#page=19) permits either sign for the interaction.

## The review that changed twice

* [PRjS](https://openreview.net/forum?id=eTic76nLQW&noteId=7J8UfDxoRh) appreciated all three objectives but challenged active cost, opaque baseline settings, implausible GPTQ, the missing BF16 router control, kernel evidence and terminology. The [authors' archived follow-up](https://openreview.net/forum?id=eTic76nLQW&noteId=cvnSFwwYjs) acknowledges a calibration fix and reports a new router control. Its numerical result and the extensive original responses referenced in discussion are absent here.
* In the [first follow-up](https://openreview.net/forum?id=eTic76nLQW&noteId=3BaZmdbIDu), PRjS accepts that counting baseline masks and scales may actually favor BitMoE at approximately 1.7 versus 2.5–2.9 active bits. Tables across versions still disagreed. Only AWQ and GPTQ had been rerun after the fix. Revised 3-bit GPTQ was comparable and a 4-bit baseline reached 68.07 versus 59.85. The reviewer also flags a conflict between illustrative and measured throughput and a 10.94 GB report for roughly 30.5 billion weights at 1.41 bits, which predicts 5.38 decimal GB.
* [PRjS finally moved from 2 to 3](https://openreview.net/forum?id=eTic76nLQW&noteId=QVQmvZKDAm) after active budgets and baseline settings reached the main tables, while questioning the remaining 80B size and missing attention and dense implementation. These comments describe later versions. The [archived Table 2, p. 7](https://openreview.net/pdf?id=eTic76nLQW#page=7) still lists only static bits and [§4.2, p. 8](https://openreview.net/pdf?id=eTic76nLQW#page=8) still claims superiority over 3-bit GPTQ. Retire that claim.

## Why the paper still cleared review

[7f1H](https://openreview.net/forum?id=eTic76nLQW&noteId=BBDXiVMKYG) credited the ablations and storage derivation, requesting a practical 4-bit reference, QMoE and BitNet coverage, proper team names and engine details. [JKhN](https://openreview.net/forum?id=eTic76nLQW&noteId=vtJGeyZIQo) valued the controlled mechanism tests and [routing transfer across quantizers, pp. 36–37](https://openreview.net/pdf?id=eTic76nLQW#page=36), but asked whether a cheap full-precision router avoids the very failure being repaired. Expert coverage, strong 2-bit and equivalent-memory smaller models, and large remaining reasoning losses also matter. Qwen3-Next HumanEval is 60.67 against 94.51 BF16. The [chair](https://openreview.net/forum?id=eTic76nLQW&noteId=5cpr4FFdHt) accepts on the binary results and component evidence despite comparison and deployment gaps.

## A reusable audit

Reconcile every storage number twice, first from tensors and then from the exported file. [Eq. 67, p. 30](https://openreview.net/pdf?id=eTic76nLQW#page=30) gives 1.11 target, 1.72 active and 1.41 whole-model bits per weight. Only the last estimates resident checkpoint bytes. [Figure 6, p. 9](https://openreview.net/pdf?id=eTic76nLQW#page=9) reports 42.17 to 98.52 decode tokens/s at batch four versus BF16. Require a hardware trace before converting active bits into traffic. Whenever calibration changes, enumerate every baseline sharing that path and rerun affected rows before interpreting the ranking.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PRjS](https://openreview.net/forum?id=eTic76nLQW&noteId=7J8UfDxoRh) | 70 | substantive | Challenges the active cost, reference settings and router precision and follows up on reproducible budgets. |
| [7f1H](https://openreview.net/forum?id=eTic76nLQW&noteId=BBDXiVMKYG) | 60 | substantive | Requests a practical four-bit reference and engine details alongside attribution edits. |
| [JKhN](https://openreview.net/forum?id=eTic76nLQW&noteId=vtJGeyZIQo) | 70 | substantive | Identifies an inexpensive alternative that might prevent the routing failure before repair becomes relevant. |

<!-- checked pages=1-38 reviews=all discussion=all -->
