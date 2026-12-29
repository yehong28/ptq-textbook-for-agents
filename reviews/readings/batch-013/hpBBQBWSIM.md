# RAG-QAF — Robust Adaptation and Generalization for Quantization-Aware Fine-Tuning

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=hpBBQBWSIM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=hpBBQBWSIM) · [Chair](https://openreview.net/forum?id=hpBBQBWSIM&noteId=SBi6vt28KE) · [Reject](https://openreview.net/forum?id=hpBBQBWSIM&noteId=tuB9EdORGt)

## A model can learn to finish

RAG-QAF asks whether one can preserve unrelated abilities while specializing a low-bit model. The adapter and frozen backbone both see a perturbed RMSNorm gain. The perturbation climbs the task loss, emphasizing channels with larger relative weight quantization error scaled by the original gain (Eqs. 2–9, pp. 4–5). Figure 1 motivates delaying the perturbation because sensitivity to random noise falls during training. The p. 2 extraction interleaves duplicate text. Section 3.2 and Table 10 clarify that the schedule is fixed in advance. It does not measure sensitivity online.

Equation 5 puts the maximum inside the expectation. The economical implementation accumulates gradients for both players from one pass and carries a shared perturbation into the next optimizer step (p. 6). This is a proxy for the stated example-specific worst case. The efficiency evidence is concrete. Figure 5 (p. 9) reports 15.26 versus 14.94 seconds per step for SFT on Qwen3-4B with similar peak memory.

## Three ways to question a gain

[WBmR](https://openreview.net/forum?id=hpBBQBWSIM&noteId=IOpCT2hgiw) notices an unusual discrepancy before examining comparisons among adapters. The BF16 Qwen3-8B scores 23.33 on AIME24 against 76.0 in the technical report as cited by the reviewer. Table 11 (p. 16) combines greedy decoding, thinking mode and an 8,192-token cap. A model that finishes sooner could improve on both mathematics and ostensibly unrelated reasoning tasks without solving more problems at a generous budget. The reviewer asks for truncation rates, lengths, longer decoding and multiple seeds. The contrast with GLM is suggestive, though architecture and training also differ.

The larger model provides a useful cross-check. In Table 6 (p. 15), Qwen3-32B gains 2.29 OOD points over SFT. RBench alone contributes 9.41 divided by four, or 2.35 points. The other three changes are +2.50, −2.41 and −0.33. The concentration is real. Its cause remains open.

[Dy7q](https://openreview.net/forum?id=hpBBQBWSIM&noteId=f9TPUSwz1e) asks whether guided ascent beats simpler perturbations with the same schedule and budget, including related adversarial and noise methods absent from the comparisons. Gaussian noise hurts on 4B but wins over SFT by 5.17 ID and 2.32 OOD points on 8B (Table 1, p. 7). The full method leads overall while trailing DFT on GLM OOD. Figure 3 adds components in one order only. Moreover Eq. 10 sets the step proportional to the maximum radius and Table 10 uses the current radius. These differ even with identical projection rules during ramp-up.

[hthu](https://openreview.net/forum?id=hpBBQBWSIM&noteId=poF8kxTfHa) asks why this injection site works and whether repeated training can resolve small differences. For example, the final curriculum adds 0.08 OOD points on 8B (Fig. 3). Table 11 specifies Gaussian resampling frequency but leaves its exact injection site unclear. The [chair](https://openreview.net/forum?id=hpBBQBWSIM&noteId=SBi6vt28KE) records no reply and highlights all three concerns in the [rejection](https://openreview.net/forum?id=hpBBQBWSIM&noteId=tuB9EdORGt).

## A decisive measurement

Plot the probability of finishing and the probability of returning a correct answer for the same prompts over increasing token budgets. Change the decoding rule separately. If the advantage disappears once both models finish reliably, report efficiency at a fixed budget. A persistent gap on fully evaluated attempts would give the generalization claim a stronger basis.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hthu](https://openreview.net/forum?id=hpBBQBWSIM&noteId=poF8kxTfHa) | 60 | substantive | Connects the injection site to a narrow curriculum margin. No independent rerun. |
| [WBmR](https://openreview.net/forum?id=hpBBQBWSIM&noteId=IOpCT2hgiw) | 70 | substantive | Checks a particular AIME score against the cited reference before trusting the ordering. Prompt parity is open. |
| [Dy7q](https://openreview.net/forum?id=hpBBQBWSIM&noteId=f9TPUSwz1e) | 60 | substantive | Keeps perturbation budget and training schedule fixed in a useful proposed control. |

<!-- checked pages=1-16 reviews=all discussion=all -->
