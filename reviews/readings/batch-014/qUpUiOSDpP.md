# CONTRACT-ALIGNED QUANTIZATION FOR FSS- BASED SECURE TRANSFORMER INFERENCE

Coverage | Paper: pp. 1–20, all extracted text including references and appendices A–J | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · qUpUiOSDpP](https://openreview.net/pdf?id=qUpUiOSDpP) · [Reject](https://openreview.net/forum?id=qUpUiOSDpP&noteId=bg9kBuGDHv)

## What does it mean to train for the deployed arithmetic?

Two eight-bit operators can disagree on rounding, the interval of legal inputs, table encoding and what the next layer receives. PROTOQUANT proposes to freeze all these choices and compose their numerical behavior during retraining. [§§3.2–3.4, pp. 5–7](https://openreview.net/pdf?id=qUpUiOSDpP#page=5) start from a distilled, head-pruned BERT-base, calibrate scales, repair extreme attention scores, add a range penalty during training and screen each final model. The intervention combines avoidance of illegal inputs with adaptation to errors on legal ones.

[Table 2, p. 7](https://openreview.net/pdf?id=qUpUiOSDpP#page=7) makes the strongest case for the problem. Generic quantization-aware training on SST-2 yields 92.89% under idealized evaluation and 82.57% under the integer reference. The proposed procedure reaches 91.02%. On QNLI and MRPC even repairing violations leaves generic training at 80.18% and 82.84%. That shows a repaired checkpoint can remain inaccurate. It leaves open whether a matched range penalty **during** generic training would recover most of the difference.

## Three reviews, two different assessments of novelty

- [EW6A](https://openreview.net/forum?id=qUpUiOSDpP&noteId=LxgpukQXJH) liked the explicit operator specification and attention to preprocessing. The reviewer wanted separation of inherited components from new work and a composition argument for the declared privacy model. On the ML side, hold domain constraints, table encodings and scales fixed before attributing recovery to simulating correlated truncation. On the systems side, compare full executions against FuseFSS as well as SIGMA and test a larger architecture. The reviewer explicitly described conditions for raising the rating.
- [aihT](https://openreview.net/forum?id=qUpUiOSDpP&noteId=WuPCuujYE4) regarded the same idea as straightforward systems integration, while accepting the practical mismatch. The proposed discriminating test comes from [Appendix C.1, pp. 14–15](https://openreview.net/pdf?id=qUpUiOSDpP#page=14). The authors report row sums near 0.50 over 128 positions versus 0.94–1.00 on the single-party path, and describe a correction free at runtime. Would generic training still suffer its large gap with that correction? Switching the operator after training would introduce another mismatch. Train both versions from the beginning. The reviewer also wanted substantial simulator validation and matched full-system costs including preprocessing.
- [unJ7](https://openreview.net/forum?id=qUpUiOSDpP&noteId=ilmzUM7RDe) valued the equal-thread check and disclosed failures. The review asks for low-margin examples from each task, repeated executions with independent randomness, logit and layer discrepancies, normalization statistics under masking and a precise acceptance rule. It separates validity on new inputs from privacy and asks which domains the optional runtime check actually covers. [Appendix C.3, p. 17](https://openreview.net/pdf?id=qUpUiOSDpP#page=17) prices a LayerNorm variance check. The current Softmax specification stops at 255 positions, and training seeds share a distilled initialization.

## Read the denominators and the footnotes

[Tables 14–15, p. 20](https://openreview.net/pdf?id=qUpUiOSDpP#page=20) compare actual two-party execution to simulation on **one SST-2 example**. All task accuracies use the simulator. QNLI averages only two successful seeds out of four. One failed despite a clean training scan. Another allegedly lost 0.47 points versus a 0.3-point allowance below the distilled student. Yet the accepted scores 89.90 and 90.22 are both more than a point below Table 2's 91.52. The intended reference remains unresolved.

[Table 5](https://openreview.net/pdf?id=qUpUiOSDpP#page=8) extrapolates 4.8 seconds and 684 MB over twelve layers. [Appendices D–E](https://openreview.net/pdf?id=qUpUiOSDpP#page=18) do support operator gains at four threads, but distinguish reusable tables from material consumed per inference. The conclusion's one-time characterization obscures that distinction. Price the selected model, retries, preprocessing, runtime checks and actual matched execution separately.

The [chair](https://openreview.net/forum?id=qUpUiOSDpP&noteId=GN5Bj8ftck) records no author rebuttal and notes provenance flags affecting two reviews, with one reviewer reporting translation assistance. Those ancillary exchanges are absent here. The chair explicitly rests the recommendation independently on EW6A. The transferable check is to pair simulated and deployed outputs before crediting a method with closing their gap. A simulator that improves against itself is evidence for a candidate intervention.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [EW6A](https://openreview.net/forum?id=qUpUiOSDpP&noteId=LxgpukQXJH) | 60 | substantive | Distinguishes inherited components from the new method and identifies missing comparisons. The chair cites this separately, with no author exchange. |
| [aihT](https://openreview.net/forum?id=qUpUiOSDpP&noteId=WuPCuujYE4) | 50 | mixed | Distinguishes the practical mismatch from the novelty of the remedy. The chair reports an unanswered flag. The drafting process remains unknown. |
| [unJ7](https://openreview.net/forum?id=qUpUiOSDpP&noteId=ilmzUM7RDe) | 70 | substantive | Calls for paired low-margin checks and notices atypical row sums. According to the chair, a flag prompted disclosure of translation after independent judgment. No direct declaration survives here. |

<!-- checked pages=1-20 reviews=all discussion=all -->
