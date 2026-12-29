# HeadGuard — Selective Head Protection for Low-Bit VLM KV-Cache Quantization

Coverage | Paper: pp. 1–39 of 39 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: one reviewer follow-up, one author response, chair report and decision. Earlier rebuttals alluded to in the discussion and revised Appendices H and J are absent from this archive.

[Manuscript](https://openreview.net/pdf?id=e1LpPIjhQW#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=e1LpPIjhQW) · [Chair](https://openreview.net/forum?id=e1LpPIjhQW&noteId=z4NDOGvYIl) · [Reject](https://openreview.net/forum?id=e1LpPIjhQW&noteId=Rrogck3Ggf)

## Does repairing a weak base justify the selection rule?

HeadGuard asks when reserving a few physical KV heads in high precision repairs image-cache quantization. The important constraint is whether a deployment can change quantizers. With 2-bit min–max, keeping image keys and values in BF16 for an eighth of the heads increases the six-task mean across eight vision-language models from 0.436 to 0.580. Unprotected KIVI-style arithmetic already scores 0.687 (Tables 1–2, p. 5). A fixed min–max implementation and a free choice of implementation thus pose different questions.

One gate scales only the post-softmax contribution from image tokens. The other scales the whole head output. HeadGuard averages absolute gradients over examples and over query heads sharing a physical KV head, then adds standardized scores and takes the global top K. The image gate uses correct-answer log probability and the whole-head gate uses text-prompt loss. The two probes change both the perturbation and its target (Eqs. 1–2, pp. 2–3). A fixed mask transfers across tasks. Text KV remains in BF16.

## The reviewers found three different comparison problems

[6aZ7](https://openreview.net/forum?id=e1LpPIjhQW&noteId=DfWwFbWwNk) valued keys-only recovery, asked about protected-head overlap, quantizer details, model-specific budgets and statistical reliability, and questioned the image fraction after extended generation. Modeled image storage rises from 2.25 to 3.97 bits per element for full protection of the selected heads, or 3.11 for keys alone (§5.4, p. 6). Keys alone and paired protection both reach 0.580 on min–max, but the separate protocols have different uniform scores (pp. 5–6, 8). With half the cache occupied by text, even the 3.11 estimate would imply roughly 9.56 bits overall for equal-sized entries. The short outputs and bounded images on p. 4 leave that fraction open.

[fHde](https://openreview.net/forum?id=e1LpPIjhQW&noteId=EWKxJtJNhn) asked what the simplified quantizers omit, whether preprocessing and scoring drive results, and whether repeated calibration draws give stable masks. The strongest counterexample is Qwen2.5-VL on 2-bit AKVQ-style arithmetic. With POPE calibration, adding image sensitivity takes capped six-task accuracy from 0.779 to 0.781. With MMBench calibration it changes 0.774 to 0.627 (Tables 16–17). The capped evaluation questions also shift slightly. On the same 200 TextVQA examples, the hybrid changes 0.758 to 0.795 under POPE calibration and 0.748 to 0.380 under MMBench calibration (Tables 18, 20). This reversal deserves its own study. The POPE image-cluster bootstrap on p. 13 conditions on the selected mask.

[C7wY](https://openreview.net/forum?id=e1LpPIjhQW&noteId=lu3i7rpqSa) asked whether head-level BF16 beats intermediate precision, channel or layer allocation, cheaper rankings and stronger quantizers at equal bytes. The hybrid adds only 0.25 points beyond the output score on 2-bit KIVI-style arithmetic. No repeated-calibration uncertainty accompanies that mean.

## What changed during review

[6aZ7 maintained the score](https://openreview.net/forum?id=e1LpPIjhQW&noteId=kGxaHaRFOd) despite useful implementation and head analyses. The [authors recommended the label-free output score by default](https://openreview.net/forum?id=e1LpPIjhQW&noteId=7uHpPTMvxb) and described three crucial Qwen2-VL heads. That localization is reported in the reply. The cited appendix lies outside the archived paper. The [chair](https://openreview.net/forum?id=e1LpPIjhQW&noteId=z4NDOGvYIl) reports agreement on rejection.

A useful next test freezes the base and total bytes, swaps only heads on which the two rankings disagree, and repeats across calibration draws on fixed images. This separates reliable localization of fragile heads from sensitivity to the labeling task.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [6aZ7](https://openreview.net/forum?id=e1LpPIjhQW&noteId=DfWwFbWwNk) | 70 | substantive | Returns to whether head-level protection delivers measured efficiency after the response. Questions overlap and budget selection separately. |
| [fHde](https://openreview.net/forum?id=e1LpPIjhQW&noteId=EWKxJtJNhn) | 60 | substantive | Asks whether repeated draws preserve the mask and whether preprocessing explains the result. No measured overlap supplied. |
| [C7wY](https://openreview.net/forum?id=e1LpPIjhQW&noteId=lu3i7rpqSa) | 70 | substantive | Prices alternative head, channel and layer policies at equal bytes and challenges the need for BF16 rescue. |

<!-- checked pages=1-39 reviews=all discussion=all -->
