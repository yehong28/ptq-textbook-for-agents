# ARCH-CPTQ — Replay-Free Continual Post-Training Quantization with Curvature History and Anchoring

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 11 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=W7Pi7omZu9#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=W7Pi7omZu9) · [Chair](https://openreview.net/forum?id=W7Pi7omZu9&noteId=4Vt52snEpo) · [Accept](https://openreview.net/forum?id=W7Pi7omZu9&noteId=Rs7JDOMvLl)

## What can a curvature matrix remember?

Suppose a shared quantized checkpoint must accommodate one additional domain each month. The calibration service retains the original high-precision model and previous checkpoint, but discards each domain’s examples. For a fixed layer input matrix, weighted reconstruction loss depends on the examples only through their input Gram matrix. A weighted sum of Grams therefore suffices for that particular loss (Eqs. 1–2, pp. 2–3). The identity says nothing about how those examples would propagate through a newly updated prefix.

ARCH weights incoming sequences by the previous checkpoint’s reconstruction error. A discrepancy computed on small diagonal blocks controls both the history mixture and a penalty on changes from the previous checkpoint. The full matrices enter a reformulated GPTQ objective (Eqs. 4–8, pp. 4–5). Exact algebra assumes positive semidefinite curvature. The lossy packing in Appendix F.3 (p. 26) can violate this. The [reference implementation](https://openreview.net/forum?id=W7Pi7omZu9&noteId=u7RO2VMgX9) reportedly rejects sufficiently negative eigenvalues.

## Four ways to audit the central result

[NdfZ](https://openreview.net/forum?id=W7Pi7omZu9&noteId=gYxvNjbHcw) asks why one would store 4.78 GB of Llama-2-7B state in place of a small replay buffer. The [authors](https://openreview.net/forum?id=W7Pi7omZu9&noteId=PCcTiVmUPB) clarify that access to retained samples is prohibited by assumption. Joint access actually wins average performance on three models at W2A16, 0.5112 to 0.5006. [NdfZ](https://openreview.net/forum?id=W7Pi7omZu9&noteId=FnZj1LSWyW) retains the novelty concern about adapting existing continual-learning ideas.

[2gx7](https://openreview.net/forum?id=W7Pi7omZu9&noteId=wAADdibkYD) requests paired inference, coefficient selection details and cheaper variants. The [response](https://openreview.net/forum?id=W7Pi7omZu9&noteId=03j0ejAN8K) confines the five-precision claim to descriptive means. The six-model gain over equal curvature averaging is 2.16 points at W2A16 but 0.08 at W4A8 (Table 6, p. 18). Llama-2-7B update memory rises from 5.49 to 8.06 GiB. [2gx7](https://openreview.net/forum?id=W7Pi7omZu9&noteId=NuKkNkSb8P) maintains the rating.

[Jw2v](https://openreview.net/forum?id=W7Pi7omZu9&noteId=wx7mWalXTX) asks whether a tiny anchoring coefficient changes codes and whether the reported averages are internally consistent. The [authors distinguish distance from solver blocks](https://openreview.net/forum?id=W7Pi7omZu9&noteId=4uitGwmejF) and [measure code changes](https://openreview.net/forum?id=W7Pi7omZu9&noteId=MMxDvieO9R) of 0.0692–0.0829% against 0.0018–0.0024% for repeated unanchored runs. [Recomputing arrival accuracy](https://openreview.net/forum?id=W7Pi7omZu9&noteId=jIvm9H51Rk) prompts a [correction](https://openreview.net/forum?id=W7Pi7omZu9&noteId=V4c1bQLKup) from 0.4862 to 0.4876 in the three-model comparison and changes several standard deviations. The reply shows one set of original perplexity values and rounding. The supplementary audit files were outside this reading. [Jw2v](https://openreview.net/forum?id=W7Pi7omZu9&noteId=PcVGEYIq7A) leans toward weak acceptance.

[yznk](https://openreview.net/forum?id=W7Pi7omZu9&noteId=7N9O975Zo1) questions an average that includes future tasks and a fixed-coefficient control outside the operating range. After [matching model means](https://openreview.net/forum?id=W7Pi7omZu9&noteId=u7RO2VMgX9), the reviewer asks to [match each layer’s mean across time](https://openreview.net/forum?id=W7Pi7omZu9&noteId=kvO3Czc0tO). The [remaining adaptive advantage](https://openreview.net/forum?id=W7Pi7omZu9&noteId=nCZrYNSWr0) is 0.44 points, paired interval 0.12–0.76. [yznk](https://openreview.net/forum?id=W7Pi7omZu9&noteId=NmjBsuPJtl) raises the score while spotting a hidden loss.

## Recover the omitted endpoint

Equation 14 (p. 16) implies that seven times arrival accuracy minus six times earlier-task arrival accuracy yields the last task’s score. Using earlier-task final accuracy minus backward transfer in the [new table](https://openreview.net/forum?id=W7Pi7omZu9&noteId=nCZrYNSWr0) gives approximately 40.7% on MedQA for ARCH versus 57.4% with fixed layer means. The [authors acknowledge](https://openreview.net/forum?id=W7Pi7omZu9&noteId=AvWeIvfKj2) the trade-off. Move MedQA earlier and vary the final domain to separate position from task difficulty. The [chair](https://openreview.net/forum?id=W7Pi7omZu9&noteId=4Vt52snEpo) remains concerned about novelty despite [acceptance](https://openreview.net/forum?id=W7Pi7omZu9&noteId=Rs7JDOMvLl).

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NdfZ](https://openreview.net/forum?id=W7Pi7omZu9&noteId=gYxvNjbHcw) | 70 | substantive | Compares the stored state to the simpler replay alternative and weighs novelty after the access restriction is clarified. |
| [2gx7](https://openreview.net/forum?id=W7Pi7omZu9&noteId=wAADdibkYD) | 70 | substantive | Presses for paired comparisons and explicitly weighs a residual memory cost after the additional tests. |
| [yznk](https://openreview.net/forum?id=W7Pi7omZu9&noteId=7N9O975Zo1) | 80 | substantive | Moves from a mismatched scalar control to matching individual layer means after seeing a model-level correction. |
| [Jw2v](https://openreview.net/forum?id=W7Pi7omZu9&noteId=wx7mWalXTX) | 70 | substantive | Asks whether the tiny coefficient actually changes discrete codes and revises after the direct measurements. |

<!-- checked pages=1-26 reviews=all discussion=all -->
