# AutoQS: Automated Quantization Strategy Design with Large Language Models
Coverage | Paper: archived extracted text pp. 1–20 of 20 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=sPAEy9VbRn) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=sPAEy9VbRn&noteId=uzsoXCKMhN)

## What did the search learn beyond its development tasks?

AutoQS asks whether an LLM can coordinate how many weights share a scale, keeping the payload bit-width fixed. [Equation 1](https://openreview.net/pdf?id=sPAEy9VbRn#page=4) couples Q/K/V and gate/up for implementation compatibility. Each layer has four decisions including output and down projections. Legal settings are 16, 32, 64, 128 and an implementation-specific −1. The proposer edits one to four layer configurations of a parent. The controller validates the source of each edit, rejects incompatible configurations and tries to repair duplicates.

The distinction between screening and selection matters. [Sections 3.2–3.4](https://openreview.net/pdf?id=sPAEy9VbRn#page=5) describe a low-cost score, repository and search history. Every fifth iteration the **latest eligible** candidate from that window gets a fresh GPTQ build. Proxy rank does not determine promotion. A hundred iterations yield at most twenty such opportunities. The measured search objective, Macro3, averages ARC-Challenge, PIQA and BoolQ. [Algorithm 1](https://openreview.net/pdf?id=sPAEy9VbRn#page=6) appears to skip a boundary on an invalid edit even though the following prose requires a fallback check. Page 7 flags the empty-window termination branch for verification against the controller.

## The highest-value reanalysis costs no new runs

[LW1b](https://openreview.net/forum?id=sPAEy9VbRn&noteId=N68blQzt1f) isolates the three development tasks in [Table 4](https://openreview.net/pdf?id=sPAEy9VbRn#page=14). Recomputing the differences for Qwen2.5-7B-Instruct W4 against GPTQ G128 from the printed scores gives the following.

| Tasks | AutoQS minus GPTQ in percentage points | Mean |
|---|---|---|
| ARC-Challenge, PIQA, BoolQ | +3.59, +0.05, +0.95 | +1.53 |
| MMLU, HellaSwag, ARC-Easy, WinoGrande | −0.06, −0.05, +0.51, −0.08 | +0.08 |

The reported +0.70 on seven tasks is arithmetically consistent. Almost all of the summed advantage comes from tasks used to choose checkpoints. This pattern motivates a generalization test. It does not establish how much came from selection noise versus genuine task specialization. The authors disclose the overlap on [pp. 7 and 13](https://openreview.net/pdf?id=sPAEy9VbRn#page=13).

[Table 2](https://openreview.net/pdf?id=sPAEy9VbRn#page=8) concerns the separate Qwen **base** checkpoint and one search seed. Best Macro3 is 73.8521 versus 73.4465 for random edits and 72.5777 without checkpoint feedback. [Table 8](https://openreview.net/pdf?id=sPAEy9VbRn#page=16) gives 74.21 versus 73.27 Macro7 across two Qwen-Plus search seeds with the evaluation seed held fixed. [Table 10](https://openreview.net/pdf?id=sPAEy9VbRn#page=18) supplies a useful warning from another model. Among eight frozen LLaMA-7B candidates, the last-ranked Macro3 candidate ranks first by Macro7. Spearman correlation is 0.071. The authors keep the original choice for transfer. [Table 6](https://openreview.net/pdf?id=sPAEy9VbRn#page=15) shows +0.07 on Llama2 and −0.15 on Vicuna versus local uniform baselines after fresh target calibration and packing.

## What the remaining objections imply

- [fhNt](https://openreview.net/forum?id=sPAEy9VbRn&noteId=QW7LjP5pld) asks whether group size is the right resource to allocate, what an LLM contributes over integer programming or sensitivity-based approaches, and how much labeled evaluation is compatible with the intended PTQ budget. Using different quantizers at uniform G128 confounds the allocation question. Smaller groups can increase effective bits through metadata.
- [LW1b](https://openreview.net/forum?id=sPAEy9VbRn&noteId=N68blQzt1f) also requests an executable proxy, parent and repair rules, measured sizes, conventional search controls and the four unseen-task scores for each ablation. Equation 2 gives two names for the score. The candidate-specific NLL calculation and reference remain unspecified. The manuscript says checkpoint size is measured but omits it alongside accuracy.
- [1gLz](https://openreview.net/forum?id=sPAEy9VbRn&noteId=Dyz4wmXaMk) requests prompts, API version, sampling settings, proxy corpus, runtime and stronger optimizer controls. The reviewer also corrects [Appendix E.1](https://openreview.net/pdf?id=sPAEy9VbRn#page=19). Counting all 196 or 224 physical modules independently gives an unconstrained count. Respecting Equation 1 leaves at most 5¹¹² and 5¹²⁸ policies for these architectures. [Table 3](https://openreview.net/pdf?id=sPAEy9VbRn#page=14) lacks token and API costs. [Appendix E.3](https://openreview.net/pdf?id=sPAEy9VbRn#page=20) says the Instruct policy artifact had yet to be recovered.

[The chair](https://openreview.net/forum?id=sPAEy9VbRn&noteId=Tpfs30NAty) finds the search advantage and generalization unresolved. No rebuttal is archived.

**Textbook implication.** Test whether the proposer learns *where* to spend metadata. Freeze each selected policy and shuffle its settings among compatible equal-shape groups, preserving actual packed size. Compare that control, a sensitivity allocator and budget-matched evolutionary search on the four untouched tasks across search seeds. This would separate the benefit of extra scales from the benefit of their placement and from the cost of proposing that placement.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fhNt](https://openreview.net/forum?id=sPAEy9VbRn&noteId=QW7LjP5pld) | 60 | substantive | Separates resource choice from the contribution of the language-model optimizer. Proposes simpler allocation alternatives. |
| [LW1b](https://openreview.net/forum?id=sPAEy9VbRn&noteId=N68blQzt1f) | 70 | substantive | Isolates development tasks when checking whether the reported gain transfers. The detailed recalculation can be checked against Table 4. |
| [1gLz](https://openreview.net/forum?id=sPAEy9VbRn&noteId=Dyz4wmXaMk) | 70 | substantive | Checks the appendix count and identifies missing search settings needed to compare optimizer budgets. |

<!-- checked pages=1-20 reviews=all discussion=all -->
