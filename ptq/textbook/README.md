# Quantization of language models

## Core methods

Read the [walkthroughs by paper](../repository-walkthroughs/core/README.md) or follow the link beside a method in a chapter’s **Core** list. The labels distinguish available implementations, individual components, independent work, comparisons and paper-only explanations. In the downloaded reader, [filter the index to core methods](../../paper-index.html#core).

## Conference papers

[Read all 469 published studies by chapter](../../output/main-conference.html) · [Print edition](../../output/pdf/main-conference.pdf) · [Page references](main-conference/coverage.csv) · [Chapter files](main-conference/README.md)

The [ICML and NeurIPS library](../../data/quant_conferences/index.html) has one subsection per paper. The two books include 165 studies and ten appendix chapters cover the other 304. Each section separates the procedure, experimental controls and findings from our interpretation. We selected the comparisons and chapter placements. The links count pages from the beginning of the PDF.

## Negative results

[ICLR reviewer excerpts](../../output/negative-results.html#iclr) · [Print the ICLR cases](../../output/pdf/iclr-reviews.pdf)

The 15 ICLR case studies follow the experiments through the review discussion. For a worked calculation, [fit four levels to 128 weights with QUASAR](../../output/negative-results.html#iclr/Dhg6TEC1WG). For two different diagnoses of failed retrieval, compare [the missing digits in SIEVE](../../output/negative-results.html#iclr/M33a4XnrZE) with [the separate key and value tests in KVLoRA](../../output/negative-results.html#iclr/FYmK6zNgGt).

The ICLR reader groups papers by their primary benchmark. Open **Compare findings by benchmark** to see the [one-line findings](negative-results.md#iclr-results-by-benchmark) and jump to a paper. For each paper, compare the main result with the secondary checks and see which models and bit budgets were tested. The benchmark roles are our interpretation of the experiments. A nominal weight size counts parameters × bits ÷ 8 before scales, other metadata and runtime memory.

Each highlighted passage links to a reviewer’s own words. Some passages describe a result directly. Others ask for a comparison that appears in a later author reply. The quotes are verbatim excerpts with emphasis added. [Review archive](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Browse cases in both books](../../output/negative-results.html) · [Print the companion](../../output/pdf/negative-results.pdf) · [Read by chapter](negative-results.md) · [How we searched ICML and NeurIPS](../research_notes/review_synthesis/icml_neurips.md)

Each chapter asks where a promising idea falls short and which measurement would change the conclusion. Start with [learned rotations at 70B](../../output/post-training.html#negatives/6), [long-context retrieval](../../output/post-training.html#negatives/11) or [general recovery versus specialization](../../output/qat-finetuning.html#negatives/6). The four illustrated chapters have longer worked cases.

## Post-Training Quantization, Chapters 1, 4, 8 and 12

[Read the illustrated chapters](../../output/ptq-chapters.html) · [Print edition](../../output/pdf/ptq-chapters.pdf) · [Chapter sources and Python examples](post-training/chapters/README.md)

## Current tables of contents

| Book | Chapters | Proposed core papers, methods and research questions |
| --- | ---: | --- |
| I. [Post-Training Quantization](post-training/README.md) | 14 | [Search the book outline](../../output/post-training.html) · [Research questions](post-training/questions.md) |
| II. [Quantization-Aware Training and Fine-Tuning](qat-finetuning/README.md) | 9 | [Search the book outline](../../output/qat-finetuning.html) · [Research questions](qat-finetuning/questions.md) |

The core in each chapter is a shortlist of seminal papers for review. The methods sections cover subsequent work. Each proposed research direction includes the question, its connection to prior work and a way to investigate it.

[Compare the papers covered in both books](shared-papers.md) · [Book home](../../index.html)

The numbered chapter plans in the two book folders are the editable sources. Add each case under `## Negative results` before `## Future work`, with a third-level heading and a link to the evidence. Include the venue and year in the citation. Mark rejected submissions explicitly. For an ICLR case, add its forum ID, method, model and one-sentence finding to `iclr-index.csv`. Run `python ptq/textbook/contents.py` from the project root to update the tables, paper registers, offline readers and archive. Run `node ptq/textbook/print-cases.cjs` with Playwright and Chrome to rebuild the print companion.

## Earlier drafts

The [earlier combined manuscript](book/README.md), [workbook](edition/README.md) and original drafts below have separate numbering. They predate the two-book outline.

<details>
<summary>Original 24-chapter plan and its supporting material</summary>

All 24 chapter numbers have drafts in 18 files. The [mathematical audit](../research_notes/textbook_audit.md) records targeted corrections to the original ten drafts and links the unedited copies (workspace file `ptq/research_notes/textbook_originals`). The checks cover selected derivations, examples and source claims.

## Reading paths

- **Implement a quantized layer.** Start with Chapters 1, 4 and 5. Compare the [released implementations](../research_notes/paper_code_discrepancies.md) and reproduce the [grid experiment](../research_opportunities/pilot/README.md).
- **Design a calibration experiment.** Read Chapters 6, 17 and 24. Then look at [what changes when tokens stay fixed](../research_opportunities/pilot/controls.md) and [how an evaluation contrast changes a conclusion](../research_opportunities/fragcal/README.md).
- **Plan a deployment.** Read Chapters 13–14 and 19–23. Use the [storage calculator](../research_opportunities/storage/README.md), [timing guide](../research_notes/compute_guide.md) and [cost per correct answer explorer](../research_opportunities/reasoning/explorer.html).

## Chapters

| Number | Draft |
|---|---|
| 1 | [From a floating-point row to a working quantized layer](ch01-quantization-foundations.md) |
| 2 | [What a reconstruction loss actually measures](ch02-reconstruction-geometry.md) |
| 3 | [How to fit a quantization scale](ch03-scale-fitting.md) |
| 4 | [Second-order optimization and Optimal Brain Surgeon](ch04-obs-second-order.md) |
| 5 | [GPTQ and its intellectual lineage](ch05-gptq-lineage.md) |
| 6 | [When the input to a layer has already changed](ch06-cross-layer-error.md) |
| 7–8 | [Outliers and equivalent transformations](ch07-08-outliers-and-equivalent-transforms.md) |
| 9 | [Orthogonal rotations and incoherence processing](ch09-rotations.md) |
| 10–11 | [Learned rounding and blockwise optimization](ch10-11-learned-rounding-and-blockwise.md) |
| 12 | [Vector quantization and codebooks](ch12-vector-quantization.md) |
| 13–14 | [Fitting a codebook and paying for it](ch13-14-codebook-fitting-and-storage.md) |
| 15–16 | [Mixed-precision allocation and sensitivity](ch15-16-mixed-precision-and-sensitivity.md) |
| 17 | [Selecting and constructing calibration data](ch17-calibration-data.md) |
| 18 | [Designing a calibration experiment](ch18-calibration-experiments.md) |
| 19–20 | [Activation and KV-cache quantization](ch19-20-activation-and-kv-cache.md) |
| 21–22 | [From a packed weight to a served token](ch21-22-serving-and-kernels.md) |
| 23 | [How fast is a correct answer?](ch23-cost-per-correct-answer.md) |
| 24 | [Evaluation and benchmark reliability](ch24-evaluation.md) |

## Reproducible chapter examples

Start with the [general numerical checks](../research_notes/check_ptq_math.py). Additional examples cover [scale fitting and reconstruction](../research_notes/check_grid_chapters.py), [codebook replay and packing](../research_notes/check_codebook_chapter.py), [calibration design](../research_notes/check_calibration_chapter.py), [serving](../research_notes/check_serving_chapter.py) and [reasoning costs](../research_opportunities/reasoning/test_break_even.py). Commands appear in the project guide (workspace file `ptq/README.md`).

## Short planning notes

The five older outlines have separate numbering and were outside the audit. They cover [calibration](01-calibration-and-bitwidth-sensitivity.md), [second-order methods](02-second-order-methods-and-cross-layer-error.md), [rotations](03-outliers-and-rotations.md), [KV caches](04-kv-cache-quantization.md) and [serving performance](05-serving-performance.md).

</details>

Project overview (workspace file `ptq/README.md`) · [Paper library](../../paper-index.html)
