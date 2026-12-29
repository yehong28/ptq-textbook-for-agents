# DLLMQuant · Checking the published tables

The later manuscript includes timing and ablations. Two questions remain about how the paper calculated speedup and averaged scores. The discrepancies below come from the tables themselves. The saved ICLR review summary, §7 (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) records earlier concerns and provides no source for these arithmetic checks.

## Material checked

- [ICML 2026 record](https://proceedings.mlr.press/v306/xu26h.html) and [proceedings PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf) pages 7, 8 and 13, Tables 1, 4 and 7. The publication adds an author and changes the title. The numerical overlap allows a direct comparison with [arXiv 2508.14090v2](https://arxiv.org/pdf/2508.14090v2#page=7).
- [Discovery reading note](../discovery/DLLMQuant.md) for method details and the parallel preprint check. Both records refer to the same work. Use paper ID `arXiv:2508.14090` and ICLR forum `UmdmJRGb9u`.
- The checked PMLR PDF has SHA-256 `f932b6be37ff4eb32af1e33aa1fc293e891de5c9e643d41776bf2379654139ea`. It was read in memory. The [audit CSV](DLLMQuant_averages.csv) retains the numerical inputs needed to recalculate the averages offline.

## Table 4 · Throughput on page 8

For the reported 4-bit versus FP16 test, divide the quantized token rate by the full-precision token rate. Only the LLaDA row produces a material discrepancy.

| Model | FP16 tokens/s | Quantized tokens/s | Printed speedup | Ratio of displayed rates |
|---|---|---|---|---|
| LLaDA | 34.59 | 50.14 | 1.71× | 1.450× |
| LLaDA-1.5 | 35.55 | 60.43 | 1.70× | 1.700× |
| DREAM | 23.27 | 35.84 | 1.54× | 1.540× |

The arithmetic mean of the printed factors is 1.65×. The mean of the three recalculated ratios is 1.563×. The text’s figure above 1.6× depends on which numbers are used. This inconsistency also appears in the preprint’s Table 4, p. 7. A mean of paired run ratios can differ from a ratio of mean rates. The table alone does not establish which quantity was calculated. Preserve both and request per-run measurements and aggregation rules.

## Tables 1 and 7 · Nine-task score checks

For each of 34 row occurrences, take the unweighted mean of the nine displayed scores, then compare with the printed Avg. column. Four row occurrences differ by more than 0.01 score units. The full-precision result repeats, leaving three distinct model–method pairs to query. The small tolerance is a screening threshold. Rounding of scores to one decimal place can contribute more than 0.01 in principle. The three flagged differences exceed even that explanation.

| Model | Location | Row | Printed | Calculated | Printed minus calculated |
|---|---|---|---|---|---|
| LLaDA | Tables 1 and 7 | FP | 59.87 | 58.9911 | +0.8789 |
| LLaDA | Table 7 | DLLMQuant\* | 50.75 | 50.0811 | +0.6689 |
| LLaDA | Table 7 | DLLMQuant\*\* | 50.11 | 50.2256 | −0.1156 |

The two starred rows **reverse order** under an equal-task mean. The single-star row follows GPTQ in the table. The two-star row follows SmoothQuant. Use the row labels and their order when citing them, since the extracted caption repeats a star. Both variants still improve on their respective baselines under equal weighting. In Table 1, the score gap between full precision and DLLMQuant++ changes from 5.58 printed points to about 4.70 calculated points.

## What would resolve this

Archive raw per-task denominators, subset definitions, unrounded results and the averaging function. For timing, record exact GPU, generated length, batch size, mask schedule, denoising steps, warmup policy and synchronized elapsed times. Compare cost per completed answer at matched task accuracy. A fixed-step kernel speedup alone cannot determine the cost of reaching a target quality level.
