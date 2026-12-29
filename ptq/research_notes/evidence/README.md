# Figure evidence for 15 PTQ papers

All 16 questions in the saved queue (workspace file `ptq/inbox/figure-queue/queue.md`) have an evidence note. Coverage spans 17 page images. Each note links the image, archived paper, version and prior reading notes. An answer can identify a missing label or conflicting values. Questions outside these pages remain open.

## Findings to carry into comparisons

- **Check reported rates against the objects counted.** [BAQ’s histogram](BAQ-p008.md) implies a different mean rate from its table. Its [accuracy plot](BAQ-p007.md) also disagrees with the printed result at OPT-2.7B.
- **Preserve the comparison denominator.** [FragCal](FragCal-p007.md) uses different controls in its plot and paired table. [SmoothQuant](SmoothQuant-p006.md) gives two different 175B rankings depending on the tasks averaged.
- **Separate a plotted trend from an uncertainty claim.** [CalibrationOutliers](CalibrationOutliers-p014.md) has no error bars in the requested panel. [AMQ](AMQ-p008.md) changes the supported bit range across iterations and leaves the band statistic unspecified.

## Visual checks

| Note | Main finding |
|---|---|
| [FragCal · Figure 2, task-group recovery](FragCal-p007.md) | The 5.6× target/other ratio belongs to SignRound V2 at W2. |
| [Calibration content · Figure 18, SmoothQuant](CalibrationOutliers-p014.md) | Figure 18 has no error bars. Figure 19 has overlapping bars and a method-label conflict. |
| [ResQ · Figure 6b, calibration sample count](ResQ-p008.md) | Meta-Llama-3-8B plateaus around 128 samples. Llama-3.2-3B dips at 256. |
| [BAQ · Figure 1, the gap to three-bit GPTQ](BAQ-p007.md) | No crossover. The OPT-2.7B ARC-Easy point disagrees with Table 1. |
| [BAQ · Figure 2, bit allocation for OPT-2.7B](BAQ-p008.md) | The modal width is two. The plotted mean and total require reconciliation. |
| [AMQ · Figure 11, six-seed search frontiers](AMQ-p008.md) | The widest band occurs at iteration 10 near 3.4 bits. Coverage changes with iteration. |
| [SmoothRot · Figure 3, migration strength](SmoothRot-p003.md) | All three models beat QuaRot on the sampled grid from α = 0.35 through 0.65. |
| [BF16 trade-offs · Figure 1, output similarity](BF16Tradeoffs-p006.md) | Three heatmaps print all 36 scores. INT4 ranks above INT8 on the 405B panel. |
| [Coupled quantization · Figures 6 and 7, channel structure](CoupledQuantization-p017.md) | The value heatmaps and key scatter plots show different tensors and pronounced layer variation. |
| [BiLLM · Figure 11, PTB and C4 perplexity](BiLLM-p015.md) | BiLLM has the lowest printed perplexity in 15 of 18 model–dataset comparisons. |
| [RPTQ · Figures 4 and 7, clustering sensitivity](RPTQ-p009.md) | The plotted grid includes 16 clusters. More calibration helps selected cases, especially OPT-13B R3 on PT. |
| [AQLM · Figure 4, initialization at matched steps](AQLM-p015.md) | Residual K-means is ahead throughout. The x-axis does not specify beam-search updates. |
| [CommVQ · Figure 2, needle retrieval by position](CommVQ-p008.md) | FP16 already weakens in long contexts. CommVQ-1 has an additional loss at high depth. |
| [SmoothQuant · Figure 7, scale-dependent rankings](SmoothQuant-p006.md) | The methods separate at OPT-6.7B. W8A8 edges ahead of ZeroQuant at 175B. |
| [Q-Palette · Figure 3, matched bit budgets](Q-Palette-p006.md) | No crossover occurs at the shared markers. The two lowest rates lack a VQ point. |
| [LLM-FP4 · Figures 4 and 5, format and module effects](LLM-FP4-p013.md) | The bar chart tests 8-bit formats. Six E5M2 bars exceed its visible range. |

## Reproducing numerical readings

The [227 numerical estimates](plot_estimates.csv) cover seven figures in six archived papers. [The extraction script](read_plot_paths.py) uses PyMuPDF and the labeled PDF tick positions to map marker centers, polylines, bands and histogram heights into data units. The script reads the local PDFs and rewrites only the estimate CSV. Its fixed coordinates apply to the linked versions. Run it from the workspace root with the bundled dependency directory in PowerShell.

```powershell
$env:PYTHONPATH = 'tmp/pdfdeps'
python ptq/research_notes/evidence/read_plot_paths.py
```

The CSV retains digits to make the calculation checkable. They do not express measurement accuracy. Six off-scale bars in LLM-FP4 carry an explicit clipping flag. In each record, append `.md` to `evidence_note` to find the corresponding interpretation. Printed labels are transcribed separately in the notes, including [36 similarity scores](BF16Tradeoffs-p006.md) and [54 perplexities](BiLLM-p015.md).
