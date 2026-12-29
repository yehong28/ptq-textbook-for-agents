# What survives a change of comparison?

[70B task breakdown, alternative recipes and Table 50 rounding check](task_panels.md)

**The clearest result in these tables is specific to SignRound V2 at two bits.** In [FragCal-DC v1, Table 11](https://arxiv.org/pdf/2611.11079v1#page=15), all six models improve. Every leave-one-model-out mean remains above 1.60 percentage points. The common-reference W3 comparison offers much weaker evidence for an advantage across optimizer classes.

The numbers below are recalculations from the rounded values printed in the PDF. They verify the arithmetic and sensitivity to panel composition. They do not verify checkpoints, source examples or raw task scores.

| FragCal minus Pile-200 contrast | Positive models | Mean change, pp | Model-level 95% t interval, pp | Exact two-sided sign-flip p | Mean after dropping one model, pp |
|---|---:|---:|---:|---:|---:|
| SR-V2 W2 | 6/6 | +1.832 | +0.910 to +2.753 | 0.03125 | +1.604 to +2.090 |
| OmniQuant W2, selected models | 5/5 | +1.776 | +1.282 to +2.270 | 0.0625 | +1.640 to +1.903 |
| OmniQuant W2, all models | 5/6 | +1.197 | −0.339 to +2.732 | 0.125 | +0.972 to +1.776 |
| SR-V2 minus AWQ at W3 | 5/6 | +0.402 | −0.095 to +0.899 | 0.09375 | +0.292 to +0.542 |
| Iterative minus single-pass at W3 | 3/6 | +0.059 | −0.680 to +0.799 | 0.875 | −0.082 to +0.304 |

The model is the sampling unit. Only 32 sign patterns exist with five models, so even five positive responses yield at least 2/32 on a two-sided sign-flip test. The t interval makes a different distributional assumption. These are descriptive checks on related model families with no multiplicity adjustment. The models are a small selected panel. Exact enumeration removes simulation noise, but sign symmetry and independent model units remain assumptions.

Five of the six models also informed [task-family selection](https://arxiv.org/pdf/2611.11079v1#page=19) in an exploratory SR-V2 W2G16 scan. The authors report [unresolved item overlap](https://arxiv.org/pdf/2611.11079v1#page=8). Consistency across seeds is conditional on this calibration recipe and model panel.

## Three choices that change the interpretation

1. **Which models qualify?** The [selection rule on p.5](https://arxiv.org/pdf/2611.11079v1#page=5) removes Mistral-7B from the OmniQuant W2 panel. That model moves from 0.3201 to 0.3031, a −1.70 point change. Its inclusion changes uncertainty substantially. [Table 26](https://arxiv.org/pdf/2611.11079v1#page=26) separately drops one anomalous seed in a descriptive row. The six-model check here keeps the four-seed Table 11 record.
2. **What is held constant?** [Table 17](https://arxiv.org/pdf/2611.11079v1#page=18) pairs the mean of SR-V2 and OmniQuant with the mean of GPTQ and AWQ at W3 within each model. Removing Llama-2-7B changes the contrast to −0.082 points. Removing Qwen3-8B gives +0.304. The printed Table 11 terms yield 0.000 for Q2.5-7B-Inst, whereas Table 17 prints −0.01. This is compatible with rounding. The separate gap-closure test uses different SR-V2 references for five models. See [Appendix B](https://arxiv.org/pdf/2611.11079v1#page=17). A common Pile-200 label still does not guarantee equal processed tokens, as the loader audit on p.15 explains.
3. **What counts as improvement?** For the separate 70B case, [Table 5](https://arxiv.org/pdf/2611.11079v1#page=6) reports GPTQ ahead of SR-V2 on absolute W2 gain, +2.33 versus +0.86 points. Dividing by the available gap to BF16 reverses the order to 6.6% versus 13.8%. A relative recovery score becomes unstable when the starting accuracy approaches the reference. Always report the absolute change and denominator.

## Follow-up worth running

[Table 23](https://arxiv.org/pdf/2611.11079v1#page=25) gives 20 of 20 positive SR-V2 W2 calibration-seed differences across five models, ranging from +0.09 to +2.91 points. [RTN-opt](https://arxiv.org/pdf/2611.11079v1#page=24) gives 9 of 20. These seed pairs are nested within models. Treating them as 20 independent models would overstate the evidence.

In [Table 31](https://arxiv.org/pdf/2611.11079v1#page=27), **16 of 29** model–method pairs combine increased fixed-reference reconstruction error with improved task accuracy. This includes 5/6 AQLM and 4/6 AWQ cells. Coverage varies by method and the reference text comes from held-out Pile. SR-V2 error uses one seed while its accuracy uses four. These rows cannot identify a within-run mechanism.

For the next test, measure reconstruction on three held-out distributions for every calibrated checkpoint, using the same seed as the matching accuracy observation. Use generic prose, disjoint task-style examples and an unrelated transfer domain. Match processed tokens, context lengths, optimization steps and backend. Record whether error on the task-style probe predicts accuracy more reliably than generic error when a model family is held out. A null result across probes would weaken the explanation that the reference distribution alone caused the mismatch.

## Reproduce

Run `python -B ptq/research_opportunities/fragcal/recheck.py` from the workspace root. It reads [page-marked text](https://arxiv.org/pdf/2611.11079v1), checks keys and rounding tolerances, and writes five UTF-8 tables.

- [96 model records](models.csv) preserve the paper’s printed deltas, rather than subtracting rounded means.
- [19 summaries](effects.csv) cover 16 method–format cells, the filtered OmniQuant subset and two paired contrasts.
- [W3 matched effects](matched_w3.csv) show why the aggregate can change sign.
- [40 seed pairs](paired_seeds.csv) cover RTN-opt and SR-V2 in five models.
- [29 reconstruction comparisons](reconstruction.csv) retain the model, format and reference error change.

For the visual denominator check, see the [Figure 2 reading](../../research_notes/evidence/FragCal-p007.md).
