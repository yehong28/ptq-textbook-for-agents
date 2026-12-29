# Where the calibration gain comes from at 70B

**Three tasks contribute about 0.69 of the 0.855 percentage-point SignRound V2 gain reconstructed at W2.** On the five strict comparison tasks the mean change is only +0.145 points. GPTQ gains considerably more on those five tasks, averaging +1.21 points, although its final ten-task accuracy remains well below SignRound V2’s. The results refer to a single Llama-3.1-70B checkpoint.

[Task pairs](70b_pairs.csv) · [By task](70b_by_task.csv) · [Groups](70b_groups.csv) · [By seed](70b_seeds.csv) · [Leave one task out](70b_leave_one_task_out.csv) · [Reproduction script](task_panels.py)

## 1. Keep the task groups fixed

I applied the task split from [Table 6](https://arxiv.org/pdf/2611.11079v1#page=7) to the separately reported 70B run. The selected group is MMLU, ARC-Challenge and HellaSwag. ARC-Easy and OpenBookQA are additional recipe sources. The strict group contains BoolQ, LAMBADA, PIQA, TruthfulQA MC1 and WinoGrande. “Strict” describes the list of task families excluded from construction. Item-level independence is unverified.

Subtract Pile-200 accuracy from FragCal accuracy for the same task, method and seed. Average over four seeds, then over the tasks in the group. The final ten-task average gives the three groups weights of 0.3, 0.2 and 0.5.

| W2G128 | Selected three | Other two sources | Strict five | Reconstructed ten | Published ten |
|---|---:|---:|---:|---:|---:|
| [SR-V2, Table 46](https://arxiv.org/pdf/2611.11079v1#page=34) | +2.300 | +0.463 | +0.145 | +0.855 | +0.86 |
| [RTN-opt, Table 48](https://arxiv.org/pdf/2611.11079v1#page=35) | +0.317 | +0.788 | +0.030 | +0.268 | +0.26 |
| [GPTQ, Table 49](https://arxiv.org/pdf/2611.11079v1#page=36) | +3.150 | +3.963 | +1.210 | +2.343 | +2.33 |

All numbers are percentage points. Each input accuracy is printed to three decimal places, so subtraction can move a task change by up to 0.10 points under nearest rounding. Extra digits make the calculations traceable. Use [Table 5](https://arxiv.org/pdf/2611.11079v1#page=6) for headline values. There are 120 paired cells, four calibration seeds and **one** 70B model.

### Is one task driving the result?

- **SR-V2.** MMLU contributes +0.295 points to the ten-task response. Removing it leaves +0.622 points averaged over the other nine. Across all ten omissions, the remaining gain ranges from +0.622 to +0.981. The strict five vary between −0.40 and +0.56 across seed means.
- **GPTQ.** ARC-Easy and HellaSwag together contribute +1.188 points to the ten-task response. Removing any one task leaves +1.906 to +2.697. The strict five improve in all four printed seed means, from +0.24 to +2.44.
- **RTN-opt.** The strict change of +0.03 lies inside the ±0.10 display-rounding envelope. The other two recipe sources contribute +0.158 to the ten-task change.

The selected three have a larger mean percentage-point gain for GPTQ than SR-V2 (3.15 versus 2.30), as do the remaining seven collectively (about 2.00 versus 0.24). Changing only the total weight assigned to those two groups, holding each group’s internal weights uniform, cannot reverse that ordering. A different estimand can. [Table 5](https://arxiv.org/pdf/2611.11079v1#page=6) shows SR-V2 recovering a larger **fraction of its smaller remaining gap** to BF16. Baseline accuracy, calibration objective and quantizer also differ.

## 2. Check the single-seed W3 extension separately

The [30 task deltas](70b_w3_seed42.csv) in [Table 50](https://arxiv.org/pdf/2611.11079v1#page=36) are from seed 42 alone. All three methods gain on the selected three and lose on the strict five in this split. A single calibration seed cannot establish repeatability.

| Method | Selected three | Other two sources | Strict five | Mean of ten printed changes | Printed average change |
|---|---:|---:|---:|---:|---:|
| AWQ | +0.720 | +0.365 | −0.184 | +0.197 | +0.19 |
| GPTQ | +0.263 | +0.990 | −0.338 | +0.108 | +0.12 |
| SR-V2 | +1.193 | +0.750 | −0.384 | +0.316 | +0.32 |

**One small consistency issue.** The ten displayed GPTQ changes sum to 1.08 points. Under rounding to the nearest 0.01, their unrounded mean can be in [0.103, 0.113]. The reported average change of +0.12 requires [0.115, 0.125]. The [intervals](70b_w3_rounding.csv) miss by at least 0.002 percentage points. I verified the printed row and columns visually. This discrepancy is too small to change the conclusion about response size. Recompute the task deltas and average from the same unrounded checkpoint scores before updating the table. The available evidence cannot identify which entry or calculation differs.

## 3. Compare alternative recipes on their own panels

**Random QA.** On [Table 57’s six models](https://arxiv.org/pdf/2611.11079v1#page=43), subtract the random-QA gain from the FragCal gain within model. Their shared reference cancels algebraically. The [six differences](random_qa.csv) in points are −0.99, −0.59, +1.27, +1.48, +1.56 and +0.13. They average **+0.477**. Every leave-one-out mean is positive (+0.260 to +0.770), while a two-sided exact model sign-flip test gives 0.34375. The contrast changes both a generic-text anchor and source allocation. It cannot identify the causal effect of ranking tasks by fragility.

**MMLU transfer.** [Table 58](https://arxiv.org/pdf/2611.11079v1#page=44) compares 32 ARC/OpenBookQA supplements with 32 MMLU supplements on top of Pile-128. The [five printed model gains](supplements.csv) average +1.506 points on MMLU. All five are positive, and 19 of 20 paired seeds improve. The minimum possible two-sided model sign-flip probability with five nonzero differences is 0.0625, attained here. The paper’s hierarchical bootstrap and this discrete check use different assumptions. Neither makes the 20 seed pairs independent model draws. Both sign-flip checks assume independent sign symmetry at the model level and are exploratory.

**Overlap.** [Table 59](https://arxiv.org/pdf/2611.11079v1#page=44) records 4 MMLU, 10 ARC-Challenge, 5 ARC-Easy, 22 OpenBookQA question-key matches and two HellaSwag completion matches [summed across four seeds](overlap_counts.csv). A match can recur between seeds. These figures cannot identify unique affected items, prove full duplication or supply a correction to accuracy.

## 4. A test with an interpretable null result

Use the [overlap tool](../overlap/README.md) on both candidate pools and the evaluation sets. Save separate masks for matching stems, verified full items and matched completions. Construct equal-token calibration twins with matched source proportions, one retaining verified overlaps and one replacing them from the same source and length bin. Preserve the same set of held-out questions for both runs, then report a second comparison with flagged questions removed from **both** arms. A gain confined to flagged questions supports an item-specific explanation. A residual gain on clean questions motivates the format and activation controls in [experiment 2](../README.md).

## Reproduce

Run `python -B ptq/research_opportunities/fragcal/task_panels.py` from the workspace root. It extracts the printed cells from [page-marked text](https://arxiv.org/pdf/2611.11079v1) using exact rational arithmetic. It checks task names, seed counts, aggregate tolerances, and the specific W3 discrepancy. See the [original six-model reanalysis](README.md) for the different estimand at smaller scales.
