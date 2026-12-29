# Why eight individually good code edits can make a model worse

**Reanalysis of saved GPT-2 results.** Beginning with two-bit nearest rounding, choosing up to eight edits per output row using their original individual scores raised mean negative log likelihood in 23 of 24 held-out windows. Updating the scores after every edit lowered it in all 24. Beginning with compensated rounding reduced the scale of the effect. At four bits the comparison varied by text. These counts describe this pilot only.

## A score is conditional on the codes around it

For one output row, let e be decoded minus original weights. Let H be the mean input outer product and use half the mean squared reconstruction error, `F = e H eᵀ / 2`. Changing coordinate j by a signed step d reduces F by

```text
gain(j,d) = −d (eH)ⱼ − d² Hⱼⱼ / 2
```

This is exact for a single change on a fixed grid. For a batch, subtract the sum of `dᵢ dⱼ Hᵢⱼ` over distinct pairs i < j from the sum of the individual gains. When the channels are correlated and edits point in the same direction, their interaction can consume the entire expected improvement.

Take one token with eight features all equal to 1 and eight weight errors of −0.1. Each coordinate permits a +1 code step. The original output error is −0.8. Any one step makes it 0.2, reducing half squared error from 0.32 to 0.02. Executing all eight makes it 7.2 and raises the loss to 25.92. The sum of the individual gains is 2.4, but the 28 pair terms each cost 1. After the first change, rescoring rejects every remaining +1 step.

## What the pilot measured

Only the attention and MLP output projections in each of 12 GPT-2 blocks changed. The remaining weights stayed in floating point. Each row uses fixed min/max grids in groups of 128 columns. The two starts use nearest rounding or a local GPTQ-style implementation with natural column order, static grids and 1% relative damping. The edit objective uses the original undamped input Gram. It uses activations captured from the floating model for all 24 projections.

Each text contributes eight contiguous, nonoverlapping windows of 129 tokens with 128 next-token targets each. One PTQ note supplies calibration. A different PTQ note and two essays supply the three held-out sets. The tables report unweighted means across 24 projection MSEs on calibration and across eight window losses per held-out text, in nats per token. The end-to-end evaluation activates all changed projections together.

| Start at two bits | Edits per row | Calibration MSE | PTQ note | Essay 1 | Essay 2 |
|---|---:|---:|---:|---:|---:|
| Nearest | 0 | 0.82764 | 7.8965 | 6.8233 | 6.7724 |
| Nearest, one exact edit | 1 | 0.54095 | 7.5269 | 6.4405 | 6.4162 |
| Nearest, stale scores | 8 | 2.08052 | 8.5017 | 7.9809 | 7.8813 |
| Nearest, full refresh | 8 | 0.28744 | 6.7940 | 5.9629 | 5.9849 |
| Nearest, shortlist refresh | 5.32 | 0.34512 | 6.6060 | 5.9129 | 5.8994 |
| Nearest, same count, stale | 5.32 | 0.79411 | 7.0966 | 6.7745 | 6.8256 |
| Compensated | 0 | 0.04616 | 5.2518 | 4.6321 | 4.5796 |
| Compensated, stale scores | 7.88 | 0.10119 | 5.3336 | 4.6859 | 4.6668 |
| Compensated, full refresh | 7.58 | 0.03742 | 5.2384 | 4.6169 | 4.5392 |
| Compensated, shortlist refresh | 4.75 | 0.03980 | 5.2460 | 4.6033 | 4.5612 |
| Compensated, same count, stale | 4.75 | 0.04721 | 5.2451 | 4.5929 | 4.5748 |

**The useful control is the matched count.** Full refresh searches all unused coordinates again after each accepted change. Shortlist refresh freezes the top 32 candidate positions and directions, updating their gains by the pair term after each choice. The matched control takes the same number of original proposals per row without refreshing. From nearest rounding, the shortlist beats that control on all three mean losses. From compensated rounding it improves local MSE but loses to the matched control on two of the three texts. An explanation based solely on the number of changes misses the first comparison. A claim of universal end-to-end improvement fails the second.

## The four-bit counterexample

From the four-bit compensated start, stale scores more than double mean calibration MSE, from 0.001747 to 0.003906. Yet held-out PTQ loss falls from 4.833185 to 4.829255, improving in seven of eight windows. Both essay means rise. Even a correct calculation of the local objective leaves open what the downstream network does with the perturbations.

A follow-up should change the calibration text, keep the same count control, and repeat on independent documents with the same projection set. Report per-document differences. Adjacent windows from three texts provide limited information about generalization. No runtime or packed weight advantage follows from these data. The tables were recomputed from saved CSV rows, without rerunning GPT-2. The CSV files alone cannot authenticate the original model revision or input token hashes.

## Evidence and recomputation

[Experiment script](code_steps.py) · [Nearest projection losses](code_steps_layers.csv) · [Nearest window losses](code_steps_nll.csv) · [Compensated projection losses](code_steps_gptq_layers.csv) · [Compensated window losses](code_steps_gptq_nll.csv)

Run `python -B ptq/research_notes/review_synthesis/summarize_code_steps.py` from the workspace root. The [aggregation script](summarize_code_steps.py) checks all projection and window keys, common floating results and matched edit counts. The [complete summary](code_steps_summary.tsv) includes the first-order controls, all four-bit settings and the number of windows improved over the starting point.

Compare the original GPTQ release (workspace file `ptq/code-walkthroughs/details/gptq.md`) and [rounding order](../../../implementations/rounding.md) before transferring this pilot to a different quantization pipeline.
