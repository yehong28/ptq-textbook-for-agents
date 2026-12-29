# Why two weight quantizers can trade places

**Which comparison changed the winner?** Start with a single projection on the same token windows. Record the dense target, the input that actually reached the candidate, the decoded weights and the packed layer's output. A change in the first two can reverse a ranking before packing enters the experiment.

## Choose a question before running the baseline

| Question | Hold fixed | Change |
|---|---|---|
| Does error feedback help? | Starting weights, groups, levels, clipping bounds, column order, damping and input samples | Compare independent nearest rounding with compensation |
| Does the transform help? | Dense function, calibration split, bit budget, grouping rule and rounding solver | Refit the grid in each basis and compare outputs in original coordinates |
| Do exceptions justify their cost? | Total stored bytes, including metadata, and the evaluation workload | Trade ordinary precision for retained values |
| Does the implementation preserve the result? | Fitted codes, metadata, permutations, inputs and biases | Compare independent decoding, checkpoint reload and kernel execution |

The first experiment fixes the actual numerical grid. The second lets it move because the transform is meant to change which values set the step size. For an end-to-end comparison allow each method its own fit, then report how much calibration and storage each used.

## Work through a reversal with no packing

Use a row `w=(0.2,0.4)`, a unit grid containing zero and one, and two calibration tokens `(1,1)` and `(1,2)`. Their mean outer product is `H=[[1,1.5],[1.5,2.5]]`. Use zero damping. Score the mean squared output change, with no factor of one half beyond averaging the two tokens.

When fixing coordinate i to q, the best remaining continuous coordinate j moves by `(wᵢ−q) Hᵢⱼ/Hⱼⱼ`. Different orders now yield different final codes.

- Fix the first coordinate to zero. The second moves to `0.4 + 0.2 × 1.5/2.5 = 0.52` and rounds up.
- Fix the second to zero first. The first moves to `0.2 + 0.4 × 1.5/1 = 0.8` and rounds up.

| Method | Decoded row | Calibration MSE | MSE on tokens (1,0) and (0,1) |
|---|---|---:|---:|
| Independent nearest | (0,0) | 0.68 | 0.10 |
| First coordinate first | (0,1) | 0.58 | 0.20 |
| Second coordinate first | (1,0) | 0.08 | 0.40 |

The inverse diagonal is (10,4). The [OBC](traces/OBC.md) greedy scores are 0.004 and 0.04, so its local criterion commits the first coordinate first. Descending activation energy in [GPTQ](traces/gptq.md) favors the second. Both continuous corrections are exact. Neither protects against the loss of correlation on the second token set. These are hand calculations under a shared grid. The released programs also make different choices about fitting the grid and damping.

If an implementation misses the intermediate 0.52 or 0.8, check the permutation of both Hessian axes and the free-coordinate solve with the [GPTQ numerical diagnostic](../details/weights.md). If it reaches the expected intermediate value but picks a different code, log the scale and zero point at that step. In the GPTQ trace, a group starting inside a tile may fit from weights that have yet to receive the within-tile feedback. Freeze all group grids before testing whether tile size alone changes the answer.

## Separate local error from inherited error

There is also an interaction within a single output row. In [the GPT-2 edit experiment](edits.md), a score that was exact for one edit failed when eight were applied together. The paired control holds the number of edits per row fixed while allowing their positions to change.

Let X be the dense prefix's token columns, Z the candidate prefix's columns, W the original weights and U the decoded weights in the same basis. Preserve three outputs on identical token positions.

```text
WX − UZ = W(X − Z) + (W − U)Z
            inherited      local
```

The two errors can cancel. Take `W=(1,1)`, `X=(1,1)ᵀ` and `Z=(0.5,1)ᵀ`. Keeping W gives zero local error and misses the dense target by 0.5. A candidate `U=(2,1)` has local error −0.5 and hits the dense target exactly. On a new token where Z equals X, that advantage disappears. Measure both terms and their inner product before crediting a method with correcting upstream drift.

Which inputs should you save?

- [llm-awq](traces/llm-awq.md) advances the floating block output before its scale and clipping search. Its clipping score squares group errors separately. Opposite group errors that cancel at the linear output still cost something there. Compare scaling alone, clipping alone and their combination on a fresh copy of the same weights.
- [FlatQuant](traces/FlatQuant.md) propagates teacher outputs between calibration blocks. Its W4A4KV4 recipe also quantizes activations and cache tensors. Check the dense fold with clipping and rounding disabled, then enable one source of error at a time before comparing with weight-only results.
- GPTQ replays a converted block before fitting its successor. Its finer sequential option also changes the inputs seen by projections within a block. Record the actual hooked tensor at the first disagreement.
- [MagR](traces/MagR.md) uses the last hooked window for magnitude reduction and all windows for the following Gram-based steps. Swap the final two windows of a frozen projection. Compare after shrinking, after GPTQ and after coordinate descent. The logged GPTQ loss covers only the middle step.
- [QuIP](traces/QuIP.md) rotates the metric as well as the weights. The traced Balance diagnostic uses transformed residuals with a restored metric. Compute a matched pair before undoing the transform and independently measure output error afterward. Trace normalization and added ridges also change the reported units.

## Check what extra precision buys

[owq](traces/owq.md) protects whole input columns that remain free to absorb previous errors. Freeze the chosen indices and all ordinary codes, then restore just those columns to their original values. Any difference isolates the value of the updates at the same storage cost. Removing the target-bit argument can also change grid search, making that command a poor control.

[SpQR](traces/SpQR.md) can exclude a scalar while fitting a grid and later decide separately whether to retain it. Record both masks and the decoded grid. Count actual bytes for codes, nested scales, zeros, indices, sparse values and padding. A threshold is insufficient to infer exception density or file size.

Finally, send a basis vector through each suspect input column and subtract the bias. The result should equal the independently decoded column. Include a group boundary, a protected entry and a sparse placeholder whose decoded value is nonzero. Repeat identical token rows across dispatch boundaries, especially seven versus eight rows for the traced AWQ kernels and one versus two for OWQ. A discrepancy confined to one dispatch path warrants a kernel check before another calibration run.

Report paired held-out token losses, bytes and timings separately. These controls can locate a discrepancy in a projection or its representation. They establish no universal ordering of models, corpora or hardware.

[Weight-only PTQ](../core/weights.md) · [Reconstruction](../core/reconstruction.md) · [Evaluation](../core/evaluation.md)
