# Where did the outlier go?

**What paid for the smaller activation range?** Look at the consumer of the transformed tensor. The cost may appear in a bias, larger weight columns, a lossy merge or a more expensive set of coordinates. A plot of activation maxima alone cannot discriminate these mechanisms.

Start with [activation ranges](../core/activations.md) and [equivalent rotations](../core/rotations.md). Each implementation trace below follows a specific released path. The calculations in this chapter are synthetic controls for diagnosing a port.

## Recognize the operation at a linear boundary

| Trace | What changes | First invariant to check |
|---|---|---|
| [Outlier Suppression+](traces/Outlier_Suppression_Plus.md) | Subtract channel midpoints, then divide selected coordinates by a scale. Each consuming projection changes its bias and columns. | Preserve every dense output, including the value at zero input. |
| [SmoothRot](traces/smoothrot.md) | Fold reciprocal scales into the up and down projections of a gated MLP. Mix the product online. | Keep the scale on the linear branch. Verify scaling precedes mixing. |
| [QLLM](traces/QLLM.md) | Replace an outlying channel with several smaller copies. Merge ordinary channels to recover the original width. | The split preserves the product. Measure the merge error with rounding disabled. |
| [ResQ](traces/project-resq.md) | Project onto complementary subspaces, rotate within each and allocate extra bits to the high-energy coordinates. | Check the sum of both dense products and the energy assigned to each grid. |

## A single input on which all four agree

Use a row input `x=(8,2,1,1)`, a PyTorch weight row `w=(1,1,2,−1)` and zero bias. The reference output is 11. Freeze the following choices by hand to test the algebra independently of calibration.

1. **Shift and scale.** Subtract 6 from the first coordinate and divide it by 2. The transformed input is (1,2,1,1). Double the first weight and add 6 to the bias. The linear part contributes 5 and the offset restores 11. A bias computed with the already doubled weight would add 12, leaving an error of 6 on every input.
2. **Scale and mix.** Interpret x as the gated MLP product. Halve its first component by halving the corresponding up row. Double the first down weight. Apply a normalized two-point Hadamard to adjacent pairs on both sides. The resulting rows are (6,2,2,0)/√2 and (3,1,1,3)/√2. The dot product is (18 + 2 + 2)/2 = 11.
3. **Split and merge.** Replace the first activation by (4,4) with weights (1,1). Width temporarily reaches five. Average the last two equal activations and add their weights, yielding activation 1 and weight 1. The final dot product is 4 + 4 + 2 + 1 = 11.
4. **Protect one direction.** Choose the first axis as the protected subspace and move it to the last position on both sides. Its product contributes 8 and the complement contributes 3. The protected activation carries 64/70 of this row's squared energy. A four-bit main grid and eight-bit protected grid would use 20 nominal bits for this vector, averaging five bits per coordinate. The released one-eighth fraction gives 4.5 bits where applied.

The two-point blocks and one-quarter fraction make the arithmetic visible. They are not fitted configurations. Even a perfect match on this input tells little about which operation was implemented.

## Perturb one coordinate and predict the error

Change only the last input from 1 to 3. Keep every transformation fixed. The reference falls from 11 to 9. The affine fold, paired orthogonal transform and exact subspace products still give 9. The split remains exact too. But the merged activation is now 2 with weight 1, so the merged result is **12**.

For activation pair (a,b) and weight pair (u,v), the reference minus merged output is `(a−b)(u−v)/2`. Here that is −3. Repeat on equal activations to make the error disappear. This distinguishes a merge discrepancy from a misplaced affine offset, which stays constant across the perturbation. The QLLM trace also shows why a low matching score in the release cannot certify a small dense error.

If a paired transform fails before rounding, feed the zero vector and then one unit vector per suspect channel into the same boundary. The zero response isolates the offset. Subtract it from each unit response to recover the effective weight columns. For a nonlinear block insert the probe at the linear input, since a probe through SiLU also changes the gate.

## When the dense control passes

**Match the statistic.** Keep the first batch fixed when checking OS+ migration. Change it deliberately to measure how much the chosen transform depends on it. For SmoothRot log both signed and absolute weight maxima. For QLLM save the installed merge pairs and the trial pairs in original channel coordinates. For ResQ compare the projected energy under the uncentered moment actually accumulated by the program. A change in eigenvector sign by itself leaves the projector unchanged.

**Measure the cost where it occurs.** Compare activation-only, weight-only and joint rounding using the same captured inputs and the fitted grids for each transform. Include a dense post-merge reference for QLLM. Score ResQ against another subspace at the same rank and bit budget before comparing it with uniform four-bit quantization. The example ResQ evaluation keeps weights at 16 bits. The SmoothRot example uses GPTQ, whereas its α sweep uses direct rounding.

**Verify inference separately.** Count temporary split coordinates, activation gathers, online Hadamards, scales, offsets and high-precision payloads. Inspect the dtype and layout actually read by the kernel. A folded scale can remove one online multiplication without removing the surrounding transform. Use identical held-out tokens for quality, then profile prefill and cached decode separately. The dense identities predict neither the best rounded model nor its speed.
