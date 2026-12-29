# Jointly round the three weight vectors of one SwiGLU channel

**First choice for a methods project.** Start from the strongest reproducible W2A16 group-128 scalar checkpoint. Take one hidden channel, try a handful of gate and up rows, and for *each* such pair compute the best representable down column for the actual block output. Then keep the best triple. This replaces three independent rounding decisions by one decision while leaving the bitstream format intact. All improvements, speed and originality are unverified. The derivation below is a proposal.

## Why this is a plausible improvement

An up row that shrinks the intermediate signal may look bad until the down column is allowed to compensate. The down column has a separate code in each output row. Conditional on the hidden signal, all those choices are independent in an unweighted squared output loss. At fixed group scales this makes the combinatorial third step cheap.

Consider two calibration tokens whose nonzero inputs are `[8, .8, .5]` and `[8, .9, .5]`. Pad to a legal group. Let every scale be one and legal signed codes be −2, −1, 0, 1. Fix the gate at [1,0,0] and divide the intermediate activations and targets by the common positive SiLU(8). In one output coordinate the teacher wants [−1,−1].

| Up row | Down code | Predicted output | Sum of squared errors |
|---|---:|---|---:|
| [0,1,0] | −1 | [−.8,−.9] | .05 |
| [0,0,1] | −1 | [−.5,−.5] | .50 |
| [0,1,0] | −2 | [−1.6,−1.8] | 1.00 |
| [0,0,1] | −2 | [−1,−1] | 0 |

At down code −1, any nonzero first up code overshoots and the best legal up row on these three inputs is [0,1,0]. At this up row, −1 is the best down code. A greedy optimizer alternating these two projections stalls. The joint update reaches zero. This example isolates the up/down interaction with a fixed gate. Its frequency and importance on real models are unknown.

There is a second, distinct failure mode. For the same target and code grid, offer activations [.7,.7] and [.8,.9]. The first admits a perfect continuous fit, while the second does not. Rounding the first fit to −1 gives .18 loss. The second at −1 costs only .05. This establishes why a continuous solve followed by rounding only the winner can misrank discrete proposals.

## The conditional optimum

Let X have T tokens and d features. Use gate and up matrices with one row per intermediate channel. Let A be the T × m SwiGLU activation and write the down weights as m × d for convenience. Its row i below is column i in a PyTorch linear weight. Let R = A D − Y, with Y the teacher target, and let a and w be the current activation column and output row for channel i. The residual excluding that channel is C = R − a w.

For a proposed pair of **decoded** gate and up rows g and u compute

    b = SiLU(X g) ⊙ (X u)
    v = bᵀ b
    c = −bᵀ C = (bᵀ a) w − bᵀ R

For output j let G_ij be the actual list of representable values of its down weight, using that row's existing group scale, zero point, clipping and storage round trip. With no tie preference other than keeping the incumbent, the answer is

    w'_j = nearest in G_ij to c_j / v
    score(b) = v ||w'||² − 2 c·w'

The common term ||C||² cancels across proposals. This is exact in real arithmetic for this fixed input, squared output loss and fixed grids. It follows by expanding ||C + b w'||² and minimizing a scalar quadratic per output. Handle v = 0 by keeping w. Compute the incumbent score with its *actual* w before comparing. Include its unchanged input rows with a freely reoptimized down column as a separate candidate. Exclude padding, masks, tied values and any banned codes. For arbitrary nonuniform fixed levels a small lookup suffices. For affine integers use nearest with clipping and verify the actual decoded value. Round and replay selected edits in the target execution dtype.

Two useful variants preserve the formula.

* With token weights, place the same diagonal weights in all token inner products. In an MoE, b and a include the token's actual mixing weight for this expert and are zero elsewhere. Use the residual of the *whole mixture* and gather only tokens that reach the expert. This is exact for frozen current-layer routing. Recompute subsequent routes after committing upstream edits.
* For a penalty λ||w'−w||², replace v by v+λ and c by c+λw throughout. With a cap of k changed down codes, take the k largest positive per-output savings at fixed b. Use this to test whether improvements come from a handful of coordinated edits.

**A check against channel rescaling.** For the fixed C, the lowest possible loss using the old hidden direction a and *arbitrary real* output weights is ‖C‖² − ‖aᵀC‖²/‖a‖² for nonzero a. Any scalar multiple of a is already covered. The toy's lower bound is 2 − 1.7²/1.45 = 1/145, strictly above the legal joint solution. Count how often a new legal solution beats that bound on unseen tokens, holding all other channels fixed. This is sufficient evidence of a useful direction change on those tokens. Failure to beat the bound does not prove the effect is rescaling.

The result does not solve an entire weight group, a correlated output metric, a normalized residual stream or the end-to-end model objective. A learned rotation between the hidden activation and down weights destroys the one-column structure unless it is a permutation or a signed permutation. With dynamic activation quantization, changing b may change other channels' scales. Use an ordinary weight-only coordinate system for the first claim.

## Building a shortlist without a full backward pass

1. Cache the deployed-prefix input, the teacher target and the decoded low-bit MLP outputs. For one matched control set Y to the original MLP applied to X. For a second, use the original block output on its own input less the current residual path, isolating how much comes from absorbing earlier errors.
2. Compute P = R Dᵀ in tiles. The unrestricted improvement from changing a alone with w fixed is ||P_i||² / ||w||². This is a prioritization heuristic for the joint move, **not an upper bound on the joint improvement**. Mix the top 1% with a small random sample, dead columns and channels whose output row alone can improve. Treat zero w separately.
3. Start with four choices per input branch including identity. Draw legal groups from a second quantizer on the same grid, local single-code moves and a residual-directed replacement. For the latter, aim at a* = a − P_i / ||w||² for nonzero w. Given an alternative gate, the up row is a linear fit with design diag(SiLU(Xg)) X. Score a few legal neighboring up rows against a* using only changed groups. Keep an independent cartesian shortlist for the main comparison so every control sees the same candidates. Charge conditional proposal generation separately.
4. Stack b for the chosen channels and candidates. Compute the expensive terms bᵀR in one tiled multiplication. Discard candidates that cannot beat the incumbent even with unrestricted real-valued w' (lower bound −||c||² / v when v > 0 and no penalty). Decode the actual grid for the rest.
5. For each channel retain the best triple, score the joint batch by recomputing its total residual change, and accept only a decrease. If a batch fails, halve it, refresh the accepted residual and rescore remaining edits. Stop after a fixed number of passes. Never sum stale isolated improvements and call that the gain.
6. Store only legal codes and the original scales. Compare exported tensor shapes, metadata, weight bytes and logits after reload. Re-run the next block with the new upstream state. A lightweight beam can keep two prior block variants only if its extra evaluations are budgeted for every competing optimizer.

For a candidate changing one gate and one up group, compute each preactivation change using only X at the group's input columns. The old and new down contribution difference has rank at most two. Its batch interactions can also be accumulated from small Gram matrices. Recomputing the residual directly is a simpler first check.

### Cost on memory-rich hardware

For T = d = 4,096 and m = 14,336, gate and up preactivations plus A use 336 MiB at 16 bits. R takes 64 MiB FP32. Materializing P costs another 224 MiB FP32. A panel of 144 channels × 16 pairs uses 36 MiB each for b and bᵀR in FP32. The bᵀR multiply costs about 77.3 GFLOP, roughly 5.36% of the three dense MLP forward multiplies, counting a fused multiply-add as two operations. Computing P for all rows costs one more down-sized multiply, about one third of that forward. These estimates exclude regeneration, proposal creation, memory traffic and rescoring. Cache and block-shard first. Measure before choosing how many channels to revisit. No specific Intel throughput is assumed.

## Closest overlaps and how to try to disprove the idea

| Existing mechanism | What remains to demonstrate |
|---|---|
| [D²Quant, Algorithm 1](https://arxiv.org/pdf/2602.02546#page=5) coordinates up and down through a foldable scale. [InvarExplore, Algorithm 1](https://arxiv.org/pdf/2502.06844#page=6) searches joint transformations of adjacent layers with requantization. | Add a scaling-only control, then count improvements exceeding the continuous old-direction bound. |
| [LPCD, p. 7 and Appendix A.1.3](https://arxiv.org/pdf/2512.01546#page=7) optimizes the same residual-inclusive MLP target, freezing the gate and alternating relaxed up/down updates with layerwise quantization. | Use its [implementation with enable_ud explicitly true](https://fujitsuresearch.github.io/OneCompression/algorithms/lpcd/). First hold our gate fixed, then measure what allowing gate edits adds at equal cost. |
| [COMQ §3.1 Eqs. 5–7](https://arxiv.org/pdf/2403.07134#page=7) solves the discrete coordinate step for fixed activations. [Variable projection](https://arxiv.org/pdf/2007.13171#page=3) eliminates a continuous linear subproblem for each nonlinear feature choice. | Neither elementary step is a novelty claim. Test the gain from ranking legal nonlinear input pairs by their *already discretely optimized* outgoing column. |
| [SACQ Eqs. 14–17](https://openreview.net/pdf?id=zpXMAB7b1x) models gate and up sensitivity through the product and down projection in a VLA quantizer. | Show that the best legal output code *conditional on each nonlinear candidate* beats the first-order score on the same proposed edits. |
| [TReQ, sequential block reconstruction](https://openreview.net/pdf?id=m6tf9gModK) refits the output transform after fixing upstream choices. [GSQ Tables 1 and ablations](https://arxiv.org/pdf/2604.18556#page=8) optimizes blocks and then scales. | Compare against first selecting a pair with frozen D, then fitting that down column. Also compare extra GSQ or SignRound optimization using equal time. |
| [JointQ §5](https://arxiv.org/pdf/2611.20384#page=26), [DuetQ](https://arxiv.org/abs/2612.41241) and [2PTC](https://arxiv.org/abs/2612.37417) improve interdependent codes and grids or fit the values that error feedback actually rounds. | Hold their final integer grids fixed and test the added value of crossing the nonlinearity during discrete search. Check full-precision exceptions and rotations before selecting a compatible start. |
| [QuantForge](https://arxiv.org/html/2609.34680) includes coupled activation and weight corrections. [SchurQuant and additional baselines](scalar.md) make improved residual targets credible independent sources of gain. | Attribute the gain using the same target, initial checkpoint, edit menu, tokens and total device time. No claim of priority follows from the papers checked. |

### The decisive comparison

| Arm | Choose gate and up | Choose down |
|---|---|---|
| 0 | Unchanged | Unchanged |
| 1 | Unchanged | Best legal column |
| 2 | Best pair for fixed down | Frozen |
| 3 | As in 2 | Best column after pair is chosen |
| 4 | Best pair after evaluating each with its own down column | Best conditional column |
| 5 | Repeat arm 3 or reverse its order to consume the same device time as 4 | Coordinate descent |
| 6 | Best established block optimizer with equal extra device time | Its ordinary rule |
| 7 | Choose the pair minimizing −‖c‖²/v on nonzero candidates, using zero for v = 0 | Quantize only the continuous winner's down column |
| 8 | LPCD with the up/down submodule enabled, matched extra time | Its native rule |

Match accepted edit counts in a secondary control. Also compare the same input proposals paired with an equal-cost random set of other channels. Count moves like the example above that improve only jointly. Keep the empirical advantage of arm 4 over the best other arm as the decision statistic. A higher number of unusual moves alone is insufficient.

**Proposed gates.** On four spaced layers, two fresh calibration draws and document-disjoint evaluation states, seek at least a 1% relative reduction in held-out squared block error over the best cheaper control on a majority of the layer/draw pairs. Require a corresponding advantage in end-to-end development KL or task accuracy on a rebuilt 8B. If arm 3 or 5 matches arm 4, abandon the conditional contribution. For a 70B confirmation aim for at least 0.5 absolute points on the matched five-task panel at identical bytes, report the paired uncertainty, and include a second task family and independent quantizations. The numerical gates are proposed filters, not power calculations or evidence of gains.

[Scalar evidence and exact two-branch derivation](scalar.md) · [Benchmark calculations](benchmarks.md) · [MoE extension](moe.md) · [Index](README.md)
