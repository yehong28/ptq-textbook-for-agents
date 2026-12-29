# Low-rank error compensation

## Core

- [ZeroQuant-V2 (2023)](https://arxiv.org/abs/2303.08302) — Low-rank compensation keeps a compressed matrix and restores part of what its quantizer lost. The singular spectrum of the residual gives an explicit answer to how much squared weight error an additional rank can remove.
- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — The quantized matrix can change in response to its correction. Alternate the low-bit approximation and the low-rank approximation. The decomposition before task training is a PTQ algorithm in its own right.
- [QERA (2024)](https://arxiv.org/abs/2410.06040) — Formulates correction in terms of expected layer-output error. This gives a closed-form reference for comparing practical approximations that ignore input correlations or use cheaper scaling statistics.

## Methods

### Change the metric used to fit the correction

- [LQ-LoRA (2023)](https://arxiv.org/abs/2311.12023) — Its data-aware decomposition weights the approximation by a Fisher estimate. In a PTQ comparison, score the decomposed weights before updating any adapter so that optimization on task labels cannot mask a poor factorization.
- [LQER (2024)](https://arxiv.org/abs/2402.02446) — Uses activation-derived rescaling to reshape the spectrum of the weight error. The rescaled residual may admit a much better truncated approximation at fixed rank.
- [EoRA (2024)](https://arxiv.org/abs/2410.21271) — Builds an eigenspace-based correction using calibration activations and no subsequent task training. Check transfer across input distributions before treating an activation-weighted fit as a general repair.
- [Align, Then Correct (2026)](https://arxiv.org/abs/2610.08164) — Aligns outputs under a Fisher-weighted asymmetric objective, then collects statistics again for a rank-constrained first-order correction. The second estimate measures an already changed model.

### Decide which signal to protect before rounding

- [QLLM (2023)](https://arxiv.org/abs/2310.08041) — Reassembles activation channels and learns a small low-rank correction. Separate how much the transformation prevents from how much the auxiliary weights repair.
- [ResQ (2024)](https://arxiv.org/abs/2412.14363) — Protects a principal subspace of the activations at higher precision. It gives a useful comparison against protecting singular directions of the weight error at an equal number of auxiliary bits.
- [ODLRI (2025)](https://arxiv.org/abs/2506.02077) — Initializes the low-rank component to represent activation-sensitive weights. This assigns the two components different roles before they compete to explain the same residual.
- [Preserve-Then-Quantize (2026)](https://arxiv.org/abs/2602.02001) — Allocates some rank to the leading activation-scaled directions before quantization and reserves the rest for repair. The split itself becomes an optimization variable.

### Correct errors that arise at the input

- [QEP (2025)](https://arxiv.org/abs/2504.09629) — An earlier quantized layer changes the input on which a correction must work. Its propagated-error objective supplies a comparison with unconstrained compensation folded into the main matrix.
- [ResCom (2026)](https://arxiv.org/abs/2610.35955) — Feeds the activation rounding residual into a low-rank correction. This addresses a varying input-dependent signal that a constant approximation to the weight residual may fail to capture.

## Future work

### Does a residual have a stable effective rank across domains?

QERA gives an optimum for a chosen input distribution. Fit separate corrections on code, dialogue and mathematics. Compare their principal angles, then evaluate every correction on every domain. A flat transfer curve despite large angles would mean that many subspaces are functionally interchangeable. Test whether a common subspace selected by worst-domain error can match separate corrections at a smaller total rank.

### Can a rank budget be assigned to paths through a block?

Two adjacent projections may each exhibit a large residual that the other already cancels. Compare allocating one rank at a time by a matrix’s own singular spectrum with allocating it by reduction in the final residual-stream error. Refit downstream corrections after each addition. On small blocks, enumerate allocations to separate poor scoring from a failure of greedy allocation itself.

### When is preserving a direction better than repairing it?

Structured Residual Reconstruction already splits the rank before and after quantization. The remaining question is whether one can predict the right split without trying every value. Measure how removing a leading singular direction changes the distribution of group maxima. A direction with moderate energy might improve many neighboring codes. Test whether this spillover predicts the best split beyond the singular values alone.

### Can a correction survive being quantized itself?

Most rank arguments assume that the two factors retain adequate precision. Insert an invertible change of basis between them and its inverse on the other side. The product is unchanged before rounding. Optimize this basis for factor quantization and test it against spending the same bytes on fewer, wider columns. A win confined to the calibration domain would suggest overfitting the representation of the repair.

### Which corrections can be absorbed into the original codes?

Given a fitted low-rank product, search a small neighborhood of each affected group’s legal codes and scales. Score candidates against the corrected output, then discard the product entirely. Compare with direct optimization of the same output objective from the original grid. If equally expensive direct search wins, the factorization offered no useful intermediate direction for a fixed-format model.

### Is a second correction using fresh information?

Align, Then Correct takes new statistics after applying its first solution. Run a second solve with old statistics, with fresh activations only and with both fresh activations and gradients. Give a one-pass fit the same total rank and observations. A benefit from fresh gradients only when the first step is large would motivate an adaptive rule based on the actual displacement of the output distribution.

### Can the error from rounded activations be predicted from their codes?

ResCom can directly observe a rounding residual during conversion. Ask how much of the same correction is recoverable from the code, scale and neighboring groups alone. Estimate the conditional residual on training inputs, then compute the unrecoverable conditional variance on fresh inputs. A large remaining variance in directions amplified by the weight matrix would set a limit on any predictor using those observables.

### Should different heads share the same correction directions?

A common input creates an opportunity to share a right factor across query, key and value projections. Compare a stacked factorization, separate factors and a shared subspace with private extensions. Match total scalar count. Compare attention outputs as well as projection errors. An apparent saving in rank may be an artifact of repairing the largest matrix at the expense of a small but sensitive head.

### How much covariance estimation does a low-rank repair need?

The exact activation-weighted optimum can be fragile when the number of independent examples is smaller than the input dimension. Estimate a shrinkage path from diagonal scaling to full covariance. Compare the rank order of candidate corrections on fresh documents. A useful stopping statistic is the stability of the selected subspace across resamples, especially when the residual spectrum has no clear gap.

### Can a frozen repair generalize across neighboring checkpoints?

Quantize two nearby checkpoints independently with identical settings, then exchange their corrections. Relate the loss to changes in scale boundaries, code assignments and activation subspaces. Repeat with shared scales to separate discretization jumps from changes in the underlying weights. If the right factors transfer but the left factors fail, one could reuse the expensive subspace estimate and only refit coordinates.
