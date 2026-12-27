# Activation PTQ | outliers, smoothing and the reduction axis

Use this when weight-only accuracy survives but activating the input quantizer breaks a projection. Identify whether the failure is a graph rewrite, a wrong scale axis, a bad range or an interaction between the two operands.

## Identify what shares a range

Use `W[m,d]` and `X[d,n]` with valid token positions in columns. On a signed symmetric grid with largest code `qmax`, compute a positive step by dividing the absolute peak by `qmax`. Give an all-zero group a neutral step and zero codes. Distinguish these reductions.

| Quantity | NumPy reduction on absolute values | Result |
| --- | --- | --- |
| Dynamic activation peak per token | `np.abs(X).max(axis=0, keepdims=True)` | `[1,n]` |
| Calibration peak by input channel | `np.abs(X).max(axis=1)` | `[d]` |
| Matched weight peak by input channel | `np.abs(W).max(axis=0)` | `[d]` |
| Weight peak per output row | `np.abs(W).max(axis=1, keepdims=True)` | `[m,1]` |

For `[batch,length,d]` hidden states, the per-token reduction is over the last dimension. A per-channel calibration statistic and a per-token quantizer can coexist. A dynamic token scale should give identical decoded values for a token alone and beside an unrelated larger token, with the captured input held fixed. Run this check before attention or any cross-token operation.

## Choose the intervention

- **Ranges differ across tokens.** Compare a static baseline against per-token activation quantization with unchanged weight grouping. [ZeroQuant, section 4.1](https://arxiv.org/abs/2206.01861v1) pairs token-wise activations with grouped weights. A large feature within a token still sets that token's scale.
- **A few channels dominate repeatedly.** [LLM.int8(), section 3.2, Eq. 8](https://arxiv.org/abs/2208.07339v2) separates exceptional input dimensions for higher-precision products. Test this as a diagnostic by splitting matching weight columns and activation rows. Refit ranges on the remaining entries and add each contribution once. Report the exceptional set's size and stability across batches.
- **Both operands must use narrow grids.** [SmoothQuant, Eq. 4](https://arxiv.org/abs/2211.10438v7) proposes channel factors `d_j = a_j^α / b_j^(1-α)` from activation peaks `a` and matched weight peaks `b`. The check uses one on inactive channels. Record any floor or clipping applied to these factors. At α zero this rule still changes the weights. Include the identity explicitly.

## Verify the rewrite before rounding

Compute `V = W * d` and `Z = X / d[:,None]`. Verify `V @ Z == W @ X` within working precision. If the reciprocal is folded into an affine normalization output, divide the matching gain and offset and inspect every consumer. A shared input to query, key and value projections needs consistent compensation across all three. An unmodified residual consumer can invalidate an otherwise exact local rewrite. Stop if full-precision replay changes.

## Local diagnostic and expected signals

Run [activations.py](../checks/activations.py). The fixture uses signed levels −3 through 3, per-row weights and dynamic per-token inputs. Pass actual decoded operands `U,A` to `decompose(W,X,d,U,A)`. The exact output error is

    ew = (V - U) @ Z
    ea = U @ (Z - A)
    W @ X - U @ A = ew + ea

Report squared norms and twice the inner product divided by token count. Activation-only error uses `V @ (Z-A)`, which differs from `ea` after weight rounding. Adding two independent ablation losses omits the interaction.

On the fixture α zero minimizes weight-only error, whereas α 0.5 minimizes joint error among the tested settings at 2.14937. Swapping the activation axis changes it to 3.82378 and breaks token independence. Use these numbers to check the implementation. Select α on separate evidence.

Freeze the selected transform and static ranges on independent documents. Compare saturation fraction, loss on ordinary positions, worst-token loss and final task behavior. A lower maximum alone cannot justify a transform that moved the error into sensitive weight columns.

[Core ideas](../core/activations.md) · [Probe](../checks/activations.py) · [Paper index](../papers/activations.md)
