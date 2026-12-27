# Rotation placement · residuals, RMSNorm, RoPE and GQA

Use when porting QuaRot, QuIP or SpinQuant, debugging dense drift before quantization, or deciding whether learned mixing improved the quantizer. Run `python -B checks/rotations.py`. Use `fixture()` to compare the actual rewrite on a nonsymmetric rotation. An involution such as a symmetric Hadamard can hide an inverse-transpose bug.

## Freeze the graph before rounding

Record which logical axes the checkpoint stores, whether projections are fused, where gains and biases live, the query-to-KV map, rotary pairing convention, head padding, shared readers and tied weights. Disable dropout and replay identical tokens, masks, position IDs and cache history. First compare in FP64 on a small block. Then repeat at the stored dtype to isolate folding error.

Use column tokens `X[d,n]` and `W[m,d]`. For orthogonal R, a reader of `R @ X` uses `W @ R.T`. A writer to a rotated residual uses `R @ W` and rotates its output bias. Undo the basis before comparing hidden states. For statistics computed at this same edge use `H_rot = R @ H @ R.T` with `H = X @ X.T / n`. A different quantized upstream path requires new inputs. A stale H can give a correct dense product and poor compensation.

[QuaRot, Stages 1a–1c, pp. 4–6](https://arxiv.org/pdf/2404.00456v2#page=4) describes the graph rewrite in row-token notation. Apply these checks in order.

- Gain-free RMS normalization commutes with an orthogonal transform. A learned channel gain g generally does not. Fold it as `(W * g[None, :]) @ R.T` into **every** reader and reset the norm gain to ones. Include a router if it consumes this output. At a tied embedding and output head, check whether folding the final gain would require breaking the tie.
- Residual addends must arrive in the same basis. Centering in LayerNorm adds a projection onto the mean-free subspace. Test commutation with that projection separately.
- A general rotation cannot pass through SiLU or a pointwise gate product. If the intermediate is rotated by S after multiplication, the down projection with a rotated residual output becomes `R @ W_down @ S.T`.
- For grouped-query attention, rotate the cached value head k by Sₖ and multiply every corresponding output-projection slice on the right by Sₖᵀ. The script uses `V[kv,channel,history]`, `P[query,history]` for one decoding position and `O[out,query,channel]`. Leaving one reader untouched must break the test. Mixing heads before their distinct probability-weighted sums is generally invalid.

## Distinguish pre-RoPE from post-RoPE

[QuaRot, Eqs. 13–14](https://arxiv.org/pdf/2404.00456v2#page=6) rotates queries and keys after their positional transforms. A single extra orthogonal S preserves a dot product when both operands use it. Folding S into Q and K weights before position encoding instead requires `S.T @ P_i.T @ P_j @ S = P_i.T @ P_j` for each relative position.

**Diagnostic derived here.** Use `q=(1,0)`, `k=(0,1)`, S negating the second coordinate and a counterclockwise relative quarter-turn. The reference and post-RoPE logits are −1. Pre-RoPE gives +1. At equal positions all three give zero. Reproduce `rope_counterexample()`, then test a separate cache append. Verify each key is rotated exactly once and that every query reader uses the matching transform. These are unscaled logits before masks or bias.

## Audit learned rotations

[SpinQuant, Section 3.2, Eqs. 2–4](https://arxiv.org/pdf/2405.16406v4#page=5) optimizes rotations on the orthogonal manifold. Check the optimizer’s transpose, gradient sign, momentum and step normalization against its own convention. The script’s `cayley` is a reference solve for a smooth linear loss, independent of a particular released optimizer.

For Euclidean gradient G let A = (GRᵀ − RGᵀ)/2. Solve (I + ηA/2)R′ = (I − ηA/2)R. The derivative of the linear loss at zero step is −‖A‖²_F. Both step signs preserve orthogonality. A reversed sign is therefore invisible to an orthogonality-only check. A surrogate derivative through quantization need not improve the discrete loss at every step.

Stop attributing gains to a learned basis if the folded dense outputs already disagree. Once they match, compare identity, several fixed random bases and the learned basis at matched grid, grouping, calibration and search budget. Measure held-out loss with weight, activation and cache quantization enabled separately, then together. Reduced peak magnitude alone does not establish improved output fidelity.

[Core ideas](../core/rotations.md) · [Probe](../checks/rotations.py) · [Paper index](../papers/rotations.md)
