# PrismQuant | Where does the dominant activation energy go?

**Anonymous authors.** *PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers*, ICLR 2027 submission. [Manuscript](https://openreview.net/pdf?id=VXb6iC5X71) · [Archived text](https://openreview.net/pdf?id=VXb6iC5X71) · [Pinned source](https://github.com/ForeverBlue816/PrismQuant/tree/dd66a12f5c15b769d57a84f7393310b776bcea71)

Adding a constant to every entry of a quantization group moves its minimum and maximum by the same amount. Their difference stays fixed. PrismQuant exploits this by turning leading activation directions into shared levels within groups. The repository exposes both a small example that learns the rotation and a model loader that consumes previously calculated factors. They answer different parts of the reproduction question.

**Source boundary.** The checkout is `ptq/codebases/git-clones/ForeverBlue816/PrismQuant/dd66a12f5c15b769d57a84f7393310b776bcea71` at commit `dd66a12f5c15b769d57a84f7393310b776bcea71`. The trace follows the standalone rotation example and the README's Qwen3-0.6B-Base generation command. The offline GPTQ helpers, expert branch and separate packed down-projection kernels are identified where they depart from those calls.

## 1. Establish the meaning of a group offset

**Main body.** Section 3.1, Eqs. (1)–(3) ([p. 4](https://openreview.net/pdf?id=VXb6iC5X71#page=4)) partitions each token into contiguous groups of $g$ features. The span of their normalized indicator vectors has dimension $d/g$. A component in that span contributes zero within-group range. It remains present in the reconstructed vector through the affine offset.

[prismquant/quantization.py, L29–L33](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L29-L33) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    xg = group_view(x.float(), group_size)
    lo = xg.amin(dim=-1, keepdim=True)
    hi = xg.amax(dim=-1, keepdim=True)
    raw_scale = (hi - lo) / QMAX
    scale16 = torch.where(raw_scale > 0, raw_scale, torch.ones_like(raw_scale)).to(torch.float16)
```

[prismquant/quantization.py, L41–L47](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L41-L47) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    scale16 = torch.where(scale16 > 0, scale16, torch.ones_like(scale16))
    zero16 = lo.to(torch.float16)
    scale = scale16.float()
    zero = zero16.float()
    q = torch.round((xg - zero) / scale).clamp_(0, QMAX)
    deq = q * scale + zero
    return deq.reshape_as(x).to(original_dtype), scale16.squeeze(-1), zero16.squeeze(-1), q.to(torch.uint8)
```

The function groups the last axis, computes extrema in FP32 and rounds the minimum and range divided by 15 to FP16 ([prismquant/quantization.py, L10–L25](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L10-L25)). The second scale guard catches a positive FP32 scale that underflows to zero on conversion. Codes use the rounded metadata. A group of 128 identical values equal to 3.25 has scale one, offset 3.25 and zero codes. A shared level with an inexact FP16 representation can incur error even at zero range. Tests cover 3.25, tiny ranges and the relation between codes and decoded values ([tests/test_core.py, L32–L40](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/tests/test_core.py#L32-L40)).

Section 3.5 ([p. 7](https://openreview.net/pdf?id=VXb6iC5X71#page=7)) budgets $4+32/g$ bits per value. At $g=128$, 64 bytes of packed codes plus four bytes of metadata give 4.25 bits per value. This function returns one byte per code and the decoded tensor as well. The representation budget alone cannot describe its allocated memory.

## 2. Estimate directions and distinguish the optimization objective

**Main body.** Section 3.2, Eqs. (4)–(6) and Proposition 1 ([p. 5](https://openreview.net/pdf?id=VXb6iC5X71#page=5)) maximize the expected energy captured by $k$ selected group indicators. An orthogonal rotation mapping the top $k$ eigenvectors of the uncentered second moment to those indicators attains the sum of their eigenvalues. Equation (11) ([p. 7](https://openreview.net/pdf?id=VXb6iC5X71#page=7)) predicts a mean step under a residual-shape assumption. Section 4.3 ([p. 9](https://openreview.net/pdf?id=VXb6iC5X71#page=9)) reports nonmonotonic task behavior with rank, consistent with the narrower scope of the energy optimum.

[examples/rotation.py, L5–L12](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/examples/rotation.py#L5-L12) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
torch.manual_seed(0)
calibration = torch.randn(512, 256)
calibration[:, 0] *= 10
factor = fit_rotation(calibration, rank=2)
signs = torch.ones(256)
x = torch.randn(16, 256)
y = factor.apply(x, signs)
x_roundtrip = factor.transpose(y, signs)
```

The standalone example amplifies the first calibration feature, fits two directions for two groups and supplies all-positive signs. Its round-trip print compares $R^\top Rx$ with $x$ before any rounding. The later quantizer call operates on the rotated samples ([examples/rotation.py, L13–L15](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/examples/rotation.py#L13-L15)). In the README variation, the inverse receives decoded quantized samples ([README.md, L116–L125](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/README.md#L116-L125)). The two reconstruction errors would measure different operations.

[prismquant/calibration.py, L21–L30](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/calibration.py#L21-L30) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    slots = n // group_size
    rank = slots if rank is None else rank
    if not isinstance(rank, int) or not 1 <= rank <= slots:
        raise ValueError(f'rank must be in [1, {slots}]')
    rows = activations.reshape(-1, n).float()
    if not rows.shape[0] or not torch.isfinite(rows).all():
        raise ValueError('Calibration activations must be nonempty and finite')
    moment = rows.double().T @ rows.double() / rows.shape[0]
    _, vectors = torch.linalg.eigh(moment)
    return factor_from_vectors(vectors[:, -rank:].flip(1).float(), rows, group_size)
```

The public fitter requires power-of-two group size, exact divisibility and a rank at most the slot count ([prismquant/calibration.py, L16–L20](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/calibration.py#L16-L20)). It converts rows to FP32 before forming a full FP64 second moment. Reversing the selected eigenvector columns gives descending order. Keeping the mean preserves energy from persistent activation offsets.

Section 3.3 ([p. 6](https://openreview.net/pdf?id=VXb6iC5X71#page=6)) describes a three-pass randomized eigensolver with orthogonalization and Rayleigh–Ritz extraction at wide sites, and direct diagonalization for small value moments. The public fitter uses direct diagonalization at every width. A single $8192^2$ FP64 moment takes 512 MiB before eigensolver workspaces. The example also receives one activation matrix, leaving the paper's pooling over layers or heads to the caller.

## 3. Map the directions to the first coordinate of each group

**Main body.** Equations (7)–(9) ([p. 5](https://openreview.net/pdf?id=VXb6iC5X71#page=5), [p. 6](https://openreview.net/pdf?id=VXb6iC5X71#page=6)) factor $R=H_g D\Pi G$ into a Householder product, a permutation, signs and block Walsh–Hadamard transforms. The coordinate numbered $1+(i-1)g$ in the paper becomes `index * b` in Python.

[prismquant/rotations.py, L66–L77](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L66-L77) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    for index in range(rank):
        anchor = index * b
        target = torch.zeros(n, dtype=work.dtype, device=work.device)
        target[anchor] = 1.0
        delta = work[:, index] - target
        norm = delta.norm()
        if float(norm) < 1e-7:
            reflector = None
        else:
            reflector = delta / norm
            work[:, index:] -= 2 * reflector[:, None] * (reflector @ work[:, index:])[None, :]
        reflectors.append(reflector)
```

Each reflector also updates the remaining columns, so the next difference is computed in the basis already established. A norm below $10^{-7}$ yields an inactive slot. The release records maximum anchor and off-anchor errors and stores inactive vectors as zeros with a separate mask ([prismquant/rotations.py, L78–L83](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L78-L83), [prismquant/rotations.py, L247–L254](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L247-L254)). This diagnostic checks placement of the estimated directions. It cannot establish the estimator's accuracy against the population eigenspace.

[prismquant/rotations.py, L223–L231](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L223-L231) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    energies = x_after_g.square().mean(0).double().cpu()
    absorbed_sources = [index * b for index in range(rank)]
    remaining = [index for index in range(n) if index not in absorbed_sources]
    fillers = sorted(remaining, key=lambda index: (float(energies[index]), index))[: groups - rank]
    anchor_sources = absorbed_sources + fillers
    residual_sources = [index for index in remaining if index not in fillers]
    residual_sources.sort(key=lambda index: (-float(energies[index]), index))
    residual_energies = [max(0.0, float(energies[index])) for index in residual_sources]
    target = [group * b for group in range(groups)] + _balanced_target_slots(residual_energies, groups, b)
```

After applying the reflectors to calibration rows ([prismquant/rotations.py, L314–L322](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L314-L322)), the code reserves the first $k$ anchors. It fills unused first coordinates with the lowest-energy remaining channels, sorts the residuals by decreasing energy and assigns each to the least loaded group with capacity. Ties use occupied slots, then group index ([prismquant/rotations.py, L84–L95](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L84-L95)). The permutation is checked for uniqueness ([prismquant/rotations.py, L232–L235](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L232-L235)).

[prismquant/rotations.py, L294–L301](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L294-L301) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    def apply(self, x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        rows = x.float().reshape(-1, self.n)
        rows = apply_reflectors(rows, self.reflectors, self.active)
        permuted = torch.empty_like(rows)
        permuted[:, self.target_order] = rows[:, self.source_order]
        signed = (permuted * signs).reshape(-1, self.n // self.b, self.b)
        return _fast_walsh_hadamard(signed).reshape(original_shape)
```

In the flattened row convention this returns $XR^\top$. The normalized butterfly maps an anchor to a constant level of magnitude $1/\sqrt g$ per unit coefficient ([prismquant/rotations.py, L17–L30](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L17-L30)). The inverse applies the butterfly first, undoes signs and permutation, then reverses the reflector sequence ([prismquant/rotations.py, L304–L311](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L304-L311)).

[prismquant/rotations.py, L352–L355](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L352-L355) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    def apply_g(self, value: torch.Tensor) -> torch.Tensor:
        rows = value.float().reshape(-1, self.factor.n)
        projected = rows @ self.w
        return torch.addmm(rows, projected, self.y.T, beta=1.0, alpha=-1.0).reshape_as(value)
```

Equation (9) writes $X-(XY)W^\top$. The implementation names the two factors for the row product in the opposite order. Its recurrence appends the transformed new reflector to the left factor and the reflector itself to the right factor ([prismquant/rotations.py, L323–L343](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/rotations.py#L323-L343)). This yields `rows - (rows @ w) @ y.T`. The source test compares this formulation with sequential reflection and checks serialization and inversion ([tests/test_core.py, L7–L21](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/tests/test_core.py#L7-L21)). The correction has rank at most $k$ while the full rotated vector retains all $d$ entries.

## 4. Follow the offline folds and the GPTQ update

**Main body.** Section 3.4 ([p. 7](https://openreview.net/pdf?id=VXb6iC5X71#page=7)) shares $R_1$ across the residual stream, one $R_2$ per layer across value heads, and one $R_4$ per dense down-projection input. Section 4 ([p. 8](https://openreview.net/pdf?id=VXb6iC5X71#page=8)) uses 128 sequences of 2,048 tokens for both rotation statistics and GPTQ. Algorithm 1, lines 17–32 (Appendix A.5, [p. 21](https://openreview.net/pdf?id=VXb6iC5X71#page=21)) attaches the rotations for weight calibration and enables activation and KV quantization afterward.

The dense folding helper first materializes a separate output head if tied, absorbs RMSNorm gains into the consumer columns and sets the gains to one ([prismquant/folding.py, L38–L61](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/folding.py#L38-L61)). The same row operation, applied to a matrix or its transpose, implements right or left compensation ([prismquant/folding.py, L12–L35](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/folding.py#L12-L35)).

[prismquant/folding.py, L63–L71](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/folding.py#L63-L71) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    r1 = lambda value: rotations.apply("r1", 0, value)
    _transform_weight_rows(model.model.embed_tokens, r1, row_batch)
    _transform_weight_rows(model.lm_head, r1, row_batch)
    for block in model.model.layers:
        for module in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj,
                       block.mlp.gate_proj, block.mlp.up_proj):
            _transform_weight_rows(module, r1, row_batch)
        for module in (block.self_attn.o_proj, block.mlp.down_proj):
            _transform_weight_left(module, r1, row_batch)
```

A reader becomes $A R_1^\top$ and a writer becomes $R_1 A$. For $R_2$, the code reshapes the output-projection weight using the number of attention heads, applying the same head transformation to each expanded block. The down-projection weight receives $R_4$ on its input axis ([prismquant/folding.py, L73–L83](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/folding.py#L73-L83)). The extra `apply_r3` operation is an identity for the aligned variant. The Hadamard baseline has a separate cross-head transform there ([prismquant/model.py, L71–L81](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L71-L81)).

[prismquant/gptq.py, L322–L330](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L322-L330) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
                if groupsize != -1 and (block_start + offset) % groupsize == 0:
                    self.quantizer.find_params(weight[:, block_start + offset:block_start + offset + groupsize])
                qcolumn = self.quantizer.quantize(column.unsqueeze(1)).flatten()
                quantized[:, offset] = qcolumn
                error = (column - qcolumn) / divisor
                working[:, offset:] -= error.unsqueeze(1) @ block_hinv[offset, offset:].unsqueeze(0)
                errors[:, offset] = error
            output[:, block_start:block_stop] = quantized
            weight[:, block_stop:] -= errors @ hinv[block_start:block_stop, block_stop:]
```

The standalone GPTQ class accumulates sequence-normalized input Gram matrices, handles zero diagonals, optionally orders columns and adds 1% of the mean diagonal by default ([prismquant/gptq.py, L252–L309](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L252-L309)). On a positive-definiteness failure in FP32 the factorization retries the same damped matrix in FP64 ([prismquant/gptq.py, L197–L224](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L197-L224)). Each decoded column induces an immediate correction inside the block and a deferred update to later blocks. The final weight is copied back in the layer dtype ([prismquant/gptq.py, L331–L344](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L331-L344)).

The class defaults to symmetric, full-row weights with 128-column processing blocks. The Qwen checkpoint below specifies asymmetric groups of 128. The corresponding source branch searches 80 shrink factors from 1.00 through 0.21, minimizing the sum of absolute errors raised to 2.4. Its zero point is an integer, distinct from the real activation offset in Eq. (1) ([prismquant/gptq.py, L38–L41](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L38-L41), [prismquant/gptq.py, L60–L85](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L60-L85), [prismquant/gptq.py, L117–L142](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/gptq.py#L117-L142)). The tests exercise both configurations ([tests/test_core.py, L64–L73](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/tests/test_core.py#L64-L73)). The release describes the missing full calibration and benchmarking orchestration explicitly ([docs/reproduction.md, L31–L40](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/docs/reproduction.md#L31-L40)). These helpers explain how to implement the update without establishing the exact inputs used to build any downloaded artifact.

## 5. Resolve the actual Qwen command and hook order

**Main body.** Section 4 ([p. 8](https://openreview.net/pdf?id=VXb6iC5X71#page=8)) includes dense Qwen3 in the wider evaluation and averages results over three seeds. The README's smallest generation example selects one checkpoint ([README.md, L58–L85](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/README.md#L58-L85)).

[prismquant/cli.py, L38–L43](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/cli.py#L38-L43) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    from .model import load_model
    loaded = load_model(args.model, args.checkpoint, device=args.device, device_map=args.device_map, **options)
    try:
        print(loaded.generate(args.prompt, max_new_tokens=args.max_new_tokens))
    finally:
        loaded.close()
```

The catalog resolves `qwen3_0.6b_base` to `gptq_nar_kmax_seed0_g128_asym`, 28 layers, FP32 compute, artifact revision `48352eb797db63f064697143b072222484e39d89` and base revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` ([prismquant/models.json, L2395–L2401](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/models.json#L2395-L2401), [prismquant/models.json, L2539–L2546](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/models.json#L2539-L2546), [prismquant/models.json, L2631–L2638](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/models.json#L2631-L2638)). The Hub helper selects required files by variant and checks their presence and model metadata ([prismquant/hub.py, L15–L47](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/hub.py#L15-L47), [prismquant/hub.py, L57–L62](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/hub.py#L57-L62)). The loader obtains the base architecture at the configured dtype and checks its type and layer count ([prismquant/model.py, L137–L171](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L137-L171)).

[prismquant/model.py, L176–L180](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L176-L180) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    rotations = rotation_cls(snapshot, model_key, variant, model.config)
    restore_unquantized_state(model, rotations)
    for i, layer in enumerate(model.model.layers):
        load_layer(layer, snapshot / 'checkpoints' / model_key / name / f'layer_{i:02d}.pt')
    model.eval()
```

Loading skips the decoder-wide offline fit. It restores the unquantized embedding and head in the shared basis, resets norm gains, then copies the seven supplied projection tensors per layer into ordinary weights after a key-set check ([prismquant/model.py, L84–L113](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L84-L113), [prismquant/folding.py, L96–L116](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/folding.py#L96-L116)). A synthetic two-layer test compares this restoration to full folding before exercising padded generation ([tests/test_model.py, L25–L56](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/tests/test_model.py#L25-L56)).

The factor loader reads the shared residual factor and layer-local value and down factors. It validates widths and group size, derives signs from the checkpoint seed plus site-specific offsets and layer index, and caches compact factors for $R_4$ ([prismquant/model.py, L28–L48](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L28-L48), [prismquant/model.py, L58–L69](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L58-L69)). The activation and KV switches both default on ([prismquant/model.py, L137–L145](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L137-L145), [prismquant/model.py, L183–L194](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L183-L194)).

[prismquant/runtime.py, L113–L122](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L113-L122) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
        for layer, block in enumerate(self.model.model.layers):
            self.handles.append(block.self_attn.v_proj.register_forward_hook(self.rotate_v(layer)))
            if self.rotations.method == "hadamard":
                self.handles.append(block.self_attn.o_proj.register_forward_pre_hook(self.rotate_o()))
            self.handles.append(block.mlp.down_proj.register_forward_pre_hook(self.rotate_down(layer)))
            if self.activation_kind is not None:
                for module in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj,
                               block.self_attn.o_proj, block.mlp.gate_proj, block.mlp.up_proj,
                               block.mlp.down_proj):
                    self.handles.append(module.register_forward_pre_hook(self.quantize_input))
```

The value hook rotates **after** the value projection, reshaping to head width. The down hook rotates **before** the down projection. Its earlier registration makes the activation quantizer see the rotated gated product. All seven decoder linear inputs receive the asymmetric 128-feature operation ([prismquant/runtime.py, L27–L54](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L27-L54)). Turning off activation quantization leaves the basis changes in place. The default generation call enables caching and greedy selection, and `close` removes the hooks and restores the previous attention implementation ([prismquant/model.py, L123–L134](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L123-L134), [prismquant/runtime.py, L124–L136](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L124-L136)).

## 6. Work out which keys and values bypass rounding

**Main body.** Section 3.4 ([p. 7](https://openreview.net/pdf?id=VXb6iC5X71#page=7)) retains the current key chunk and the latest 32 values at full precision. Keys use a per-channel grid across time and values use a per-token grid across head features. The code implements this distinction with query-dependent corrections.

[prismquant/quantization.py, L103–L111](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L103-L111) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    length = key.shape[-2]
    prefix = (max(0, length - 1) // KV_RESIDUAL_LENGTH) * KV_RESIDUAL_LENGTH
    if prefix == 0:
        return key
    source = key if valid is None else _fill_padded_tokens(key, valid)
    transposed = source[..., :prefix, :].transpose(-1, -2).contiguous()
    quantized, _, _, _ = dynamic_asym_int4(transposed, K_TOKEN_GROUP)
    output = key.clone()
    output[..., :prefix, :] = quantized.transpose(-1, -2)
```

The key prefix contains $32\lfloor(L-1)/32\rfloor$ tokens. At sequence length 32 it is empty. At length 33 it contains the first 32 keys. Transposing puts time on the grouping axis. When a validity mask is available, padded keys are replaced with neighboring valid keys before the extrema calculation ([prismquant/quantization.py, L66–L98](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L66-L98)). The attention implementation quantizes values over the head and repeats original and decoded KV tensors for grouped-query attention ([prismquant/runtime.py, L60–L74](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L60-L74)).

[prismquant/runtime.py, L78–L80](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L78-L80) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
        weights = torch.matmul(query, quantized_key.transpose(-1, -2))
        correction = torch.matmul(query, (key - quantized_key).transpose(-1, -2))
        weights.add_(correction.masked_fill_(~key_full_mask, 0)).mul_(scaling)
```

[prismquant/runtime.py, L90–L93](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L90-L93) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
        output = torch.matmul(weights, quantized_value)
        recent_weights = weights.masked_fill(~value_full_mask, 0)
        output.add_(torch.matmul(recent_weights, value - quantized_value))
        return output.transpose(1, 2).contiguous(), None
```

For each causal query the key mask selects positions from the beginning of its own chunk. The value mask selects the sliding window of up to 32 tokens ([prismquant/quantization.py, L115–L127](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/quantization.py#L115-L127)). Thus for token 33, counting from one, only key 33 is in the current chunk while values 2–33 are recent. The first correction restores selected attention logits before masking and FP32 softmax ([prismquant/runtime.py, L81–L87](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/runtime.py#L81-L87)). The second restores the corresponding weighted value differences afterward. The floating-point cache makes both corrections possible. This arithmetic simulates the precision policy while retaining access to full values.

## 7. Locate the expert-specific change of basis

**Main body.** Section 4.2 ([p. 9](https://openreview.net/pdf?id=VXb6iC5X71#page=9)) gives Qwen3-30B-A3B a separate $R_4$ for each expert and keeps the router outside INT4 quantization. The loader selects a dedicated MoE implementation for this architecture ([prismquant/model.py, L172–L175](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L172-L175)).

[prismquant/moe.py, L78–L85](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/moe.py#L78-L85) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
                slot, token = torch.where(mask[expert])
                gate, up = torch.nn.functional.linear(x[token], module.gate_up_proj[expert]).chunk(2, dim=-1)
                h = module.act_fn(gate) * up
                h = self.rotations.apply_expert(layer, expert, h).to(h.dtype)
                out = torch.nn.functional.linear(self._quantize(h), module.down_proj[expert])
                out = out * top_k_weights[token, slot, None]
                final.index_add_(0, token, out.to(final.dtype))
            return final
```

The router consumes the restored residual basis, with its post-attention norm and $R_1$ folded into its weight ([prismquant/model.py, L97–L106](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/model.py#L97-L106)). The expert replacement receives routing decisions that have already been made. It quantizes each token's input once, gathers tokens for active experts, applies each expert's transform after the gate, requantizes for the down projection and accumulates weighted outputs ([prismquant/moe.py, L61–L78](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/moe.py#L61-L78), [prismquant/moe.py, L98–L109](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/moe.py#L98-L109)). Expert factors load lazily by layer, expert and device and use all-positive signs ([prismquant/moe.py, L12–L37](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/moe.py#L12-L37)).

The paper specifies a BF16 router. The catalog requests FP32 for this base model ([prismquant/models.json, L3487–L3494](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/models.json#L3487-L3494)), and the restoration code preserves the router's existing dtype. Thus the loader establishes exclusion from INT4 while leaving the exact BF16 condition unconfirmed. The released path loads expert tensors ([prismquant/moe.py, L40–L53](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/moe.py#L40-L53)). It cannot establish the shrinkage estimates used for sparsely observed experts during calibration.

## 8. Compare the separate packed kernel with the reference quantizer

**Main body.** Section 3.4, Eq. (10) ([p. 7](https://openreview.net/pdf?id=VXb6iC5X71#page=7)) moves $T=D\Pi$ through the SwiGLU product. The gate receives only the permutation because SiLU does not commute with sign changes. The up branch carries both operations.

[prismquant/fused.py, L149–L152](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/fused.py#L149-L152) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    source = folded.source.to(gate_proj.weight.device)
    signs = folded.signs.to(up_proj.weight.device, up_proj.weight.dtype).unsqueeze(1)
    gate_proj.weight.copy_(gate_proj.weight.detach().index_select(0, source))
    up_proj.weight.copy_(up_proj.weight.detach().index_select(0, source) * signs)
```

The helper checks for bias-free projections and matching width ([prismquant/fused.py, L142–L148](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/fused.py#L142-L148)). It conjugates the low-rank correction by transforming both thin factors and folds the final block Hadamard into one of them ([prismquant/fused.py, L57–L81](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/fused.py#L57-L81)). Given the already permuted gated product, the reference computation becomes a block transform minus a low-rank correction ([prismquant/fused.py, L107–L115](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/fused.py#L107-L115)). A synthetic test compares that result with the unfused route ([tests/test_core.py, L49–L61](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/tests/test_core.py#L49-L61)).

The v3 projection kernel forms partial rank products. The group kernel mixes each 128-feature tile, sums the partials, subtracts the correction and calls the v2 packing helper ([prismquant/kernels/r4_fused_v3.py, L101–L135](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/kernels/r4_fused_v3.py#L101-L135), [prismquant/kernels/r4_fused_v3.py, L206–L234](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/kernels/r4_fused_v3.py#L206-L234), [prismquant/kernels/r4_fused_v3.py, L29–L36](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/kernels/r4_fused_v3.py#L29-L36)).

[prismquant/kernels/r4_fused_v2.py, L71–L82](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/kernels/r4_fused_v2.py#L71-L82) · commit `dd66a12f5c15b769d57a84f7393310b776bcea71`

```python
    lo = tl.min(value, axis=1)
    hi = tl.max(value, axis=1)
    raw_scale = (hi - lo) * (1.0 / 15.0)
    scale = tl.where(raw_scale > 0.0, raw_scale, 1.0).to(tl.float16)
    zero = lo.to(tl.float16)
    scale_f = tl.reshape(scale.to(tl.float32), (BLOCK_T, 1))
    zero_f = tl.reshape(zero.to(tl.float32), (BLOCK_T, 1))
    quant = tl.floor((value - zero_f) / scale_f + 0.5)
    quant = tl.maximum(0.0, tl.minimum(15.0, quant)).to(tl.uint8)
    pairs = tl.reshape(quant, (BLOCK_T, 64, 2))
    low, high = tl.split(pairs)
    packed = low | (high << 4)
```

Adjacent codes share a byte, with the second in the upper nibble. Scales and offsets occupy separate arrays ([prismquant/kernels/r4_fused_v2.py, L83–L92](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/prismquant/kernels/r4_fused_v2.py#L83-L92)). Two boundary cases distinguish this helper from the reference in Section 1.

- For a group containing 0, 0.5 and 15 with all other entries zero, the scale is exactly one and the offset zero. The reference's ties-to-even rounding sends 0.5 to code 0. The kernel's floor after adding 0.5 sends it to code 1.
- A range of $10^{-8}$ gives a strictly positive FP32 scale that rounds to zero in FP16. The kernel checks positivity before conversion only. The reference checks again afterward and substitutes one. The packed helper therefore permits a zero divisor on this input.

These are arithmetic comparisons at the helper boundary. The kernel guide separates these calls from `load_model` and the dedicated deployment study ([docs/kernels.md, L3–L23](https://github.com/ForeverBlue816/PrismQuant/blob/dd66a12f5c15b769d57a84f7393310b776bcea71/docs/kernels.md#L3-L23)). The default completion command provides no measurement of packed throughput or memory savings.

**Verification limits.** The trace checks the local manuscript, pinned source, catalog declarations and test assertions. No model artifacts were fetched, and no downloaded code, tests, calibration, kernels, generation or benchmarks were executed.
