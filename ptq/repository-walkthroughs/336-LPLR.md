# LPLR | Fit the second factor to the first factor after rounding

**Rajarshi Saha, Varun Srivastava and Mert Pilanci.** *Matrix Compression via Randomized Low Rank and Low Precision Factorization*, NeurIPS 2023. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf) · [Local paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf)

**Release.** [pilancilab/matrix-compressor at `2d53a4faad42e0f58af2bae4625d01db1b054d3b`](https://github.com/pilancilab/matrix-compressor/tree/2d53a4faad42e0f58af2bae4625d01db1b054d3b) is checked out at `ptq/codebases/git-clones/pilancilab/matrix-compressor/HEAD`. This static walkthrough follows the documented Llama per-layer comparison and then inspects the separate checkpoint writer. The first path compares reconstructed weights without running inference. No repository code or model files were executed or loaded.

## 1. Decide which matrices enter the comparison

**Main body.** [§4.3.2, pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=9) applies the method to two-dimensional weight tensors. [Fig. 2 and Table 8, p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=10) compare reconstruction errors with four-bit naïve quantization, using either eight or four bits for each factor.

The [README command](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/README.md#L62-L69) points at `lplr_vanilla.py`. Its [Fire entry point](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L115-L116) exposes separate factor and comparison budgets.

[scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py, L34–L40](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L34-L40) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    b1: int = 8,
    b2: int = 8,
    cr: float = 1,
    b_nq: int = 8,
    map_location: str = "cuda:0",
    sketch: str = "Gaussian",
    **kwargs,
```

[The driver sorts and loads local `*.bin` shards](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L52-L61). It iterates their entries, without building a model or using a calibration set.

[scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py, L64–L70](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L64-L70) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
            if weights.ndim == 2:
                if weights.shape[1] > weights.shape[0]:
                    weights = weights.T
                    transpose = True
                min_dim = weights.shape[1]
                max_dim = weights.shape[0]
                assert max_dim >= min_dim
```

The [non-matrix branch logs an unchanged tensor](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L111-L112). The initial transpose standardizes the tall orientation. Both that matrix and its transpose subsequently get their own fit. This matters because the algorithm approximates a column space, and transposition exchanges the roles of the two spaces.

## 2. Turn the nominal storage budget into a sketch width

**Main body.** [§3.2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=6) counts `m(n+d)` factor entries for an `n × d` input. [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=7) sets equal factor precisions and compares methods at equal total bit budgets.

[scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py, L72–L76](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L72-L76) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
                col_input = weights
                row_input = weights.T

                col_output_rank = maximum_output_rank(cr, b1, b2, b_nq, col_input.shape)
                row_output_rank = maximum_output_rank(cr, b1, b2, b_nq, row_input.shape)
```

[src/lplr/utils.py, L70–L72](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/utils.py#L70-L72) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    numerator = compression_ratio * math.prod(input_shape) * b_nq
    denominator = np.dot(input_shape, (b1, b2))
    return math.floor(numerator / denominator)
```

The formula is `floor(cr × n × d × b_nq / (n × b1 + d × b2))`. It budgets the two factors against naïvely quantized storage, dropping an incomplete rank. Although [the argument description](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L44-L50) speaks of original model size, the operative reference is `b_nq`. It does not use the checkpoint's original dtype or count scales and offsets. The [script asserts identical widths when factor bits match](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L84-L85).

For a 4,096-by-4,096 matrix and `cr = 1`, the arithmetic gives the following settings.

| Configuration | `b1` | `b2` | `b_nq` | Width `m` |
| --- | ---: | ---: | ---: | ---: |
| README example with the driver's defaults | 8 | 8 | 8 | 2,048 |
| Fig. 2a | 8 | 8 | 4 | 1,024 |
| Fig. 2b | 4 | 4 | 4 | 2,048 |

The example therefore needs a different comparison budget to describe Fig. 2a. Keeping the default and only reducing `cr` could reproduce a factor width while still evaluating the wrong naïve baseline.

## 3. Draw the randomized basis

**Main body.** [§2.2 and Algorithm 1, lines 1–3, pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=4) approximate the column space by multiplying by a Gaussian sketch with entries of variance `1/m`. The first quantized factor is `L = Q(AS)`.

[scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py, L87–L92](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L87-L92) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
                col_sketch = lplr(
                    col_input, col_output_rank, b1, b2, sketch=sketch, **kwargs
                )
                row_sketch = lplr(
                    row_input, row_output_rank, b1, b2, sketch=sketch, **kwargs
                )
```

The driver [passes additional keyword options to both calls](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L31-L41). The [compressor defaults](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L25-L36) choose no seed reset, no power iterations and no final affine correction. [The input is converted to FP32](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L45-L51).

[src/lplr/compressors.py, L53–L57](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L53-L57) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
        case Sketch.GAUSSIAN:
            # Sketch the column space of X with S matrix
            S = torch.randn(X.shape[1], r, device=X.device, dtype=X.dtype) / math.sqrt(
                r
            )  # Gaussian sketching matrix
```

Here `r` is the paper's sketch width `m`, distinct from the target rank `k` in [Theorem 3.2, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=4). Standard normal samples divided by the square root of `r` give the stated variance. A [sparse JL alternative](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L58-L66) uses [random signed entries on a subset of columns](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/utils.py#L40-L60). The default takes the Gaussian branch.

[src/lplr/compressors.py, L73–L78](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L73-L78) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    Y = X @ S
    for k in range(q):
        print(f"Running power iteration: {k}/{q}")
        Y = X @ (X.T @ Y)

    Z = quantize(X=Y, B=B1, preserve_original_dtype=True)
```

At `q = 0` the first quantization sees exactly the sketch. If enabled, each pass applies `XXᵀ` to the sketch before rounding. With no explicit seed the two orientation calls consume successive random draws. Supplying a seed resets PyTorch's generator inside each call.

## 4. Check the rounding law separately from the randomness of the sketch

**Main body.** [§2.1, Eqs. (1)–(2), p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=3) define a uniformly spaced **stochastic** quantizer. A value a fraction `r` of the way to the next level goes up with probability `r`. This supports the unbiasedness and variance statements used in the error analysis. [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=7) describes nearest-level rounding for the naïve baseline.

The [quantizer dispatch](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L24-L43) can use native 64-, 32- or 16-bit casts. Four and eight bits reach the simulation path.

[src/lplr/quantizers.py, L45–L50](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L45-L50) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
            M = 2**B  # No. of quantization points per dimension
            res = 2 / (M - 1)  # Resolution

            # Normalize the coordinates of the quantizer input to [-1,1]
            X_min = X.min().item()
            X_max = X.max().item()
```

[CPU NumPy interpolation](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L53-L55) maps each whole tensor's observed extrema to −1 and +1. [The grid calculation](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L59-L68) locates the two bracketing levels.

[src/lplr/quantizers.py, L69–L72](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L69-L72) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
            mask = torch.abs(X - L) <= res / 2
            Q[mask * mask0] = L[mask * mask0]
            mask = torch.abs(U - X) <= res / 2
            Q[mask * mask0] = U[mask * mask0]
```

The closest level wins deterministically. If both comparisons hold at an exact midpoint, the upper write comes last. [Reverse interpolation](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/quantizers.py#L75-L86) uses the observed quantized extrema and restores the requested floating dtype. Both factors and the [naïve baseline](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L94-L98) use this helper. At one quarter of a grid interval, Eq. (1) sometimes rounds up. The code consistently rounds down. The Gaussian sketch is still random, but it does not implement independent dithering of the factor entries. Consequently the theoretical quantizer assumptions and dynamic ranges cannot be inferred from this experiment.

## 5. Refit against the rounded basis, then round again

**Main body.** [Eq. (3), p. 3 and Algorithm 1, lines 4–6, p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=3) solve the least-squares problem **after** the first quantizer. Among matrices multiplying the actual left factor, the pseudoinverse gives a minimum-norm least-squares solution.

[src/lplr/compressors.py, L85–L89](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L85-L89) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    pinv = torch.linalg.pinv(Z.float()).type(X.dtype)
    if torch.isnan(pinv).any().item():
        logger.error(f"NaNs encountered in pinv")

    W = pinv @ X
```

[src/lplr/compressors.py, L94–L94](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L94-L94) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    W = quantize(W, B=B2, preserve_original_dtype=True)
```

`Z` is the first low-precision reconstruction, of shape `n × m`. The pseudoinverse is taken on `Z`, so the fit already accounts for the perturbation to its columns. `W` has shape `m × d` and can use a separate budget. The second quantizer introduces a new approximation after the solve. [The NaN checks](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L81-L97) log issues and do not select a different solver.

[src/lplr/compressors.py, L100–L107](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L100-L107) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    out = Z @ W
    if normalize_and_shift:
        out = normalize_and_shift_wrt_inner_prod(X, Z @ W)

    if torch.isnan(out).any().item():
        logger.error(f"NaNs encountered in LPLRed matrix")
    out = out.type(orig_dtype)
    return out
```

The default immediately multiplies the factors and returns a dense matrix in the input dtype. The optional [scale-and-shift fit](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/utils.py#L16-L37) would use the original matrix again. No sketch matrix is needed after the fit. The function also does not return a pair of packed factors or quantization metadata to the caller.

## 6. Distinguish the two SVD baselines

[§2.2, p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=3) describes direct SVD as independently quantizing `U_k Σ_k` and `V_kᵀ`. For LPLR-SVD it discusses fitting to a quantized left singular space. [Footnote 1, p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=9) says the experiments use a Gaussian sketch of `U_k`.

- **LPLR-SVD.** The [parallel comparison driver](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_svd.py#L69-L97) uses [a truncated SVD followed by a Gaussian sketch](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L210-L228) and [refits the other factor](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L244-L264). The sketched operand includes the singular values, so it computes `Q(U_k Σ_k S)`. The two unquantized spaces can agree while the component ranges presented to the quantizer differ.
- **Direct SVD.** The [separate batch driver](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/batch_quantizers/quantize_llama_svd.py#L25-L36) calls [the NumPy-based SVD routine](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L129-L144). This implementation moves the singular values to the right factor.

[src/lplr/compressors.py, L146–L151](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L146-L151) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    Z = U
    Z = quantize(Z, B=B1)

    # Normalize and quantize the second low-rank factor
    W = torch.diag(S) @ VT
    W = quantize(W, B=B2)
```

This placement preserves the unrounded product. Independent rounding breaks that equivalence. The [direct routine multiplies without a pseudoinverse refit](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/lplr/compressors.py#L153-L155).

## 7. Read the logs and the separate checkpoint path

**Main body.** [§4.3.2, Fig. 2 and Table 8, pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3bf4b55960aaa23553cd2a6bdc6e1b57-Paper-Conference.pdf#page=10) discuss relative Frobenius error and explicitly separate it from task performance. [The metric chooses the Frobenius norm for matrices](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/shared/error.py#L5-L10).

[src/shared/error.py, L11–L12](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/shared/error.py#L11-L12) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
    diff_norm = torch.linalg.norm(estimated - target, ord)
    res = diff_norm / t_norm
```

This is an unsquared norm ratio, distinct from the squared residual used to fit the second factor. The [comparison driver swaps labels back for initially transposed weights and logs both errors and the baseline](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/per_layer_naive_quantization_comparison/lplr_vanilla.py#L94-L112). It leaves both orientations in the log. The path does not select a winner, aggregate Table 8 or save replacement layer weights. The README's output log comes from the shell pipeline.

[scripts/llama/batch_quantizers/quantize_llama.py, L27–L31](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/batch_quantizers/quantize_llama.py#L27-L31) · commit `2d53a4faad42e0f58af2bae4625d01db1b054d3b`

```python
        for name, layer in tqdm(model.named_parameters()):
            param = layer.data.detach()
            assumed_rank = ceil(f * min(param.shape))
            if param.ndim == 2:
                layer.data = lplr(param, r=assumed_rank, B1=b1, B2=b2)
```

The [separate writer defaults to 16-bit factors and a 0.7 fraction of the smaller dimension](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/batch_quantizers/quantize_llama.py#L14-L23). [With tokenizer loading disabled, the loader returns the causal LM directly](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/src/llama/loaders/loader.py#L88-L96). The writer then selects its `.model` attribute and [saves that module](https://github.com/pilancilab/matrix-compressor/blob/2d53a4faad42e0f58af2bae4625d01db1b054d3b/scripts/llama/batch_quantizers/quantize_llama.py#L35-L37). For a wrapper with a separate language-model head, this selects the backbone. The assignment stores the dense result of `lplr`. Neither path demonstrates a complete packed causal-LM reload or a factorized inference kernel, and the budget calculation alone does not measure serialized size.
