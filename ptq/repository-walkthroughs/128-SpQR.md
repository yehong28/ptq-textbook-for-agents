# 128 · SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression

[ICLR 2024 manuscript](https://openreview.net/pdf?id=Q1u25ahSuy) · [Local manuscript text](https://openreview.net/pdf?id=Q1u25ahSuy) · [Vahe1994/SpQR at `543d10e56f921e5eeb10d5f0aaaccd30b6662d0e`](https://github.com/Vahe1994/SpQR/tree/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e)

SpQR assigns small groups their own grids and reserves individual high-cost entries for sparse storage. The central distinction is between a candidate that distorts the grid for its neighbors and a weight whose **own** reconstruction is expensive after the grid and preceding decisions have changed. Those decisions use different tests. A third question arises after saving, when an additive sparse decoder has to reproduce the replacement used in calibration.

## 1. Separate the two released paths

**Main body.** [§4.1, pp. 5–6](https://openreview.net/pdf?id=Q1u25ahSuy#page=5) adds bilevel quantization and sensitivity-based exceptions to sequential layer reconstruction. [Algorithm 1, p. 6](https://openreview.net/pdf?id=Q1u25ahSuy#page=6) returns weight codes, two levels of grid parameters and a sparse matrix.

[README.md L69–79](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/README.md#L69-L79)

```bash
python main.py $MODEL_PATH $DATASET \
    --wbits 4 \
    --groupsize 16 \
    --perchannel \
    --qq_scale_bits 3 \
    --qq_zero_bits 3 \
    --qq_groupsize 16 \
    --outlier_threshold=0.2 \
    --permutation_order act_order \
    --percdamp 1e0 \
    --nsamples 128 
```

This command selects a four-bit simulated reconstruction. The prose below it also mentions three bits ([README.md L84–91](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/README.md#L84-L91)). Only the command determines the active width. The CLI defaults to no saving ([main.py L443–451](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L443-L451)), and passes `save_quantization` to the engine separately from the grid choices ([main.py L240–254](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L240-L254)). To follow the later packed branch, the additional case traced below changes `--wbits` to 3 and supplies a `--save` directory, retaining both group widths of 16 and the two three-bit metadata settings. The converter targets that narrower representation.

## 2. Determine the input coordinates and threshold

**Paper.** [Algorithm 1, lines 1–3](https://openreview.net/pdf?id=Q1u25ahSuy#page=6) builds an input Gram matrix, regularizes it and takes a Cholesky factor of the inverse. Let $X$ have token columns. The code first intercepts the input to the initial decoder layer ([main.py L95–108](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L95-L108), [main.py L133–164](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L133-L164)). The default block pass attaches hooks to the projections before any of their weights have been replaced ([main.py L175–191](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L175-L191), [main.py L208–238](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L208-L238), [main.py L470–478](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L470-L478)). Each hook calls the following accumulator.

[spqr_engine.py L27–36](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L27-L36)

```python
        tmp = inp.shape[0]

        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()

        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

The resulting Gram is $2XX^T/N$ where $N$ counts batch items before token flattening. In particular, a batch of one long sequence increments the denominator by one. Activation order sorts the original diagonal from largest to smallest ([weight_permutation.py L40–41](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/weight_permutation.py#L40-L41)). The permutation changes the weight columns and both axes of the Gram ([spqr_engine.py L98–104](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L98-L104)), so each 16-column group now gathers neighbors in activation order.

[spqr_engine.py L105–114](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L105-L114)

```python
        self.dead = torch.diag(H) == 0  # indices of input features that do not affect outputs
        if percdamp > 0:
            ix = torch.arange(len(H), device=weight.device)
            H[ix, ix] += percdamp * abs(torch.diag(H)).mean()
            del ix
        H[self.dead, self.dead] = 1
        weight[:, self.dead] = 0
        H_inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
        H_inv_cho = torch.linalg.cholesky(H_inv, upper=True)
        H_inv_cho_diag = torch.diag(H_inv_cho)
```

The specified damping of 1.0 adds a **full** mean absolute diagonal. The parser default is 0.01. Zero original diagonal entries become one and the associated weight columns become zero. Let $U$ be the upper factor satisfying $U^TU=H_{\rm repaired}^{-1}$.

[spqr_engine.py L129–130](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L129-L130)

```python
        outlier_scale = (weight.var(dim=0) / torch.diag(H_inv_cho).square()).mean().item()
        unstructured_outlier_threshold = outlier_relative_threshold * outlier_scale
```

The threshold is $T=0.2\,\operatorname{mean}_j[\operatorname{Var}_i(W_{ij})/U_{jj}^2]$ for the whole projection. The argument sets a multiplier. It does not set an exception density of 20%. Despite the help text in [main.py L516–526](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L516-L526), increasing the multiplier can only remove qualifying entries for any fixed scores. Fitting again can change the scores by changing the grid.

## 3. First test, protect the group fit

[Algorithm 1, subroutine for outliers](https://openreview.net/pdf?id=Q1u25ahSuy#page=6) compares the reconstruction error before and after omitting a candidate. The implementation makes a tensor containing each possible retained set of 15 from the current 16-entry row segment. It fits those smaller sets independently ([spqr_engine.py L298–314](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L298-L314)). The comparison sums over **all retained weights**, normalizing each residual by its corresponding diagonal entry.

[spqr_engine.py L318–322](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L318-L322)

```python
    # -- this is because the left-out weights will not be quantized, and therefore, has zero quantization error
    loo_errors_sq = (
        ((loo_groupwise_reconstructed_weights - groupwise_loo_data) / loo_group_diag_hessian_inv_cho).square().sum(-1)
    )
    assert loo_errors_sq.shape == group_weight.shape  # [num_groups, num_loo = groupsize]
```

[spqr_engine.py L324–335](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L324-L335)

```python
    # as a baseline error, quantize data normally without outliers
    base_quantizer = Quantizer(shape=group_weight.shape)
    base_quantizer.configure(bits, perchannel=True, sym=sym)
    base_quantizer.find_params(group_weight, weight=True)
    baseline_reconstructed_weights = base_quantizer.quantize_dequantize(group_weight)
    baseline_errors_sq = (
        ((baseline_reconstructed_weights - group_weight) / group_diag_hessian_inv_cho).square().sum(dim=1, keepdim=True)
    )

    # outlier's usefulness = how much does mse decrease from treating this weight as an outlier
    reduction_in_squared_error = baseline_errors_sq - loo_errors_sq
    return reduction_in_squared_error
```

The difference includes the benefit of shrinking the range for neighboring weights. For example, use two bits, unit curvature diagonals and $(0,1,2,9)$. The full spacing is 3. The two interior entries each incur one unit of squared error, while 9 incurs zero. Removing 9 gives spacing $2/3$ and total squared error $1/9$. Its exclusion improves the group error by $17/9$ despite perfect direct reconstruction at the endpoint.

The screening quantizers receive only width, per-channel selection and symmetry. The higher-order grid is absent from that preliminary score. The main driver then forms a provisional mask for improvements strictly greater than $T$ ([spqr_engine.py L146–161](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L146-L161)). The default skips this step only for an infinite cutoff or if simplified detection is selected.

[spqr_engine.py L163–170](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L163-L170)

```python
                        non_outlier_mask = 1 - likely_unstructured_outlier_mask
                        mean_over_non_outliers = torch.sum(
                            group_weight * non_outlier_mask, dim=1, keepdim=True
                        ) / torch.sum(non_outlier_mask, dim=1, keepdim=True).clamp_min(1)
                        group_weight_without_outliers = group_weight * non_outlier_mask + mean_over_non_outliers * (
                            1 - non_outlier_mask
                        )
                        quantizer.find_params(group_weight_without_outliers, weight=True)
```

**Paper versus implementation.** The statistics routine in Algorithm 1 multiplies by a non-outlier mask. The release replaces each provisional exception by the mean of the retained weights when fitting. In a positive group $(2,3,4,100)$, excluding the last value by mean substitution retains the range $[2,4]$. Filling its slot with zero would give $[0,4]$. The distinction also explains why zero need not be representable by the fitted grid.

## 4. Fit, compress and immediately decode the grid

[§4.1 and Algorithm 1](https://openreview.net/pdf?id=Q1u25ahSuy#page=6) require both levels to be used during fitting. The release's ordinary row grid uses $s=(\max-\min)/(2^b-1)$ and $z=-\min/s$. Constant groups get fallback bounds $[-1,1]$. The example leaves `round_zero` unset, so the zero point can be fractional ([main.py L493–498](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L493-L498), [quant_groups.py L57–65](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/quant_groups.py#L57-L65), [quant_groups.py L77–93](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/quant_groups.py#L77-L93)).

[quant_groups.py L103–110](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/quant_groups.py#L103-L110)

```python
        if self.qq_scale_bits is not None:
            scale_groups = self.scale.reshape(-1, self.qq_groupsize)
            self.qq_scale = Quantizer(shape=scale_groups.shape)
            self.qq_scale.configure(self.qq_scale_bits, perchannel=True, sym=False, round_zero=False, **self.qqq_params)
            self.qq_scale.find_params(scale_groups, weight=True)
            assert self.qq_scale.scale.shape == (scale_groups.shape[0], 1), self.qq_scale.scale.shape
            self.quant_scale = self.qq_scale.quantize(scale_groups)
            self.scale = self.qq_scale.dequantize(self.quant_scale).reshape_as(self.scale)
```

The next compression axis is **across output rows**. For one input segment, 16 rows contribute 16 scales, which form one second-level group. Zero points undergo a separate fit ([quant_groups.py L112–121](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/quant_groups.py#L112-L121)). Each metadata code uses three bits. The newly decoded first-level scale and zero replace their original floating values before the engine visits columns. The output row count must admit the reshapes. The actual encoding rounds after adding the zero point to a scaled weight.

[quant_groups.py L10–16](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/quant_groups.py#L10-L16)

```python
def quantize(x, scale, zero, maxq, eps=1e-9):
    q = torch.clamp(torch.round(x / scale.clamp_min(eps) + zero), 0, maxq)
    return q


def dequantize(x, scale, zero, eps=1e-9):
    return scale * (x - zero)
```

## 5. Second test, protect the current value

The paper explains that the value saved at high precision may already compensate for previous errors ([§4.1, p. 6](https://openreview.net/pdf?id=Q1u25ahSuy#page=6)). At column $j$, the release measures the cost of reconstructing the current weight using the decoded metadata.

[spqr_engine.py L211–219](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L211-L219)

```python
                delta_weight_i = weight[:, column_index] - weight_i_quantized  # [out_dim]
                quantization_errors[:, column_index] = (
                    delta_weight_i / H_inv_cho[column_index, column_index]
                )  # [out_dim]

                if unstructured_outlier_threshold != float("inf"):
                    unstructured_outlier_mask[:, column_index] = (
                        quantization_errors[:, column_index].square() > unstructured_outlier_threshold
                    )
```

The final mask is recomputed from this column's own squared normalized error. The preceding leave-one-out mask does not bind it. Positions exceeding $T$ are re-encoded at a dense input of zero. For simulation, the corresponding dense result is discarded and the current compensated weight is substituted directly.

[spqr_engine.py L223–234](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L223-L234)

```python
                    weight_quant_i = quantize(
                        (weight[:, column_index] * (1 - is_outlier)).unsqueeze(1),
                        quantizer.scale,
                        quantizer.zero,
                        quantizer.maxq,
                    )
                    weight_i_quantized_wo_outliers = dequantize(
                        weight_quant_i, quantizer.scale, quantizer.zero
                    ).reshape_as(weight[:, column_index])
                    weight_i_quantized = (
                        weight_i_quantized_wo_outliers * (1 - is_outlier) + weight[:, column_index] * is_outlier
                    )  # [out_dim]
```

[spqr_engine.py L236–237](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L236-L237)

```python
                    if save_quantization:
                        save_quant_dict["outliers_matrix"][:, column_index] = weight[:, column_index] * is_outlier
```

The engine recomputes normalized errors after substitution, giving zero outgoing error at each retained position. Subsequent columns within a block receive a rank-one update. Columns in later blocks receive the accumulated matrix product ([spqr_engine.py L241–248](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L241-L248), [spqr_engine.py L38–48](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L38-L48)).

[spqr_engine.py L249–260](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L249-L260)

```python
                weight[:, column_index] = weight_i_quantized
                weight[:, column_index + 1 : block_end].addr_(
                    quantization_errors[:, column_index],
                    H_inv_cho[column_index, column_index + 1 : block_end],
                    alpha=-1,
                )

            weight[:, block_end:].addmm_(
                quantization_errors[:, block_start:block_end],
                H_inv_cho[block_start:block_end, block_end:],
                alpha=-1,
            )
```

This gives two nested scales of work, 16-column grid fits inside 128-column feedback blocks. The returned dense matrix regains its original column order. Codes and sparse locations remain in processing order with an explicit permutation ([spqr_engine.py L262–281](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L262-L281), [spqr_engine.py L289–294](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L289-L294)). The caller installs the dense result, runs the block again and swaps the buffers. The next block sees the reconstructed prefix ([main.py L257–269](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L257-L269), [main.py L275–299](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L275-L299)).

## 6. Carry a single exception through packing

[§4.2, pp. 6–7](https://openreview.net/pdf?id=Q1u25ahSuy#page=6) separates dense codes, first-level statistics, second-level statistics and sparse values with indices. The save branch appends first-level codes as eight-bit containers and stores the outer parameters at model precision ([spqr_engine.py L83–94](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L83-L94), [spqr_engine.py L174–202](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L174-L202), [spqr_engine.py L246–247](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L246-L247)). It saves the sparse matrix and permutation per projection, with arguments and nonquantized parameters in separate files ([spqr_engine.py L266–273](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L266-L273), [main.py L257–261](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L257-L261), [main.py L325–334](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L325-L334)).

The converter reconstructs its settings from `args.pt` ([inference_lib/src/spqr_quant/inference.py L65–71](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference.py#L65-L71)) and flattens the metadata by input segment. The sparse values come directly from the saved exceptions.

[convert_legacy_model_format.py L44–49](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/convert_legacy_model_format.py#L44-L49)

```python
    perm = legacy_tensor["perm"]

    outliers_matrix = legacy_tensor["outliers_matrix"].to_sparse_csr()

    col_ids = outliers_matrix.col_indices().short()
    values = outliers_matrix.values().half()
```

The converter stores column/value pairs in single words and can instead interleave padded rows ([convert_legacy_model_format.py L51–67](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/convert_legacy_model_format.py#L51-L67), [inference_lib/src/spqr_quant/sparse_util.py L7–25](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/sparse_util.py#L7-L25), [inference_lib/src/spqr_quant/inference.py L161–192](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference.py#L161-L192)). The C++ packer requires FP16 outer parameters and sets its code width independently of the nominal model arguments.

[inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L346–349](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L346-L349)

```cpp
  using Bit_t = uint64_t;

  constexpr int BITS = 3;
  TileArray<Bit_t, BITS> tile_array(static_cast<Bit_t *>(out.data_ptr()));
```

The CUDA specializations use three bits and tiles of $16\times16$ ([inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L304–309](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L304-L309), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu L128–154](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu#L128-L154)). Therefore the four-bit perplexity command does not establish a working four-bit packed path. The following issue can occur even with three bits.

**Independent round-trip check.** For one exceptional coordinate let $w$ be its current value and let the decoded dense grid be $(s,z)$. The saved dense code is $q_0=\operatorname{clip}(\operatorname{round}(z),0,7)$. The dense reconstruction is $d_0=s(q_0-z)$. The simulated and additive reconstructions at this coordinate are therefore

$$
w_{\rm sim}=w,\qquad w_{\rm add}=w+d_0.
$$

This difference follows from both the host decoder and the CUDA accumulator. The host decodes each dense code and **adds** the sparse value at the matching column ([inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L98–105](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L98-L105), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L195–202](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L195-L202), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L213–228](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L213-L228)). The CUDA code evaluates the dense affine grid ([inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu L65–69](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu#L65-L69), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu L308–323](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu#L308-L323)), then adds the sparse product in the CSR branch.

[inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu L366–373](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda_kernel.cu#L366-L373)

```cuda
    for (u32 i = s + subtile_id; i < e; i += BLOCK_WIDTH) {
      ColVal colval{
        ._ = __ldg(col_vals + i)
      };
      auto c = colval.members.c;
      auto v = colval.members.v;
      acc += __half2float(v) * __half2float(s_x[c]);
    }
```

Take $s=0.5$, $z=0.25$ and $w=4$ with unit input. The ordinary three-bit reconstruction saturates at 3.375. If flagged, simulation substitutes 4. The code for zero is 0 and decodes to −0.125. Adding the stored exception produces 3.875. An integer zero point inside the representable range makes this discrepancy vanish. A test comparing only two additive decoders would miss the difference from simulation. This is a conditional arithmetic check. No actual checkpoint discrepancy rate was measured.

## 7. Account for physical layout

The estimator charges $b+6/16+64/256+32p$ bits per weight with exception fraction $p$ ([main.py L35–69](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py#L35-L69)). At $p=0.002$ it reports 4.69 for the four-bit recipe. For three bits the idealized dense part is 3.625 before sparse terms. The optimized format instead allocates one 64-bit word per row of 16 aligned weights ([inference_lib/src/spqr_quant/inference.py L141–150](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference.py#L141-L150), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L362–381](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L362-L381), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L390–410](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L390-L410)). That allocation alone costs four physical bits per weight. Row offsets, permutation, sparse entries and tile padding are additional.

The paper discusses coding relative index shifts. The traced converter uses 16-bit column IDs and FP16 values. PTCSR pads a group of 16 sparse rows to its maximum occupancy ([inference_lib/src/spqr_quant/sparse_util.py L28–43](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/sparse_util.py#L28-L43), [inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp L316–343](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference_kernels/spqr_cuda.cpp#L316-L343)). The wrapper additionally packs permutation indices in pairs ([inference_lib/src/spqr_quant/inference.py L194–229](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference.py#L194-L229)). For the selected batch-one path the wrapper loops over positions and dispatches a matrix-vector operator, reshaping the result to a leading dimension of one ([inference_lib/src/spqr_quant/inference.py L296–351](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/inference_lib/src/spqr_quant/inference.py#L296-L351)).

**Verification boundary.** These are pinned source comparisons and independent scalar examples. No downloaded model, compiled kernel or hardware benchmark was run. The separate focused reading (workspace file `ptq/code-walkthroughs/details/SpQR.md`) contains the earlier evidence and review discussion.
