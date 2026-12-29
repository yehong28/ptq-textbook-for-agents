# Preserve-Then-Quantize | Which directions should bypass rounding?

**Yoonjun Cho, Dongjae Jeon, Soeun Kim, Moongyu Jeon and Albert No.** *Preserve-Then-Quantize: Balancing Rank Budgets for Quantization Error Reconstruction in LLMs*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf) · [Pinned source tree](https://github.com/cyoonjun/srr/tree/46b245d2176f6f68df031aaed2069220e39540ba)

[§2, Fig. 1 and Eq. (1), p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=2) frame a linear projection as `xW`, with `W` of shape `m × n` and calibration scale `S` of shape `m × m`. For a fixed quantized weight `Q`, a rank-`r` correction can minimize `‖S(W − Q − LR)‖F` by truncating the SVD of `S(W − Q)` and undoing the scale. The complication is that rounding a low-rank matrix can yield a high-rank error. The leading directions might have been cheaper to keep before rounding.

Structured Residual Reconstruction (SRR) therefore also chooses the matrix passed to the quantizer. In [§3, Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=3), `k` of the `r` directions protect a component `P` of the original weight. The quantizer sees `W − P`. The remaining `r − k` directions can repair the resulting rounding error. The released PTQ command uses this split to construct `Q` and then follows [§4.3, Eq. (6), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5) to refit **all r directions jointly** for that `Q`.

## 1. Resolve the PTQ recipe

The rank-32 launcher is the first of two PTQ commands in [README.md, L34–L58](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/README.md#L34-L58). The checkout is `ptq/codebases/git-clones/cyoonjun/srr/46b245d2176f6f68df031aaed2069220e39540ba`. The enabled model is LLaMA-2 7B, both length settings are 4,096 and the scaling mode is `cholesky` ([experiments/ptq/run_srr_3bit_32rank.sh, L14–L45](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/ptq/run_srr_3bit_32rank.sh#L14-L45)).

[experiments/ptq/run_srr_3bit_32rank.sh, L62–L71](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/ptq/run_srr_3bit_32rank.sh#L62-L71)

```bash
    python -u ptq_pipeline.py experiments/configs/srr_3bit_rank32_iter1.yaml \
      --model-name "$model_name" \
      --perplexity-eval-batch-size 1 \
      --max-position-embeddings "$current_token_length" \
      --perplexity-max-seq-length "$current_seq_length" \
      --lr-scaling-mode "$scaling_mode" \
      --num-calibration-samples 256 \
      --srr-seed 42 \
      --disable-lm-eval \
      -ow
```

Two further invocations replace seed 42 with 1234 and 4321 ([experiments/ptq/run_srr_3bit_32rank.sh, L73–L93](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/ptq/run_srr_3bit_32rank.sh#L73-L93)). The wrapper calls `pipeline_qera` ([ptq_pipeline.py, L1–L12](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/ptq_pipeline.py#L1-L12)). Non-null command options overwrite the YAML, including its TinyLlama model name, batch size four and sequence length 2,048 ([src/qera/ptq_pipeline.py, L474–L489](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L474-L489), [experiments/configs/srr_3bit_rank32_iter1.yaml, L1–L22](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L1-L22)). No invocation sets `--apply-rand-svd`, which would change the SRR initializer ([src/qera/ptq_pipeline.py, L460–L472](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L460-L472), [src/qera/ptq_pipeline.py, L492–L506](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L492-L506)).

The YAML assigns one recipe to the four attention projections and three MLP projections. It specifies rank 32, PTQ mode, one iteration and activation bypass ([experiments/configs/srr_3bit_rank32_iter1.yaml, L37–L41](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L37-L41), [experiments/configs/srr_3bit_rank32_iter1.yaml, L50–L57](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L50-L57)).

[experiments/configs/srr_3bit_rank32_iter1.yaml, L58–L66](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L58-L66)

```yaml
    w_quantizer:
      name: mxint
      width: 3
      block_size: 32
      block_axis: -1
    lr_initializer:
      name: srr
    b_quantizer:
      name: bypass
```

The two attention matrix products also bypass operand quantization ([experiments/configs/srr_3bit_rank32_iter1.yaml, L68–L75](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L68-L75)). This is the three-bit MXINT, block-size-32 setting of [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=6), with QERA-exact supplying the scale. The script evaluates in BF16 after fitting in FP32. The comparison below is a static trace of the pinned source.

## 2. Build the metric before changing any weights

The pipeline loads an eager-attention model and requests the input statistics before fitting any projections ([src/qera/ptq_pipeline.py, L629–L669](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L629-L669), [src/qera/ptq_pipeline.py, L730–L738](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L730-L738)). The YAML's `hess: false` does not suppress this stage. The scaling mode itself requests the Gram matrix ([src/qera/ptq_pipeline.py, L83–L108](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L83-L108)). An existing cache under the configured `/opt/shared_folder` is keyed by model, calibration set and sample count. It stores diagonal and upper-triangle entries, which the loader mirrors ([src/qera/ptq_pipeline.py, L115–L140](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L115-L140)). The key omits seed and sequence length.

On a cache miss, the profiler requests up to `20 × 256 = 5,120` raw examples from each split, then uses the unshuffled training loader at batch size one ([src/qera/ptq_pipeline.py, L237–L275](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L237-L275), [src/qera/datasets/__init__.py, L98–L115](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/datasets/__init__.py#L98-L115)). The data module selects SlimPajama-6B, joins texts with blank lines, tokenizes and groups tokens into chunks ([src/qera/datasets/__init__.py, L18–L23](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/datasets/__init__.py#L18-L23), [src/qera/datasets/__init__.py, L59–L65](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/datasets/__init__.py#L59-L65), [src/qera/datasets/slim_pajama.py, L4–L31](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/datasets/slim_pajama.py#L4-L31), [src/qera/datasets/slim_pajama.py, L34–L59](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/datasets/slim_pajama.py#L34-L59)). The forward loop asks for 256 constant-length sequences and checks availability ([src/qera/evaluate/evaluate_lm.py, L20–L38](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/evaluate/evaluate_lm.py#L20-L38), [src/qera/evaluate/evaluate_lm.py, L47–L64](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/evaluate/evaluate_lm.py#L47-L64)).

LLaMA registers hooks on the key projection, attention output, gate and down projection. Query and value share key's input statistics, and up shares gate's ([src/qera/models/__init__.py, L115–L117](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/__init__.py#L115-L117), [src/qera/models/llama_decoder.py, L381–L407](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/llama_decoder.py#L381-L407), [src/qera/statistic_profiler/scale.py, L535–L544](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L535-L544), [src/qera/statistic_profiler/scale.py, L582–L586](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L582-L586)). The hook flattens all leading dimensions into token rows and initializes an FP64 accumulator ([src/qera/statistic_profiler/scale.py, L169–L184](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L169-L184)).

[src/qera/statistic_profiler/scale.py, L200–L203](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L200-L203)

```python
                delta = torch.einsum("bi,bj->ij", x, x).to(torch.float64)  # *: hard-coded float64
                # delta = torch.einsum("bi,bj->ij", x, x).to(self.torch_dtype)
                scales += 2 * delta
                self.scales[name] = scales.cpu()
```

After dividing by the total row count `T`, the profiler has `2XᵀX/T`. Per-batch products are computed from float inputs and accumulated in double precision. The cache stores FP32 summaries ([src/qera/statistic_profiler/scale.py, L194–L197](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L194-L197), [src/qera/statistic_profiler/scale.py, L209–L217](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/statistic_profiler/scale.py#L209-L217), [src/qera/ptq_pipeline.py, L279–L297](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L279-L297)).

[src/qera/ptq_pipeline.py, L178–L182](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L178-L182)

```python
            for k, h in tqdm(hess_dict.items(), desc="Loading Scales"):
                H = h/2  #assume hess is 2x.Tx 
                H = H.to(torch.float64).to('cuda')
                try: 
                    L = torch.linalg.cholesky(H).to(torch.float32).cpu()
```

The returned scale is `S = Lᵀ` ([src/qera/ptq_pipeline.py, L196–L196](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L196-L196)). With successful unregularized Cholesky, `SᵀS = XᵀX/T`, so the squared scaled error in Eq. (1) equals the mean squared output-vector norm on those tokens. The transpose matters because the Cholesky factor is lower triangular. Failure triggers a `10⁻⁶ I` retry and then an eigenvalue-clamped factorization ([src/qera/ptq_pipeline.py, L183–L196](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L183-L196)). The latter can produce a singular factor. The subsequent initializer explicitly inverts `S`, so a successful fallback factorization alone does not guarantee a usable inverse.

## 3. Choose the split from two spectra

The model helper selects linear modules except the language-model head ([src/qera/models/__init__.py, L95–L97](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/__init__.py#L95-L97), [src/qera/models/llama_decoder.py, L410–L421](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/llama_decoder.py#L410-L421)). The approximation routine seeds CPU and CUDA once before traversing these modules, clones the matching statistics and resolves each layer configuration ([src/qera/approximate.py, L61–L85](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L61-L85)). Shared statistics therefore need not give two matrices the same split. Each has its own weight spectrum and call to the probe sampler.

The scaled route dispatches to `srr_init` with `return_ada=True` ([src/qera/approximate.py, L141–L168](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L141-L168), [src/qera/approximate_with_init.py, L7–L12](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L7-L12)). PyTorch stores an output-by-input matrix, so the code's `W.T` denotes the paper's `W`.

[src/qera/approximate_with_init.py, L34–L36](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L34-L36)

```python
    elif scale.ndim == 2:
        scaled_W = scale @ W.T
        inv_scale = torch.linalg.inv(scale)
```

The default uses `torch.linalg.svd(..., full_matrices=False)`. The optional randomized path would compute twice the rank with four power iterations and obtain total energy separately ([src/qera/approximate_with_init.py, L40–L45](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L40-L45)). The initializer passes the following dimensions into the split selector.

[src/qera/approximate_with_init.py, L47–L52](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L47-L52)

```python
    k_star, _ = find_optimal_k(
        M=scaled_W.shape[1],
        N=scaled_W.shape[0],
        sigma_SW=S_vals,
        scale=scale,
        rank_budget=rank,
```

[§4.2, Eqs. (3)–(4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=4) factors squared error into scaled quantization-error energy and the fraction of that energy left after the best rank-`r − k` repair. The first term is modeled as proportional to the energy of `SW` outside its top `k` directions. A single scaled random matrix models the spectrum in the second term. [Eq. (5) and Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5) select the minimum over `k = 0,…,r` of `ρₖ(SW) ρᵣ₋ₖ(SE)`, where `ρ` is the fraction of squared singular-value energy left over.

The implementation includes both endpoints and computes the first tail by subtracting the cumulative top singular-value squares from the total ([src/qera/approximate_with_init.py, L109–L126](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L109-L126)).

[src/qera/approximate_with_init.py, L128–L130](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L128-L130)

```python
    prefix = torch.zeros(r + 1, device=device, dtype=dtype)
    prefix[1:] = ctop
    alpha2 = (total - prefix).clamp_min(0.0)
```

`alpha2` is the unnormalized tail. It differs from `ρₖ(SW)` by the same positive factor `‖SW‖²F` for every `k` when the matrix is nonzero. This leaves the minimizing split unchanged.

[src/qera/approximate_with_init.py, L136–L140](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L136-L140)

```python
    a = (12.0 / max(int(N), 1)) ** 0.5
    E = (torch.rand(m, int(N), device=device, dtype=dtype) - 0.5) * a
    Y = apply_S(E)

    norm2 = (Y.square()).sum().clamp_min(eps)
```

The amplitude of the uniform probe differs from the paper's `U[−1,1]` by a scalar that cancels in the normalized tail away from the numerical floor. **The shape can differ too.** Here `m` is the scale dimension ([src/qera/approximate_with_init.py, L109–L109](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L109-L109)), and the caller supplies `N = scaled_W.shape[0] = m`. The output dimension arrives as `M` and is unused in the draw. The probe is therefore `m × m` even when `SW` is `m × n`. For instance, a projection mapping 4,096 inputs to 11,008 outputs would use a 4,096-by-4,096 probe in place of a 4,096-by-11,008 one. Changing aspect ratio can change the singular-value fractions and hence the split.

[src/qera/approximate_with_init.py, L148–L155](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L148-L155)

```python
        svals = torch.linalg.svdvals(Y)[:r]
    cs2 = torch.cumsum(svals.square(), dim=0)
    rho_vec[1:] = (1.0 - cs2 / norm2).clamp(0.0, 1.0)

    rho = rho_vec[qs.to(torch.long)]
    obj = alpha2 * rho
    best_k = int(torch.argmin(obj).item())
    return best_k, obj.tolist()
```

The complementary index `qs = r − ks` reverses the probe tail ([src/qera/approximate_with_init.py, L111–L112](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L111-L112)). One probe serves every split for that projection. The scan needs no candidate-specific rounding. A tie goes to the first minimum in ascending `k`.

## 4. Protect the selected subspace, then round the remainder

The initializer takes the first `k⋆` columns of the scaled weight's left singular vectors ([src/qera/approximate_with_init.py, L57–L58](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L57-L58)). On the dense-scale, deterministic path it builds a projector.

[src/qera/approximate_with_init.py, L72–L77](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L72-L77)

```python
        else:
            Ph_sorted = U_top @ U_top.T
            Ph_scaled = inv_scale @ (Ph_sorted @ scale)

    L = Ph_scaled
    R = W.T
```

In paper orientation the product of these temporary factors is `P = S⁻¹UₖUₖᵀSW = S⁻¹ SVDₖ(SW)`, the component specified by [§4.1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=3). The intermediate left factor is square. Its product has rank at most `k⋆` even though these are not the thin inference factors. For `k⋆ = 0` the projection vanishes and the quantizer sees the full weight.

[src/qera/approximate.py, L170–L172](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L170-L172)

```python
        if num_iter == 1:
            w_res = weight_orig - (A @ B).T 
            weight_q = w_quantizer(w_res).to(device)
```

The transpose returns the projection to the stored layout before subtraction. Quantizer dispatch uses MXINT for weights and bypass for the low-rank output factor ([src/qera/approximate.py, L121–L138](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L121-L138), [src/qera/quantize/quantizers/__init__.py, L8–L15](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/__init__.py#L8-L15), [src/qera/quantize/quantizers/bypass.py, L1–L2](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/bypass.py#L1-L2)). MXINT converts to FP32, pads the last axis as needed and groups input coefficients in contiguous runs of 32 per output row ([src/qera/quantize/quantizers/mxint.py, L40–L55](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L40-L55), [src/qera/quantize/quantizers/mxint.py, L82–L90](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L82-L90), [src/qera/quantize/quantizers/mxint.py, L111–L123](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L111-L123)).

It separates the sign, zeros magnitudes below BF16's smallest normal and extracts the FP32 exponent field ([src/qera/quantize/quantizers/mxint.py, L126–L132](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L126-L132)). The block maximum exponent, reinterpreted with zero mantissa, gives a shared power-of-two factor `h`. There is an explicit all-zero guard.

[src/qera/quantize/quantizers/mxint.py, L135–L140](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L135-L140)

```python
    group_max_exp = exponent.max(dim=1, keepdim=True).values
    group_max_exp = torch.where(is_zeros, 1, group_max_exp)
    group_max_exp = (group_max_exp << 23).view(torch.float32)

    # elements after the shared scale is extracted
    x = x / group_max_exp
```

[src/qera/quantize/quantizers/mxint.py, L146–L150](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L146-L150)

```python
    x = x * (2 ** (width - 2))
    x = x.round().clamp(0, 2 ** (width - 1) - 1)

    x = x * group_max_exp / (2 ** (width - 2))
    x = torch.where(sign, -x, x)
```

At width three this is `sign(x) × (h/2) × clamp(round(2|x|/h), 0, 3)`. There are seven distinct signed levels including zero. Cropping and a dtype conversion return a dense floating-point tensor ([src/qera/quantize/quantizers/mxint.py, L153–L158](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L153-L158), [src/qera/quantize/quantizers/mxint.py, L161–L170](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L161-L170), [src/qera/quantize/quantizers/mxint.py, L178–L186](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantizers/mxint.py#L178-L186)). Thus block exponents and three-bit magnitudes describe the simulated grid. No index packing occurs at this point.

## 5. Distinguish Algorithm 1 from the alternative in Eq. (6)

[Algorithm 1, lines 5–7, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5) would next form `E = W − P − Q`, fit `r − k⋆` directions to `SE` and concatenate them with the preserved factors. The decisive operand in the one-iteration release is instead the difference between the **original** weight and the rounded residual.

[src/qera/approximate.py, L179–L181](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L179-L181)

```python
            elif scale.ndim == 2:
                assert scale.shape[0] == scale.shape[1], "Scale must be a square matrix"
                scaled_q_error_T = scale @ ((weight_orig - weight_q).transpose(0, 1))
```

[src/qera/approximate.py, L185–L189](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L185-L189)

```python
            U, S, V_T = torch.linalg.svd(scaled_q_error_T)
        
            U = U[:, :rank]
            S = S[:rank]
            V_T = V_T[:rank, :]
```

[src/qera/approximate.py, L194–L196](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L194-L196)

```python
            elif scale.ndim == 2:
                A = _compute_scale_inv_dot_U(scale, U)
                B = ab_quantizer(torch.diag(S) @ V_T)
```

The code's `S` returned by SVD in this excerpt contains singular values. The activation scale remains `scale`. The solve computes `A = scale⁻¹ Uᵣ`, with an SVD-based repair on failure ([src/qera/approximate_with_init.py, L159–L183](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate_with_init.py#L159-L183)). With bypass, `B = diag(σᵣ)Vᵣᵀ`. Consequently `AB = scale⁻¹ SVDᵣ(scale(W − Q))` in paper orientation. This is exactly the option in [Eq. (6), §4.3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5). The choice of `k⋆` still affects `Q`. The final factors need not retain the original `k⋆` vectors as a separate fixed component. Even at `k⋆ = r` the release refits the entire correction.

The approximation routine computes ordinary weight MSE and a normalized activation-weighted trace error for `Q + (AB)ᵀ` in stored layout ([src/qera/approximate.py, L37–L45](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L37-L45), [src/qera/approximate.py, L200–L205](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L200-L205)). These are post-fit diagnostics. The loop that could alternately round and refit again ([src/qera/approximate.py, L206–L238](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L206-L238)) is outside the chosen `iter: 1` route. The caller collects CPU tensors for `.L`, `.R` and `.W_q` under each module name ([src/qera/approximate.py, L245–L246](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L245-L246), [src/qera/approximate.py, L86–L96](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L86-L96)).

## 6. Follow the tensors through evaluation

The pipeline releases the fitting model, reloads the base in the evaluation dtype and replaces each decoder with a quantization-aware decoder ([src/qera/ptq_pipeline.py, L753–L774](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L753-L774), [src/qera/models/__init__.py, L71–L74](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/__init__.py#L71-L74), [src/qera/models/llama_decoder.py, L342–L364](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/llama_decoder.py#L342-L364)). The attention and MLP projections resolve to `LinearQERA` ([src/qera/models/llama_decoder.py, L36–L38](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/llama_decoder.py#L36-L38), [src/qera/models/llama_decoder.py, L86–L89](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/models/llama_decoder.py#L86-L89), [src/qera/quantize/quantized_layers/__init__.py, L1–L15](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantized_layers/__init__.py#L1-L15)). The attachment functions convert `A,B,Q` to the new layer's dtype and device, install the two factors and mark the weight already quantized ([src/qera/approximate.py, L249–L278](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/approximate.py#L249-L278)).

The flag skips the first-forward rounding branch ([src/qera/quantize/quantized_layers/linear.py, L70–L80](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantized_layers/linear.py#L70-L80)). Both intermediate output quantizers inherit the activation bypass ([src/qera/quantize/quantized_layers/linear.py, L55–L68](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantized_layers/linear.py#L55-L68)).

[src/qera/quantize/quantized_layers/linear.py, L81–L85](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/quantize/quantized_layers/linear.py#L81-L85)

```python
                out = F.linear(x, self.weight, self.bias)
                if self.A is not None and self.B is not None:
                    xA = self.A_out_quantizer(torch.matmul(x, self.A))
                    xAB = self.B_out_quantizer(torch.matmul(xA, self.B))
                    return out + xAB
```

The result is `xQ + (xA)B` in the convention of [§4.1, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=4), with BF16 storage in this configuration. The WikiText evaluation still calls the harness even though downstream tasks are disabled ([src/qera/ptq_pipeline.py, L776–L813](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L776-L813)). The output directory is seed-specific ([src/qera/ptq_pipeline.py, L63–L80](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L63-L80)). With `save_params: false` the pipeline writes configuration, approximation diagnostics and evaluation output ([experiments/configs/srr_3bit_rank32_iter1.yaml, L15–L21](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/configs/srr_3bit_rank32_iter1.yaml#L15-L21), [src/qera/ptq_pipeline.py, L816–L842](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L816-L842)). The route accepting preloaded factor dictionaries raises `NotImplementedError` ([src/qera/ptq_pipeline.py, L734–L750](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/ptq_pipeline.py#L734-L750)). The inference demonstration uses tensors passed in memory, without establishing a packed three-bit checkpoint or its reload path.

## 7. Locate the separate gradient rule

[§4.4, Eq. (7), pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/cho26e/cho26e.pdf#page=5) describes a fine-tuning extension. The PTQ invocation has no adapter training loop. The README's GLUE route ([README.md, L66–L88](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/README.md#L66-L88)) uses a RoBERTa classifier with rank eight, four-bit MXINT, 32-element blocks and one SRR iteration ([experiments/qpeft/glue/srr.sh, L8–L20](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/qpeft/glue/srr.sh#L8-L20)). It requests `rxx` scaling on 256 WikiText-2 MLM calibration examples and invokes the classification adaptation pipeline ([experiments/qpeft/glue/adapt_and_glue_train.sh, L105–L120](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/qpeft/glue/adapt_and_glue_train.sh#L105-L120), [experiments/qpeft/glue/adapt_and_glue_train.sh, L178–L201](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/qpeft/glue/adapt_and_glue_train.sh#L178-L201), [adapt_and_save.py, L4–L12](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/adapt_and_save.py#L4-L12), [src/qera/peft_pipeline.py, L1160–L1188](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/peft_pipeline.py#L1160-L1188)).

For this quantizer, the classification path obtains the scales and calls the k-bit initializer ([src/qera/peft_pipeline.py, L778–L829](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/peft_pipeline.py#L778-L829), [src/qera/peft_pipeline.py, L905–L924](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/peft_pipeline.py#L905-L924), [src/qera/fine_tuning/initialization.py, L696–L710](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/fine_tuning/initialization.py#L696-L710)). It records `k⋆` as `freeze_rank`, rounds the residual and refits the full available rank to the scaled difference from the original weight ([src/qera/fine_tuning/initialization.py, L582–L598](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/fine_tuning/initialization.py#L582-L598), [src/qera/fine_tuning/initialization.py, L612–L634](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/fine_tuning/initialization.py#L612-L634), [src/qera/fine_tuning/initialization.py, L311–L326](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/fine_tuning/initialization.py#L311-L326)). It compensates for LoRA's own multiplier in the B weight, installs the rounded base and saves the adapter, split metadata and separate base ([src/qera/fine_tuning/initialization.py, L715–L722](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/fine_tuning/initialization.py#L715-L722), [src/qera/peft_pipeline.py, L964–L988](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/src/qera/peft_pipeline.py#L964-L988)).

The training command passes those paths to `glue_train.py` ([experiments/qpeft/glue/adapt_and_glue_train.sh, L214–L221](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/qpeft/glue/adapt_and_glue_train.sh#L214-L221), [experiments/qpeft/glue/adapt_and_glue_train.sh, L242–L253](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/experiments/qpeft/glue/adapt_and_glue_train.sh#L242-L253)). For positive `k⋆`, the training code divides the **refitted** adapter at that index. The first rows of A and first columns of B carry the suffix `frozen` but remain trainable. A zero split is skipped, and a full split conflicts with the strict `freeze_r < total_r` assertion ([glue_train.py, L689–L745](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L689-L745)). Both contributions are summed in the patched forward ([glue_train.py, L768–L778](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L768-L778)).

[glue_train.py, L834–L837](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L834-L837)

```python
                    if is_A:
                        grad2 = grad * a.view(-1, 1)
                    else:
                        grad2 = grad * a.view(1, -1)
```

The hooks target just the leading factors ([glue_train.py, L789–L809](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L789-L809), [glue_train.py, L842–L849](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L842-L849)). With the saved spectrum the multiplier is hard-coded to 0.1 per leading direction, and the command's fallback default is also 0.1 ([glue_train.py, L328–L355](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L328-L355), [glue_train.py, L244–L248](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L244-L248)). This implements gradient attenuation. It does not imply a tenfold change in parameter displacement under the subsequent AdamW optimizer ([glue_train.py, L852–L870](https://github.com/cyoonjun/srr/blob/46b245d2176f6f68df031aaed2069220e39540ba/glue_train.py#L852-L870)). The correspondence of the leading refitted directions to the pre-rounding subspace is approximate, as anticipated by the discussion of Eq. (6).
