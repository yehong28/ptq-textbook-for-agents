# SINQ | Where does the second scale enter a quantized linear layer?

**Lorenz K. Muller, Philippe Bich, Jiawei Zhuang, Ahmet Çelik, Luca Benfenati and Lukas Cavigelli.** *SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf) · [Pinned source tree](https://github.com/huawei-csl/SINQ/tree/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f)

[§2.1, Fig. 1 and Eqs. (1)–(3), p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=2) describe an output-by-input weight matrix `W`. A conventional rectangular tile has one scale and shift per output row. SINQ adds an input-column factor `t`, giving `Ŵᵢⱼ = sᵢ(Qᵢⱼ + zᵢ)tⱼ` within a tile. An outlier can now change the resolution of its column as well as its row. Across an `N × M` matrix with tile width `T` the paper counts `2NM/T + M` auxiliary values. How those values are encoded depends on the entry point.

[§2.2.1, Eqs. (4)–(5), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=3) motivates learning the scales from weights alone. Column standard deviations can carry information about input magnitudes, but rescaling only columns can create new outliers within rows. The proposed objective for normalization is the ratio of the largest to the smallest standard deviation across both axes. This is a proxy for a more favorable rounding problem. It does not require a batch of input activations.

## 1. Resolve the method string before interpreting the flags

The pinned checkout is `ptq/codebases/git-clones/huawei-csl/SINQ/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f`. The primary trace follows the README's uniform, uncalibrated command in `tests` ([README.md, L422–L446](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L422-L446)). The direct Python example at [README.md, L195–L219](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L195-L219) supplies the separate save, reload and accelerated inference path. The distinction also affects the advertised calibrated variant.

[README.md, L443–L443](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L443-L443)

```bash
python quant_model_eval.py --model_name Qwen/Qwen3-1.7B
```

The command seeds Python, NumPy and PyTorch with 42 and defaults to CUDA device zero, four bits, group size 64, axis 1, one-dimensional tiling and method `sinq` ([tests/quant_model_eval.py, L22–L30](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/quant_model_eval.py#L22-L30), [tests/quant_model_eval.py, L76–L88](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/quant_model_eval.py#L76-L88)). It changes the method before calling the configuration builder.

[tests/quant_model_eval.py, L91–L93](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/quant_model_eval.py#L91-L93)

```python
    model, tokenizer, memory = get_model(args.model_name, nbits=args.nbits, group_size=args.group_size, 
                                         axis=args.axis, device=args.device, tiling_mode=args.tiling_mode,
                                         method= args.method+"_nogemlite")
```

`get_model` constructs a dictionary containing BF16 and automatic device mapping, but the actual pretrained call passes only the model name. The quantization call requests FP16 computation ([tests/quant_model_eval.py, L33–L60](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/quant_model_eval.py#L33-L60)). The direct example explicitly loads and requests BF16. Both reach `BaseQuantizeConfig`, an alias for `sinq_base_quant_config` ([sinq/sinqlinear.py, L451–L460](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L451-L460), [sinq/sinqlinear.py, L490–L498](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L490-L498)).

[sinq/sinqlinear.py, L462–L467](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L462-L467)

```python
    if method == "asinq":
        # Remap sinq_awq_l1_quantAux to behave like asinq (A-SINQ in the paper)
        method = "sinq_awq_l1_quantAux"
    elif method == "sinq":
        # Remap so that users can use sinq_quantAux as sinq (scales and zeros are quantized to 8-bit)
        method = "sinq_quantAux"
```

The two comparisons require exact equality. Later branches check substrings. This gives the following dispatch, before the per-matrix fallback discussed below.

| Entry point | Method reaching the quantizer | Activation search | 8-bit row metadata | Initial GemLite eligibility |
|---|---|---|---|---|
| Uniform evaluation command | `sinq_nogemlite` | No | No | No |
| Direct API, `sinq` | `sinq_quantAux` | No | Yes | Conditional |
| NF4 evaluation command | `sinq_nf4_nogemlite` | No | No | No |
| Advertised `--method asinq` command | `asinq_nogemlite` | No | No | No |
| Direct API, `asinq` | `sinq_awq_l1_quantAux` | Yes | Yes | Conditional |

In particular, `asinq_nogemlite` contains `sinq` but lacks `awq`. The command at [README.md, L460–L466](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L460-L466) therefore takes the uncalibrated normalization path despite its label. The exact API alias does request the calibrated method. The controlling tests are in [sinq/patch_model.py, L567–L586](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L567-L586), [sinq/quantizer.py, L199–L201](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L199-L201) and [sinq/sinqlinear.py, L61–L78](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L61-L78). This comparison uses the pinned source and static argument checks. It does not infer the flags used in unpublished runs.

## 2. Replace linear layers and identify the matrices that keep their normalization

The patcher names modules, derives linear tags with the language-model head excluded and applies the supplied configuration to the selected tags ([sinq/patch_model.py, L46–L48](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L46-L48), [sinq/patch_model.py, L62–L86](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L62-L86), [sinq/patch_model.py, L546–L548](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L546-L548), [sinq/patch_model.py, L591–L597](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L591-L597)). It freezes the model and replaces each eligible linear through its parent module ([sinq/patch_model.py, L246–L269](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L246-L269), [sinq/patch_model.py, L323–L335](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L323-L335), [sinq/patch_model.py, L726–L726](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L726-L726)). With no `awq` substring the constructor gets `layer_activations=None` ([sinq/patch_model.py, L668–L691](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L668-L691)). The module quantizes its weight with packing enabled, retains the bias separately and normally releases the original linear ([sinq/sinqlinear.py, L101–L106](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L101-L106), [sinq/sinqlinear.py, L122–L147](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L122-L147)).

The quantizer remembers the original shape, reshapes to rows of 64 coefficients and sets the integer range to 0 through 15. It computes preliminary min–max parameters ([sinq/quantizer.py, L147–L183](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L147-L183)) and passes them to the optimizer ([sinq/quantizer.py, L186–L197](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L186-L197)). Despite the name `optimize_weights_proximal`, the active implementation delegates the final fit to the tiled routines ([sinq/quantizer.py, L78–L80](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L78-L80), [sinq/optimize.py, L107–L120](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L107-L120)). The CUDA route stages weights as FP16 before subsequent FP32 statistics ([sinq/optimize.py, L83–L89](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L83-L89)).

**A whole-matrix exception.** The optimizer flattens the matrix, subtracts its global mean and computes the fourth central moment divided by the square of the second moment, with a variance floor of `10⁻⁶` ([sinq/optimize.py, L27–L37](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L27-L37)). The default threshold is 5 ([sinq/optimize.py, L63–L75](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L63-L75)).

[sinq/optimize.py, L98–L102](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L98-L102)

```python
    kurt_th = opt_params.get("kurtosis_threshold", None)
    if kurt_th is not None and ("sinq" in str(method).lower()):
        k0 = float(kurtosis(W_f.view(shape)))
        if k0 > float(kurt_th):
            method = "rtn"
```

The threshold applies before tiling. For a matrix above it, the tile routine still evaluates Sinkhorn but immediately reverses the normalization and resets both factors to one.

[sinq/dual_shift.py, L150–L155](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L150-L155)

```python
    matrix, mu1, mu2 = sinkhorn_log(matrix, 16)

    if not ('sinq' in method):
        matrix = matrix * mu1 * mu2
        mu1 = torch.ones_like(mu1)
        mu2 = torch.ones_like(mu2)
```

This is an extra decision beyond [Algorithm 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=3). In the uniform example such a matrix gets ordinary round-to-nearest with no effective second scale. The method change is local to the optimizer. Metadata records the outer method string ([sinq/optimize.py, L107–L117](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L107-L117), [sinq/quantizer.py, L209–L221](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L209-L221)), so that string alone cannot determine which layers retained the normalization. Individual layer decisions require the actual weights.

## 3. Normalize each rectangular tile in log space

The 1D branch restores `[N,M]`, reshapes it to `[N,M/T,T]` and permutes to `[M/T,N,T]`. The helper can halve an incompatible requested width and requires a divisor at least 16 ([sinq/dual_shift.py, L206–L222](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L206-L222)). For compatible Qwen projections `T=64`. The uncalibrated branch maps the same function independently over these tiles ([sinq/dual_shift.py, L229–L232](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L229-L232)). Statistics for a column span every output row, whereas statistics for a row cover only that tile's input interval.

[Algorithm 1, lines 1–4, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=3) initializes row and column log-scales at zero. The implementation uses `log_mu1` for columns and `log_mu2` for rows. It operates in FP32, calls `torch.std` with its default correction, and floors the denominator of the imbalance ratio at `10⁻¹²` ([sinq/sinkhorn.py, L21–L30](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L21-L30)).

[sinq/sinkhorn.py, L35–L41](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L35-L41)

```python
    tgt_small = torch.minimum(
        m.std(1).clamp(clip_min, clip_max).min(),
        m.std(0).clamp(clip_min, clip_max).min()
    ) + eps

    log_mu1 = torch.zeros(m.shape[1], dtype=dtype, device=dev)
    log_mu2 = torch.zeros(m.shape[0], 1, dtype=dtype, device=dev)
```

The target is the minimum initial standard deviation after clipping the deviations to `[10⁻³,10³]`, plus `10⁻⁶`. Although the algorithm labels the target as variance, its operands and the implementation are standard deviations. The tile caller requests 16 iterations, overriding the helper's default eight ([sinq/dual_shift.py, L143–L150](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L143-L150), [sinq/sinkhorn.py, L7–L12](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L7-L12)). The original matrix is an explicit best-so-far candidate ([sinq/sinkhorn.py, L44–L48](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L44-L48)).

[sinq/sinkhorn.py, L50–L58](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L50-L58)

```python
    for _ in range(order):
        cur       = (m / log_mu1.exp()) / log_mu2.exp()
        ib        = imbalance(cur)

        # update the best-so-far candidates
        better    = (ib <= imb_min).to(dtype)   # 1 if new best
        imb_min   = torch.min(imb_min, ib)
        mu1_star  = torch.where(better.bool(), log_mu1.exp(), mu1_star)
        mu2_star  = torch.where(better.bool(), log_mu2.exp(), mu2_star)
```

Both axes use the same current matrix. Ties replace the saved factors because the code uses `<=`, whereas the paper writes a strict improvement. The first increase above the best imbalance permanently turns off further changes for that tile ([sinq/sinkhorn.py, L61–L66](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L61-L66)). The loop continues with zero update weight even when other tiles are still improving.

[sinq/sinkhorn.py, L68–L75](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L68-L75)

```python
        std_r  = measure(cur, 1).clamp(clip_min, clip_max)
        std_c  = measure(cur,0).clamp(clip_min, clip_max)

        sal_col = (std_c / tgt_small).clamp(0.7, 2.0).log()
        sal_row = (std_r[:, None] / tgt_small).clamp(0.7, 2.0).log()

        log_mu1 = (log_mu1 + (sal_col * g)).clip(-.3, 10.)
        log_mu2 = (log_mu2 + (sal_row * g)).clip(-.3, 10.)
```

Thus one scale update can multiply by at most two or by as little as 0.7, and cumulative log-scales are constrained to `[−0.3,10]`. The routine assesses imbalance before each update. A final proposal made after the sixteenth assessment cannot become the saved state. The return uses `W / mu1_star / mu2_star` and the two recorded vectors ([sinq/sinkhorn.py, L77–L79](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinkhorn.py#L77-L79)). The selection criterion is imbalance throughout, with no rounding-error or output-error evaluation in this loop.

## 4. Round in the normalized space and put the row scale back

The standard command has none of the `hqq`, `noz` or nonuniform flags, so it reaches uniform round-to-nearest ([sinq/dual_shift.py, L162–L178](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L162-L178)). The row extrema determine the final step `Δ`. A floor applies to the range before division by 15.

[sinq/dual_shift.py, L85–L92](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L85-L92)

```python
    max_val = w.amax(dim=1, keepdim=True)
    min_val = w.amin(dim=1, keepdim=True)
    max_int = min_max[1]
    min_int = min_max[0]
    scales  = (max_val - min_val).clamp(min=1e-4) / max_int
    zeros   = -torch.round(min_val / scales)
    q       = torch.clamp(torch.round(w / scales + zeros), min_int, max_int).to(torch.int8)
    return q.contiguous(), scales.to(orig_dtype), zeros.to(orig_dtype), orig_dtype
```

The stored zero point is `z_code = −round(min/Δ)`. Only the integer code is clamped to the representable range. For the plus-shift convention of [Eq. (3), p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=2), `z_paper = −z_code`. For example, row endpoints `−1,2` give `Δ = 0.2` and `z_code = 5`. The code 5 decodes to zero. Adding that same stored 5 at reconstruction would give the wrong sign.

[sinq/dual_shift.py, L195–L203](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L195-L203)

```python
    scales2 = torch.ones(1,matrix.shape[1]).to(dev).to(mu1.dtype) * mu1
    scales = scales*mu2

    q = q.to(dtype).to(dev)
    s1 = (scales).to(dtype) 
    s2 = (scales2).to(dtype) 
    z = (z).to(dtype).to(dev)

    return q, s1.to(dev), s2.to(dev), z
```

The row normalization is folded into the step, `s = Δ × mu2`. The column factor `t = mu1` is kept separately, as required by Algorithm 1's last line. The routine casts back to the incoming tile dtype. The return order of the helper is `q,s1,s2,z`. The outer optimizer reorders these for its caller ([sinq/optimize.py, L107–L117](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L107-L117)).

[sinq/dual_shift.py, L235–L242](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L235-L242)

```python
        z = z.view(-1)[0]
    else:
        z = z.permute(1,0,2).reshape(-1,1)

    Q = Q.permute(1,0,2).reshape(-1, block)
    s1 = s1.permute(1,0,2).reshape(-1,1)
    s2 = s2.permute(1,0,2).view(1, -1)
    return Q, s1, s2, z
```

There are `NM/64` row scales, equally many zero points and `M` column scales for the uncalibrated rectangular case. The layout implements the count in §2.1.2. Storing all three vectors in FP16 would add `32/64 + 16/N` bits per weight before headers, bias or alignment. The direct API changes the first two arrays' representation.


## 5. Pack the codes and decide which operand receives the column factor

The quantizer dispatches on bit width, records the packing mode, shape, axis and auxiliary values and packs the codes ([sinq/quantizer.py, L78–L111](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L78-L111), [sinq/quantizer.py, L209–L238](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L209-L238)). Four-bit packing splits the **first** axis in half. Each high nibble comes from the first half of the group rows and its low nibble from the corresponding row in the second half.

[sinq/bitpack.py, L25–L29](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/bitpack.py#L25-L29)

```python
    def pack_4bit_u8(W_q: Tensor) -> Tensor:  # uint8 > uint8/2
        W_q = W_q.to(uint8)
        _step = int(len(W_q) / 2)

        return (W_q[:_step] << 4) | W_q[_step:]
```

For an even number of groups this gives `[NM/128,64]` bytes. The inverse places the nibbles back into separate halves ([sinq/bitpack.py, L31–L41](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/bitpack.py#L31-L41)). Reading adjacent columns as one byte would scramble the rows.

**Evaluation command.** The suffix selects PyTorch ([sinq/sinqlinear.py, L61–L86](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L61-L86), [sinq/sinqlinear.py, L285–L294](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L285-L294)). The layer delegates to the quantizer, which unpacks to the computation dtype and moves the auxiliary tensors to the codes' device ([sinq/sinqlinear.py, L306–L335](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L306-L335), [sinq/quantizer.py, L242–L268](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L242-L268)). The subtraction and first multiplication act on rows of 64. Restoring the full matrix before multiplying by `scale2` aligns the second factor with the original input coordinates.

[sinq/quantizer.py, L313–L316](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L313-L316)

```python
        if len(s.shape) == 2:
            s2_eff = 1 if s2 is None else s2
            W_r = W_r[: s.shape[0]]
            W_r = ((W_r - z) * s).reshape(meta["shape"]) * s2_eff
```

After checking for NaNs and casting the decoded weight ([sinq/quantizer.py, L338–L341](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L338-L341)), the module computes a dense product and adds any bias.

[sinq/sinqlinear.py, L270–L274](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L270-L274)

```python
    def forward_pytorch(self, x: Tensor) -> Tensor:
        out = torch.matmul(x, self.dequantize().t())
        if self.bias is not None:
            out += self.bias
        return out
```

The script compiles this model and supplies a literal batch size of eight to the evaluator ([tests/quant_model_eval.py, L95–L104](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/quant_model_eval.py#L95-L104)). On the WikiText-2 path the text is joined with blank lines and tokenized ([tests/eval_my/datautils.py, L320–L328](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/eval_my/datautils.py#L320-L328)). The loss loop takes one 2,048-token window at a time and shifts labels by one token ([tests/eval_my/evaluate_.py, L99–L126](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/tests/eval_my/evaluate_.py#L99-L126)). These inputs enter after the weight fit.

**Direct API.** [§3.3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=5) describes eight-bit row parameters in the calibrated experiments. The API alias enables them even in the uncalibrated case.

[sinq/quantizer.py, L199–L201](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L199-L201)

```python
        if 'quantAux' in method:
            scale = rtn8(scale)
            zero = rtn8(zero, tile=torch.numel(zero)) if not (zero is None) else zero
```

`rtn8` views the scales as `[32,−1]` and reduces down the first axis. Each range therefore covers 32 values separated by the second dimension's stride. All zero points instead share one range. Each tuple retains unsigned byte codes, step, minimum and original shape. This helper has no explicit floor for a constant range ([sinq/quantizer.py, L46–L53](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L46-L53)). `scale2` bypasses this compression. The decoder accepts raw tensors, tuples and serialized dictionaries ([sinq/quantizer.py, L55–L76](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L55-L76)).

With GemLite installed, the direct four-bit, 1D CUDA path checks both dimensions against 16 and input divisibility by the group size and 32 ([sinq/sinqlinear.py, L15–L22](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L15-L22), [sinq/sinqlinear.py, L61–L86](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L61-L86)). The layer checks the stored element count, decodes the row parameters, unpacks SINQ codes and asks GemLite to pack its own format. It keeps the second factor separately and offloads the original codes and top-level metadata tensors to CPU ([sinq/sinqlinear.py, L154–L225](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L154-L225)). The wrapper can rebuild its cached arguments for the runtime dtype ([sinq/sinqlinear.py, L228–L256](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L228-L256)).

[sinq/sinqlinear.py, L262–L268](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L262-L268)

```python
            return gemlite.forward_functional(
                self._gl_scale2 * x,
                self._gl_bias,
                self._gl_tensor_args,
                self._gl_meta_args,
                -1,
            )
```

This is the other association of [Eq. (7), §2.3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4). Writing the row-decoded matrix as `B`, the PyTorch product is `x (B diag(t))ᵀ`, while the GemLite call receives `x ⊙ t` for multiplication against `Bᵀ`. They agree in exact arithmetic for the same parameters. Changing the row metadata precision or the point at which a product is rounded can change the numerical answer.

## 6. Restore a quantized checkpoint

The model API example ([README.md, L241–L277](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L241-L277)) dispatches by architecture ([sinq/patch_model.py, L1646–L1678](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1646-L1678), [sinq/patch_model.py, L167–L205](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L167-L205)). The saver handles tied parameters separately ([sinq/patch_model.py, L783–L825](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L783-L825), [sinq/patch_model.py, L864–L882](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L864-L882)). A quantized layer exports `W_q`, optional bias and the complete metadata dictionary ([sinq/sinqlinear.py, L373–L387](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L373-L387)). The auxiliary tuple is converted explicitly so its three tensors survive serialization.

[sinq/sinqlinear.py, L365–L368](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L365-L368)

```python
                ):
                    x, s, m, shape = v
                    return {"x": to_cpu(x), "s": to_cpu(s), "m": to_cpu(m), "shape": list(shape)}
                return [to_cpu(e) for e in v]
```

The saver flattens nested tensors, writes safetensors shards and their weight index and places remaining metadata in a separate JSON sidecar ([sinq/patch_model.py, L1045–L1078](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1045-L1078), [sinq/patch_model.py, L1086–L1127](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1086-L1127)). The loader constructs an empty model, reads the weights and restores the nested names, dtypes and devices ([sinq/patch_model.py, L1729–L1763](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1729-L1763), [sinq/patch_model.py, L1438–L1456](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1438-L1456), [sinq/patch_model.py, L1480–L1483](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1480-L1483), [sinq/patch_model.py, L389–L423](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L389-L423), [sinq/patch_model.py, L426–L475](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L426-L475)). It checks missing leaves, recognizes `W_q` as a quantized layer, fills a fresh `SINQLinear` and restores weight ties ([sinq/patch_model.py, L1193–L1228](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1193-L1228), [sinq/patch_model.py, L1244–L1256](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1244-L1256), [sinq/patch_model.py, L1279–L1287](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L1279-L1287)).

The layer chooses the backend again ([sinq/sinqlinear.py, L419–L445](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L419-L445)). Its reload predicate assumes 1D tiling if that key is missing, as it is in the quantizer's metadata above. It checks CUDA availability, dimensions, axis, group, four bits and presence of `scale2`, but omits the construction-time `nogemlite` exclusion and a codebook check ([sinq/sinqlinear.py, L389–L416](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/sinqlinear.py#L389-L416)). Consequently, saving a model constructed with the suffix would not guarantee PyTorch inference after a reload. For NF4 this matters because the GemLite preparation passes integer indices, scales and zeros without the explicit lookup below.

## 7. Change either the rounding grid or the search objective

**NF4.** The [§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=5) variant changes the normalized grid. The command at [README.md, L450–L456](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L450-L456) selects the codebook branch ([sinq/dual_shift.py, L13–L30](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L13-L30), [sinq/dual_shift.py, L162–L173](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L162-L173)). The default shift centers each row at its mean, with the maximum absolute centered residual setting the scale ([sinq/dual_shift.py, L44–L58](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L44-L58)).

[sinq/dual_shift.py, L72–L77](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L72-L77)

```python
            elif nf_shift_kind == "mean":
                mu     = w.mean(dim=1, keepdim=True)
                x      = w - mu
                scales = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-4)
                zeros  = (-mu / scales)
                norm   = w / scales + zeros
```

The nearest codebook entry minimizes absolute distance ([sinq/dual_shift.py, L81–L83](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L81-L83)). The PyTorch decoder first gathers those levels and only then applies the usual subtract, scale, reshape and column multiply ([sinq/quantizer.py, L271–L283](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L271-L283)). There is a conditional inconsistency. If a matrix trips the global kurtosis threshold, the local method `rtn` removes the NF4 selection before encoding ([sinq/optimize.py, L98–L109](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L98-L109)). The outer metadata still names NF4 ([sinq/quantizer.py, L209–L221](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/quantizer.py#L209-L221)). For such a matrix the decoder would interpret uniform integers as codebook indices. Whether particular weights trigger this condition was not tested.

**ASINQ.** [§2.2.2, Eq. (6), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=3) introduces an input-magnitude power and an output reconstruction objective. The [footnote on p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4) specifies the L1 choice for the combined method. With the direct `asinq` alias, the patcher requests calibration text ([sinq/patch_model.py, L570–L586](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L570-L586)). The simple provider uses five embedded prompts, discards long tokenizations, concatenates tokens and cuts 128-token blocks. A cap of 128 samples does not establish that 128 blocks exist ([sinq/awq.py, L81–L83](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L81-L83), [sinq/awq.py, L143–L160](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L143-L160)). Hooks retain linear inputs on CPU in BF16 while full-precision blocks are traversed in order ([sinq/awq.py, L267–L279](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L267-L279), [sinq/awq.py, L300–L328](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L300-L328), [sinq/awq.py, L347–L380](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L347-L380)). Matching layers receive those inputs during replacement ([sinq/patch_model.py, L675–L687](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/patch_model.py#L675-L687)).

The search runs **before** the kurtosis check ([sinq/optimize.py, L89–L104](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L89-L104)). It uses 20 exponents `α = 0, 0.05, …, 0.95` and a single `β = 0`. The token statistics reduce over sample and sequence, the weight means over output rows ([sinq/awq.py, L403–L418](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L403-L418)).

[sinq/awq.py, L425–L433](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L425-L433)

```python
    for alpha in alpha_values:
        for beta in beta_values:
            scales = (mu_tokens.view(-1).pow(alpha) * std_tokens.view(-1).pow(beta)).clamp(min=1e-4)

            if use_weightscale:
                # scaling with the weights is used in the auto-awq code as well
                scales = (scales / (mu_weights.pow(1-alpha) + 1e-4)).clamp(min=1e-4)

            scales = scales / (scales.max() * scales.min()).sqrt()
```

Thus the activation power is divided by a complementary power of mean absolute **weight** plus a small offset. The candidate is normalized by the geometric mean of its extremes. Each candidate is evaluated on rectangular tiles ([sinq/awq.py, L383–L400](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L383-L400)).

[sinq/awq.py, L36–L41](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L36-L41)

```python
def sinq_fake_quant(matrix, awq_scales, min_max):
    matrix, mu1, mu2 = sinkhorn_log(matrix, 16)
    matrix = matrix*awq_scales
    dq = dequantize_rtn(*quantize_rtn(matrix, None, min_max))
    mu1 = mu1 / awq_scales
    return dq*mu1*mu2
```

The search compares predicted and original linear outputs by mean absolute difference and keeps the first strict minimum ([sinq/awq.py, L436–L451](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/awq.py#L436-L451)). In the final quantizer the winning vector multiplies the normalized weight and divides the column factor. No separate activation scale survives in the return ([sinq/dual_shift.py, L157–L159](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/dual_shift.py#L157-L159), [sinq/optimize.py, L113–L117](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/sinq/optimize.py#L113-L117)). A forced `rtn` method also bypasses that multiplication, so the search may be performed and then discarded.

## 8. Fold the column scale into neighboring operators for pre-SINQ

[§2.3.1, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=4) moves the rescaling into the original network before another quantizer runs. The separate GGUF workflow ([README.md, L483–L493](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/README.md#L483-L493)) illustrates why projections sharing one input need coordinated factors. The Qwen helper concatenates weights along the output dimension, tiles the combined matrix and median-normalizes the column factors, optionally incorporating AWQ ([presinq_models_generation/presinq_gguf.py, L311–L345](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L311-L345)). It leaves output-projection normalization off by default ([presinq_models_generation/presinq_gguf.py, L571–L584](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L571-L584)).

The down projection divides its columns by a factor absorbed into the up projection's output rows ([presinq_models_generation/presinq_gguf.py, L500–L513](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L500-L513)). Query, key and value share another factor. It multiplies the preceding normalization weight and divides all three projections' columns ([presinq_models_generation/presinq_gguf.py, L516–L544](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L516-L544)).

[presinq_models_generation/presinq_gguf.py, L533–L538](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L533-L538)

```python
        layer.input_layernorm.weight.data = (
            layer.input_layernorm.weight.data.cuda() * t_qkv.view(-1)
        ).to(dev)
        layer.self_attn.q_proj.weight.data = torch.matmul(
            layer.self_attn.q_proj.weight.data.cuda(), torch.diag(1 / t_qkv)
        ).to(dev)
```

The gate and up projections similarly share a factor with the post-attention normalization ([presinq_models_generation/presinq_gguf.py, L547–L568](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L547-L568)). This removes the corresponding explicit input multiplication from deployment. The script explores group widths 32, 64 and 128, two to 32 iterations by powers of two and one or two passes, reloading each candidate ([presinq_models_generation/presinq_gguf.py, L1176–L1213](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L1176-L1213)). It saves the transformed model before external GGUF conversion and ranks successful candidates on `pile_val_5k.txt` ([presinq_models_generation/presinq_gguf.py, L1220–L1233](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L1220-L1233), [presinq_models_generation/presinq_gguf.py, L1246–L1267](https://github.com/huawei-csl/SINQ/blob/42ca83edf8fe1afc48c40fca6acc973c5d2bb59f/presinq_models_generation/presinq_gguf.py#L1246-L1267)). This selection uses text even when AWQ is disabled. It is separate from the uncalibrated weight-only command traced above.

The comparison establishes source order, storage conventions and conditional dispatch at this revision. No downloaded code, model conversion, kernel or reload was executed.
