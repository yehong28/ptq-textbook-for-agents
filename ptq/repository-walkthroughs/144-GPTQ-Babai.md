# 144 · The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm

[ICLR 2026 manuscript](https://openreview.net/pdf?id=NFB4QGGS65) · [Local manuscript text](https://openreview.net/pdf?id=NFB4QGGS65) · [IST-DASLab/GPTQ-Babai at `02d915ef1c6493f971732718746e723edd592c06`](https://github.com/IST-DASLab/GPTQ-Babai/tree/02d915ef1c6493f971732718746e723edd592c06)

Two weight formats in [§5, p. 9](https://openreview.net/pdf?id=NFB4QGGS65#page=9) address a practical problem with GPTQ. The input to a rounding decision can fall outside a range fitted to the original weights. Scale-adjusted SpQR (SSQR) reserves space for a correction to a bounded code. Huffman-encoded post-training quantization (HPTQ) instead allows a wide alphabet and budgets the mean length of its symbols. This walkthrough follows the released LLM applications from calibration to the model files, including the separate converter for SSQR.

## 1. Resolve the two configurations

**SSQR.** The command runs from the quantization directory with a model checkpoint substituted for `CKPT`.

[quantization/README.md L81–97](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/README.md#L81-L97)

```bash
python main.py \
    --model-dir=CKPT \
    --quant-group-size=128 \
    --quant-bit-width=4 \
    --quant-order=act \
    --do-rtn=False \
    --quant-use-entropy-mode=none \
    --quant-do-clip=False \
    --quant-use-mse=True \
    --seqlen=2048 \
    --data-train-n-samples=256 \
    --do-quant=True \
    --batch-size=1 \
    --data-seed=42 \
    --eval-openllm=False \
    --outlier-percentage=0.01 \
    --save-model=True
```

**HPTQ.** Its command shares the data, order and saving settings but changes the requested rate and grid options ([quantization/README.md L60–75](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/README.md#L60-L75)).

[quantization/README.md L62–68](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/README.md#L62-L68)

```bash
    --quant-group-size=128 \
    --quant-bit-width=4.125 \
    --quant-order=act \
    --do-rtn=False \
    --quant-use-entropy-mode=strict_h \
    --quant-do-clip=False \
    --quant-use-mse=False \
```

The parser accepts floating-point bit widths and explicitly parses the textual booleans ([quantization/parse_args.py L4–12](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/parse_args.py#L4-L12), [quantization/parse_args.py L22–44](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/parse_args.py#L22-L44)). Calibration defaults to C4 ([quantization/parse_args.py L50–59](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/parse_args.py#L50-L59)). Both recipes request 256 samples of length 2048 with seed 42. The driver forwards these settings and the outlier fraction to the quantizer ([quantization/main.py L70–90](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/main.py#L70-L90)).

[quantization/gptq.py L227–242](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L227-L242)

```python
                if outlier_percentage is not None:
                    # SSQR quantization
                    gptq_result: dict[str, dict] = gptq_outliers_quantize(
                        weight=weight,
                        hessian_util=hessian_util,
                        quant_group_size=quant_group_size,
                        quant_bit_width=quant_bit_width,
                        quant_use_entropy_mode=quant_use_entropy_mode,
                        quant_symmetric=True,
                        quant_use_mse=quant_use_mse,
                        quant_max_shrink=.8,
                        quant_n_grid=100,
                        quant_norm=2.4,
                        save_device=device,
                        quant_outlier_percentage=outlier_percentage
                    )
```

Presence of an outlier fraction selects SSQR. Zero would still take this branch. With the default `None`, the second command reaches the regular dispatcher and its `strict_h` branch ([quantization/parse_args.py L86–89](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/parse_args.py#L86-L89), [quantization/gptq.py L243–258](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L243-L258), [quantization/gptq_core.py L176–185](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L176-L185), [quantization/gptq_core.py L208–219](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L208-L219)). The SSQR call supplies its own symmetric grid settings. The generic clipping flag is absent from that call.

## 2. Identify which weights share a scale

The driver captures the decoder input, extracts dependencies among linear projections and wraps them ([quantization/gptq.py L145–174](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L145-L174)). For each set of projections sharing an input it collects that hidden state by replaying the block, then builds the activation statistics ([quantization/gptq.py L190–205](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L190-L205), [quantization/gptq_core.py L21–33](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L21-L33)). The requested `act` order sorts features by descending diagonal of the input second moment ([quantization/gptq.py L218–225](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L218-L225), [quantization/gptq_core.py L48–56](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L48-L56)).

**SSQR, main body.** [§5](https://openreview.net/pdf?id=NFB4QGGS65#page=9) starts from group scales, drops SpQR's second quantization of those scales and searches a common multiplier. The code fits initial scales to contiguous groups in each original weight row ([quantization/gptq_core.py L324–341](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L324-L341), [quantization/gptq_core.py L103–115](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L103-L115)). A width of 128 requires complete groups for `unflatten`. A four-bit symmetric grid represents signed integers from $-8$ through $7$ as unsigned values with zero point 8.

[quantization/gptq_triton/quantize.py L78–84](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_triton/quantize.py#L78-L84)

```python
        maxq: torch.Tensor = torch.tensor(2 ** bit_width - 1, dtype=x_dtype, device=device)  # ()
        if symmetric:
            # scale: torch.Tensor = x.abs().amax(dim=-1) * (2. / maxq) + epsilon  # (...)
            scale_pos: torch.Tensor = x.amax(dim=-1) * (2. / (maxq - 1.))  # (...)
            scale_neg: torch.Tensor = -x.amin(dim=-1) * (2. / (maxq + 1.))  # (...)
            scale: torch.Tensor = round_fp(torch.maximum(scale_pos, scale_neg) + epsilon, dtype)  # (...)
            qzero: torch.Tensor = torch.full_like(scale, ((maxq + 1.) * .5).item())  # (...)
```

The starting scale therefore covers both tails using different divisors. The option called `mse` then tries 100 shrink factors from 1 to 0.2 ([quantization/gptq_core.py L116–126](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L116-L126)). Its loss deserves a closer look.

[quantization/gptq_triton/quantize.py L125–130](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_triton/quantize.py#L125-L130)

```python
    scale_p = tl_round_fp(scale[:, None] * p, dtype)[:, :, None]  # (R, P, 1)
    q = tl_dequantize_quantized(x, scale_p, qzero, maxq, dtype)  # (R, P, C)
    best_idx = tl.argmin(tl.sum(tl_pow(q - x, norm), axis=-1), axis=-1, tie_break_left=False)  # (R)

    scale = tl_round_fp(scale * tl.load(p_ptr + best_idx), dtype)  # (R)  # TODO: replace with tl.gather()
    tl.store(scale_ptrs, scale, mask=b_mask)  # (R)
```

The caller specifies `quant_norm=2.4` and the power helper takes absolute values ([quantization/gptq.py L235–240](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L235-L240), [quantization/gptq_triton/quantize.py L11–12](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_triton/quantize.py#L11-L12)). The objective used to rank candidates is $\sum_j|\hat w_j-w_j|^{2.4}$, whereas mean squared error would use power two. Dividing by a fixed group size would leave the minimizer unchanged. Changing the power can change it.

Only after fitting are the expanded scales and zero points reordered alongside weights ([quantization/gptq_core.py L138–148](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L138-L148), [quantization/gptq_core.py L343–345](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L343-L345)). The SSQR path reverses the activation permutation and visits the reordered entries from the other end ([quantization/gptq_core.py L310–312](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L310-L312), [quantization/gptq_core.py L362–375](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L362-L375)). Each input feature thus retains its original group parameters even when visited next to a feature from another group.

## 3. Account for an overflow at the time it occurs

The paper writes a scaled integer plus a sparse correction. The following lines determine what goes into each term. Let $v$ be the current compensated weight, $s$ its adjusted scale and $z$ its zero point.

[quantization/gptq_core.py L376–381](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L376-L381)

```python
                w_vec_int: torch.Tensor = (w_vec / scale_chunk[..., j1:j2, :] + qzero_chunk[..., j1:j2, :]).round()  # (..., 1, R)
                qw_chunk[..., j1:j2, :] = w_vec_int.clamp(0., maxq)  # (..., 1, R)
                w_vec_dq: torch.Tensor = (qw_chunk[..., j1:j2, :] - qzero_chunk[..., j1:j2, :]) * scale_chunk[..., j1:j2, :]  # (..., 1, R)
                w_chunk_dq[..., j1:j2, :] = torch.where(w_vec_int == qw_chunk[..., j1:j2, :], w_vec_dq, w_vec)  # (..., 1, R)
                ow_chunk[..., j1:j2, :] = w_chunk_dq[..., j1:j2, :] - w_vec_dq  # (..., 1, R)
                y_chunk[..., :j1, :] -= basis_chunk[..., :j1, j1:j2] @ w_chunk_dq[..., j1:j2, :]  # (..., ?, R)
```

Define $k=\mathrm{round}(v/s+z)$, $q=\mathrm{clip}(k,0,15)$ and $d=s(q-z)$. If the integer fits, the decoder gets $d$ and the correction is zero. If the rounded integer overflows, the reference value becomes $v$ itself and the correction is $v-d$. The next update uses this reference value. The exception preserves even the part between grid points.

For example, with $s=0.5$, $z=8$ and $v=4.2$, the rounded integer is 16. The dense code 15 contributes 3.5 and the remaining 0.7 recovers 4.2. With $v=3.6$ the rounded integer is already 15. Although 3.6 exceeds the largest decoded grid point, the code fits and the correction is zero. A test against the endpoints in floating point would count the second case differently.

[quantization/gptq_core.py L350–358](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L350-L358)

```python
    sscale_min = torch.zeros(*scale.shape[:-2], 1, n_out_features, dtype=h_dtype, device=device)  # (..., 1, R)
    sscale_max = torch.full_like(sscale_min, 2.)  # (..., 1, R), this should not be too large!
    max_iter: int = 10

    for it in range(max_iter + 1):
        if it < max_iter:
            sscale = (sscale_min + sscale_max) * .5  # (..., 1, R)
        else:
            sscale = sscale_max  # (..., 1, R)
```

[quantization/gptq_core.py L385–388](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L385-L388)

```python
        outlier_count = oweight.to(dtype=torch.bool).sum(dim=-2, keepdim=True)  # (..., 1, R)
        mask = outlier_count <= quant_outlier_percentage * n_in_features  # (..., 1, R)
        sscale_min = torch.where(mask, sscale_min, sscale)  # (..., 1, R)
        sscale_max = torch.where(mask, sscale, sscale_max)  # (..., 1, R)
```

The search has one multiplier per output row, shared over all groups in that row. Each trial starts again with the original permuted weights ([quantization/gptq_core.py L360–371](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L360-L371)). A row passes when its count of nonzero corrections is at most the fraction times its input width. At 1% with 4096 input features the allowed count is 40 per output row. A matrix-wide average below 1% alone cannot certify that condition.

Ten midpoint trials narrow the interval $[0,2]$, followed by a final pass at the upper endpoint. The inequality allows fewer exceptions than the target. The code neither expands the initial upper bound if it fails nor requires exact equality in the last pass. Its reported fraction aggregates the matrix ([quantization/gptq_core.py L412–421](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L412-L421)). The paper describes the inverse relation between scale and overflow frequency as a general observation, so the search should be interpreted with that qualification.

## 4. Follow the different budget in HPTQ

**Main body.** [§5, p. 9](https://openreview.net/pdf?id=NFB4QGGS65#page=9) specifies a single scalar for a matrix and an initial search range proportional to the maximum weight. The release sets the group width to the entire input width, fixes all zero points at zero, and fills the entire scale tensor with a single trial value.

[quantization/gptq_core.py L209–219](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L209-L219)

```python
        quant_group_size: int = n_in_features
        weight_perm: torch.Tensor = weight_orig.to(dtype=h_dtype).transpose(-2, -1)[hessian_util.perm]  # (C, R)
        qzero: torch.Tensor = torch.zeros(n_in_features, n_out_features, dtype=h_dtype, device=device)  # (C, R)

        std: float = torch.linalg.vector_norm(weight).item() * weight.numel() ** -.5
        s_min, s_max = 0., std * 3.
        max_iter = 10
        tol = 1e-3
        for i in range(max_iter + 1):
            s_mid: float = (s_min + s_max) * .5 if i < max_iter else s_max
            scale: torch.Tensor = torch.full((n_in_features, n_out_features), s_mid, dtype=h_dtype, device=device)  # (C, R)
```

Despite its name, `std` is the root mean square $\lVert W\rVert_F/\sqrt{RC}$ for $R$ output rows and $C$ input features. The upper bound is three times that RMS. A single unusually large weight affects this range differently from a maximum. The command's group size of 128 does not imply a distinct scale per 128 weights here.

Each trial begins from a clone of the original reordered weights. The call passes `maxq=None`. Its block size of 128 controls computation ([quantization/gptq_core.py L225–235](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L225-L235)). The separate RTN option would instead make independent rounding decisions ([quantization/gptq_core.py L221–224](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L221-L224)).

[quantization/gptq_core.py L237–249](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L237-L249)

```python
            match quant_use_entropy_mode:
                case 'strict_e':
                    entropy: float = get_entropy_bits(qweight).item()
                case 'strict_h':
                    entropy: float = get_huffman_bits(qweight)
                case _:
                    raise NotImplementedError
            # if do_rtn and abs(entropy - quant_bit_width) < tol:
            #     break
            if entropy < quant_bit_width:
                s_max: float = s_mid
            else:
                s_min: float = s_mid
```

[quantization/entropy_utils.py L79–84](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/entropy_utils.py#L79-L84)

```python
    symbols, counts = x.unique(sorted=True, return_counts=True)
    frequencies: torch.Tensor = counts / x.numel()
    symbols_list, frequencies_list = symbols.tolist(), frequencies.tolist()
    codes: dict = huffman_code(symbols_list, frequencies_list)
    huffman_bits: float = sum(freq * len(codes[s]) for s, freq in zip(symbols_list, frequencies_list))
    return huffman_bits
```

`strict_h` counts symbols over the entire integer matrix and computes $\sum_k p_k\ell_k$ using the lengths of a binary Huffman code ([quantization/entropy_utils.py L58–69](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/entropy_utils.py#L58-L69)). `strict_e` would use Shannon entropy ([quantization/entropy_utils.py L25–48](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/entropy_utils.py#L25-L48)). For frequencies $3/4$ and $1/4$, two one-bit codewords cost one bit per weight, while the entropy is about 0.811. Equality to the target goes to the lower-endpoint update in this search. As in SSQR there are ten midpoint trials and a final evaluation at the upper endpoint.

## 5. Distinguish the saved tensors from the variable-length representation

After undoing the permutation, HPTQ stores integer symbols in an int16 tensor. Its identical scalar is repeated once per output row in the saved scale array ([quantization/gptq_core.py L250–263](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L250-L263)). The utility module contains a bitstream writer and reader ([quantization/entropy_utils.py L152–192](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/entropy_utils.py#L152-L192)), but the rate calculation above only uses lengths. This command does not serialize a Huffman payload or charge for a decoding table, alignment or the saved scales in its 4.125 target.

The SSQR branch also undoes the permutation. It retains one scale and zero point per original group and a full-size tensor of corrections.

[quantization/gptq_core.py L396–403](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L396-L403)

```python
    quant_meta: dict[str, torch.Tensor] = {
        # 'weight': weight.contiguous().to(device=save_device),  # (R, C)
        'qweight': qweight.contiguous().to(dtype=torch.int16, device=save_device),  # (R, C)
        'scale': scale[:, ::quant_group_size].contiguous().to(dtype=dtype, device=save_device),  # (R, G)
        'qzero': qzero[:, ::quant_group_size].contiguous().to(dtype=torch.int16, device=save_device),  # (R, G)
        'quant_group_sizes': torch.full((n_in_features // quant_group_size,), quant_group_size, dtype=torch.int16, device=save_device),  # (G)
        'oweight': oweight.contiguous().to(dtype=dtype, device=save_device),  # (R, C)
    }
```

[quantization/gptq_core.py L438–443](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq_core.py#L438-L443)

```python
    for k in range(len(group_ids) - 1):
        i1, i2 = group_ids[k], group_ids[k + 1]
        weight[:, i1:i2] = dequantize(qx=qweight[:, i1:i2], scale=scale[:, k:k+1], qzero=qzero[:, k:k+1])
    if oweight is not None:
        weight += oweight
    return weight  # (R, C)
```

Reconstruction expands the group metadata and adds the corrections. With reduced-precision scales and corrections this need only agree with the internal working-precision result up to casting. The driver installs an ordinary linear layer with the existing bias and retains the metadata separately ([quantization/gptq.py L261–269](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L261-L269)). It computes the next block's inputs with those reconstructed weights ([quantization/gptq.py L290–301](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/gptq.py#L290-L301)).

[quantization/main.py L104–109](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/quantization/main.py#L104-L109)

```python
            output_dir = os.path.join(args.output_base, save_model_name)
            logging.info(f'saving model to {output_dir}')
            model.save_pretrained(output_dir)
            tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=args.model_dir, use_fast=False)
            tokenizer.save_pretrained(output_dir)
            torch.save(results, os.path.join(output_dir, f'{save_model_name}.pt'))
```

The pretrained directory contains the reconstructed model. The additional `.pt` file holds the quantization records. Counting nonzeros in `oweight` does not measure the size of either file.

## 6. Locate the SSQR conversion for inference

**Main body.** The CUDA paragraph on [p. 10](https://openreview.net/pdf?id=NFB4QGGS65#page=10) describes two- to four-bit inliers and a sparse path. The corresponding end-to-end example first loads the ordinary model ([inference_kernels/tests/test_e2e.py L25–43](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test_e2e.py#L25-L43)), then optionally replaces its projections.

[inference_kernels/tests/test_e2e.py L45–55](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test_e2e.py#L45-L55)

```python
    if do_convert in [1, 2]:
        records: dict[str, dict[str, dict]] = torch.load(next(pathlib.Path(pretrained_model_path).rglob('*.pt')), map_location=torch.device('cpu'), weights_only=True)
        for key, value in tqdm(records['data'].items()):
            m8a_layer: M8aLinear = M8aLinear(
                bit_width=int(value['qzero'].flatten()[0].log2().round()) + 1,
                group_size=value['qweight'].size(-1) // value['scale'].size(-1),
                weight_int=value['qweight'].to(torch.int8),
                weight_scale=value['scale'],
                weight_sparse=value['oweight'] if do_convert == 1 else None,
            )
            model.set_submodule(key, m8a_layer)
```

Mode 1 passes the corrections. Mode 2 drops them, so it changes the decoded matrix when they are nonzero. The inferred bit width assumes the symmetric midpoint convention. Zero-valued HPTQ zero points and missing `oweight` make this an SSQR-specific route.

[inference_kernels/tests/test.py L42–51](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test.py#L42-L51)

```python
        csr: torch.Tensor = weight_sparse.to_sparse_csr()
        row_offsets: torch.Tensor = csr.crow_indices().to(dtype=torch.int32)
        col_vals: torch.Tensor = (csr.values().view(dtype=torch.uint16).to(dtype=torch.int32) << 16).view(dtype=torch.int32) | csr.col_indices().to(dtype=torch.int32)

        reordered_scales: torch.Tensor = torch.empty_like(weight_scale)
        row_offsets_v2: torch.Tensor = torch.zeros(n_out_features // 16 + 1, dtype=torch.int32)
        call_matryoshka_pack(bit_width, n_out_features, n_in_features, weight_int, buffer0, buffer1, buffer2, buffer3, buffer4, group_size, weight_scale, reordered_scales, v_buffer, dtype == torch.bfloat16, row_offsets, row_offsets_v2)

        col_vals_v2: torch.Tensor = torch.zeros(row_offsets_v2[-1].item(), dtype=torch.int32)
        call_post_process_sparsity(n_out_features, row_offsets, col_vals, row_offsets_v2, col_vals_v2)
```

Here the dense correction array becomes CSR. Each entry combines the 16-bit value pattern with its column index in a 32-bit word. The code then reorganizes offsets and entries for the kernel. The packed weight buffer, reordered scales and processed sparse arrays become module state supplied to the batched multiply ([inference_kernels/tests/test.py L33–40](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test.py#L33-L40), [inference_kernels/tests/test.py L55–89](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test.py#L55-L89)). The reference comparison explicitly adds the sparse term to the group-decoded matrix ([inference_kernels/tests/test.py L124–128](https://github.com/IST-DASLab/GPTQ-Babai/blob/02d915ef1c6493f971732718746e723edd592c06/inference_kernels/tests/test.py#L124-L128)). Packed inference storage must account for these buffers, including offset and padding costs. Its size cannot be read off the quantization command's target alone.
