# MirrorQuant | Which downstream projections guide the learned reflections?

**Anonymous authors.** *MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization*, ICLR 2027 submission. [Submission manuscript](https://openreview.net/pdf?id=j8fLzLZ27h#page=1) · [Local extracted text](https://openreview.net/pdf?id=j8fLzLZ27h) · [Pinned source tree](https://github.com/jiawenGuan1/MirrorQuant/tree/7f1e1f41870d6d099cdb13ee217da3c9facd4c24)

[§2.2, Eqs. 2–6, p. 3](https://openreview.net/pdf?id=j8fLzLZ27h#page=3) writes a linear map on rows of tokens as `XW = (XR)(RᵀW)`. For orthogonal `R` the floating-point map is unchanged. Quantization introduces the reconstruction error `E = Q(XR)Rᵀ − X`. The next layer sees `EW`, which can be large even for a small `E` if the error points along a direction amplified by `W`. [Eq. 7 and Fig. 2, p. 4](https://openreview.net/pdf?id=j8fLzLZ27h#page=4) motivate learning rotations with both reconstruction and projection errors. PyTorch stores the linear weight as `Wᵀ` in this notation.

**Execution path.** The following pair of commands uses a fresh Llama-2-7B calibration and W4A4KV4 evaluation in `ptq/codebases/git-clones/jiawenGuan1/MirrorQuant/7f1e1f41870d6d099cdb13ee217da3c9facd4c24`.

[README.md, L144–L144](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/README.md#L144-L144)

```bash
bash scripts/run.sh train llama2_7b 0
```

[README.md, L154–L154](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/README.md#L154-L154)

```bash
bash scripts/run.sh eval llama2_7b  0 --w_bits 4 --a_bits 4 --k_bits 4 --v_bits 4
```

The launcher resolves model and bit settings at [scripts/run.sh, L7–L47](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L7-L47) and [scripts/run.sh, L61–L76](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L61-L76). It trains once, then selects bit widths at evaluation. A `.done` marker skips its stage on a subsequent run ([scripts/run.sh, L78–L99](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L78-L99)). The three supported model keys cover a subset of [§4, p. 7](https://openreview.net/pdf?id=j8fLzLZ27h#page=7). In particular, the separate grouped-query loss switch applies to Llama-3-8B.

## 1. Gather the two Stage I reference sets

[Fig. 3 and §3.2, p. 6](https://openreview.net/pdf?id=j8fLzLZ27h#page=6) separate the shared residual-stream rotation `R₁` from the per-layer attention-context rotation `R₂`. The script requests 128 WikiText-2 sequences of length 2,048 with seed zero ([scripts/run.sh, L101–L104](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L101-L104)). The collector fuses norms, intercepts the input of the first block, and runs the layers with hooks at three consumers ([calibrater/get_train_data.py, L211–L228](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/get_train_data.py#L211-L228), [calibrater/get_train_data.py, L52–L75](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/get_train_data.py#L52-L75), [calibrater/get_train_data.py, L96–L136](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/get_train_data.py#L96-L136)).

[calibrater/get_train_data.py, L144–L148](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/get_train_data.py#L144-L148)

```python
        for k, v in q_proj_inp.items():
            torch.save(q_proj_inp[k], os.path.join(
                save_path['r1'], f'sample_{k}_layer_{idx}_self_attn_q_proj.pt'))
            torch.save(up_proj_inp[k], os.path.join(
                save_path['r1'], f'sample_{k}_layer_{idx}_mlp_up_proj.pt'))
```

The query input identifies the shared attention input, including the value projection. The up input identifies the shared input to the gated MLP. Both enter a single pool for `R₁`, with filenames identifying the layer and interface. In contrast, the collector concatenates all attention contexts immediately before `o_proj` into a separate file per layer for `R₂` ([calibrater/get_train_data.py, L150–L153](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/get_train_data.py#L150-L153)).

## 2. Fit four directions on top of a fixed base

[§3.1, Eqs. 8–12, pp. 4–5](https://openreview.net/pdf?id=j8fLzLZ27h#page=4) defines `Pᵢ = I − 2uᵢuᵢᵀ` and `R = B P₁ … Pₖ`. In the `R₁` trainer a Hadamard base acts first. Each subsequent reflection only requires a dot product and a vector update ([calibrater/train_R1_householder.py, L40–L60](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L40-L60), [calibrater/householder_rotation.py, L41–L44](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/householder_rotation.py#L41-L44), [calibrater/householder_rotation.py, L54–L56](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/householder_rotation.py#L54-L56)).

[calibrater/householder_rotation.py, L47–L52](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/householder_rotation.py#L47-L52)

```python
        for i in range(self.k):
            v = self.v[i].to(dtype=x.dtype)
            u = v / (v.norm(p=2) + self.eps)
            proj = x.matmul(u)
            x = x - 2.0 * proj.unsqueeze(-1) * u
        return x
```

The unit-vector premise behind exact orthogonality holds algebraically for division by `‖v‖`. Adding `eps` to the norm makes the computed direction slightly shorter even in exact arithmetic. The paired initialization also differs from the unit orthogonal perturbation in [§3.1, p. 5](https://openreview.net/pdf?id=j8fLzLZ27h#page=5).

[calibrater/goc_init.py, L20–L25](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_init.py#L20-L25)

```python
        a = torch.randn(hidden_size, device=device, dtype=dtype)
        a = a / (a.norm(p=2) + eps)
        b = a + noise_scale * torch.randn(hidden_size, device=device, dtype=dtype)
        b = b / (b.norm(p=2) + eps)
        vectors[2 * pair_idx] = a
        vectors[2 * pair_idx + 1] = b
```

This is an independent Gaussian perturbation per coordinate. Its expected squared length before renormalization is `d δ²` for width `d` and noise scale `δ`. The design still starts consecutive reflections close to cancellation. The launcher uses depth four, `δ = 0.001` and Adam with learning rate 0.01 over 20 epochs for both stages of the foldable fit ([scripts/run.sh, L106–L126](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L106-L126), [calibrater/train_R1_householder.py, L232–L258](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L232-L258), [calibrater/r2_base_qr.py, L155–L174](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L155-L174)).

## 3. Trace the two terms of the R₁ loss

[Eq. 15, p. 6](https://openreview.net/pdf?id=j8fLzLZ27h#page=6) gives every reference a reconstruction term, with added projection guidance only on attention examples. Each epoch samples 10% of the cached dataset without replacement ([scripts/run.sh, L109–L116](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L109-L116), [calibrater/train_R1_householder.py, L264–L277](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L264-L277)). The active preference coefficients reduce the global term to activation reconstruction ([calibrater/train_R1_householder.py, L68–L81](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L68-L81), [calibrater/goc_loss.py, L133–L157](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L133-L157)). For each token the asymmetric four-bit quantizer uses the whole width, multiplies extrema by 0.9 and handles an all-zero group before forming its grid ([calibrater/goc_loss.py, L8–L13](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L8-L13), [calibrater/goc_loss.py, L24–L36](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L24-L36)).

[calibrater/goc_loss.py, L37–L41](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L37-L41)

```python
        scale = (xmax - xmin).clamp_min(eps) / maxq
        zero_float = -xmin / scale
        zero = torch.round(zero_float)
        q = torch.clamp(torch.round(xg / scale) + zero, 0, maxq)
        xq = scale * (q - zero)
```

This resolves the quantizer choice left by the symmetric example in [§2.1, Eq. 1, p. 3](https://openreview.net/pdf?id=j8fLzLZ27h#page=3). The global loss divides each token's mean squared error by that token's mean squared rotated signal with a denominator floor, then averages ([calibrater/goc_loss.py, L72–L84](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L72-L84)). Chunk gradients are weighted by their share of tokens ([calibrater/train_R1_householder.py, L157–L179](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L157-L179)). [Eq. 7, p. 4](https://openreview.net/pdf?id=j8fLzLZ27h#page=4) gives a ratio of squared Frobenius norms with additive stabilization. For a multi-token matrix, averaging tokenwise ratios gives relatively more influence to low-energy tokens.

For the extra term the trainer loads norm-fused value weights, selects at most 16 query-input samples per batch and at most 128 tokens per selected sample ([calibrater/train_R1_householder.py, L88–L104](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L88-L104), [calibrater/train_R1_householder.py, L107–L137](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L107-L137)). It detaches the quantized target and uses `XR − Q(XR)` ([calibrater/goc_loss.py, L87–L102](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L87-L102)). Reversing the sign of a residual preserves a squared loss. The layer and multiplication order also matter.

[calibrater/train_R1_householder.py, L138–L144](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L138-L144)

```python
        unrotated_err = apply_rotation_transpose_to_basis(model, q_err.T).T
        weight = weights[layer_id].to(device=device, dtype=unrotated_err.dtype)
        err_out = unrotated_err.matmul(weight.T)
        with torch.no_grad():
            teacher_out = x.matmul(weight.T)
            denom = teacher_out.pow(2).mean(dim=-1).clamp_min(args.v_loss_eps)
        losses.append((err_out.pow(2).mean(dim=-1) / denom).mean())
```

The value projection and its reference share the corresponding layer's weight. The launcher scales this loss by 0.001 ([scripts/run.sh, L61–L64](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L61-L64), [calibrater/train_R1_householder.py, L173–L178](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L173-L178)). There is an **order discrepancy** in undoing the rotation. The helper called on `q_err.T` delegates directly to the following method ([calibrater/train_R1_householder.py, L84–L85](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L84-L85)).

[calibrater/householder_rotation.py, L61–L67](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/householder_rotation.py#L61-L67)

```python
        if self.base_matrix is not None:
            x = self.base_matrix.to(device=x.device, dtype=x.dtype).T.matmul(x)
        for i in reversed(range(self.k)):
            v = self.v[i].to(dtype=x.dtype)
            u = v / (v.norm(p=2) + self.eps)
            x = x - 2.0 * u.unsqueeze(1) * u.unsqueeze(0).matmul(x)
        return x
```

Writing `D = P₁ … Pₖ`, the loop left-multiplies first by `Pₖ` and last by `P₁`. The column result is `D Bᵀ q_errᵀ`. Transposing gives `q_err B Dᵀ`. Eq. 7's row reconstruction requires `q_err Dᵀ Bᵀ` for the implemented forward `B D`. Even a symmetric base need not commute with the chain. The dense matrix materialized and saved under `R1` uses the forward order ([calibrater/householder_rotation.py, L69–L90](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/householder_rotation.py#L69-L90), [calibrater/train_R1_householder.py, L297–L301](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L297-L301), [calibrater/train_R1_householder.py, L377–L377](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_R1_householder.py#L377-L377)).

## 4. Check whether R₂ uses the output weight

The trainer builds one base and four directions per KV head, expands these across the corresponding query heads, rotates each head independently, then flattens the result ([calibrater/r2_base_qr.py, L36–L42](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L36-L42), [calibrater/r2_base_qr.py, L51–L79](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L51-L79)). Group size 128 in this recipe gives one quantizer per head ([scripts/run.sh, L119–L126](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L119-L126)). Despite the filename `r2_base_qr.py` the launcher explicitly selects Householder parameterization.

[calibrater/r2_base_qr.py, L190–L196](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L190-L196)

```python
            outputs = module(samples.to(device=device).float())
            if args.loss_type == "gqa_aq":
                loss = gqa_balanced_activation_quant_loss(outputs, args)
            else:
                loss = activation_quant_loss(
                    outputs,
                    bits=args.aq_bits,
```

The selected `aq` branch continues with bit width, group size, asymmetry, clipping and epsilon ([calibrater/r2_base_qr.py, L197–L202](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L197-L202), [scripts/run.sh, L73–L76](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L73-L76)). It calls the reconstruction loss above. **The R₂ objective omits the output projection term** that [§3.2, Eq. 15, p. 6](https://openreview.net/pdf?id=j8fLzLZ27h#page=6) assigns to every attention context with `g = 1` and `W = Wₒ`. The context comes from the correct location, but `Wₒ` does not weight its error. After optimization the trainer exports the dense head rotations under each layer's `self_attn.R2` key ([calibrater/r2_base_qr.py, L82–L94](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L82-L94), [calibrater/r2_base_qr.py, L205–L219](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L205-L219), [calibrater/r2_base_qr.py, L279–L289](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/r2_base_qr.py#L279-L289)).

## 5. Regenerate the gated-MLP products with the upstream model fixed

[Eq. 16, p. 6](https://openreview.net/pdf?id=j8fLzLZ27h#page=6) needs the product `SiLU(XW_gate) ⊙ (XW_up)` after upstream quantization. The collector reloads `R₁` and `R₂`, folds them into the base model and prepares the fixed Hadamard at the MLP output. It uses GPTQ with four-bit weights and four-bit upstream activations ([scripts/run.sh, L128–L131](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L128-L131), [calibrater/collect_r4_regenerated_w4a4_data.py, L44–L44](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L44-L44), [calibrater/collect_r4_regenerated_w4a4_data.py, L66–L94](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L66-L94), [fake_quant/deployment_build_utils.py, L69–L78](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/deployment_build_utils.py#L69-L78), [fake_quant/deployment_build_utils.py, L204–L241](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/deployment_build_utils.py#L204-L241)).

[calibrater/collect_r4_regenerated_w4a4_data.py, L80–L86](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L80-L86)

```python
        a_bits=4,
        a_groupsize=-1,
        a_asym=True,
        a_clip_ratio=args.a_clip_ratio,
        a_bits_down_proj=16,
        k_bits=16,
        v_bits=16,
```

The down input and both KV paths stay at 16 bits. In particular the key-wrapper installer returns before adding the query/key transform when keys have 16 bits ([fake_quant/deployment_build_utils.py, L181–L200](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/deployment_build_utils.py#L181-L200)). This regenerated calibration stream is therefore distinct from the final W4A4KV4 stream. The down wrapper's hook takes its original input, before the wrapper's own Hadamard, and draws 128 positions per sequence using a seed that varies by layer and sample ([calibrater/collect_r4_regenerated_w4a4_data.py, L98–L115](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L98-L115), [fake_quant/quant_utils.py, L245–L260](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/quant_utils.py#L245-L260)).

[calibrater/collect_r4_regenerated_w4a4_data.py, L109–L113](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L109-L113)

```python
            keep = min(args.tokens_per_sample, seq_len)
            gen = torch.Generator(device=x.device)
            gen.manual_seed(args.seed + layer_id * 100000 + len(storage[layer_id]))
            idx = torch.randperm(seq_len, generator=gen, device=x.device)[:keep]
            storage[layer_id].append(x.index_select(-2, idx).squeeze(0).detach().cpu())
```

The collector verifies the sample count and saves one stacked tensor per layer ([calibrater/collect_r4_regenerated_w4a4_data.py, L117–L144](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/collect_r4_regenerated_w4a4_data.py#L117-L144)). These tensors carry upstream quantization effects. The basis used to measure their errors comes from a separate floating-point model.

## 6. Put the singular-vector metric in Hadamard coordinates

[Eq. 17, p. 6](https://openreview.net/pdf?id=j8fLzLZ27h#page=6) and [Eq. 18, p. 7](https://openreview.net/pdf?id=j8fLzLZ27h#page=7) retain the top left singular directions of `W_down R₁`, weighted by singular value. The basis builder loads a fresh model, folds the norms and rotations and reads the resulting down weight ([calibrater/build_adaptive_pd_output_basis.py, L119–L134](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L119-L134), [calibrater/build_adaptive_pd_output_basis.py, L153–L166](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L153-L166)). The stored weight `A` already includes the fixed Hadamard on the input side and `R₁ᵀ` on the output side ([fake_quant/rotation_utils.py, L206–L217](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L206-L217), [fake_quant/rotation_utils.py, L354–L361](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L354-L361)). For the paper's row convention this is `Aᵀ = Hᵀ W_down R₁`.

[calibrater/build_adaptive_pd_output_basis.py, L50–L55](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L50-L55)

```python
    weight = weight.to(device=device, dtype=torch.float32)
    gram_out = weight.matmul(weight.T)
    evals, evecs = torch.linalg.eigh(gram_out)
    evals = evals.clamp_min(0.0)
    evals_desc = torch.flip(evals, dims=[0])
    evecs_desc = torch.flip(evecs, dims=[1])
```

If `Aᵀ = U Σ Vᵀ`, then the columns selected from the eigenvectors of `A Aᵀ` are `Vᵣ`. Multiplication by `Aᵀ` recovers `Uᵣ Σᵣ` directly. Eigenvalue sums measure squared singular-value energy ([calibrater/build_adaptive_pd_output_basis.py, L57–L62](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L57-L62)).

[calibrater/build_adaptive_pd_output_basis.py, L64–L68](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L64-L68)

```python
        rank = max(rank_min, min(rank_max, energy_rank, weight.shape[0]))
        rank_policy = "energy_clamped"

    basis = weight.T.matmul(evecs_desc[:, :rank])
    captured_energy = float(cumulative[rank - 1].item())
```

The script asks for the first rank reaching 90% energy, clamped to 64 through 512 for Llama-2-7B, with FP16 storage ([scripts/run.sh, L61–L64](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L61-L64), [scripts/run.sh, L133–L137](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L133-L137), [calibrater/build_adaptive_pd_output_basis.py, L81–L81](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/build_adaptive_pd_output_basis.py#L81-L81)). Hitting the upper bound can leave less than 90% captured. Because the basis already uses Hadamard coordinates, the projected loss only needs to undo the learned chain.

## 7. Fit R₄ against both errors and save its vectors

The trainer applies a Hadamard and a new layer-specific chain, then forms a detached-target activation residual ([calibrater/train_adaptive_pd_output_householder.py, L46–L74](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L46-L74), [calibrater/adaptive_hh_train_utils.py, L23–L46](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/adaptive_hh_train_utils.py#L23-L46), [calibrater/train_adaptive_pd_output_householder.py, L25–L36](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L25-L36)). Here the transpose acts on **row vectors** in reverse reflection order ([calibrater/train_adaptive_pd_output_householder.py, L17–L22](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L17-L22)).

[calibrater/train_adaptive_pd_output_householder.py, L37–L43](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L37-L43)

```python
    error = apply_chain_transpose(error, model)
    reference = apply_chain_transpose(z, model)
    projected_error = error.matmul(basis)
    with torch.no_grad():
        projected_reference = reference.matmul(basis)
        denominator = projected_reference.pow(2).mean(dim=-1).clamp_min(args.eps)
    return (projected_error.pow(2).mean(dim=-1) / denominator).mean()
```

The projected reference supplies a separate denominator for every token. The global term also uses per-token relative energy. [Eq. 18, p. 7](https://openreview.net/pdf?id=j8fLzLZ27h#page=7) instead adds two unnormalized squared Frobenius errors. In particular, scaling a token changes its absolute contribution in the paper, whereas the coded ratios largely cancel a common scale away from numerical floors.

[calibrater/train_adaptive_pd_output_householder.py, L83–L85](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L83-L85)

```python
            residual_loss = ((rotated - base).pow(2).mean(dim=-1) / base.pow(2).mean(dim=-1).clamp_min(args.eps)).mean()
            loss = args.output_lambda * output_loss + args.aq_lambda * activation_loss + args.rotation_lambda * residual_loss
            (loss / args.accumulation_steps).backward()
```

For the selected model these weights are 1 for the projection, 0.10 for reconstruction and 0 for deviation from the base. Adam trains four directions for 20 epochs, with batch size four and initial learning rate 0.003 ([scripts/run.sh, L61–L64](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L61-L64), [scripts/run.sh, L139–L144](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L139-L144), [calibrater/train_adaptive_pd_output_householder.py, L119–L124](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L119-L124), [calibrater/train_adaptive_pd_output_householder.py, L91–L107](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L91-L107)). The checkpoint contains per-layer `P_d_householder` vectors and metadata. The actual projection bases are calibration inputs only ([calibrater/train_adaptive_pd_output_householder.py, L147–L167](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/train_adaptive_pd_output_householder.py#L147-L167)).

## 8. Fold the weights before GPTQ and run the remaining online transforms

[§2.3, p. 4](https://openreview.net/pdf?id=j8fLzLZ27h#page=4) and [Deployment, p. 7](https://openreview.net/pdf?id=j8fLzLZ27h#page=7) distinguish the two fully foldable rotations from the online query/key and MLP transforms. Evaluation requires all three learned files ([scripts/run.sh, L147–L166](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/scripts/run.sh#L147-L166)). It fuses norms and folds `R₁` into the embeddings, head, attention and MLP maps. The layer's `R₂` acts on value outputs and the corresponding columns of the attention output map ([fake_quant/main_for_test.py, L191–L223](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L191-L223), [fake_quant/rotation_utils.py, L326–L364](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L326-L364), [fake_quant/rotation_utils.py, L246–L258](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L246-L258)). On the down projection the fixed base is already installed. With the quantizer-only option off ([fake_quant/args_config_gen.py, L49–L49](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/args_config_gen.py#L49-L49)), the launcher takes the final branch below.

[fake_quant/main_for_test.py, L244–L248](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L244-L248)

```python
                    if args.adaptive_r4_quant_only:
                        qlayers[name].set_input_quant_householder(vectors)
                    else:
                        adaptive_hh_utils.apply_input_householder_to_linear_weight(qlayers[name].module, vectors)
                        qlayers[name].set_online_householder(vectors)
```

The weight helper applies the same forward chain to each row of the stored PyTorch weight ([fake_quant/adaptive_hh_utils.py, L93–L101](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/adaptive_hh_utils.py#L93-L101), [fake_quant/adaptive_hh_utils.py, L12–L19](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/adaptive_hh_utils.py#L12-L19)). Transposition into the paper's notation turns this right product into `Dᵀ Hᵀ W_down R₁`, precisely the folded side of `R₄ = H D`. The online side takes the product of the MLP branches as input because a general rotation does not distribute across that elementwise multiplication.

The launcher disables weight fine-tuning. Defaults select symmetric GPTQ with clipping and groups of 128 ([fake_quant/args_config_gen.py, L85–L88](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/args_config_gen.py#L85-L88), [fake_quant/main_for_test.py, L275–L289](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L275-L289), [fake_quant/gptq_utils.py, L203–L241](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/gptq_utils.py#L203-L241)). The fitted weight is written back in the layer's floating dtype ([fake_quant/gptq_utils.py, L106–L124](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/gptq_utils.py#L106-L124)). The wrappers then configure asymmetric activation grids, per-head context quantization, per-group value-output quantization and a 16-bit exception for the output head ([fake_quant/main_for_test.py, L346–L384](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L346-L384)). The key wrapper runs after rotary position embedding ([fake_quant/main_for_test.py, L386–L404](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L386-L404)).

[fake_quant/rotation_utils.py, L397–L401](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L397-L401)

```python
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        if self.use_r3:
            q = hadamard_transform(q.float(), scale=1 / math.sqrt(q.shape[-1])).to(dtype)
            k = hadamard_transform(k.float(), scale=1 / math.sqrt(k.shape[-1])).to(dtype)
```

This shared normalized transform preserves unquantized query-key dot products. The selected key path then quantizes per head ([fake_quant/args_config_gen.py, L122–L122](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/args_config_gen.py#L122-L122), [fake_quant/rotation_utils.py, L405–L414](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/rotation_utils.py#L405-L414)). Thus the cache precision determines whether this fixed `R₃` path is installed.

For `R₄`, [Eqs. 13–14, p. 5](https://openreview.net/pdf?id=j8fLzLZ27h#page=5) require a fast transform and four linear-cost updates. The default fused backend checks width, CUDA dtype, vector count and asymmetric per-token quantizer settings before it enables the specialized kernels ([fake_quant/main_for_test.py, L412–L423](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L412-L423), [fake_quant/r4_fused.py, L63–L79](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/r4_fused.py#L63-L79)). After an inner fast Hadamard, the FP16 branch applies an outer factor and three reflections before combining the last correction with quantization.

[fake_quant/r4_fused.py, L94–L99](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/r4_fused.py#L94-L99)

```python
        z = (had @ inner).reshape(x.shape)
        for u in unit[:3]:
            z = z - 2.0 * z.matmul(u).unsqueeze(-1) * u
        correction = 2.0 * z.matmul(unit[3]).unsqueeze(-1) * unit[3]
        _last_hh_a4[(flat.size(0),)](z, correction, out, width, qmax, num_warps=8, enable_fp_fusion=False)
        return out
```

The other supported dtype uses a kernel that also includes the outer factor and all reflections ([fake_quant/r4_fused.py, L35–L59](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/r4_fused.py#L35-L59), [fake_quant/r4_fused.py, L100–L104](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/r4_fused.py#L100-L104)). The final grid includes zero when computing extrema, unlike the direct training extrema for a strictly one-sided row ([fake_quant/r4_fused.py, L10–L20](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/r4_fused.py#L10-L20), [calibrater/goc_loss.py, L30–L41](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/calibrater/goc_loss.py#L30-L41)). It stores dequantized values, and the wrapper calls the original linear module.

[fake_quant/quant_utils.py, L248–L252](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/quant_utils.py#L248-L252)

```python
        if self.r4_unit is not None:
            from r4_fused import fused_r4_a4
            x = fused_r4_a4(x, self.had_K, self.r4_unit, self.quantizer.bits)
            self.fused_calls += 1
            return self.module(x).to(x_dtype)
```

**Verification boundary.** The source supports a fused rotation and fake-quantized activation path with a floating-point linear call. It does not establish packed four-bit matrix multiplication or a packed KV store. The evaluator checks fused calls per layer ([fake_quant/main_for_test.py, L425–L434](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L425-L434), [fake_quant/main_for_test.py, L436–L455](https://github.com/jiawenGuan1/MirrorQuant/blob/7f1e1f41870d6d099cdb13ee217da3c9facd4c24/fake_quant/main_for_test.py#L436-L455)). This walkthrough checks the pinned source against the submission's main body. No calibration, kernel execution or numerical comparison was performed.
