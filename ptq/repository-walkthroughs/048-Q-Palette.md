# Q-Palette | Which fractional rate belongs on each projection?

**Deokjae Lee and Hyun Oh Song.** *Q-Palette: Fractional-Bit Quantizers Toward Optimal Bit Allocation for Efficient LLM Deployment*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf) · [Pinned source](https://github.com/snu-mllab/Q-Palette/tree/025f27f311774d4618fcc0d47e4c8d33ee568a6c)

A 3.25-bit **budget** lets the optimizer spend more bits on some projections and fewer on others. A 3.25-bit **quantizer** assigns two different trellis rates to halves of one projection. Q-Palette can do both. A separate throughput target changes the choices again because a shared input makes it possible to execute several projections in one kernel.

**Source boundary.** The checkout is `ptq/codebases/Q-Palette` at commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`. The two README commands below target data-free Llama-3.1-8B quantization. The paper's data-aware experiments have a separate checkpoint collection ([README.md, L53–L54](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L53-L54)). All numerical checks here use source constants.

## 1. Turn sensitivity and distortion into a finite choice

**Main body.** Section 2, Eq. (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=3)) selects one quantizer per matrix. Section 3.1, Eq. (2) and Theorem 3.1 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=3), [p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=4)) derive a continuous allocation under ideal Gaussian distortion. Section 4.1, Eq. (3) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=6), [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=7)) returns to finite candidates, using precomputed Gaussian distortion multiplied by the layer sensitivity in the data-free case.

[README.md, L63–L63](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L63-L63) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```bash
python solve_mem_const.py --model meta-llama/Llama-3.1-8B --target_bitwidth 3.25
```

[solve_mem_const.py, L119–L126](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L119-L126) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        cached_errs = torch.load("assets/quant_err.pt")
        for i in range(nlayers):
            mem_err_val_dict[f"{i}_{key}"] = {}
            for quantizer_str in qlist:
                mem = get_layer_mem(model_key, f"{key}", quantizer_str)
                orig_mem = get_layer_mem(model_key, f"{key}", "default")
                mem_err_val_dict[f"{i}_{key}"][quantizer_str] = {
                    "err": cached_errs[quantizer_str],
```

**Released choices.** The memory solver searches eight TCQ rates and seven intermediate half-TCQ rates ([solve_mem_const.py, L4–L22](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L4-L22)). The data-free suffix `none` omits a calibration Hessian. Each quantizer has one cached error, shared across projections. A separate model file indexes sensitivities by block number and projection ([solve_mem_const.py, L93–L104](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L93-L104), [solve_mem_const.py, L137–L160](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L137-L160)). The helper for building an error table samples a 4096 × 4096 Gaussian matrix, calls the corresponding quantizer without curvature feedback and returns its error ([lib/utils/mem_op.py, L336–L371](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L336-L371)). TCQ reports squared reconstruction error divided by mean squared weight magnitude ([lib/quantizer/tcq_quant.py, L62–L79](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/tcq_quant.py#L62-L79)). The helper writes to `eval_results/coeffs` ([lib/utils/mem_op.py, L417–L426](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L417-L426)), while the solver reads `assets`. Rebuilding the cache requires reconciling those locations. This trace verifies the computation and the lookup, leaving the provenance and numerical contents of the distributed tensor files unverified.

## 2. Count bytes, solve, and save the assignment

**Main body.** The budget in Eq. (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=3)) charges bitwidth times number of weights. Figure 3 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=6)) distinguishes the complete TCQ set from restricted integer-rate sets.

[solve_mem_const.py, L56–L60](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L56-L60) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        expr = 0
        for lidx in range(nlinears):
            for qidx in range(len(qlist)):
                expr += P[lidx][qidx] * mem_err_val_dict[lidx_to_key(lidx)][qlist[qidx]]["mem"]
        solver.Add(expr <= mem_limit)
```

[solve_mem_const.py, L71–L76](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L71-L76) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    obj = 0
    for lidx in range(nlinears):
        for qidx in range(len(qlist)):
            obj += P[lidx][qidx] * (float(err_coeff_dict[lidx_to_key(lidx)]) * mem_err_val_dict[lidx_to_key(lidx)][qlist[qidx]][imp_key])
    solver.Minimize(obj)
    status = solver.Solve()
```

The model has seven projections per block and 32 blocks, yielding 224 assignment constraints and 3,360 binary variables. SCIP enforces one choice for each projection ([solve_mem_const.py, L35–L52](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L35-L52)). The default global bound uses the summed FP16 bytes of the 224 matrices times `3.25/16`. It excludes embeddings and the language head. The output `3.25bit.pt` contains chosen strings, one per matrix ([solve_mem_const.py, L80–L91](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L80-L91), [solve_mem_const.py, L166–L184](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L166-L184)). The code sets a 60-second solver limit and reads the choices without branching on the solve status. A filename alone cannot certify optimality.

[lib/utils/mem_op.py, L320–L323](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L320-L323) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        elif quant_info["quantizer"] == "tcq_ldlq": 
            mem = in_features * out_features * quant_info["KV"] / quant_info["V"] / 8 + (2 ** quant_info["tlut_bits"]) * 2 * 16 / 8
        elif quant_info["quantizer"] == "combt_ldlq":
            mem = in_features * out_features * (quant_info["KV"][0] + quant_info["KV"][1]) / 2 / quant_info["V"] / 8 + (2 ** quant_info["tlut_bits"]) * quant_info["V"] * 16 / 8
```

**Accounting check.** The solver includes a table cost in addition to the bitstream. For a 4096 × 4096 query projection ([lib/utils/mem_op.py, L96–L126](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L96-L126)), `tcomb_6_7_0.5_none_0.9` uses (6 + 7) / (2 × 2) = 3.25 bits per weight. Its predicted cost is 6,815,744 bytes plus 2,048 bytes for 512 pairs of FP16 values ([lib/utils/mem_op.py, L282–L292](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L282-L292)). An allocation using exactly 3.25 payload bits everywhere would therefore exceed the nominal budget. The solver records a separate constant for sign vectors ([solve_mem_const.py, L130–L135](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_mem_const.py#L130-L135)) but omits it from the active inequality. The reported average adds a bit per input for four rotation groups ([lib/utils/mem_op.py, L446–L469](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/utils/mem_op.py#L446-L469)). Neither calculation measures the complete serialized cache with scales and metadata.

## 3. Price a fused projection once and charge its members' errors separately

**Main body.** Section 4.2, Eq. (4), constraints C1 and C2 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=7)) require each layer to belong to one selected group and the sum of profiled group latencies to fit the budget.

[README.md, L88–L88](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L88-L88) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```bash
python solve_lat_const.py --target_thp 200 
```

[solve_lat_const.py, L95–L98](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L95-L98) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    for lidx in range(nlayers):
        for key in ["q", "k", "v", "o", "u", "g", "d"]:
            var_has_key = [P[lidx][name] for name in P[lidx] if key in name]
            solver.Add(sum(var_has_key) == 1)
```

**Group coverage.** The latency family adds seven scalar and ten two-dimensional vector options ([solve_lat_const.py, L5–L39](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L5-L39)). For each choice it constructs seven singletons and five additional groups, QK, KV, QV, QKV and up–gate, unless `--no_fuse` is set ([solve_lat_const.py, L70–L91](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L70-L91)). Each letter in a group name contributes to its own coverage equation. Choosing QK rules out QKV and any other group containing Q or K, leaving V separate. The objective sums the constituent projection losses ([solve_lat_const.py, L127–L137](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L127-L137)), while latency includes a fixed model cost plus one lookup per selected group. The default 200 tokens/s becomes 0.005 seconds per step ([solve_lat_const.py, L215–L234](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L215-L234), [solve_lat_const.py, L249–L263](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L249-L263)). The command supplies no optional memory cap.

[solve_lat_const.py, L117–L123](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L117-L123) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
            simple_key, qidx, simt = name.split("_")
            qidx = int(qidx)
            quantizer_str = qlist[qidx]
            simt_str = "True" if simt == 1 else "False"
            lat_coeff = lat_coeff_dict[f"{simple_key}_{quantizer_str}_{simt_str}"] 
            lexpr += P[lidx][name] * lat_coeff
    solver.Add(lexpr <= lat_limit)
```

**A branch discrepancy.** The default profile name `4090_cc` does not enable CUDA Core choices. The optional `--use_cc` flag adds them for scalar and vector quantizers. Even then, splitting the variable name returns a **string** for `simt`. Comparing it with integer `1` selects the `False` profile for both variants. The exported tuple retains the original string ([solve_lat_const.py, L140–L162](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/solve_lat_const.py#L140-L162)), and inference compares it with `"1"` ([eval/measure_latency_merge_simt.py, L67–L71](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L67-L71)). This can disconnect pricing from execution when the flag is enabled. The README's default command only offers variant zero.

## 4. Materialize a projection in the common rotated basis

**Main body.** Section 3.3 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=5)) applies a shared input rotation to matrices consuming the same vector and rescales each output independently. Section 5 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=8)) uses the TCQ family for the memory experiment and the full Tensor Core menu for the latency experiment.

[eval_qdict.py, L65–L69](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L65-L69) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
            if not os.path.exists(f"{quant_dir}/{quantizer_str}/{i}_{key}.pt"):
                target_linear = getattr(getattr(layer, mkey), skey)
                quantize(target_linear, model_key, i, key, quantizer_str, seed, left_only=True, save_dir=save_dir)
            setattr(getattr(layer, mkey), skey, IncoherentLinear.gen_layer_from_quantizer_str_and_key(
                model.config, quant_dir, quantizer_str, f"{i}_{key}", merge_layers=True, use_simt=simt))
```

The two solvers have so far only chosen configurations. The WikiText2 command ([README.md, L75–L81](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L75-L81), [README.md, L102–L108](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L102-L108)) loads the base model and walks the seven projections in each block. It accepts either a quantizer string or a (string, implementation flag) tuple ([eval_qdict.py, L41–L64](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L41-L64)). On a cache miss it quantizes that matrix, then reconstructs a module from the saved layer record. An existing result file causes an even earlier return unless `--re_eval` is set ([eval_qdict.py, L73–L91](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L73-L91)). Re-evaluation still reuses existing quantized layers.

[quantize_layer.py, L118–L123](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L118-L123) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    elif layer_key in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]:
        SU = SU_qkvs[layer_idx].clone()
    elif layer_key in ["mlp.gate_proj", "mlp.up_proj"]:
        SU = SU_upgates[layer_idx].clone()
    elif layer_key in ["mlp.down_proj"]:
        SU = SU_dp[layer_idx].clone()
```

[lib/quantizer/tcq_quant.py, L123–L127](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/tcq_quant.py#L123-L127) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    W = linear.weight.data.clone().to(dtype_)
    Wr = matmul_hadUt_head(matmul_hadUt_head(W.T.to(device) * SV, hadV).T * SU, hadU) if not left_only else matmul_hadUt_head(W * SU, hadU)

    if left_only:
        Wscale = Wr.to(torch.float64).square().mean(-1).sqrt().view(-1, 1).to(dtype_) / (cb.lut.to(torch.float64).square().mean().sqrt().float() * scale_override) # (out_features, 1)
```

The cached signs are shared across Q/K/V and across gate/up. Attention output and MLP down receive their own signs. The driver disables the output rotation and constructs a cache path keyed by model, seed, quantizer and projection ([quantize_layer.py, L105–L117](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L105-L117), [quantize_layer.py, L126–L147](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L126-L147)). In PyTorch's [output, input] convention, multiplying by `SU` and transforming the last dimension rotates the input coordinates. The TCQ divisor is `RMS(output row) / (RMS(codebook) × 0.9)` for this setting. The code stores a scale per output and divides the rotated weights by these scales ([lib/quantizer/tcq_quant.py, L132–L143](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/tcq_quant.py#L132-L143)).

## 5. Encode two rates in one matrix

**Main body.** Section 3.2 and Table 1 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=5)) define the rate as the number of new bits per trellis step divided by the vector dimension. Half-TCQ splits the input axis. The paper writes that axis first.

**Dispatch.** Single-rate TCQ selects one codebook ([quantize_layer.py, L28–L40](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L28-L40)). For `tcomb`, the driver selects two 16-bit-window codebooks with V = 2 and computes their input widths ([quantize_layer.py, L56–L68](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L56-L68)). The neighboring `comb` implementation splits outputs ([quantize_layer.py, L41–L55](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L41-L55)) and is absent from the solver menus. For NUQ and VQ the solver's `ldlq` names select scalar or pair codebooks ([quantize_layer.py, L71–L78](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L71-L78)). The implementation loads cached centroids or builds them by Gaussian k-means and uses the nearest entry ([lib/codebook/vq_codebook.py, L18–L44](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/codebook/vq_codebook.py#L18-L44), [lib/quantizer/vq_quant_ldlq.py, L18–L37](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/vq_quant_ldlq.py#L18-L37)).

[lib/quantizer/comb_quant.py, L36–L40](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/comb_quant.py#L36-L40) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    if not use_hess:
        eye = torch.eye(n, device=Wr.device, dtype=torch.float64)
        LRr, D = block_LDL(eye, td_y)
        LRr[diag, diag] = 0
        LRrs.append(LRr)
```

**Why LDLQ appears in data-free quantization.** With no Hessian file the half-TCQ converter starts from the identity, shares the TCQ normalization and requires equal lookup values in the two codebooks ([lib/quantizer/comb_quant.py, L185–L201](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/comb_quant.py#L185-L201)). The `none` branch factors the identity and zeros the diagonal, so the feedback matrix is zero. The same reverse-column traversal still runs. It processes buffers of 128 columns, permutes 16 × 16 tiles into kernel order, and uses the second codebook for the high-index half before visiting the first half ([lib/algo/ldlq.py, L128–L137](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/algo/ldlq.py#L128-L137), [lib/algo/ldlq.py, L151–L187](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/algo/ldlq.py#L151-L187), [lib/quantizer/comb_quant.py, L47–L60](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/comb_quant.py#L47-L60)). This differs from Section 5.2 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=9)), where measured validation loss and a proxy Hessian inform the data-aware experiment.

[lib/codebook/bitshift.py, L288–L292](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/codebook/bitshift.py#L288-L292) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        roll_X = torch.roll(X, T // (2 * self.V) * self.V, 0)
        state = self.quantize_seq(roll_X, overlap=None)
        overlap = state[T // (2 * self.V)] >> self.KV
        state = self.quantize_seq(X, overlap=overlap)
        hatX = self.recons(state).transpose(0, 1).reshape(X.shape)
```

[lib/quantizer/comb_quant.py, L62–L63](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/comb_quant.py#L62-L63) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
    packed1 = pack_trellis(Qidxs[:, :n//2//V].contiguous(), td_x, td_y, cb1, m, n//2, KV[0], V)
    packed2 = pack_trellis(Qidxs[:, n//2//V:].contiguous(), td_x, td_y, cb2, m, n//2, KV[1], V)
```

The encoder first estimates the wraparound state overlap on a shifted sequence. It then constrains the endpoints in a second Viterbi search on the original sequence ([lib/codebook/bitshift.py, L217–L261](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/codebook/bitshift.py#L217-L261), [lib/codebook/bitshift.py, L263–L283](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/codebook/bitshift.py#L263-L283)). Packing verifies adjacent windows, removes duplicated overlap bits, and aligns to 16-bit words ([lib/codebook/bitshift.py, L296–L328](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/codebook/bitshift.py#L296-L328)). At 3.25 bits the two halves use shifts 6 and 7. A tile of 256 weights has 128 pairs, giving 48 and 56 words per tile respectively. The layer stores two packed streams and one shared table ([lib/quantizer/comb_quant.py, L86–L114](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/quantizer/comb_quant.py#L86-L114), [lib/linear/comb_linear.py, L178–L201](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/comb_linear.py#L178-L201)). Its cache also stores signs, scales, rotation metadata and the quantization record ([quantize_layer.py, L93–L97](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/quantize_layer.py#L93-L97), [lib/linear/incoherent_linear.py, L467–L484](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L467-L484)).

## 6. Separate perplexity evaluation from fused decoding

**Main body.** Section 3.3 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=5), [p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=6)) targets four online rotations per block. Section 5, Figure 4 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=8)) distinguishes batch-one optimization from larger-batch evaluation.

**Perplexity.** The evaluator rebuilds individual projections, applying the saved rotation flags within each wrapper ([lib/linear/incoherent_linear.py, L486–L506](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L486-L506), [lib/linear/incoherent_linear.py, L519–L545](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L519-L545)). It receives no fusion plan. It uses complete 8,192-token WikiText2 windows by default, computes shifted cross-entropy with cache disabled, and exponentiates the mean window loss ([eval_qdict.py, L17–L38](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L17-L38), [eval_qdict.py, L93–L113](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L93-L113), [eval_qdict.py, L123–L137](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval_qdict.py#L123-L137)). Its `merge_layers=True` applies rotation settings to an individual layer. It does not combine Q, K and V.

[lib/linear/incoherent_linear.py, L81–L84](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L81-L84) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        x = matmul_hadU_cuda(x * self.SU_qkv, self.had_left_qkv_T, self.hidden_K) / self.scale
        if self.merge_qkv:
            qkv = self.qkv_proj(x.half()) * self.Wscale_qkv * self.scale
            q, k, v = qkv.split([self.hidden_size, self.kv_out, self.kv_out], dim=-1)
```

**Throughput.** The README timing command supplies the second file containing merge choices and requests both attention and MLP wrappers ([README.md, L110–L122](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/README.md#L110-L122), [eval/measure_latency_merge_simt.py, L24–L56](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L24-L56), [eval/measure_latency_merge_simt.py, L74–L98](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L74-L98)). It expects the Llama-3.1-8B layer cache by default. The attention wrapper arranges scales and packed matrices in the selected order, including Q–V–K for a QV merge ([lib/linear/incoherent_linear.py, L205–L255](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L205-L255)). Sharing the QKV input transform is possible even when the solver keeps projections separate. The other three transforms serve the attention output, up/gate and down paths ([lib/linear/incoherent_linear.py, L85–L108](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L85-L108), [lib/linear/incoherent_linear.py, L324–L338](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/incoherent_linear.py#L324-L338)).

[lib/linear/comb_linear.py, L227–L233](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/comb_linear.py#L227-L233) · commit `025f27f311774d4618fcc0d47e4c8d33ee568a6c`

```python
        if bs <= 8:
            if self.use_comb_kernel:
                wrapper = getattr(
                    torch.ops.ours_lib,
                    f"decompress_gemm_tcq_combt_{self.out_features}_{bs}_{k}_{self.tlut_bits}_{self.KV[0]}_{self.KV[1]}"
                )
                x = wrapper(self.trellis1, self.trellis2, x, self.tlut)
```

Equal input halves enable the combined kernel. The threshold counts rows **after** flattening batch and sequence. Above eight rows the code decompresses and multiplies a dense matrix ([lib/linear/comb_linear.py, L223–L226](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/comb_linear.py#L223-L226), [lib/linear/comb_linear.py, L246–L270](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/lib/linear/comb_linear.py#L246-L270)). Thus the timing path and long-context perplexity path can use different implementations of the same weights. The benchmark takes the last token of a prompt, warms up generation, synchronizes CUDA around timed calls and reports generated tokens per second across the batch ([eval/measure_latency_merge_simt.py, L211–L227](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L211-L227), [eval/measure_latency_merge_simt.py, L245–L281](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L245-L281)). Defaults are batch one, 64 new tokens and five samples ([eval/measure_latency_merge_simt.py, L324–L327](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L324-L327), [eval/measure_latency_merge_simt.py, L363–L366](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L363-L366), [eval/measure_latency_merge_simt.py, L382–L404](https://github.com/snu-mllab/Q-Palette/blob/025f27f311774d4618fcc0d47e4c8d33ee568a6c/eval/measure_latency_merge_simt.py#L382-L404)).

**Verification limits.** This is a static source trace with independent rate and storage arithmetic. No checkpoint, cached tensor or generated assignment was deserialized. No repository code, SCIP solve, GPU kernel or benchmark was run. The reported perplexities and throughput remain unverified.
