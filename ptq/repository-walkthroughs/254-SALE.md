# SALE | How does the four-bit estimate decide which blocks survive?

**Xiaodong Ji, Hailin Zhang, Fangcheng Fu and Bin Cui.** *SALE: Low-bit Estimation for Efficient Sparse Attention in Long-context LLM Prefilling*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf)

**Release.** [BirdChristopher/SALE at `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`](https://github.com/BirdChristopher/SALE/tree/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a) is checked out at `ptq/codebases/git-clones/BirdChristopher/SALE/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`. The [documented Llama calibration and LongBench commands](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/README.md#L79-L101) lead to three different precisions. INT4 selects blocks, the calibration candidate uses the regular computation pass, and the supplied evaluation script requests the SageAttention INT8 QK pass.

## 1. Fit a threshold for each query head

**Main body.** [§3.1, Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=3) turns a block decision into a mask of zero or −∞ on all its logits. [§3.3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=4) controls sparsity through the L1 output difference divided by sequence length. The objective is to omit as many blocks as the error allowance permits. [§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) uses an initial τ of 0.008 and θ = 0.4 for Llama-3.1.

[run_kv_calib.sh, L7–L12](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/run_kv_calib.sh#L7-L12) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CALIBRATION="calib_error" \
CUDA_VISIBLE_DEVICES=0,1 \
python kv_retrieve_calib.py \
--model ${model_path} \
--error ${theta}
```

[The parser](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/kv_retrieve_calib.py#L12-L19) and [JSONL reader](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/kv_retrieve_calib.py#L69-L80) select the Llama retrieval calibration data. [Each untruncated prompt requests one greedy output token](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/kv_retrieve_calib.py#L21-L40), enough to run prefill. The [environment flag installs the calibration attention and casts the layer to half](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L388-L393). Although [the driver copies a threshold option](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/kv_retrieve_calib.py#L49-L56), the live vector starts at a literal value.

[int4_flash_attn/patch/llama31_sparse_patch_4_51.py, L148–L148](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L148-L148) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
    attn.dynamic_threshold = torch.zeros([attn.num_heads], dtype=torch.float).fill_(0.008)
```

After [RoPE and causal dense attention](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L76-L95), the [candidate takes one query head and the associated grouped K and V head](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L98-L115). It uses 64 × 32 tiles, 128-token segments, implementation 2 and quantization mode 3.

[int4_flash_attn/patch/llama31_sparse_patch_4_51.py, L117–L123](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L117-L123) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
                error = (result.to(torch.float) - ref_output.to(torch.float)).abs().sum()
                if error < error_threshold or self.dynamic_threshold[h_idx].item() == 0:
                    break
                else:
                    self.dynamic_threshold[h_idx] /= 2         
                    if self.dynamic_threshold[h_idx].item() <= 0.0001:
                        self.dynamic_threshold[h_idx] = 0
```

The strict comparison to θ times query length implements the normalized L1 rule. It sums over coordinates before the output projection. The stop at zero is a separate escape condition. The thresholds persist across prompts and can only decrease. [The dense reference continues through the output projection](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L125-L130), so downstream layers see dense upstream outputs during fitting. [The collector concatenates the head vectors without using its coverage argument](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L525-L535).

[kv_retrieve_calib.py, L80–L83](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/kv_retrieve_calib.py#L80-L83) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
    get_pred(model, tokenizer, data_all, prompt_format)
    dynamic_threshes, _ = model.analyse_sparsity(args.coverage)
    os.makedirs(f"int4_flash_attn/models_hyperparam/{model_name}/",exist_ok=True)
    torch.save(dynamic_threshes, f"int4_flash_attn/models_hyperparam/{model_name}/dynamic_{args.error}.pt")
```

## 2. Reload the selected table and identify the active kernel

[experiments/longbench/scripts/run_llama_cuda.sh, L6–L9](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/experiments/longbench/scripts/run_llama_cuda.sh#L6-L9) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```bash
SAGE_UP=1
TIMER_UP=1
PORT=13331
CONF_NAME=dynamic_0.4
```

[The script sets 0.016 as a scalar argument and starts at layer zero](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/experiments/longbench/scripts/run_llama_cuda.sh#L11-L20). It [exports the Sage flag and passes the configuration name](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/experiments/longbench/scripts/run_llama_cuda.sh#L23-L42). [The driver loads `dynamic_0.4.pt`, requires one row per layer and one column per attention head, and slices the head range](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/experiments/longbench/pred.py#L240-L252). Missing configuration raises an exception.

[int4_flash_attn/patch/llama31_sparse_patch_4_51.py, L303–L309](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L303-L309) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
        threshold_tensor = config.sparsity[idx, :].to(get_device(attn.q_proj))
        attn.sparsity_threshold = 0.0
        sage_up = os.environ.get("SAGE_UP", "0") == "1"
        if sage_up:
            from int4_flash_attn import flash_attn_func_int4_skip_sage as int4_kernel
        else:
            from int4_flash_attn import flash_attn_func_int4_skip as int4_kernel
```

[The partial function binds this tensor](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L310-L321). Hence the scalar 0.016 does not determine the comparisons. The [position count dispatches prefill or decode](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L271-L286). Prefill [applies RoPE, updates the ordinary cache and repeats KV heads](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L171-L186). [Lengths up to 1,024 use dense attention](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L191-L218).

## 3. Form the low-bit estimator

**Main body.** [§3.2, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=4) calls for estimating individual scores before making a block decision. The [Sage wrapper invokes a particular Triton quantizer](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L187-L195). This path fixes the quantizer independently of the alternative [per-token branch in the regular implementation](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L264-L271).

[int4_flash_attn/quant_triton.py, L1015–L1016](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L1015-L1016) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
        q_mean = q.mean(dim = 2) # [bsz, n_head, dim] 
        k_mean = k.mean(dim = 2) # [bsz, kv_head, dim]
```

[The query kernel subtracts the head's sequence mean](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L831-L840). It reshapes each 16-position group into 2 × 8 and reduces the pair and head-width axes. Positions eight apart share a scale. The inverse multiplier is the maximum absolute value divided by seven.

[int4_flash_attn/quant_triton.py, L841–L845](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L841-L845) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
            int32_q = tl.extra.cuda.libdevice.float2int_rn((q_smem * q_scale).to(tl.float32)) 
            int4_q = int32_q.to(tl.int8).cast(tl.uint8, bitcast=True) & 0x0F
            int4_q_odd_channel, int4_q_even_channel = int4_q.reshape([HEAD_GROUP_SIZE, kBlockN, HeadDim // 2, 2]).split()
            int4_pack_q = int4_q_odd_channel << 4 | int4_q_even_channel
            tl.store(qq_ptr, int4_pack_q)
```

[The key kernel centers each key and computes a query-mean correction](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L937-L943). [Its reduction leaves four scale groups within the tile](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L945-L960).

[int4_flash_attn/quant_triton.py, L952–L953](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/quant_triton.py#L952-L953) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
            qmk_sk = qmk_value * k_scale.reshape([kBlockN])[None, :]
            tl.store(qmk_ptr, qmk_sk)
```

Subtracting a common key mean adds the same offset to every logit in one query row, which cancels under softmax. Subtracting the query mean changes scores differently at each key. The correction restores the missing mean-query dot centered-key term. [The map kernel rescales and rounds the correction into integer units before the row maximum](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1883-L1906). This restoration itself has finite precision.

## 4. Compare against a fixed sink and local reference

**Main body.** [§3.2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=4) forms the row maximum m and shifted exponential sum ℓ from full-precision sink and local scores. A middle block survives if any estimated relative score reaches τ. [§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) specifies a 32-token sink and at most 256 local tokens. The [driver defaults to a local window parameter of 128](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/experiments/longbench/pred.py#L49-L53). [The kernel reserves the first block and adjusts the local block count for segment alignment](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1680-L1699), making the argument a poor proxy for the exact number visited.

[int4_flash_attn/flash_attn_int4_skip.py, L205–L206](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L205-L206) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
    two_pass = True
    impl_version = 1
```

[The wrapper asks for the map only](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L208-L219). [The launch template selects the map kernel](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_launch_template_v2.h#L58-L64), which [processes the local and sink areas](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1700-L1751) and [reduces their statistics](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1821-L1823).

[csrc/flash_attn/src/softmax.h, L233–L236](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/softmax.h#L233-L236) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```cpp
        quad_allreduce_(row_sum_tmp, row_sum, sum_op);
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); mi ++){
            threshold_temp[mi] = static_cast<Element>(__log2f(row_sum_tmp[mi] * threshold) / softmax_scale_log2 + row_max[mi]);
```

**A consequential parenthesis.** Starting from exp(S̃ − m)/ℓ ≥ τ gives S̃ ≥ m + ln(τℓ). [Eq. (3), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) prints ln(τℓ + m) on the right. The source adds the maximum **outside** the logarithm. Dividing the base-two logarithm by the base-two softmax scaling converts back to raw dot-product units.

[csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h, L1914–L1917](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1914-L1917) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```cpp
                rowwise_max_dequant[0] = rowwise_max_dequant[0] * scale;
                rowwise_max_dequant[1] = rowwise_max_dequant[1] * scale;

                is_big_block = rowwise_max_dequant[0] > softmax.threshold_temp[0] || rowwise_max_dequant[1] > softmax.threshold_temp[1];
```

The kernel uses strict greater-than, so an exact tie alone does not retain the block. [The bit records are combined by OR across workers](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L1920-L1949). [The later loop repeats the test](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/csrc/flash_attn/src/flash_fwd_int4_sparse_kernel_v2.h#L2039-L2050). The output is one decision per tile.

## 5. Compute on the retained blocks, then return to dense decode

**Main body.** [§3.4 and Figure 2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) separate selection from computation. [Calibration requests the non-Sage computation path](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L285-L302). The evaluation route converts the map to a lookup table and creates new INT8 operands.

[sparge_utils/spas_sage_attn/utils.py, L302–L308](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/sparge_utils/spas_sage_attn/utils.py#L302-L308) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
def get_block_map_and_quant(q, k, km=None, map=None, is_causal=False, BLKQ=64, BLKK=32):
    Headnum = q.size(1)
    q_int8, q_scale = get_quant_int8(q, None, BLKQ)
    k_int8, k_scale = get_quant_int8(k, km, BLKK)

    lut, valid_block_num = block_map_lut_triton(map)
    return lut, valid_block_num, q_int8, k_int8, q_scale, k_scale
```

[One scale is allocated per sequence block and head](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/sparge_utils/spas_sage_attn/utils.py#L213-L221). The key mean is passed for K only. The following call receives these operands, the original V, the selected coordinates and their valid counts.

[int4_flash_attn/flash_attn_int4_skip.py, L223–L226](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py#L223-L226) · commit `4ff3703e0917b7f527ef4026cf4f8150e0a47c6a`

```python
    scale = 1.0 / (dim ** 0.5)
    qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf(q_int8, k_int8, v, result, lut, valid_block_num, sq8, sk8, 1, 1, 1, scale, True)

    return result
```

[Single-position decode updates the cache, performs dense QK, softmax and AV and projects the result](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/patch/llama31_sparse_patch_4_51.py#L251-L269). The saved artifact controls prefill sparsity. It contains neither the per-prompt low-bit tensors nor a compressed decode cache.

**Evidence boundary.** The threshold calibrated with the regular computation pass cannot certify the additional INT8 error of the evaluation path. The [README limits hardware support to Ada](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/README.md#L4-L8). The trace covers the Llama script and its kernel sources, with no calibration run, extension build or numerical comparison.
