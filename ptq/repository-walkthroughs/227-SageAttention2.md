# SageAttention2 | Which attention kernel does the public call select?

**Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu and Jianfei Chen.** *SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf) · [Pinned source](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)

Table 3 distinguishes two kernels. Their different treatments of the query mean explain why a working SageAttention2 call can contain neither an INT4 matrix product nor the extra matrix-vector product in Algorithm 1. On Hopper the public function selects the eight-bit variant. The correspondence to the paper is especially clear in the per-thread scale indices, the handling of the online softmax denominator and the lifetime of the FP8 accumulator.

**Source boundary.** The checkout is `ptq/codebases/git-clones/thu-ml/SageAttention/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5` at commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`. This revision includes multiple generations of SageAttention. The trace follows the documented dense, noncausal call on SM90, then checks the alternative Ada dispatch, the available INT4 primitives and the separate speed benchmark. All quantization here happens on input activations during attention.

## 1. Resolve the architecture before interpreting the algorithm

**Main body.** Section 4.1 and Table 3 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=8)) specify an eight-bit version for Hopper that omits Q smoothing. The four-bit version in Figure 3 ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4)) smooths both Q and K. The README gives one public entry point for several devices.

[README.md, L106–L107](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md#L106-L107) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```bash
from sageattention import sageattn
attn_output = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
```

[sageattention/core.py, L154–L157](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L154-L157) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    elif arch == "sm89":
        return sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, smooth_k=smooth_k, pv_accum_dtype="fp32+fp16")
    elif arch == "sm90":
        return sageattn_qk_int8_pv_fp8_cuda_sm90(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, smooth_k=smooth_k, pv_accum_dtype="fp32+fp32")
```

The package exports the dispatcher and named backends ([sageattention/__init__.py, L1–L5](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/__init__.py#L1-L5)). The dispatcher inspects the CUDA device, and the SM90 backend defaults to per-thread Q/K quantization and K smoothing ([sageattention/core.py, L71–L90](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L71-L90), [sageattention/core.py, L149–L163](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L149-L163), [sageattention/core.py, L835–L847](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L835-L847)). The SM89 choice `fp32+fp16` is identified by the release as SageAttention2++ ([README.md, L113–L117](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md#L113-L117)). Its default V scale ceiling is 2.25, and its short accumulator uses FP16, an important difference for interpreting experiments on an RTX 4090 ([sageattention/core.py, L803–L825](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L803-L825), [csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu, L157–L158](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu#L157-L158), [csrc/qattn/attn_utils.cuh, L916–L925](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L916-L925), [csrc/qattn/attn_utils.cuh, L966–L972](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L966-L972)).

The SM90 wrapper accepts same-device FP16 or BF16 Q/K/V, uses the last dimension for features and requires unit stride there. It pads feature widths to 64 or 128, rejects widths above 128 and sets the default attention scale from the original width ([sageattention/core.py, L917–L949](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L917-L949)). For example, a 96-wide head would run a 128-wide kernel with scale `1/√96`. The wrapper removes the extra features on return.

## 2. Account for the missing query correction

**Main body.** Equation (2) in Section 3.1 ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4)) subtracts a block mean from Q and a whole-head mean from K, both along the token axis. Subtracting the key mean changes the logits by `q · mean(K)` for every key in the same query row. Softmax cancels that row constant. Subtracting the query mean changes logits differently across keys. For the four-bit method the correction `mean(Q_block) · (K − mean(K))ᵀ` must therefore be restored before softmax.

[sageattention/core.py, L954–L958](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L954-L958) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    if smooth_k:
        km = k.mean(dim=seq_dim, keepdim=True)
        nqheads = q.size(nh_dim)
        nkheads = k.size(nh_dim)
        q_per_kv_heads = nqheads // nkheads
```

[sageattention/core.py, L974–L975](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L974-L975) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    elif qk_quant_gran == "per_thread":
        q_int8, q_scale, k_int8, k_scale = per_thread_int8_triton(q, k, km, tensor_layout=tensor_layout, BLKQ=64, WARPQ=16, BLKK=128, WARPK=128)
```

[sageattention/triton/quant_per_thread.py, L154–L159](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L154-L159) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
def per_thread_int8(q, k, km=None, BLKQ=128, WARPQ=32, BLKK=64, WARPK=64, sm_scale=None, tensor_layout="HND"):
    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)

    if km is not None:
        k = k - km
```

The Hopper quantizer sees the original Q and centered K. There is no missing query-mean term on this path. A different correction appears when the caller requests log-sum-exp. The wrapper repeats each key mean across its query heads as needed and computes the dot product with Q ([sageattention/core.py, L959–L970](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L959-L970)). The CUDA kernel stores a base-two log sum using its running maximum and denominator ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L553–L565](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L553-L565)).

[sageattention/core.py, L997–L1002](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L997-L1002) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    o = o[..., :head_dim_og]

    if return_lse:
        return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
    else:
        return o
```

Dividing by log₂(e) converts to natural log units. Adding the scaled dot product restores the row constant that cancels from normalized attention but survives in log-sum-exp. The calculation only runs for the optional diagnostic output.

## 3. Match scale ownership to the warp

**Main body.** Figure 4 and Section 3.2 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=5)) assign one query scale to rows `8k + i` and one key scale to the adjacent pair `8k + 2i, 8k + 2i + 1`. The grouping survives the move from the paper's four-bit MMA example to Hopper.

[sageattention/triton/quant_per_thread.py, L32–L33](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L32-L33) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    offs_n = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld
    offs_k = tl.arange(0, C)
```

[sageattention/triton/quant_per_thread.py, L75–L77](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L75-L77) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    offs_n0 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2
    offs_n1 = off_blk * BLK + tl.arange(0, BLK // 8) * 8 + off_tld * 2 + 1
    offs_k = tl.arange(0, C)
```

A 64-row query tile contains four 16-row warp segments. Each segment has eight scales, so rows 1 and 9 of that segment share one scale across the head width. A 128-row key tile uses four scales. One covers rows 2 and 3, 10 and 11, and the corresponding pairs through rows 122 and 123. The Triton launches use the warp widths as their inner block sizes ([sageattention/triton/quant_per_thread.py, L180–L204](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L180-L204)). The CUDA host checks for 32 query scales and four key scales per full tile and launches 128 threads ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L863–L891](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L863-L891), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L893–L914](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L893-L914)). Within a warp the query group is `lane_id / 4` and the key group is `lane_id % 4` ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L179–L195](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L179-L195)).

[sageattention/triton/quant_per_thread.py, L41–L46](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L41-L46) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
    scale = tl.max(tl.abs(x)) / 127. + 0.0000001
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)
```

The key reduction takes a shared maximum over both row sets and applies the same signed rounding convention ([sageattention/triton/quant_per_thread.py, L85–L98](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L85-L98)). The active divisors are 127. Separate Triton functions do divide by seven and store the resulting levels in byte tensors ([sageattention/triton/quant_per_thread.py, L101–L125](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L101-L125), [sageattention/triton/quant_per_thread.py, L128–L152](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_thread.py#L128-L152)). A CUDA template also distinguishes signed four-bit and eight-bit instructions ([csrc/qattn/attn_utils.cuh, L207–L214](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L207-L214), [csrc/mma.cuh, L469–L486](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/mma.cuh#L469-L486)). Neither helper establishes packed four-bit execution. The public Triton wrapper calls the two INT8 kernels, and even the two buffered SM89 launchers explicitly instantiate `DataType::kInt8` ([csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf.cu, L157–L158](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf.cu#L157-L158), [csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu, L157–L158](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu#L157-L158)). This revision's traced entry points do not establish the four-bit Q smoothing, packing and correction pipeline of Algorithm 1.

## 4. Locate both FP8 scales in the online softmax

**Main body.** Section 3.3 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=5)) gives V a per-channel scale and the unnormalized exponential weights a fixed 1/448 scale. Section 3.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=6)) describes optional V centering and leaves it off in the main experiments.

The SM90 wrapper zero-pads V along the token dimension to a multiple of 128, disables centering and transposes and permutes V into the order expected by the kernel ([sageattention/core.py, L981–L989](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L981-L989), [sageattention/quant.py, L224–L229](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/quant.py#L224-L229), [sageattention/quant.py, L269–L293](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/quant.py#L269-L293)). The FP8 tensor uses E4M3, with an FP32 scale per batch, KV head and channel. In the uncentered branch the kernel finds the larger magnitude of the two extrema.

[csrc/fused/fused.cu, L387–L392](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/fused/fused.cu#L387-L392) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
    else
    {
      s_amax_val = fmaxf(fabsf(block_max_val), fabsf(block_min_val));
    }

    scale[batch_id * stride_bz_scale + head_id * stride_h_scale + d_id] = s_amax_val / scale_max;
```

The reciprocal factor scales each input before E4M3 conversion ([csrc/fused/fused.cu, L397–L424](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/fused/fused.cu#L397-L424)). The fused PyTorch operator receives this scale array with the Q/K scales and a preallocated output, then calls the bound CUDA extension ([sageattention/core.py, L991–L995](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L991-L995), [sageattention/sm90_compile.py, L55–L73](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/sm90_compile.py#L55-L73), [csrc/qattn/pybind_sm90.cpp, L21–L25](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/pybind_sm90.cpp#L21-L25)). The host verifies the query-to-KV head ratio and builds tensor maps for the three asynchronous loads ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L847–L859](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L847-L859), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L891–L914](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L891-L914)). Four warps share a query tile while each successive K/V tile passes through shared memory ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L223–L256](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L223-L256)).

[csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L263–L264](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L263-L264) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
    float dequant_scale = q_scale * K_scale[k_scale_idx + (iter - 1) * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;
```

[csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L274–L279](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L274-L279) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
      int8_t *sQ_local = sQ + fq * 64 * head_dim;
      wgmma::wgmma_s8s8s32<CTA_K, 0, head_dim>(RS[fq], sQ_local, sK);
#pragma unroll
      for (int k_it = 1; k_it < num_tiles_qk_inner; k_it++)
      {
        wgmma::wgmma_s8s8s32<CTA_K, 1, head_dim>(RS[fq], &sQ_local[k_it*32], &sK[k_it*32]);
```

The signed INT8 matrix product accumulates in INT32 ([csrc/wgmma.cuh, L211–L222](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/wgmma.cuh#L211-L222)). Interior tiles combine both dequantization scales with the base-two softmax scale. The final tile instead multiplies the converted scores by the dequantization factor before masking invalid or future keys and passing them to the same update routine ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L365–L403](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L365-L403), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L407–L439](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L407-L439)). This explains the different placement of the scale on the last iteration.

[csrc/qattn/attn_utils.cuh, L30–L30](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L30-L30) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
#define S_FP8_OFFSET 8.807f
```

[csrc/qattn/attn_utils.cuh, L377–L380](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L377-L380) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
        if constexpr (exp_offset)
        {
          m_temp = fmaf(m_temp, sm_scale, -S_FP8_OFFSET);
        }
```

The kernel converts the original attention scale to base two ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L147–L165](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L147-L165)). Subtracting 8.807 from the new maximum makes the largest exponential approximately `2^8.807 = 447.89`. As the maximum advances, both the previous denominator and the running output are rescaled by the same ratio ([csrc/qattn/attn_utils.cuh, L391–L418](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L391-L418), [csrc/qattn/attn_utils.cuh, L436–L454](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L436-L454)).

[csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L317–L323](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L317-L323) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
        d[fq][0] += (RS_f32[fq][fk][0] + RS_f32[fq][fk][1] + RS_f32[fq][fk][4] + RS_f32[fq][fk][5]);
        d[fq][1] += (RS_f32[fq][fk][2] + RS_f32[fq][fk][3] + RS_f32[fq][fk][6] + RS_f32[fq][fk][7]);
      }
    }

    uint32_t RS_f8[num_tiles_q][num_tiles_pv_inner][4];
    RS_32_to_8<num_tiles_q, num_tiles_k>(RS_f32, RS_f8);
```

The denominator accumulates the shifted FP32 exponentials **before** conversion to FP8. The numerator consumes the rounded FP8 values. Both carry the common factor near 448, so normalization cancels it. Algorithm 1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=6)) instead shows scaling the numerator and dividing the final result by 448. Searching the output epilogue alone would miss how the implementation realizes this scale.

## 5. Find the two accumulator lifetimes

**Main body.** Section 3.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=6)) reports an effective 13-bit mantissa in the nominal FP32 accumulator of the FP8 instruction. It limits the scope of that accumulation by computing a tile result and adding it separately to a persistent FP32 output.

[csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L328–L333](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L328-L333) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
    float RO_temp[num_tiles_q][num_tiles_v][8];
    wgmma::warpgroup_arrive();
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
      wgmma::wgmma_f8f8f32<head_dim, 0, CTA_K>(RO_temp[fq], RS_f8[fq][0], &sV[0]);
```

[csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L351–L354](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L351-L354) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```cpp
        for (uint32_t k = 0; k < 8; k++)
        {
          RO[fq][fv][k] += RO_temp[fq][fv][k];
        }
```

The first warp-group product initializes `RO_temp` and later products extend it over 32-token slices of the 128-token tile. A synchronization precedes the ordinary addition to `RO` ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L145–L165](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L145-L165), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L328–L356](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L328-L356), [csrc/wgmma.cuh, L157–L164](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/wgmma.cuh#L157-L164), [csrc/wgmma.cuh, L181–L188](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/wgmma.cuh#L181-L188)). The final tile repeats the same separation ([csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L453–L490](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L453-L490)). The explicit FP32 arrays show where the two lifetimes separate. The effective hardware precision reported by the authors requires a numerical experiment to confirm.

The epilogue reduces row sums across lanes, divides each output by its denominator, multiplies by the channel scale of V and stores FP16 or BF16 values ([csrc/qattn/attn_utils.cuh, L724–L752](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L724-L752), [csrc/qattn/attn_utils.cuh, L756–L774](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/attn_utils.cuh#L756-L774), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L490–L514](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L490-L514), [csrc/qattn/qk_int_sv_f8_cuda_sm90.cu, L517–L550](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm90.cu#L517-L550)). There is no persistent model conversion or low-bit checkpoint on this inference path.

## 6. Identify what the benchmark times

**Main body.** Section 4.2 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=8)) compares attention kernels. Section 4.3 and Table 8 ([p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=9)) separately report generation latency and time to first token. The benchmark README gives an explicit Hopper command.

[bench/README.md, L27–L27](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/bench/README.md#L27-L27) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```bash
python bench_qk_int8_pv_fp8_cuda_sm90.py --pv_accum_dtype fp32+fp32 --quant_gran per_thread
```

[bench/bench_qk_int8_pv_fp8_cuda_sm90.py, L26–L28](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/bench/bench_qk_int8_pv_fp8_cuda_sm90.py#L26-L28) · commit `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`

```python
kernel = qattn.qk_int8_sv_f8_accum_f32_attn_inst_buf

_qk_quant_gran = 3 if args.quant_gran == 'per_thread' else 2
```

The command overrides the parser's `per_warp` default ([bench/bench_qk_int8_pv_fp8_cuda_sm90.py, L6–L18](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/bench/bench_qk_int8_pv_fp8_cuda_sm90.py#L6-L18)). It directly times the extension variant that omits fused V scaling. The script generates INT8 Q/K, independent random scale arrays and FP8 V before the timer. It warms up five times and requests 100 repetitions for both noncausal and causal cases ([bench/bench_qk_int8_pv_fp8_cuda_sm90.py, L30–L54](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/bench/bench_qk_int8_pv_fp8_cuda_sm90.py#L30-L54), [bench/bench_qk_int8_pv_fp8_cuda_sm90.py, L57–L81](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/bench/bench_qk_int8_pv_fp8_cuda_sm90.py#L57-L81)). It therefore omits mean reduction, input quantization, the wrapper's V preparation and the rest of the model. This measurement cannot by itself reproduce Table 8 or the relative accuracy of the two bit widths.

**Verification limits.** The trace checks the pinned Python, Triton and CUDA sources against the manuscript. Tile counts and scaling identities follow from the code. No GPU kernels were compiled, no downloaded code was executed and no timing, hardware precision or model-quality result was independently measured.
