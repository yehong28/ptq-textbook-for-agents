# 207 · NestedFP: High-Performance, Memory-Efficient Dual-Precision Floating Point Support for LLMs

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf) · [SNU-ARC/NestedFP at `3caed83ef6c3c80ae93cc10ab43450201db70df0`](https://github.com/SNU-ARC/NestedFP/tree/3caed83ef6c3c80ae93cc10ab43450201db70df0)

## One stored weight, two ways to multiply

[Sections 3.2–3.3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=4) ask whether a server can change arithmetic precision as its workload changes while keeping one copy of each weight. NestedFP exploits the unused high exponent bit of sufficiently small binary16 weights. Two bytes per eligible weight suffice. One byte is a usable E4M3 value. The other preserves the information required to recover the original half. The second byte is a bit string even though the storage tensor has an FP8 dtype.

The first decision in the release is whether the server actually selects this method. The option `--quantization nestedfp` in [README.md L177–184](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/README.md#L177-L184) reaches the engine through [scripts/vllm_simple_server.py L24–27](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/scripts/vllm_simple_server.py#L24-L27) and [scripts/vllm_simple_server.py L97–98](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/scripts/vllm_simple_server.py#L97-L98). The server sets the dtype to float16 ([scripts/vllm_simple_server.py L69–72](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/scripts/vllm_simple_server.py#L69-L72)). This matters because the converter interprets the data pointer as half precision ([nestedfp/weight_handle.cu L63–76](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/weight_handle.cu#L63-L76)). The configuration advertises both half and bfloat16 at [vllm/vllm/model_executor/layers/quantization/nestedfp.py L49–51](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L49-L51). That declaration alone is insufficient to establish a correct split for bfloat16 storage.

[vllm/vllm/model_executor/layers/quantization/nestedfp.py L68–72](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L68-L72)

```python
        if "lm_head" in prefix:
            return None
        if isinstance(layer, LinearBase):
          return NestedFPLinearMethod(self)
        return None
```

The method applies to linear layers and excludes the named output head. Its forward method asserts that no fused bias was passed ([vllm/vllm/model_executor/layers/quantization/nestedfp.py L112–121](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L112-L121)). The following trace concerns that bias-free route.

## When the loader decides to split

For a projection assembled from several output partitions the helper waits for its load count to reach the number of component sizes ([vllm/vllm/model_executor/layers/linear.py L284–289](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/linear.py#L284-L289), [vllm/vllm/model_executor/layers/linear.py L742–748](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/linear.py#L742-L748)). Another loader copies the supplied weight and invokes the split directly ([vllm/vllm/model_executor/layers/linear.py L1316–1321](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/linear.py#L1316-L1321)). Both enter the same eligibility check.

[vllm/vllm/model_executor/layers/linear.py L262–272](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/linear.py#L262-L272)

```python
    def divide_fp16(self, param: Parameter, param_data: torch.Tensor):
        TH = 1.8192

        exceeds_threshold = (param_data.abs() > TH).any().item()
        NestedFPGlobalState.increase_total_count()

        if not exceeds_threshold:
            NestedFPGlobalState.increase_load_count()
            upper_part = torch.empty_like(param_data, dtype=torch.float8_e4m3fn)
            lower_part = torch.empty_like(param_data, dtype=torch.float8_e4m3fn)
            cutlass.divide_fp16(param_data, upper_part, lower_part)
```

[Section 4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=6) retains an entire layer in FP16 when any magnitude exceeds 1.75. The release sets the threshold to 1.8192 and applies the test to the actual tensor passed to this loader. A weight of 1.8125 would disqualify a layer by the paper's rule and still allow a split here if every other magnitude is smaller. In partitioned execution the scope of the check is the supplied parameter data.

[vllm/vllm/model_executor/layers/linear.py L273–282](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/linear.py#L273-L282)

```python
            del param_data
            param.data = torch.tensor([], dtype=param.data.dtype, device=param.data.device)
            # Store the split weights as attributes of the parameter
            setattr(param, "upper_part", upper_part)
            setattr(param, "lower_part", lower_part)
            print(f"Weight successfully split into upper and lower parts. Divide Count : {NestedFPGlobalState.get_load_count()} / {NestedFPGlobalState.get_total_count()}")
            self.quant_method.is_nestedfp_enabled = True
        else:
            print("Weight exceeds threshold, not splitting.")
            self.quant_method.is_nestedfp_enabled = False
```

On success the original parameter data is replaced by an empty tensor. Its attributes now hold two equally shaped arrays of one-byte elements. Otherwise the original tensor remains available and the local flag disables both custom routes. The two-byte count covers the persistent weight payload. The loader allocates the destination arrays before dropping the original storage, so that count is insufficient to estimate peak conversion memory.

## Why the bytes overlap

The offline step in [Figure 4a, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=5) copies the sign and four exponent bits. Three mantissa bits remain in the upper byte. Only seven more are needed to complete the ten-bit half mantissa, yet the lower fragment stores eight.

[nestedfp/weight_handle.cu L9–17](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/weight_handle.cu#L9-L17)

```cuda
        uint16_t a = S[tid].raw();
        uint8_t b = a & 0xff;
        D2[tid] = cutlass::float_e4m3_t::bitcast(b);

        uint8_t s = (a >> 15) & 0x1;
        uint8_t e = (a >> 10) & 0xf;
        uint8_t m1 = (a >> 7) & 0x7;
        uint8_t m2 = a & 0x7f;
        uint8_t c = (s << 7) | (e << 3) | (m1 << 0);
```

The extra bit is an unrounded copy of the last retained mantissa bit. The half exponent's discarded high bit must be zero. The remaining seven low bits determine rounding.

[nestedfp/weight_handle.cu L19–27](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/weight_handle.cu#L19-L27)

```cuda
	assert(((a >> 14) & 0x1) == 0);

        if (e == 15 && m1 == 6) {
                D1[tid] = cutlass::float_e4m3_t::bitcast(c);
                return;
        }

        if ((m2 > 64) || ((m2 == 64) && ((m1 & 0x1) == 1))) D1[tid] = cutlass::float_e4m3_t::bitcast(c + 1);
        else D1[tid] = cutlass::float_e4m3_t::bitcast(c);
```

A tail of 64 is a tie. The high field increments only when its retained mantissa is odd. A larger tail normally increments unconditionally and may carry into the exponent. The early return prevents the largest finite E4M3 magnitude, exponent 15 with trailing field six, from becoming the reserved pattern with field seven. This explains how the looser loader cutoff can still produce a finite upper byte. For example, 1.81640625 has retained field six and tail 68. It takes the cap. Its low byte still retains the original information.

The fixed power-of-two scale in [§4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=6) follows from the exponent biases. The same normal exponent field decodes with bias 7 in E4M3 and 15 in binary16. The ratio is $2^8=256$. Thus an upper byte representing 448 corresponds to 1.75 on the original scale. The extra accepted range can saturate to that value when using just the upper bytes.

## Recovering the original bits in registers

The scalar merge checks whether the rounding increment changed the overlapping bit, as described in [Figure 4b, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=6).

[nestedfp/weight_handle.cu L34–40](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/weight_handle.cu#L34-L40)

```cuda
        uint8_t a = S1[tid].raw();
        uint8_t b = S2[tid].raw();
        uint8_t s = a & 0x80;
        uint8_t sub = (a & 0x1) ^ (b >> 7);
        uint8_t e_ = ((a - sub) >> 1) & 0x3f;
        
        D[tid] = cutlass::half_t::bitcast(((s | e_) << 8) | b);
```

[Algorithm 1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=7) has a different-looking subtraction. The packed helper recasts groups of four elements as 32-bit words ([cutlass/include/cute/algorithm/tensor_algorithms.hpp L166–181](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/cutlass/include/cute/algorithm/tensor_algorithms.hpp#L166-L181)).

[cutlass/include/cute/algorithm/tensor_algorithms.hpp L185–193](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/cutlass/include/cute/algorithm/tensor_algorithms.hpp#L185-L193)

```python
    uint32_t a = t1(i);
    uint32_t b = t2(i);
    uint32_t s = a & 0x80808080;
    uint32_t sub = (b & 0x80808080) >> 7;
    t1(i) = (((a - sub) >> 1) & 0x3f3f3f3f) | s;
    uint32_t c = __byte_perm(t1(i), t2(i), 0x1504);
    uint32_t d = __byte_perm(t1(i), t2(i), 0x3726);
    t3((B/2)*i) = c;
    t3((B/2)*i+1) = d;
```

To see why no explicit XOR is needed, write the original unsigned high field as $2h+b$, where $b$ is the stored overlap bit. After rounding, its value is $2h+b+c$ for $c$ equal to zero or one. The scalar helper identifies $c$ and subtracts it. The packed helper subtracts $b$, leaving $2h+c$. Either way the shift right by one gives $h$. Subtracting $b$ never requires borrowing from an adjacent lane because a lane with $b=1$ started with at least one. The mask discards cross-byte shift contamination, and the separate sign mask restores each sign. The byte permutations then interleave recovered high bytes with untouched low bytes.

The [independent bit check](checks.py) enumerates all 32,400 finite signed half patterns up to and including the half-rounded threshold `0x3f47`, counting both zeros. Both reconstructions recover every original pattern. This set contains 142 signed patterns above 1.75 and 14 for which the cap suppresses an increment. The counts assume comparison against the half-rounded threshold. Comparing against the literal in higher precision would exclude the two signed endpoints. This is a check of bit arithmetic, independent of GPU scheduling.

The FP16 dispatch passes both arrays and the activation to the selected kernel ([vllm/vllm/model_executor/layers/quantization/nestedfp.py L195–203](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L195-L203), [vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py L603–615](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py#L603-L615)). One available three-stage collective illustrates [§4.2, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/42215a7453772c9cd277c7e75a2b2387-Paper-Conference.pdf#page=7).

[cutlass/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_custom_3_stage.hpp L661–670](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/cutlass/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_custom_3_stage.hpp#L661-L670)

```python
      for (int k_block = 0; k_block < size<2>(tCrB) - 1; ++k_block) {
        if (k_block < size<2>(tCrB) - 2) {
          copy(smem_tiled_copy_A2, tCsA_copy_view2(_,_,k_block + 2,read_stage), tCrA_copy_view2(_,_,k_block + 2));
          copy(smem_tiled_copy_A3, tCsA_copy_view3(_,_,k_block + 2,read_stage), tCrA_copy_view3(_,_,k_block + 2));
        }
        cute::transform2(tCrA2(_,_,k_block + 1), tCrA3(_,_,k_block + 1), tmp(_,_,k_block + 1));
        
        warpgroup_arrive();
        cute::gemm(tiled_mma, tmp(_,_,k_block), tCrB(_,_,k_block,read_stage), accum);
        warpgroup_commit_batch();        
```

The load looks ahead by two blocks, reconstruction by one and the current matrix product consumes the preceding reconstruction. Several specializations are included at [cutlass/include/cutlass/gemm/collective/collective_mma.hpp L51–56](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/cutlass/include/cutlass/gemm/collective/collective_mma.hpp#L51-L56). The illustrated loop explains the overlap without asserting that every tile shape selects that specialization.

## The other route uses two distinct scale corrections

FP8 mode uses the stable activation conversion at [vllm/vllm/model_executor/layers/quantization/nestedfp.py L151–165](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L151-L165). On matrix inputs the last-axis absolute maximum is computed separately for each row and floored at $10^{-5}$. The percentile converter in [vllm/vllm/model_executor/layers/quantization/nestedfp.py L123–149](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L123-L149) is a different helper.

[vllm/vllm/model_executor/layers/quantization/nestedfp.py L167–171](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L167-L171)

```python
                # Conservative scaling
                scale = (finfo.max * 0.7) / x_abs_max
                
                # Scale 범위 강제 제한
                scale = torch.clamp(scale, min=0.1, max=50.0)
```

[vllm/vllm/model_executor/layers/quantization/nestedfp.py L179–183](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L179-L183)

```python
            x_scl_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)
            x8 = x_scl_sat.to(dtype)
            scale_factor = scale.reciprocal().to(x.dtype)
            
            return x8, scale_factor
```

For an input row peaking at one, $0.7\times448$ would give 313.6. The upper scale limit reduces that to 50. An input peak of 32 instead gives 9.8. Inputs are clamped before conversion. One inverse scale per row is retained for the output.

[vllm/vllm/model_executor/layers/quantization/nestedfp.py L186–194](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L186-L194)

```python
        if current_fp8_mode:
            if current_nestedfp_enabled:
                x8, scale_factor = fp16_to_fp8_stable(x)
                M = x8.shape[0]
                N = layer.weight.upper_part.shape[0]
                K = layer.weight.upper_part.shape[1]
                return (torch.ops.nestedfp.fp8_custom(M, N, K, layer.weight.upper_part, x8)) * scale_factor
            else:
                return F.linear(x, layer.weight, bias)
```

For example, a $4096\times4096$ projection with 32 input rows selects `fp8_5` through the first matching upper bound ([vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py L716–722](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py#L716-L722), [vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py L933–941](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py#L933-L941)). This maps to the specialization at [vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py L654–660](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py#L654-L660). The activation inverse does not undo the weight exponent shift. The kernel epilogue does that separately.

[nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu L128–129](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu#L128-L129)

```cuda
    constexpr float kAlpha = 0.00390625f;   // 1/256
    constexpr float kBeta  = 0.f;
```

The epilogue receives those constants at [nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu L140–142](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu#L140-L142). Its output is column-major half precision ([nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu L38–46](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/nestedfp/cutlass_tma_warp_specialized_fp8_kernel.cu#L38-L46)), viewed in the linear layer's input-row order at [vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py L948–953](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/utils/nestedfp_utils.py#L948-L953). The Python multiplication then removes activation scaling. The order introduces an intermediate half-precision result before the per-row correction.

## When the precision can change

[vllm/vllm/model_executor/layers/quantization/nestedfp.py L90–95](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/model_executor/layers/quantization/nestedfp.py#L90-L95)

```python
        self.is_nestedfp_enabled = True # Set to False if weight condition is not satisfied
        NestedFPGlobalState.set_nestedfp_mode(True)
        # Set NestedFP FP8 mode (For accuracy evaluation)
        NestedFPGlobalState.set_fp8_mode(True)
        # Set NestedFP FP16 mode (For throughput evaluation)
        #NestedFPGlobalState.set_fp8_mode(False)
```

[vllm/vllm/v1/core/sched/scheduler.py L444–451](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/vllm/vllm/v1/core/sched/scheduler.py#L444-L451)

```python
        #### Dynamic Switching between FP8 <-> FP16 based on load condition.
        #token_budget_half = self.max_num_scheduled_tokens // 2
        #use_fp8_mode = total_num_scheduled_tokens > token_budget_half
        #NestedFPGlobalState.set_modes(use_nestedfp = True, use_fp8 = use_fp8_mode)

        # Get the current modes
        current_nestedfp_enabled = NestedFPGlobalState.get_nestedfp_mode()
        current_fp8_mode = NestedFPGlobalState.get_fp8_mode()
```

The checked-in constructor selects FP8 and the scheduler reads the global state. The load-dependent update is commented out. The mode table at [README.md L44–54](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/README.md#L44-L54) requires source changes to select the dynamic experiment. If enabled, the shown rule compares scheduled tokens strictly against half the maximum. A 2,048-token budget therefore changes mode above 1,024 and stays on the FP16 side at equality. The dynamic server example at [README.md L202–220](https://github.com/SNU-ARC/NestedFP/blob/3caed83ef6c3c80ae93cc10ab43450201db70df0/README.md#L202-L220) sets that budget but leaves the quantization option out of its command block. The option is documented immediately below. Changing the budget alone establishes neither the presence of split weights nor an active automatic switch.
