# Attn-QAT | Follow the Blackwell FP4 forward pass and locate the training boundary

**Peiyuan Zhang, Matthew Noto, Wenxuan Tan, Chengquan Jiang, Will Lin, Wei Zhou and Hao Zhang.** *Attn-QAT: 4-Bit Attention With Quantization-Aware Training*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf)

**Partial release.** [hao-ai-lab/flash-attention-fp4 at `c206aa7e34e93a06c73d94c710ed87cde13f21f0`](https://github.com/hao-ai-lab/flash-attention-fp4/tree/c206aa7e34e93a06c73d94c710ed87cde13f21f0) is checked out at `ptq/codebases/git-clones/hao-ai-lab/flash-attention-fp4/HEAD`. [The fork identifies its contribution](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/README.md#L1-L7) as the CuTe DSL implementation of FlashAttention-4 on datacenter Blackwell GPUs. This corresponds to [§2.5, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=5). The paper separately describes Triton training kernels, a 5090 inference implementation and a vLLM evaluation modification in [§2.4, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=4). Only the datacenter inference path can be traced end to end here. The fork's ordinary backward code provides a useful check on exactly which training operations are missing.

## 1. Separate the three algorithms in the paper

[§2.1, Eqs. (1)–(3), p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=2) defines the NVFP4 quantizer. A block of 16 values shares an E4M3 scale derived from its largest absolute value divided by six. The values are rounded to the FP4 grid and the scale participates in the matrix multiplication.

* **Inference.** [Algorithm 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=3) quantizes Q, K and V. Each tile computes scaled scores, updates the row maximum and accumulates the sum of the *unrounded* exponentials. The value product uses a quantized copy of the exponentials. The final output divides the accumulated numerator by the row sum.
* **Training forward.** [§§2.2–2.3, Eqs. (6)–(7) and Algorithm 2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=3) use fake quantization and a straight-through gradient. The value operand is fake-quantized in both products. In addition to the model output `O`, which uses rounded probabilities, the training kernel forms a second output `O′` with the high-precision probabilities.
* **Training backward.** [Algorithm 3 and Eqs. (8)–(9), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=4) recompute probabilities from scores and log-sum-exp. Rounded probabilities enter `dV`. Unrounded probabilities multiply the softmax derivative. Its row reduction must use `rowsum(dO ⊙ O′)` because `O′` is the product of unrounded probabilities and the same fake-quantized V used in `dP`. Substituting the ordinary low-precision output changes that identity.

## 2. Prepare operands for the fully FP4 variant

[The benchmark commands](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/README.md#L157-L164) show several mixed choices. [The parser](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L1048-L1067) defaults to NVFP4 for QK and **BF16 for PV**. To trace Algorithm 1, the relevant arguments are `--qk_mode nvfp4 --pv_mode fp4`. The default is noncausal. The following branch selects the QK data and scale types.

[flash_attn/cute/benchmarks/bench_fp4.py, L1079–L1082](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L1079-L1082) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
    if args.qk_mode == "nvfp4":
        ab_dtype = cutlass.Float4E2M1FN
        sf_dtype = cutlass.Float8E4M3FN
        sf_vec_size = 16
```


## 5. Overlap scale transfers and finish the output

**Main body.** [§2.5, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=5) describes overlapping tensor memory for scores and scales. The older score slot can host the other stage's QK scales. [The source retains this reversed placement](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L1700-L1716) but also has a second layout, [enabled by default when eligible](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L339-L351).

[flash_attn/cute/flash_fwd_sm100_fp4.py, L495–L508](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L495-L508) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        self.decouple_sp = (
            self._decouple_sp_env
            and self.q_stage == 2
            and self.quant_qk
            and self.v_dtype.width <= 8
            and self.n_block_size == 128
            and self.m_block_size == 128
            and self.head_dim_v_padded == 128
            and self.head_dim_padded == 128
            and not self.s0_s1_barrier
            and no_block_sparsity
            and self.sfqk_tmem_slot == "s"
            and not self.fp4_pv_quant_store_pipeline
        )
```

For the dense, unsplit, 128-wide FP4 example with [128 × 128 tiles](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L218-L227) and [two Q stages](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L163-L168), [the alternate layout](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L509-L529) shares the score location between stages and reserves separate locations for probabilities and scales. The exact storage schedule therefore depends on shape and mode.

[The pipelined loop](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L2611-L2648) issues the next score multiplication, signals its completion and waits for the probability and output-rescaling barrier. [The P and V scales are copied before the value product](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L2653-L2658).

[flash_attn/cute/flash_fwd_sm100_fp4.py, L2659–L2664](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L2659-L2664) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
                            gemm_Pi[stage](
                                tCrB=tOrVi,
                                sB=sV[None, None, None, Vi_index],
                                zero_init=not O_should_accumulate,
                                mbar_ptr=mbar_ptr + self.mbar_P_full_2_offset + stage,
                                mbar_phase=P_full_O_rescaled_phase,
```

[The correction workers](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L4249-L4268) rescale earlier output when the maximum changes. [The epilogue](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L4314-L4337) applies the reciprocal row sum and V descale to the accumulated result.

**Log-sum-exp caveat.** [Algorithm 1, line 15, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=3) also specifies `L`. The interface [allocates it only if a gradient or an explicit return is requested](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L469-L497). For a plain inference benchmark it can be absent. When requested, [the stored row statistics](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3228-L3233) feed [the LSE calculation](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L4413-L4435). That expression explicitly removes a log offset only for unscaled FP8 PV. For fully scaled NVFP4, the earlier factor of six would add `ln(6)` to a conventional LSE unless compensated elsewhere. This is a source-level concern for reusing the statistic, unverified numerically. The normalized output does not require that offset subtraction.

## 6. Check the training boundary against the actual backward call

[flash_attn/cute/interface.py, L1675–L1680](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1675-L1680) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        return out, lse
```

[The backward wrapper](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1682-L1696) recovers those five tensors. There is no separately saved high-precision `O′` from Algorithm 2 or scale-tensor input to that backward call. [The ordinary backward checks](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1181-L1196) also constrain its inputs.

[flash_attn/cute/interface.py, L1186–L1189](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1186-L1189) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
    assert q.dtype in [torch.float16, torch.bfloat16], "inputs must be float16 or bfloat16"
    assert q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype, (
        "inputs must have the same dtype"
    )
```

[The preprocessor invocation](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1311-L1339) passes the same output and its gradient into the row reduction.

[flash_attn/cute/flash_bwd_preprocess.py, L318–L325](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_bwd_preprocess.py#L318-L325) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
            pdpsum = (tOrO.load().to(Float32) * tOrdO.load().to(Float32)).reduce(
                cute.ReductionOp.ADD, init_val=0.0, reduction_profile=(0, None, 1)
            )
            threads_per_row = gmem_tiled_copy_O.layout_src_tv_tiled[0].shape[0]
            assert cute.arch.WARP_SIZE % threads_per_row == 0
            pdpsum = utils.warp_reduce(pdpsum, operator.add, width=threads_per_row)
            PdP_sum = cute.make_rmem_tensor(cute.size(tOrO, mode=[1]), Float32)
            PdP_sum.store(pdpsum)
```

This computes the ordinary FlashAttention inner product with `O`. [The SM100 backward path](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_bwd_sm100.py#L3127-L3143) exponentiates recomputed scores and converts to a 16-bit tile. [The derivative step](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_bwd_sm100.py#L3185-L3193) subtracts the saved row reduction and multiplies by the probability. Neither the additional output required by Eq. (9) nor the fake NVFP4 rounding of recomputed probabilities for `dV` in Algorithm 3 is established by that code. The 16-bit input check alone would be compatible with fake quantization. The missing intermediate and recomputation steps are decisive.

**What the available checks measure.** The benchmark [times a call on already prepared low-precision inputs](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L892-L914), [builds a BF16 reference](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L943-L969) and [compares cosine similarity and absolute errors](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L1006-L1028). Input preparation is outside the timed call. [The paged KV interface](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L275-L293) requires 128-token pages for block scales. [The paged tests](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/tests/cute/test_flash_attn_paged_fp4.py#L127-L153) compare paged and contiguous forward outputs, including partially used pages. These checks do not exercise the C4 continued pretraining or supervised tuning in [§3.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=5). No kernel, training run or throughput comparison was executed for this walkthrough.

[The benchmark](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L751-L777) seeds random generation and tests several shapes. [The NVFP4 branch](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L801-L831) uses [synthetic FP32 reference tensors and an external FlashInfer quantizer](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L555-L576). It starts by converting each Q or K input to the generation dtype, normally BF16.

[flash_attn/cute/benchmarks/bench_fp4.py, L579–L588](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L579-L588) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        t2d = ref.to(dtype_gen).reshape(batch_ * seqlen_, nheads_ * headdim_)
        one = torch.ones(1, device=device, dtype=torch.float32)
        fp4_data, sf_data = nvfp4_quantize(
            t2d, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False
        )
        fp4 = (
            fp4_data.reshape(batch_, seqlen_, nheads_, headdim_ // 2)
            .view(torch.uint8)
            .view(torch.float4_e2m1fn_x2)
        )
```

[Scale layout conversion](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L589-L600) reorganizes the returned 128 × 4 layout by head and scale group. Q and K are packed along the head dimension. For PV the reduction dimension is the sequence, so [the V branch](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L602-L629) transposes before packing.

[flash_attn/cute/benchmarks/bench_fp4.py, L606–L611](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L606-L611) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        v_bf16 = v_ref.to(dtype_gen)
        v_km = v_bf16.permute(0, 2, 3, 1).contiguous().reshape(batch * nheads_kv * headdim_v, seqlen_k)
        one = torch.ones(1, device=device, dtype=torch.float32)
        v_fp4_data, v_sf_data = nvfp4_quantize(
            v_km, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False
        )
```

This gives Q/K storage shaped `(batch, sequence, heads, d/2)` and V storage shaped `(batch, heads, d_v, sequence/2)`. [The interface checks the latter](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L303-L318) and [the kernel requires that the reduced dimension be contiguous](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L660-L678). No Q/K mean subtraction or additive score correction of the kind in [Eqs. (4)–(5), pp. 2–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=2) appears in this preparation. Exact input rounding inside the imported FlashInfer function is outside the pinned source.

## 3. Dispatch the two matrix products independently

[flash_attn/cute/benchmarks/bench_fp4.py, L917–L926](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L917-L926) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
            fp4_out = flash_attn_func_python(
                q_fp4,
                k_fp4,
                v_tensor,
                causal=causal,
                window_size=window_size,
                mSFQ=q_sf,
                mSFK=k_sf,
                mSFV=v_sf,
            )
```

[The public wrapper](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1784-L1822) passes all three scale tensors through [the autograd entry point](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1653-L1674). For PyTorch FP4 pairs [the logical head dimension is twice the packed width](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L263-L267). This is the dimension used for [the default score multiplier `1/√d` and the block-scaled output type, BF16](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L439-L461). [The pointers](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L700-L728) recover the logical extents, while [the scale type](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L749-L770) determines whether a group spans 16 or 32 values.

[The compute capability 10 branch](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L853-L900) selects the specialized forward class. [The dispatch](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/interface.py#L1053-L1067) passes scales and logical shapes to the compiled function.

[flash_attn/cute/flash_fwd_sm100_fp4.py, L613–L619](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L613-L619) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        self.quant_qk = const_expr(mSFQ is not None)
        self.quant_pv = const_expr(mSFV is not None)
        if const_expr(mSFV is not None and self.v_dtype == Float8E4M3FN):
            assert self.fp4_pv_log2_quant and not self.fp4_pv_quant_store_pipeline, (
                "MXFP8 PV requires the log-domain quant path"
            )
        assert not (not self.quant_qk and self.quant_pv)
```

The flags describe **block-scaled** multiplication. Supplying V scales requires block-scaled QK. Leaving V scales absent permits either ordinary BF16 PV or [an FP8 V cast](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/benchmarks/bench_fp4.py#L652-L659), as discussed in [§2.5, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=5). [The builders](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L723-L764) choose the two MMA operations separately. The fully FP4 case binds [Q and K scales to the score product](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L2420-L2433) and [P and V scales to value accumulation](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L2446-L2457).

[flash_attn/cute/blackwell_helpers.py, L1180–L1187](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/blackwell_helpers.py#L1180-L1187) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
def _mma_inst_kind(op: cute.nvgpu.tcgen05.mma.MmaOp) -> str:
    if hasattr(op, "sf_dtype"):
        if op.a_dtype is cutlass.Float4E2M1FN:
            return "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
        return "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X"
    if _is_pure_fp8_mma(op):
        return "tcgen05.mma.cta_group::1.kind::f8f6f4"
    return "tcgen05.mma.cta_group::1.kind::f16"
```

The operation selector distinguishes native scaled FP4, scaled FP8, ordinary FP8 and 16-bit products. The FP4 case therefore reaches an actual Blackwell matrix instruction in this implementation.

## 4. Update softmax statistics and quantize the probability tile

**Main body.** [Algorithm 1, lines 8–13, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26eq/zhang26eq.pdf#page=3) keeps the running maximum and denominator separate from the low-precision numerator. The [mask and maximum update](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3907-L3931) chooses a hardware reduction when usable and otherwise reduces the masked scores. [The hardware path](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/softmax.py#L207-L239) and the ordinary path both compute a correction for earlier tiles.

[flash_attn/cute/softmax.py, L248–L252](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/softmax.py#L248-L252) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
            row_max_old = self.row_max[0]
            row_max_new = self._compute_row_max(acc_S_row, init_val=row_max_old)
            row_max_safe = row_max_new if row_max_new != -cutlass.Float32.inf else 0.0
            acc_scale_ = (row_max_old - row_max_safe) * self.scale_log2
            acc_scale = cute.arch.exp2(acc_scale_)
```

[The FP4 PV configuration](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3055-L3081) sets the rescale threshold to zero and adds `log₂(6)` in [the base-two exponent argument](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/softmax.py#L271-L285). Thus the largest shifted exponential is six. A common factor in numerator and denominator cancels when normalizing the output. This use of the FP4 dynamic range is distinct from centering Q and K.

[Architecture-specific settings](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L72-L95), [the head-size lookup](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L258-L264) and [environment overrides](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L297-L330) determine which implementation handles this tile.

[flash_attn/cute/flash_fwd_sm100_fp4.py, L3954–L3958](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3954-L3958) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
            fp4_log2_active = const_expr(
                self.fp4_pv_log2_quant
                and not self.force_e2e
                and not self.fp4_pv_quant_store_pipeline
            )
```

For a 128-wide head with ordinary settings the SM100 configuration enables `force_e2e`. It [exponentiates and updates the row sum first](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3959-L3968), then [chooses the direct group quantizer](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3993-L4010). [That routine](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3317-L3335) takes the maximum of each nonnegative group, divides by six and protects the reciprocal against zero.

[flash_attn/cute/flash_fwd_sm100_fp4.py, L3324–L3330](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3324-L3330) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        for g in cutlass.range_constexpr(num_groups):
            # 1. Group max (reduction over sf_vec_size elements)
            gmax = softmax._compute_row_max(acc_S_frag[None, g].load()) * inv6
            tSrPSF_f32[g] = gmax

            # 2. Scale by 1/gmax
            inv_gmax = Float32(1.0) / cute.arch.fmax(gmax, 1e-20)
```

For SM103 the same head size defaults to the log-domain branch. [The group calculation](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3451-L3495) determines a log scale from the group maximum minus `log₂(6)`, flooring the maximum at −100. [Subtracting the bias before exponentiation](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3365-L3378) produces the values normalized by that scale.

[flash_attn/cute/flash_fwd_sm100_fp4.py, L3504–L3515](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3504-L3515) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        row_sum_acc = Float32(0.0)
        for g in cutlass.range_constexpr(num_groups):
            self._q_bias_pass(acc_S_frag, g, biases[g])
            self._q_exp2_pass(acc_S_frag, g)
            row_sum_acc += sfs[g] * softmax._compute_row_sum(acc_S_frag[None, g].load())
            self._q_pack_pass(acc_S_frag, tSrP_frag, g)

        # row_sum update with the same rescale semantics as update_row_sum
        if const_expr(is_first):
            softmax.row_sum[0] = row_sum_acc
        else:
            softmax.row_sum[0] = softmax.row_sum[0] * acc_scale + row_sum_acc
```

The sum uses floating-point scale times floating-point group sum before packing, and propagates the previous denominator with the tile correction. [E4M3 scale packing](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3400-L3417) and [the FP4 data conversion](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/flash_fwd_sm100_fp4.py#L3381-L3390) feed the lower-precision value product. The conversion below packs eight scalar inputs per 32-bit word.

[flash_attn/cute/blackwell_helpers.py, L1655–L1659](https://github.com/hao-ai-lab/flash-attention-fp4/blob/c206aa7e34e93a06c73d94c710ed87cde13f21f0/flash_attn/cute/blackwell_helpers.py#L1655-L1659) · commit `c206aa7e34e93a06c73d94c710ed87cde13f21f0`

```python
        "cvt.rn.satfinite.e2m1x2.f32   byte0, $2, $1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, $4, $3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, $6, $5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, $8, $7;\n\t"
        "mov.b32 $0, {byte0, byte1, byte2, byte3};\n\t"
```
