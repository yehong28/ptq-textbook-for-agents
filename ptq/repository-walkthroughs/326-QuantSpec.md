# QuantSpec | What does the verifier recover from a four-bit draft?

**Rishabh Tiwari, Haocheng Xi, Aditya Tomar, Coleman Hooper, Sehoon Kim, Maxwell Horton, Mahyar Najibi, Michael W. Mahoney, Kurt Keutzer and Amir Gholami.** *QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf)

**Release.** [SqueezeAILab/QuantSpec at `661366739d89c14269c6204dddcb164727e8be7b`](https://github.com/SqueezeAILab/QuantSpec/tree/661366739d89c14269c6204dddcb164727e8be7b) is checked out at `ptq/codebases/git-clones/SqueezeAILab/QuantSpec/HEAD`. The release has one model and one history. Drafting reads a coarse approximation of the old cache. Verification adds a signed residual and replaces tentative recent states. This trace also checks how far that recent buffer can grow.

## 1. Separate the draft weights from the cache precision

**Main body.** [§§4.1–4.2, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=5) use the same architecture in two modes to reduce the memory traffic of autoregressive proposals. [Figure 3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=6) depicts INT4 draft weights and FP16 target weights. The [two launchers](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/README.md#L60-L70) differ on this point.

[tests/run.sh, L20–L25](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/run.sh#L20-L25) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```bash
    --gamma 6 \
    --B 1 \
    --prefix_len 1024 \
    --gen_len 64 \
    --benchmark \
    --compile
```

The [basic command passes a Marlin path](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/run.sh#L15-L19), but [`--wq` is a separate boolean](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L23-L29). [The benchmark creates one half-precision engine and provides that boolean to its loader](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L63-L78). [The ordinary converted checkpoint](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/convert_hf_checkpoint.py#L158-L163) is augmented with [Marlin weights only when enabled](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/utils.py#L486-L506).

[tests/run_compile.sh, L35–L42](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/run_compile.sh#L35-L42) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```bash
      --gamma $gamma \
      --B 1 \
      --prefix_len $prefix_len \
      --gen_len 90 \
      --printoutput \
      --wq \
      --benchmark \
      --compile
```

The [second launcher varies PG-19 prefix length and fixes γ = 6](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/run_compile.sh#L8-L18). Its 90-token setting follows [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=7). [Three additional feed-forward projections use groups of 128](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L538-L545). Draft attention still calls [the ordinary QKV projection](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L478-L487).

[Engine/model_quantspec.py, L550–L554](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L550-L554) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
    def draft_forward(self, x: Tensor) -> Tensor:
        if self.quantize:
            y = self.w2_quantized(F.silu(self.w1_quantized(x)) * self.w3_quantized(x))
        else:
            y = self.w2(F.silu(self.w1(x)) * self.w3(x))
```

Thus only the second launcher requests the quantized feed-forward branch. Both exercise the same cache hierarchy.

## 2. Split the prompt into a coded prefix and dense suffix

[The data path builds fixed-length batches](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L90-L100). [Encoding clears both length counters](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/backend_quantspec.py#L86-L95). [Each layer owns a cache](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L241-L254). [Prefill rotates Q and K, calls the cache writer and then uses its returned dense tensors](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L452-L470) for [causal FlashAttention](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/utils.py#L266-L270).

[Engine/model_quantspec.py, L130–L135](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L130-L135) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        self.residual_len = cache_kwargs.get("residual_len", 128)
        self.group_size = cache_kwargs.get("group_size", 128)
        self.k_bits = cache_kwargs.get("k_bits", 4)
        self.v_bits = cache_kwargs.get("v_bits", 4)

        residual_cache_shape = (max_batch_size, n_heads, 2*self.residual_len+1, head_dim)
```

[§4.3.2, pp. 6–7 and Figure 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=7) reserve two groups of recent tokens in full precision. Here one half has length 128. The allocation adds one slot to the two halves.

[Engine/model_quantspec.py, L160–L164](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L160-L164) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        prefill_len = k_cache.shape[2]
        assert prefill_len == v_cache.shape[2], "k and v must have the same length in prefill"
        if prefill_len > 2*self.residual_len:
            assert self.residual_len % self.group_size == 0, "Residual length must be divisible by group size"
            to_quant_len = prefill_len-self.residual_len-(prefill_len%self.group_size)
```

For N > 256 the retained count is 128 + (N mod 128). At N = 1,024, 896 positions are encoded and 128 remain dense. [No coding occurs for N ≤ 256](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L180-L183). [The backend separately advances the coded length with the same formula](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/backend_quantspec.py#L131-L137).

[The K call leaves positions on the penultimate axis](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L169-L173). [V transposes positions and channels first](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L175-L179). Because [the quantizer reduces the penultimate dimension](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/quantize/quant_pack_int8toint8_upperlower.py#L12-L30), one K grid describes a channel across 128 positions and one V grid describes a token across 128 coordinates. This matches [Table 3 and §4.3.1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=6).

## 3. Encode the residual on a finer grid

**Main body.** [§4.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=5) first rounds to an unsigned four-bit level, then rounds its signed error. The two streams are constructed from the floating tensor in order.

[kernels/quantize/quant_pack_int8toint8_upperlower.py, L32–L36](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/quantize/quant_pack_int8toint8_upperlower.py#L32-L36) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
	scale = (mx - mn) / (2 ** bit - 1)
	scale_lower = scale / (2 ** bit)
	data_upper = data - mn.unsqueeze(1)
	data_upper.div_(scale.unsqueeze(1))
	data_upper = data_upper.clamp_(0, 2 ** bit - 1).round_().to(torch.int8)
```

[kernels/quantize/quant_pack_int8toint8_upperlower.py, L37–L41](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/quantize/quant_pack_int8toint8_upperlower.py#L37-L41) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
	data_lower = data - (data_upper * scale.unsqueeze(1) + mn.unsqueeze(1))
	data_lower.div_(scale_lower.unsqueeze(1))
	data_lower = data_lower.clamp_(-(2 ** (bit - 1)), 2 ** (bit - 1) - 1).round_().to(torch.int8)

	data_lower = data_lower + 8 # UINT8 to represent, not INT8
```

For minimum m and step s = (max − m)/15, the coarse reconstruction is m + sU. The target adds (s/16)(Lstored − 8). This realizes the [reconstruction identity below Figure 3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=6). It differs from taking two halves of an independently fitted uniform byte with step (max − m)/255. The refinement step here is (max − m)/240. The displayed division has no explicit floor for a constant group.

[Upper and lower streams are packed separately](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/quantize/quant_pack_int8toint8_upperlower.py#L50-L65). [Four packed arrays and their common grid parameters live beside the dense K and V arrays](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L136-L153). The target therefore needs eight payload bits per coded scalar. The draft can use the coarse half without keeping a second cache.

## 4. Propose one token at a time, then verify the entire candidate block

[Prefill seeds element zero of a γ + 1 buffer](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L120-L128). [The model returns argmax IDs](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L307-L326). Each draft call [advances the live length](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/backend_quantspec.py#L69-L83), while the [cache writes at offsets relative to the coded prefix](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L200-L210).

[tests/quantspec_benchmark.py, L142–L143](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L142-L143) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        for i in range(args.gamma):
            tokens_buffer[:,i+1:i+2] = engine.draft_inference(tokens_buffer[:, i].view(-1,1))
```

[Draft attention passes both streams but requests precision four](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L499-L518). The [Triton precision argument is compile-time constant](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py#L27-L32).

[kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py, L114–L117](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py#L114-L117) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        if precision == 8:
            k = (up_k * scale_k + (low_k - 8) * low_scale_k) + min_k
        else:
            k = (up_k * scale_k) + min_k
```

[V makes the same choice](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py#L148-L160). [Lower K](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py#L88-L103) and [lower V loads](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding_stage1.py#L126-L141) appear before the branch. The formula establishes which values affect the result. Confirming removal of unused loads would require inspecting generated instructions.

[tests/quantspec_benchmark.py, L151–L154](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L151-L154) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        engine.cachelens = engine.cachelens - args.gamma

        # Target Verification    
        target_tokens = engine.inference(tokens_buffer)    
```

Restoring the original length lets [the target overwrite the draft suffix with states from its own forward](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L409-L418). [Verification requests precision eight](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L421-L440).

[kernels/flashdecoding/int8_verify_upperlower/int8kv_verify_upperlower_flash_decoding_stage1.py, L173–L176](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_verify_upperlower/int8kv_verify_upperlower_flash_decoding_stage1.py#L173-L176) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        if precision == 8:
            k = (up_k * scale_k + (low_k - 8) * low_scale_k) + min_k
        else:
            k = (up_k * scale_k) + min_k
```

[The V side adds the corresponding residual](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_verify_upperlower/int8kv_verify_upperlower_flash_decoding_stage1.py#L228-L231). [The dense suffix has a separate causal mask for each verification row](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_verify_upperlower/int8kv_verify_upperlower_flash_decoding.py#L97-L118). [Stage two merges attention partials using their log normalizers](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_verify_upperlower/int8kv_verify_upperlower_flash_decoding_stage2.py#L37-L68). One distinction is that [single-query drafting suppresses exactly zero dense logits](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/kernels/flashdecoding/int8_upperlower/int8kv_upperlower_flash_decoding.py#L100-L115). A genuine zero dot product can therefore be suppressed along with unused slots.

## 5. Commit the matching prefix and check the rollover boundary

[tests/quantspec_benchmark.py, L170–L176](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L170-L176) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        draft_tokens = tokens_buffer[:, 1:args.gamma+1]
        flag_accept_matrix = (target_tokens[:, :args.gamma] == draft_tokens)  # shape: (BATCH_SIZE, gamma)
        eot_condition = ((draft_tokens == eot_1) | (draft_tokens == eot_2))  # shape: (BATCH_SIZE, gamma)
        accept_flags_int = (flag_accept_matrix & (~eot_condition)).int()
        accept_flags_cumprod = torch.cumprod(accept_flags_int, dim=1)
        accept_flags_matrix = accept_flags_cumprod.bool()
        accept_nums = accept_flags_matrix.sum(dim=1, keepdim=True) + 1  # shape: (BATCH_SIZE, 1)
```

[Target outputs are also greedy IDs](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L270-L284). Prefix multiplication rejects all later candidates at the first mismatch or excluded end token. The added one counts the already supplied seed. [The driver undoes the full target length increment, copies the accepted prefix and advances by its actual size](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L184-L194).

[tests/quantspec_benchmark.py, L197–L201](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L197-L201) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        indices = accept_nums - 1
        bonus_tokens = target_tokens.gather(1, indices)
        if (bonus_tokens == 2).any() or (bonus_tokens == 0).any():
            terminal = True
        num_nodes += accept_nums.flatten()
```

[The gathered target ID seeds the next iteration unless generation stops](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L204-L209). Equality with this quantized target is the operative test. No full-precision reference decode participates in the decision.

**A limit of this release.** [§4.3.2 and Figure 4, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=7) prescribe quantizing the older half and moving the newer half after verification. In the traced benchmark [the encoded length changes during prefill](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/backend_quantspec.py#L122-L139), [draft and target advance the total length](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/backend_quantspec.py#L53-L83), and [the per-layer updates only scatter into the dense arrays](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L200-L210). The [commit loop](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/tests/quantspec_benchmark.py#L184-L222) has no corresponding half-buffer transfer.

[Engine/model_quantspec.py, L209–L210](https://github.com/SqueezeAILab/QuantSpec/blob/661366739d89c14269c6204dddcb164727e8be7b/Engine/model_quantspec.py#L209-L210) · commit `661366739d89c14269c6204dddcb164727e8be7b`

```python
        self.k_cache.scatter_(dim=2, index=indices, src=k_cache)
        self.v_cache.scatter_(dim=2, index=indices, src=v_cache)
```

At the script's 8,000-token prefix the dense suffix starts at 192, leaving 65 of 257 slots. After 59 committed positions another seven-position verification would need 258 slots. This is a source-derived capacity condition, not an observed failure. The short 1,024 + 64 example fits. No checkpoint, CUDA kernel or timing run was executed.
