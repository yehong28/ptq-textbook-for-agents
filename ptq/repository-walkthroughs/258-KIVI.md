# 258 · KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache

[ICML 2024 manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf) · [jy-yuan/KIVI at `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`](https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6)

## Start with the attention class the example selects

[Sections 3.1–3.2, pp. 3–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=3) motivate different axes for keys and values. A persistent large key coordinate would widen a token-wide grid for all the other coordinates. A key column instead shares its scale across time. A value is read as part of an attention-weighted sum, so its features are grouped within one token. This difference in axes also changes **when** a token can be encoded.

The example linked by [README.md L97–102](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/README.md#L97-L102) loads Llama-3.1-8B-Instruct in FP16 ([example.py L22–28](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/example.py#L22-L28)). Its settings specify both a numerical group size $G$ and a residual length $R$.

[example.py L16–20](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/example.py#L16-L20)

```python
config.k_bits = 2 # KiVi currently support 2/4 K/V bits
config.v_bits = 2
config.group_size = 32 
config.residual_length = 32 # corresponding to the number of recent fp16 tokens
config.use_flash = True
```

[models/llama_kivi.py L568–572](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L568-L572)

```python
        self.self_attn = (
            LlamaAttention_KIVI(config=config)
            if not getattr(config, "use_flash", False)
            else LlamaFlashAttention_KIVI(config=config)
        )
```

The earlier attention class in the same file also implements a cache ([models/llama_kivi.py L106–145](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L106-L145)). The example selects the FlashAttention class. The following trace follows that class through prefill and subsequent one-token calls.

## Locate the vectors being stored

The dense projections split queries into query heads and keys and values into KV heads ([models/llama_kivi.py L298–305](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L298-L305)). The code adds the previous logical length before applying rotary embeddings to queries and keys.

[models/llama_kivi.py L307–311](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L307-L311)

```python
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[-1]
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
```

On the first call the full tensors go through attention first. This implements the dense prefill described in [§3.3, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=5). The prefill output has already been computed when the cache is divided.

[models/llama_kivi.py L420–423](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L420-L423)

```python
            attn_output = self._flash_attention_forward(
                query_states.transpose(1, 2), key_states.transpose(1, 2), 
                value_states.transpose(1, 2), None, q_len, dropout=0.0
            )
```

Keys split at the previous multiple of $R$. A prompt shorter than $R$ stays dense. A prompt of exactly $R$ leaves no dense keys. The transpose moves the token axis to the final dimension.

[models/llama_kivi.py L425–436](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L425-L436)

```python
            if key_states.shape[-2] % self.residual_length != 0:
                if key_states.shape[-2] < self.residual_length:
                    key_states_quant = None
                    key_states_full = key_states
                else:
                    key_states_quant = key_states[:, :, :-(key_states.shape[-2] % self.residual_length), :].contiguous()
                    key_states_full = key_states[:, :, -(key_states.shape[-2] % self.residual_length):, :].contiguous()
            else:
                key_states_quant = key_states
                key_states_full = None
            if key_states_quant is not None:
                key_states_quant_trans, key_scale_trans, key_mn_trans = triton_quantize_and_pack_along_last_dim(key_states_quant.transpose(2, 3).contiguous(), self.group_size, self.k_bits)
```

Values instead retain the last $\min(L,R)$ tokens for prompt length $L$. The prefix keeps the order of its axes ([models/llama_kivi.py L442–452](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L442-L452)).

[models/llama_kivi.py L448–452](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L448-L452)

```python
                value_states_quant = value_states[:, :, :-self.residual_length, :].contiguous()
                value_states_full = value_states[:, :, -self.residual_length:, :].contiguous()
                value_states_quant, value_scale, value_mn = triton_quantize_and_pack_along_last_dim(value_states_quant, 
                                                                                                self.group_size, 
                                                                                                self.v_bits)
```

The returned tuple pairs each compressed prefix with its dense suffix and grid parameters. Its final element measures the sequence in tokens, independent of packing.

[models/llama_kivi.py L454–455](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L454-L455)

```python
        past_key_value = (key_states_quant_trans, key_states_full, key_scale_trans, key_mn_trans, 
                          value_states_quant, value_states_full, value_scale, value_mn, kv_seq_len) if use_cache else None
```

## Apply one encoder along two different axes

The active Triton wrapper checks four dimensions and divisibility of the final one ([quant/new_pack.py L217–227](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L217-L227)). Its local name `T` denotes time only for the transposed keys. For a value it denotes the width of a head. With head width 128, one value gets four groups of 32 features, whereas one key feature gets a group after 32 tokens.

[quant/new_pack.py L230–235](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L230-L235)

```python
	BLOCK_SIZE_N = 128
	grid = lambda meta: (triton.cdiv(data.shape[0]*data.shape[1], BLOCK_SIZE_N),)
	with torch.cuda.device(data.device):
		_minmax_along_last_dim[grid](data, mn, mx,
							 data.numel(), data.shape[0], num_groups, group_size,
							 BLOCK_SIZE_N=BLOCK_SIZE_N, num_warps=8) 
```

[quant/new_pack.py L238–245](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L238-L245)

```python
	scale = (mx - mn) / (2 ** bit - 1)
	data = data - mn.unsqueeze(-1)
	data.div_(scale.unsqueeze(-1))
	data = data.clamp_(0, 2 ** bit - 1).round_().to(torch.int32)
	data = data.view(-1, T)
	feat_per_int = 32 // bit
	packshape = (np.prod(shape[:-1]), shape[-1] // feat_per_int,)
	code = torch.zeros(*packshape, device=data.device, dtype=torch.int32)
```

Writing $m$ and $M$ for a group's minimum and maximum, the step is $(M-m)/(2^b-1)$. Encoding subtracts $m$, divides, clips and rounds. The code shown has no positive floor for the step. A constant group needs special attention because the division then has the indeterminate form $0/0$. This trace does not assume a portable integer result for converting that value.

[quant/new_pack.py L147–154](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L147-L154)

```python
	packed = tl.zeros((BLOCK_SIZE_N,), dtype=tl.int32)
	for i in range(feat_per_int):
		ptr = block_start + i
		element = tl.load(ptr, mask=offs_N<N, other=0.)
		element = element << (i * bits)
		# Combine the value using bitwise OR
		packed = packed | element
	tl.store(code_ptr + offs_N * num_int_per_y_dim + yid, packed, mask=offs_N < N)
```

The packer inserts consecutive codes into increasing bit positions. At two bits a 32-element group occupies two 32-bit words. The wrapper returns the minima and steps separately ([quant/new_pack.py L246–252](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L246-L252)). For FP16 metadata these take another 32 bits per group, bringing the compressed part to three bits per scalar before the dense suffix and other state.

## Score before closing a key group

[Equation 3, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=5) orders the compressed and residual scores chronologically. The cached call reads the tuple and invokes the mixed product on the old packed keys when present ([models/llama_kivi.py L314–325](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L314-L325)). The arriving key joins the dense suffix. For grouped queries the dense keys are repeated across the corresponding query heads.

[models/llama_kivi.py L333–341](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L333-L341)

```python
            if key_states_full is not None:
                key_states_full = torch.cat([key_states_full, key_states], dim=2)
            else:
                key_states_full = key_states
            att_qkfull = torch.matmul(query_states, repeat_kv(key_states_full, self.num_key_value_groups).transpose(2, 3))
            if att_qkquant is not None:
                attn_weights = torch.cat([att_qkquant, att_qkfull], dim=-1) / math.sqrt(self.head_dim)
            else:
                attn_weights = att_qkfull / math.sqrt(self.head_dim)
```

[models/llama_kivi.py L343–348](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L343-L348)

```python
            if key_states_full.shape[-2] == self.residual_length:
                assert self.residual_length % self.group_size == 0
                key_states_quant_trans_new, key_scale_trans_new, key_mn_trans_new = triton_quantize_and_pack_along_last_dim(key_states_full.transpose(2, 3).contiguous(), 
                                                                                                                            self.group_size, 
                                                                                                                            self.k_bits)
                key_states_full = None
```

The equality check follows the score calculation. Codes, steps and minima then extend along dimension three of the transposed prefix ([models/llama_kivi.py L349–356](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L349-L356)). The current token sees the closing group in full precision. The next token sees that same group on its quantized grid. The exact equality test also explains why appending a multi-token block that jumps over $R$ would need separate handling.

Masking and normalization operate on the joined score vector ([models/llama_kivi.py L358–375](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L358-L375)). The softmax is evaluated in FP32, then converted to the query dtype. Applying separate softmaxes to the two pieces would assign each its own unit probability mass.

## Multiply values and then evict one

The value queue has a different transition. The incoming value is appended before computing the product. Once the compressed prefix exists, the matching probability prefix multiplies quantized values. Probabilities for the dense suffix multiply the repeated KV heads. The two results sum in feature space.

[models/llama_kivi.py L377–384](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L377-L384)

```python
            value_states_full = torch.cat([value_states_full, value_states], dim=2)
            value_full_length = value_states_full.shape[-2]
            if value_states_quant is None:
                attn_output = torch.matmul(attn_weights, value_states_full)
            else:
                attn_output = cuda_bmm_fA_qB_outer(self.group_size, attn_weights[:, :, :, :-value_full_length], value_states_quant, 
                                                value_scale, value_mn, self.v_bits)
                attn_output += torch.matmul(attn_weights[:, :, :, -value_full_length:], repeat_kv(value_states_full, self.num_key_value_groups))
```

The dense-only branch calls `matmul` directly without the repetition used on the next branch. With more than one KV head and a larger number of query heads, those head dimensions cannot broadcast. For instance, a 32-head probability tensor and an eight-head dense value tensor would fail that product. The short-prompt grouped-query case therefore needs a separate check even when the long-prompt path has a compressed prefix.

[models/llama_kivi.py L386–391](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L386-L391)

```python
            if value_full_length > self.residual_length:
                assert value_full_length == self.residual_length + 1
                value_states_quant_new, scale, mn = triton_quantize_and_pack_along_last_dim(value_states_full[:, :, :1, :].contiguous(), 
                                                                                                self.group_size, 
                                                                                                self.v_bits)
                value_states_full = value_states_full[:, :, 1:, :].contiguous()
```

The implementation requires exactly $R+1$ values at eviction. It encodes the oldest one and appends on dimension two ([models/llama_kivi.py L392–400](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L392-L400)). This resolves the phrase “reaches” in [§3.3, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=5) as a queue that retains $R$ values after a successful call.

For example, starting from 63 prompt tokens, the stored key split is 32 packed and 31 dense. The value split is 31 packed and 32 dense. Token 64 scores 32 packed and 32 dense keys and reads 31 packed and 33 dense values. The next cache contains 64 packed keys, zero dense keys, 32 packed values and 32 dense values. Equal $G$ and $R$ do not synchronize the two buffers.

## Read the codes in the product

The CUDA wrapper reshapes the operands, transposes the metadata, checks head divisibility and calls the extension ([quant/matmul.py L178–205](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/matmul.py#L178-L205)).

[quant/matmul.py L212–219](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/matmul.py#L212-L219)

```python
	flatten_B = B * nh_kv
	scales = scales.view(flatten_B, scales.shape[-2], scales.shape[-1]).transpose(1, 2).contiguous()
	zeros = zeros.view(flatten_B, zeros.shape[-2], zeros.shape[-1]).transpose(1, 2).contiguous()
	assert bits in [2, 4]
	assert nh % nh_kv == 0
	c = kivi_gemv.gemv_forward_cuda_outer_dim(fA, qB, scales, zeros, bits, group_size, nh, nh_kv)
	c = c.view(B, nh, c.shape[-2], c.shape[-1])
	return c
```

The two-bit launch at [quant/csrc/gemv_cuda.cu L541–554](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L541-L554) passes both head counts. Integer division selects the shared KV head without storing a duplicated packed cache.

[quant/csrc/gemv_cuda.cu L361–365](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L361-L365)

```cuda
    const int ratio = nh / nh_kv;
    int _batch_idx = batch_idx / ratio;
    const uint32_t*  weight = _weight + _batch_idx * OC * IC / pack_factor;
    const half* scaling_factors = _scale + _batch_idx * OC * IC / group_size;
    const half* zeros = _zeros + _batch_idx * OC * IC / group_size;
```

The inner loop extracts a low field, converts it to a floating value and advances the packed word ([quant/csrc/gemv_cuda.cu L377–384](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L377-L384), [quant/csrc/gemv_cuda.cu L403–415](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L403-L415)). The argument named `zeros` carries an additive minimum. It is used as $s q + m$, distinct from subtracting an integer zero-point.

[quant/csrc/gemv_cuda.cu L404–411](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L404-L411)

```cuda
        float cur_inp = __half2float(inp[ic_0]);
        float cur_scale = __half2float(cscale[ic_0]);
        float cur_zero = __half2float(czero[ic_0]);
        for (int ic_1 = 0; ic_1 < pack_factor; ic_1++){
          int oc_idx = oc_start_idx + ic_1;
          if (oc_idx < OC){
            float cur_single_weight_fp = (float)(cur_packed_weight & num);
            float dequantized_weight = cur_scale * cur_single_weight_fp + cur_zero;
```

These are source-level shape and storage consequences. No model, Triton compiler or CUDA extension was executed.
