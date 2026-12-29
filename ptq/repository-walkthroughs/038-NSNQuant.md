# NSNQuant | How does one codebook serve a changing KV cache?

**Donghyun Son, Euntae Choi and Sungjoo Yoo.** *NSNQuant: A Double Normalization Approach for Calibration-Free Low-Bit Vector Quantization of KV Cache*, NeurIPS 2025. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf) · [Pinned source tree](https://github.com/DHdroid/NSNQuant/tree/604db3ca34e8de7026b404048eca58b894769701)

[§3.1, p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=3) motivates fitting a single vector quantizer to a predictable distribution. Token magnitudes and channel means vary with the text and the head. NSNQuant stores those statistics separately and matches short subvectors of the normalized signal to a table trained on Gaussian noise. The cache must recover a position-dependent component of each key even though a single mean serves 64 positions.

**Execution path.** The LongBench generator in [README.md, L45–L50](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/README.md#L45-L50) selects Hydra's [src/conf/longbench_config.yaml, L1–L7](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/conf/longbench_config.yaml#L1-L7). The trace follows that Llama configuration in `ptq/codebases/git-clones/DHdroid/NSNQuant/604db3ca34e8de7026b404048eca58b894769701`. The generator loads the model without overriding `forward_quant=False` and calls `generate` ([run_longbench_pred.py, L46–L51](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/run_longbench_pred.py#L46-L51), [run_longbench_pred.py, L69–L90](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/run_longbench_pred.py#L69-L90), [run_longbench_pred.py, L108–L111](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/run_longbench_pred.py#L108-L111), [src/model.py, L8–L26](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/model.py#L8-L26)). The default is the following two-bit recipe. The one-bit variant changes both the encoding and the file supplying its centers ([src/conf/quantizer/NSNquantizer_1bit.yaml, L1–L8](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/conf/quantizer/NSNquantizer_1bit.yaml#L1-L8)).

[src/conf/quantizer/NSNquantizer.yaml, L3–L8](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/conf/quantizer/NSNquantizer.yaml#L3-L8)

```yaml
kwargs:
  n_bits: 2
  codebook_path: codebooks/2bit_codebook.pt
  window_size: 64
  residual_size: 64
  hadamard: True
```

## 1. Fit the common codebook once, then quantize its entries

**Main body.** [§2, Eq. 1, p. 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=2) assigns a vector to the closest codeword. [§3.4, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=5) and [its continuation](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) distinguish that discrete decision from the cosine loss used to tune the codebook. The two-bit representation separates eight signs from one byte of indices per eight coordinates. The one-bit representation uses one byte alone.

**Released code.** The optional generator in [README.md, L58–L65](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/README.md#L58-L65) starts from 256 k-means centers in eight dimensions, using 16,384 Gaussian samples. The two-bit command takes absolute values both here and during tuning. The one-bit command retains signs in the training population ([generate_codebook.py, L16–L29](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/generate_codebook.py#L16-L29), [generate_codebook.py, L49–L54](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/generate_codebook.py#L49-L54)). The assignment uses half inputs and squared distances ([src/csrc/dist_argmin_half.cu, L53–L68](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dist_argmin_half.cu#L53-L68)), while the loss groups each sixteen selected rows into a 128-coordinate token.

[generate_codebook.py, L37–L40](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/generate_codebook.py#L37-L40)

```python
        def forward(self, x):
            index = nsn_tools.dist_argmin_half(x.half(), self.codebook.half())
            res = self.codebook[index.int()]
            return 1 - self.cossim(res.reshape(-1, D), x.reshape(-1, D)).mean()
```

Gradients reach the selected rows through indexing. The integer assignment receives no gradient. Adam sees fresh standard-normal draws across 10,000 steps. Every hundred steps the code compares the mean loss over that interval and copies the current table before the optimizer step, then saves the selected table only with `--save` ([generate_codebook.py, L42–L69](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/generate_codebook.py#L42-L69), [generate_codebook.py, L72–L89](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/generate_codebook.py#L72-L89)).

[§3.5, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) also compresses the codebook. Each Llama attention layer obtains a fresh instance with the same configuration ([src/models/llama.py, L161–L194](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L161-L194), [src/quantizers/quantizer_factory.py, L11–L30](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/quantizer_factory.py#L11-L30)). The constructor retains packed indices and two parameters per eight-coordinate codeword, plus a reconstructed table. The packed CUDA search reads the former. Thus sharing one learned table across heads and layers describes the fitted parameters, while each layer registers its own buffers.

[src/quantizers/nsn_quantizer.py, L40–L44](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L40-L44)

```python
        codebook_idx, codebook_scale, codebook_offset = quantize_tensor_4bit(torch.load(codebook_path, weights_only=True), 8)
        self.register_buffer("codebook", pseudo_quantize_tensor_4bit(torch.load(codebook_path, weights_only=True), 8))
        self.register_buffer("codebook_idx", codebook_idx)
        self.register_buffer("codebook_scale", codebook_scale)
        self.register_buffer("codebook_offset", codebook_offset)
```

The table uses an affine four-bit grid from the minimum to maximum within each row, a step floor of $10^{-5}$ and eight nibbles per 32-bit word ([src/utils.py, L157–L187](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L157-L187)). The CUDA path for the cache statistics uses the same range rule, rounds clipped values and stores the step and minimum in half precision ([src/utils.py, L190–L205](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L190-L205), [src/csrc/dq_kernels/4bit_rtn.cu, L80–L89](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/4bit_rtn.cu#L80-L89), [src/csrc/dq_kernels/4bit_rtn.cu, L96–L107](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/4bit_rtn.cu#L96-L107)).

## 2. Put values in the transformed basis and collect full-precision tokens

**Main body.** [Fig. 2 and §3.2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=4) and [the residual and projection rules, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=5) give different orders for keys and values. The value transform can be folded into the linear maps on either side of attention. Keys retain their pre-RoPE statistics until the positional transform can be applied per token.

**Released code.** The Llama loader converts to half precision and changes both projection matrices.

[src/models/llama.py, L43–L46](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L43-L46)

```python
    if (quant_config["kwargs"] is not None) and("hadamard" in quant_config["kwargs"]) and quant_config["kwargs"]["hadamard"]:
        for layer in model.model.layers:
            rotate_v_proj(layer.self_attn.v_proj, layer.self_attn.head_dim)
            rotate_o_proj(layer.self_attn.o_proj, layer.self_attn.head_dim)
```

The value weights are transposed before the normalized Hadamard acts on output coordinates within a head. The output map transforms its input coordinates, so the two orthogonal maps cancel in the absence of quantization ([src/utils.py, L78–L109](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L78-L109)). This recipe uses a fixed normalized transform. [Lemma 1, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=4) discusses a randomized transform, with the practical choice explained [on p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=5).

The model selects `NSNCache` ([src/models/llama.py, L70–L72](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L70-L72), [src/models/llama.py, L197–L205](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L197-L205)). The quantizer declares `post_rope=False` ([src/quantizers/nsn_quantizer.py, L30–L31](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L30-L31)). On the cached route the query is rotated, and the cache receives projected keys, transformed values and the current sine and cosine tensors. During prefill a rotated copy of the keys serves ordinary attention ([src/models/llama.py, L241–L266](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L241-L266), [src/models/cache.py, L79–L119](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/cache.py#L79-L119)).

[src/models/llama.py, L263–L266](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L263-L266)

```python
                    query_states = apply_rotary_pos_emb_single(query_states, cos, sin)
                    key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
                    if is_prefill:
                        key_states = apply_rotary_pos_emb_single(key_states, cos, sin)
```

The order at the call site matters. Prefill or decoder attention runs first. Only then does the layer flush full windows ([src/models/llama.py, L270–L295](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L270-L295)). The test on `forward_quant` controls this operation, despite the trailing comment.

[src/models/llama.py, L291–L292](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L291-L292)

```python
        if past_key_value is not None and self.quantizer and not self.forward_quant: # Execute only when evaluating ppl
            self.quantizer.update_cache(past_key_value, self.layer_idx, is_prefill)
```

For example, 130 prompt tokens produce full-precision prefill attention, then 128 compressed tokens and two retained tokens. The next 62 single-token calls take that remainder up to 64. The 62nd still attends to those 64 in full precision before the flush. The current sequence length includes both stores ([src/quantizers/nsn_quantizer.py, L285–L320](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L285-L320), [src/models/cache.py, L121–L145](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/cache.py#L121-L145)). The authors recommend batch size one because padding can move these boundaries ([README.md, L68–L68](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/README.md#L68-L68)).

## 3. Normalize each complete window, then assign indices

**Main body.** [§3.2, steps 1–3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=4) takes a length-by-head-width matrix $v$, computes the RMS $s_1$ of each token, subtracts the channel means $o$ of $v/s_1$, and divides the centered tokens by their new RMS $s_2$. The inverse is $s_1(s_2z+o)$. [§3.5, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) assigns four bits each to $s_1$ and $o$.

**Released code.** The first scale is grouped over 64 positions within a batch item and head. The divisor is already reconstructed from its four-bit representation.

[src/quantizers/nsn_quantizer.py, L52–L56](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L52-L56)

```python
        x_norm = x.norm(p=2, dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
        x_norm_reshaped = x_norm.reshape(B, H, L // self.window_size, self.window_size)
        x_norm_idx, x_norm_scale, x_norm_offset = quantize_tensor_4bit_cuda(x_norm_reshaped, self.window_size)
        x_norm = (dequantize_tensor_4bit_cuda(x_norm_idx, x_norm_scale, x_norm_offset)).reshape(B, H, L, 1)
        x = x / x_norm
```

The shift averages normalized tokens along the 64-token axis. The resulting per-channel values are quantized in groups of 32 channels. The subtraction also uses reconstructed statistics, so the second RMS sees both rounding operations.

[src/quantizers/nsn_quantizer.py, L58–L62](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L58-L62)

```python
        x_mean_idx, x_mean_scale, x_mean_offset = quantize_tensor_4bit_cuda(x.reshape(B, H, L // self.window_size, self.window_size, D).mean(dim=-2, keepdim=True), 32)
        x_mean = dequantize_tensor_4bit_cuda(x_mean_idx, x_mean_scale, x_mean_offset)
        x = x.reshape(B, H, L // self.window_size, self.window_size, D)
        x = x - x_mean
        x = x.reshape(B, H, L, D)
```

[src/quantizers/nsn_quantizer.py, L64–L65](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L64-L65)

```python
        x_norm2 = x.norm(p=2, dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
        x = x / x_norm2
```

The four-bit grids have a step floor. The two RMS divisions themselves have no explicit guard for zero. For a key, the normalized signal now receives RoPE and a normalized Hadamard. For a value, the analogous signal goes straight to lookup because the weight already incorporated the transform ([src/quantizers/nsn_quantizer.py, L327–L331](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L327-L331), [src/quantizers/nsn_quantizer.py, L68–L74](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L68-L74)).

[src/quantizers/nsn_quantizer.py, L323–L325](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L323-L325)

```python
            key_cache, key_norm, (key_norm_idx, key_norm_scale, key_norm_offset), key_mean, (key_mean_idx, key_mean_scale, key_mean_offset), key_norm2 = self.nsn(target_key_cache, "k")
            key_cache = apply_rotary_pos_emb_single(key_cache, target_cos, target_sin)
            key_cache = hadamard_transform(key_cache, 1/math.sqrt(key_cache.shape[-1]))
```

[Eq. 1, p. 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=2) and [§3.6, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) meet in the packed search. The wrapper reshapes the last axis into groups of eight and returns one integer per sixteen coordinates in two-bit mode, or per 32 in one-bit mode ([src/quantizers/nsn_quantizer.py, L76–L84](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L76-L84)). The two-bit kernel extracts signs before taking absolute values.

[src/csrc/dq_kernels/dist_argmin_half_packed.cu, L71–L73](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed.cu#L71-L73)

```cpp
                int32_t signs = half2_extract_sign(a_reg2[i][j]);
                packed |= (signs << (PACKED + i*N + j*2));
                a_reg2[i][j] = __habs2(a_reg2[i][j]);
```

It unpacks a tile of codewords into shared memory ([src/csrc/dq_kernels/dist_argmin_half_packed.cu, L83–L97](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed.cu#L83-L97)) and keeps the minimum squared distance so far, with earlier candidates winning exact ties. Each difference is computed in half precision before conversion for float accumulation.

[src/csrc/dq_kernels/dist_argmin_half_packed.cu, L110–L116](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed.cu#L110-L116)

```cpp
                for(int k = 0; k < N2; k++){
                    float2 diff = __half22float2(__hsub2(a_reg2[i][k], ((half2 *)&b_reg)[k]));
                    dist += (diff.x * diff.x + diff.y * diff.y);
                }
                if(dist < minDist[i]){
                    minDist[i] = dist;
                    minIdx[i] = b_idx;
```

The low bytes receive the indices ([src/csrc/dq_kernels/dist_argmin_half_packed.cu, L123–L129](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed.cu#L123-L129)). The one-bit search keeps signed inputs and packs only the indices ([src/csrc/dq_kernels/dist_argmin_half_packed_1bit.cu, L44–L56](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed_1bit.cu#L44-L56), [src/csrc/dq_kernels/dist_argmin_half_packed_1bit.cu, L85–L109](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/dist_argmin_half_packed_1bit.cu#L85-L109)). Both modes use the double-quantized table. The unpacked helper at [src/quantizers/nsn_quantizer.py, L86–L104](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L86-L104) does not drive this path.

## 4. Correct one scale per token and append the packed representation

**Main body.** [§3.3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=5) rescales the lookup vector $z_Q$ by $\|z\|^2/(z^\top z_Q)$. In exact arithmetic with nonzero denominator, the corrected error has zero inner product with $z$.

**Released code.** The default dispatcher selects the double-quantized kernel at head width 128 ([src/utils.py, L246–L256](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L246-L256)). The kernel restores signs and centers across the **entire head** ([src/csrc/dq_kernels/scale_adjustment.cu, L51–L65](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/scale_adjustment.cu#L51-L65)), then overwrites the second RMS. One correction therefore couples the sixteen independent eight-coordinate assignments.

[src/csrc/dq_kernels/scale_adjustment.cu, L67–L72](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/scale_adjustment.cu#L67-L72)

```cpp
            orig_sum += original_val * original_val;
            dot_sum += original_val * curr_val;
        }
    }
    scale *= orig_sum / dot_sum;
    norm[base_idx] = __float2half(scale);
```

The denominator has no explicit floor here. The stored correction is rounded to half precision. Each flush appends token codes, the first scale's and mean's indices and affine parameters, and the corrected second scale for each of K and V. It then replaces the full-precision cache and the matching rotary factors with the unflushed suffix ([src/quantizers/nsn_quantizer.py, L333–L354](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L333-L354), [src/models/cache.py, L50–L53](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/cache.py#L50-L53)). The payload bit width alone excludes this metadata and residual.

## 5. Use two query representations and one attention distribution

**Main body.** [§3.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=5) defers the positional rotation of the offset. [§3.6, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) separates the key dot product from the weighted value sum, with both consuming packed and residual data.

**Released code.** Before the first flush the decoder rotates all residual keys and uses ordinary matrix multiplication. With a compressed prefix it chooses a packed-only or mixed kernel and passes both the rotated query $q$ and $Hq$ ([src/quantizers/nsn_quantizer.py, L174–L179](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L174-L179), [src/quantizers/nsn_quantizer.py, L203–L243](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L203-L243), [src/utils.py, L289–L328](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L289-L328)). In the mixed kernel the residual receives RoPE directly ([src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu, L77–L106](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu#L77-L106)). The packed part combines two dot products. For a key at position $i$ the score before attention scaling is

$$
s_{1i}\left[s_{2i}'(Hq)^\top z_{Qi} + q^\top R_i o\right].
$$

Here $z_{Qi}$ approximates the already rotated and transformed signal. The kernel loads $Hq$ for the codeword term ([src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu, L191–L226](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu#L191-L226)). It then loads $q$ and computes the phase from the token index, batch offset and inverse frequency ([src/models/llama.py, L104–L106](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L104-L106), [src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu, L232–L249](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu#L232-L249)).

[src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu, L251–L254](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu#L251-L254)

```cpp
            float rotated_m1 = m1 * c - m2 * s;
            float rotated_m2 = m1 * s + m2 * c;
            m1 = rotated_m1;
            m2 = rotated_m2;
```

The shift contribution enters the same sum before multiplication by the first scale ([src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu, L257–L264](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_dot_product_fused_residual.cu#L257-L264)). Scaling, masking and one float32 softmax cover both parts ([src/quantizers/nsn_quantizer.py, L245–L254](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L245-L254)). The value branch selects its kernel by the two cache lengths ([src/quantizers/nsn_quantizer.py, L256–L283](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L256-L283), [src/utils.py, L331–L370](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/utils.py#L331-L370)). In the mixed case it directly accumulates residual values ([src/csrc/dq_kernels/quantized_weighted_sum_residual.cu, L125–L140](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_weighted_sum_residual.cu#L125-L140)), and for packed values restores the signs and applies the inverse NSN in the transformed basis.

[src/csrc/dq_kernels/quantized_weighted_sum_residual.cu, L193–L199](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_weighted_sum_residual.cu#L193-L199)

```cpp
                    ((int32_t*)&curr_val)[0] ^= ((sign2 << 31) | (sign1 << 15)); 

                    curr_val = __hfma2({n2, n2}, curr_val, ((half2 *)&m_reg)[(i%CODEBOOK_DIM)>>1]);
                    curr_val = __hmul2({n1, n1}, curr_val);
                    #pragma unroll
                    for(int j=0; j<nh; j++) {
                        ((half2*)&res[j])[(i>>1)] = __hfma2({W[j], W[j]}, curr_val, ((half2*)&res[j])[(i>>1)]);
```

After reduction ([src/csrc/dq_kernels/quantized_weighted_sum_residual.cu, L213–L227](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/csrc/dq_kernels/quantized_weighted_sum_residual.cu#L213-L227)), the already transformed output projection maps the result back ([src/models/llama.py, L294–L296](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L294-L296)).

**Perplexity uses a different route.** [§4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=6) distinguishes quantized prefill for perplexity from generation. [src/conf/ppl_config.yaml, L1–L7](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/conf/ppl_config.yaml#L1-L7) supplies a length of 4,096, divisible by the window size. [run_eval_ppl.py, L64–L75](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/run_eval_ppl.py#L64-L75) sets `forward_quant=True` and [run_eval_ppl.py, L47–L55](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/run_eval_ppl.py#L47-L55) disables caching. This branch quantizes and reconstructs both operands before ordinary attention ([src/models/llama.py, L245–L252](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/models/llama.py#L245-L252), [src/quantizers/nsn_quantizer.py, L134–L150](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L134-L150)). The key reconstruction initially passes a zero mean. The repeated mean is rotated and transformed separately, then restored with the first scale.

[src/quantizers/nsn_quantizer.py, L156–L159](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L156-L159)

```python
        key_mean = apply_rotary_pos_emb_single(key_mean, cos, sin)
        key_mean = hadamard_transform(key_mean, 1/math.sqrt(key_mean.shape[-1]))

        key_states += key_mean * key_norm
```

The final Hadamards on query and key undo the common basis change ([src/quantizers/nsn_quantizer.py, L161–L164](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L161-L164)). This route materializes reconstructed tensors and bypasses incremental cache updates. Its reshapes assume complete windows ([src/quantizers/nsn_quantizer.py, L50–L61](https://github.com/DHdroid/NSNQuant/blob/604db3ca34e8de7026b404048eca58b894769701/src/quantizers/nsn_quantizer.py#L50-L61)).

**Verification boundary.** The comparison follows the pinned Llama code, the optional table generator and the selected CUDA kernels by source inspection. The stored tables were not deserialized or compared with newly trained centers. Kernel compilation, numerical agreement and memory use remain untested.
