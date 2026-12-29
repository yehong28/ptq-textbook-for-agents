# PatternKV | Which distance actually selects each cache pattern?

**Ji Zhang, Yiwei Li, Shaoxiong Feng, Peiwen Yuan, Xinglin Wang, Yueqi Zhang, Jiayi Shi, Chuyi Tan, Boyuan Pan, Yao Hu and Kan Li.** *PatternKV: Flattening KV Representation Expands Quantization Headroom*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf)

**Release.** [HCOOOH/PatternKV at `aba09a82e14732f6a0ed1f2b133925ff368d0538`](https://github.com/HCOOOH/PatternKV/tree/aba09a82e14732f6a0ed1f2b133925ff368d0538) is a source snapshot at `ptq/codebases/collection/HCOOOH/PatternKV/aba09a82e14732f6a0ed1f2b133925ff368d0538`. The Llama example fits patterns on the prompt, packs complete windows and restores the selected patterns inside attention. **Prefill and decode use different assignment metrics.** The difference survives even if they start with identical centroids.

## 1. Locate the input to pattern mining

**Main body.** [§2, Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=3) splits total variance into within-pattern and between-pattern terms. Storing the pattern separately leaves deviations as the target for low-bit coding. The [repeated-token scores in Eqs. (3)–(4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=4) motivate a safeguard for V. Those diagnostics need token labels. The online miner consumes vectors directly.

[example.py, L17–L23](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/example.py#L17-L23) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
config.k_bits = 2 
config.v_bits = 2
config.group_size = 128 
config.residual_length = 128 
config.use_flash = True
config.num_k_base = 32
config.num_v_base = 32
```

The [example loads a user-specified FP16 model onto CUDA](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/example.py#L10-L31) and [generates up to 512 tokens](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/example.py#L39-L48). The settings follow [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=6). The [attention constructor](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L30-L42) requires FlashAttention, and the [decoder](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L1096-L1105) selects its subclass. Thus the relevant forward starts at [line 614](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L614-L628). It [projects and separates heads](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L647-L654), applies RoPE and, with no prior cache, [computes full prompt attention](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L877-L880) before coding the history.

[models/llama_patternkv.py, L661–L662](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L661-L662) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
```

## 2. Fit with Euclidean distance, then assign the prompt

**Main body.** [§3.1, Eq. (5) and Figure 4, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=5) use headwise K-means to find common structure. [§3.2, Eq. (7), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=5) then selects the pattern minimizing the span of the difference vector.

[models/llama_patternkv.py, L889–L893](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L889-L893) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
            Xmk = key_states_means.permute(1, 0, 2, 3).reshape(n_kv, 1 * seq_len, hd).to(torch.float32)  # [H, N, D]
            Xk = key_states.permute(1, 0, 2, 3).reshape(n_kv, bz * seq_len, hd).to(torch.float32)
            assign_k, k_centroids = batched_kmeans_fast_compiled(Xmk, k=self.num_k_bases, iters=30, tol=1e-4, seed=0)

            assign_k = batched_assign_compiled(Xk, k_centroids)
```

[Averaging across examples](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L885-L890) produces one point per position per KV head for fitting. Individual vectors remain available for assignment. [V follows the same sequence](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L899-L912). The [seeded top-k initialization](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L292-L304) draws distinct positions, so a prompt shorter than 32 cannot supply enough seeds for this example. [Batched distances](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L319-L328), [scatter sums and counts](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L331-L352), [empty-cluster reseeding and a movement test](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L354-L375) implement at most 30 iterations. Neither convergence nor an independent dictionary per batch element follows from this call.

[models/llama_patternkv.py, L468–L473](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L468-L473) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
    x2 = (X * X).sum(-1, keepdim=True)                    # [H, N, 1]
    c2 = (centroids * centroids).sum(-1).unsqueeze(1)     # [H, 1, K]
    xc = torch.matmul(X, centroids.transpose(1, 2))       # [H, N, K]
    d2 = x2 + c2 - 2.0 * xc                               # [H, N, K]

    assign = d2.argmin(dim=-1)                            # [H, N]
```

The assignment above minimizes squared Euclidean distance. A residual of (2, 2) has zero span but squared norm eight, whereas (0, 1) has span one and squared norm one. Eq. (7) favors the former and the prompt code favors the latter. [K gathers and subtracts the chosen vectors](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L931-L939). [V gathers its own candidates](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L955-L969) before deciding whether to use them.

## 3. Decide whether to flatten V and pack the two axes

**Main body.** [§3.3, Eqs. (8)–(11), pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=6) approximate the difference in quantization errors with a one-sided test. The executable condition depends on the [ratio of residual to original spans across head dimensions](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L543-L555).

[models/llama_patternkv.py, L559–L561](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L559-L561) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
        z = (torch.sqrt(torch.tensor(2.0, dtype=f32, device=device)) *
            torch.erfinv(torch.tensor(0.9, dtype=f32, device=device)))  # Φ^{-1}(0.95)
        z = z.to(dtype_vec)
```

[models/llama_patternkv.py, L563–L566](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L563-L566) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
        lhs = 1.0 - rho * rho
        rhs = (2.0 * z / torch.sqrt(torch.tensor(5.0 * float(hd), dtype=dtype_vec, device=device))) * torch.sqrt(1.0 + rho4)

        mask = (lhs >= rhs)                                       # True -> 进行残差化
```

The normal quantile fixes α at 0.05. The [wrapper can store another alpha](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L579-L585) but this expression uses a constant. A false mask leaves V unchanged. The [prefill packer keeps both the byte mask and the candidate index](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L974-L983). The test estimates a benefit under the paper's assumptions. It never rounds both candidates to measure realized error.

[quant/new_pack.py, L238–L243](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/new_pack.py#L238-L243) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
	scale = (mx - mn) / (2 ** bit - 1)
	data = data - mn.unsqueeze(-1)
	data.div_(scale.unsqueeze(-1))
	data = data.clamp_(0, 2 ** bit - 1).round_().to(torch.int32)
	data = data.view(-1, T)
	feat_per_int = 32 // bit
```

The [last-axis reducer](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/new_pack.py#L217-L235) requires a multiple of the group size. [K transposes time to the last axis](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L938-L939), whereas [V preserves head coordinates there](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L977-L979). With width 128 the latter gives one grid per token and head. [The packer returns codes, step and minimum](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/new_pack.py#L244-L252). Sixteen two-bit values fit in a 32-bit word. A constant group gives zero step with no visible guard before division.

## 4. Read the old cache before compressing the new window

**Main body.** [§3.4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=6) proposes two fused operators. [The generation adapter trims the prefix using slot eight](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L1447-L1468), and [the layer unpacks the rest](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L665-L676). The [key wrapper requires one query](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/matmul.py#L286-L312). It passes transposed packed data, group parameters, pattern vectors and indices to [the CUDA binding](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/pybind.cpp#L5-L10).

[quant/csrc/gemv_cuda.cu, L1131–L1132](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1131-L1132) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```cuda
          const float add = (aidx >= 0 && aidx < M_centroids) ? s_qC[aidx] : 0.f;
          outputs[oc] = __float2half(v + beta_acc + add);
```

The [tiled kernel computes query–centroid products](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1003-L1025), [accumulates the coded contribution](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1093-L1124) and adds the indexed product. The layer [concatenates those scores with scores from the dense suffix before scaling](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L679-L701). When that suffix reaches 128, it can now be retired.

[models/llama_patternkv.py, L507–L509](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L507-L509) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
        x_min = X.amin(dim=1, keepdim=True)   # [H, 1, D]
        x_max = X.amax(dim=1, keepdim=True)   # [H, 1, D]
        return (x_min + x_max) * 0.5
```

[models/llama_patternkv.py, L494–L499](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L494-L499) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
            diff = X.unsqueeze(2) - Cb.unsqueeze(1)  # [H, N, B, D]
            r = diff.amax(-1) - diff.amin(-1)       # [H, N, B]  = minmax 距离
            cand, idx = r.min(-1)                   # [H, N]
            better = cand < best_dist
            best_dist[better] = cand[better]
            best_idx[better]  = (k0 + idx)[better]
```

[§3.1, Eq. (6), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=5) gives the coordinatewise midpoint. [K pools the batch and window positions](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L703-L721), appends the midpoint and searches the enlarged table with Eq. (7) as above. [The new indices and codes join the old prefix](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L723-L751). The example's 32 is the initial table size. Each completed decode window grows the table.

[models/llama_patternkv.py, L805–L810](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L805-L810) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
                attn_output = cuda_attn_v_fused_with_base(
                    self.group_size, attn_weights_q, value_states_quant, value_scale, value_mn, self.v_bits,
                    self.v_centroids, v_assignments[:, :, :L_quant], v_assignments_idx[:, :, :L_quant],
                    nh=self.num_heads, nh_kv=self.num_key_value_heads,
                    attn_f=attn_weights_f, v_full=value_states_full
                )
```

After [masking and FP32 softmax](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L759-L770), [the split follows V's own dense length](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L772-L789). The [V wrapper](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/matmul.py#L368-L404) forwards both parts. [Only masked-in positions contribute probability mass to a centroid](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1305-L1319). The kernel adds [that weighted correction](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1367-L1383) and [the dense suffix](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1389-L1408) to the dequantized sum.

[quant/csrc/gemv_cuda.cu, L1415–L1418](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/quant/csrc/gemv_cuda.cu#L1415-L1418) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```cuda
      float vqsum = warp_reduce_sum_f32(psum[p]);
      if (lane == 0) {
        const float val = vqsum + add_base[p] + add_full[p];
        out_row[oc] = __float2half(val);
```

[The V window then adds its midpoint](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L820-L830), [minimizes span](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L605-L612), [applies the threshold and appends codes and metadata](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L834-L855). A boundary matters here. [Prefill packs K at exactly 128](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L914-L926) but [keeps V dense for lengths up to and including 128](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L945-L952). On a 128-token prompt the next append makes V length 129, already past the equality test on line 820. Under single-token decoding that suffix can keep growing.

[models/llama_patternkv.py, L986–L987](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L986-L987) · commit `aba09a82e14732f6a0ed1f2b133925ff368d0538`

```python
        past_key_value = (key_states_quant_trans, key_states_full, key_scale_trans, key_mn_trans, 
                          value_states_quant, value_states_full, value_scale, value_mn, kv_seq_len, assignments, v_assignments, v_assignments_idx) if use_cache else None
```

**Evidence boundary.** The returned tuple stores the indices and quantizer state. [The K table](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L893-L896) and [V table](https://github.com/HCOOOH/PatternKV/blob/aba09a82e14732f6a0ed1f2b133925ff368d0538/models/llama_patternkv.py#L909-L912) live on the layer. Restoring only the tuple on a fresh model would omit the patterns. This source trace covers the Llama example and its extension. Kernel correctness, memory consumption, generation and checkpoint portability remain untested.
