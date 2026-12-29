# Palu | Which path stores the low-rank cache?

**Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, Chong-Yan Chen, Yu-Fang Hu, Pei-Shuo Wang, Ning-Chi Huang, Luis Ceze, Mohamed S. Abdelfattah and Kai-Chiang Wu.** *Palu: KV-Cache Compression with Low-Rank Projection*, ICLR 2025. [Paper](https://openreview.net/pdf?id=LWMS4pk2vK) · [Local manuscript text](https://openreview.net/pdf?id=LWMS4pk2vK)

**Release.** [shadowpa0327/Palu at `bb22666e2ef96707e8dd21d93fc00146c2e0d615`](https://github.com/shadowpa0327/Palu/tree/bb22666e2ef96707e8dd21d93fc00146c2e0d615) is checked out at `ptq/codebases/git-clones/shadowpa0327/Palu/bb22666e2ef96707e8dd21d93fc00146c2e0d615`. The checkpoint path selects ranks, factorizes projections and can simulate rounding in the latent space. A separate Llama attention module writes low-rank states to a live cache and fuses value reconstruction into the output projection.

## 1. Choose the allocation unit before decomposing weights

**Main body.** [Figure 2 and Eq. (5), p. 4](https://openreview.net/pdf?id=LWMS4pk2vK#page=4) project an input into fewer coordinates and supply a reconstruction matrix. [§3.2 and Figure 3, pp. 5–6](https://openreview.net/pdf?id=LWMS4pk2vK#page=5) contrast one basis per head, one joint basis and a basis shared within a group. The group determines which heads can share directions and how many coordinates each reconstruction must read.

[README.md, L52–L59](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/README.md#L52-L59) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```bash
python compress.py \
--model_id=/Path/To/Pretrained/Model \
--calib_dataset wikitext2 \
--param_ratio_target 0.7 \
--search_method fisher_uniform \
--head_group_size 4 \
--dump_huggingface_model \
--use_cache 
```

[The entry point loads a model, searches ranks, replaces layers and then exports](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/compress.py#L12-L27). [The selected decomposition defaults to whitening](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/compress.py#L114-L127). The ratio 0.7 sets a target fraction of total KV projection width retained before rounding. It cannot by itself specify bytes per token or total model parameters.

**Main body.** [§3.3, p. 6](https://openreview.net/pdf?id=LWMS4pk2vK#page=6) assigns more rank to more important matrices using Fisher information. [§4.1, p. 7](https://openreview.net/pdf?id=LWMS4pk2vK#page=7) specifies 2,048 WikiText-2 samples of length 1,024 and equal ranks within a projection's head groups.

[palu/rank_search.py, L169–L172](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L169-L172) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
    elif args.search_method == "fisher_uniform":
        # Prepare Fisher information
        calib_loader = get_calib_data(args.calib_dataset, tokenizer, args.model_id, 2048, seqlen=args.calib_seqlen)
        calib_fisher_info(model, calib_loader, torch.device(args.device), args.use_cache)
```

The 2,048 here overrides the apparent [32-sample parser default](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/compress.py#L63-L68). [The length defaults to 1,024](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/compress.py#L85-L90). [The sampler seeds Python with three and reuses token batches by dataset, model, count, length and seed](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/data_utils.py#L9-L19). Otherwise [it selects random character starts and truncates tokenized excerpts](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/data_utils.py#L28-L42). With `--use_cache`, [a saved Fisher tensor keyed by model ID can bypass the gradient passes](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L36-L51), even if the sampling arguments change.

[palu/rank_search.py, L62–L66](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L62-L66) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
    for batch in tqdm(calib_loader):
        input_ids = batch["input_ids"][:, :-1].to(model.device)
        labels = batch["input_ids"][:, 1:].to(model.device)
        out = model(input_ids=input_ids, labels=labels)
        out[0].backward()
```

The loader supplies already offset labels to the causal LM. A model that also shifts labels internally applies an additional offset. [The loop squares gradients in FP32, clears gradients and takes a square root after averaging](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L67-L74). Thus the score uses the root mean square gradient per weight.

[palu/rank_search.py, L189–L193](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L189-L193) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
                fisher = module.fisher_info.reshape(info.num_lr_groups, -1, module.in_features)
                
                fisher_list = [torch.mean(fisher[i]).item() for i in range(info.num_lr_groups)]
                fisher_info_dict.update({name: fisher_list})
                fisher_sum += sum(fisher_list)
```

The executable statistic is a **mean of those roots**. Summing unrooted diagonal Fisher estimates as the prose might suggest can rank projections differently. [The selected branch passes all KV heads to the grouping helper](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L181-L188), yielding [one initial group per K or V projection](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/svd_llama/modeling_palu_llama.py#L38-L58). The separate [`fisher` branch](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L105-L131) allows finer distinctions.

## 2. Turn continuous shares into grouped widths

[palu/rank_search.py, L203–L207](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L203-L207) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
            for i in range(len(fisher)):
                rank_float = target_rank * fisher[i] / fisher_sum    
                ranks.append(rank_float)
                indexes.append((name, i))
                select_result[name][i] = min(select_result[name][i], math.floor(rank_float))
```

[The allocation loop sorts fractional differences in ascending order](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L211-L223) and adds units to uncapped entries. This favors smaller residuals first. With a noninteger target, subtracting one need never produce exactly zero, so the inner loop can run past the nominal target before the outer condition is retested.

[palu/rank_search.py, L225–L227](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L225-L227) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
        select_result = split_values(select_result, model.config.num_key_value_heads//args.head_group_size)
        select_result = rounding_search_result(select_result)
        rank_sum = sum([sum(v) for k, v in select_result.items()])
```

[Integer division splits the projection across equal groups](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L28-L33), then [each rank rounds to a multiple of 32 with minimum 32](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/rank_search.py#L11-L17). Even an exact earlier allocation can move at this step. The final sum is informative for cache width.

## 3. Fit the factors in the input metric

**Main body.** [§4.1, p. 7](https://openreview.net/pdf?id=LWMS4pk2vK#page=7) identifies the truncation-aware SVD route. [The dispatcher](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L262-L268) calls a second data collection stage. [Whitening requests 256 WikiText-2 windows of length 2,048](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L24-L31) and [can reload a separate matrix cache](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L50-L63).

[palu/decomposition.py, L129–L131](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L129-L131) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
            adds = torch.matmul(inp.transpose(1,2), inp)
            adds_sum = torch.sum(adds, dim=0)
            module.scaling_diag_matrix += adds_sum
```

For token rows X, the statistic is the full Gram matrix XᵀX despite the attribute's name. [Cholesky supplies a lower triangular factor C, with an eigenvalue shift on failure](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L147-L170). Ignoring regularization, the calibration error of a PyTorch weight approximation is ‖X(W−Ŵ)ᵀ‖² = ‖(W−Ŵ)C‖². The [layer replacement](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/decomposition.py#L215-L226) uses [contiguous output groups and one factorization per selected rank](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L171-L187).

[palu/model/modules/svd_linear.py, L17–L21](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L17-L21) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
    W_scale = torch.matmul(weight.to(torch.float32), scaling_diag_matrix.to(torch.float32))
    
    U, S, Vt = torch.linalg.svd(W_scale, full_matrices=False)
    
    V = torch.matmul(Vt, scaling_matrix_inv)
```

[palu/model/modules/svd_linear.py, L28–L32](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L28-L32) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
    sqrtSigma = torch.sqrt(torch.diag(S))

    # Fuse the SVD components
    L = torch.matmul(U, sqrtSigma).to(original_dtype)
    R = torch.matmul(sqrtSigma, V).to(original_dtype)
```

[The truncation](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L24-L26) keeps the largest singular directions. Square roots distribute singular values across both factors. [The right factors become one stacked down-projection `VT` and each left factor becomes a separate `U`](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L190-L204). This resolves the matrix convention in Eq. (5) by following the actual call order.

## 4. Reload and rotate the latent coordinate system

[Export records each module's ranks and switches the model type](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/utils.py#L48-L76). On Llama, [the custom constructor restores low-rank modules at those names](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/svd_llama/modeling_palu_llama.py#L30-L34). The [evaluation defaults](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/utils.py#L101-L109) keep 16 bits, zero additional grouping, asymmetric rounding, unit clip ratio and no rotation. The [three-bit example](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/README.md#L80-L85) requests both rounding and Hadamard fusion. [The runner forwards the options after loading](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/run_ppl_eval.py#L130-L138) to [every matching module](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/quant_utils.py#L13-L15).

**Main body.** [§3.4 and Eq. (8), pp. 6–7](https://openreview.net/pdf?id=LWMS4pk2vK#page=7) exploit the cancellation of a matched orthogonal pair. The transformation spreads the larger leading singular coordinates over the group.

[palu/model/modules/svd_linear.py, L160–L166](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L160-L166) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
            VT_weight_i = self.VT.weight.data[total_ranks: total_ranks+self.ranks[i], :]
            VT_weight_i = apply_hadamard(VT_weight_i.t())
            self.VT.weight.data[total_ranks: total_ranks+self.ranks[i], :] = VT_weight_i.t()
            # Apply Q^T to U
            U_weight_i = self.U[i].weight.data
            U_weight_i = apply_hadamard(U_weight_i)
            self.U[i].weight.data = U_weight_i
```

[The implementation transforms the last axis](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/hadamard_utils.py#L85-L90) with [width normalization](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/hadamard_utils.py#L137-L151). Transposing one weight first aligns both transforms with the latent dimension. The floating product is preserved in exact arithmetic. Rounding between the two factors makes the basis consequential.

[palu/model/modules/svd_linear.py, L86–L90](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L86-L90) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
        low_rank_latents = self.project_to_latent(hidden_states)
        if self.quantized_latents:
            low_rank_latents = self.quantize_latent(low_rank_latents)
        outputs = self.reconstruct(low_rank_latents)
        return outputs
```

[The latent tensor is sliced by decomposition group](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/svd_linear.py#L128-L139). [Flattening preserves each slice's last dimension](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/quant.py#L61-L79), so without further grouping each token and head group gets its own grid.

[palu/model/modules/quant.py, L37–L39](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/quant.py#L37-L39) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
        scales = (w_max-w_min).clamp(min=1e-5) / q_max
        base = torch.round(-w_min/scales).clamp_(min=q_min, max=q_max)
    w = (torch.clamp(torch.round(w / scales) + base, q_min, q_max) - base) * scales
```

With three bits, [the code limits are 0 and 7](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/palu/model/modules/quant.py#L31-L36). The expression immediately rescales to floating point. [The evaluator disables model caching](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/run_ppl_eval.py#L89-L95). This path can expose prediction changes due to roundoff without storing a packed three-bit cache.

## 5. Trace the separate attention implementation

**Main body.** [§3.1.1, Eqs. (6)–(7), and §3.1.2, p. 4](https://openreview.net/pdf?id=LWMS4pk2vK#page=4) allow value reconstruction to move into the output projection. A position-dependent rotation between key reconstruction and scoring prevents the analogous static query fusion in Llama.

[The attention timing driver builds a fresh FP16 Llama attention module from requested ranks](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/run_latency_attention.py#L40-L55) and [initializes random cache tensors](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/run_latency_attention.py#L57-L65). [Its conversion](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L266-L279) uses [ordinary grouped SVD with singular values on the left](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L88-L119), separate from the whitened checkpoint path.

[kernel/palu_attention.py, L296–L298](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L296-L298) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
                new_o_weight[:, total_fused_dims:total_fused_dims + group_rank] = \
                    module.o_proj.weight[:, total_dims_2:total_dims_2 + head_dim] @ \
                    new_module.v_proj.U_list[i].weight[total_dims:total_dims + head_dim, :]
```

This is Eq. (6) in transposed linear-layer storage. [Low-rank K and V are reshaped by group](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L164-L174) and written directly to the cache.

[kernel/palu_attention.py, L193–L193](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L193-L193) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
            key_h_states, value_h_states = past_key_value.update(key_h_states, value_h_states, self.layer_idx)
```

[Prefill reconstructs K, rotates and scores](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L196-L206). For one query [the code rotates Q and dispatches the reconstruction kernel](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L214-L219). [Two tiled products recover halves of K](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/abx_rope.py#L80-L92) before applying the position-dependent rotation.

[kernel/abx_rope.py, L100–L103](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/abx_rope.py#L100-L103) · commit `bb22666e2ef96707e8dd21d93fc00146c2e0d615`

```python
    xb_rope_0 = xb_0 * cos - xb_1 * sin
    xb_rope_1 = xb_1 * cos + xb_0 * sin
    xb_0 = xb_rope_0.to(tl.float16)
    xb_1 = xb_rope_1.to(tl.float16)
```

[The kernel reduces the dot product with Q](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/abx_rope.py#L106-L111). [Attention weights multiply the cached latent V before the fused projection](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/palu_attention.py#L248-L257). That reshape fixes batch size to one. [The Triton launch also fixes a 32-head grid and RoPE base 10,000](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/kernel/abx_rope.py#L124-L148), which limits extrapolation to other configurations.

**Evidence boundary.** The release demonstrates the factorized checkpoint, simulated quantization and a separate FP16 latent-cache path. [§4.1, p. 7](https://openreview.net/pdf?id=LWMS4pk2vK#page=7) also discusses low-bit CUDA kernels. [The README lists integrated reconstruction and quantization as pending](https://github.com/shadowpa0327/Palu/blob/bb22666e2ef96707e8dd21d93fc00146c2e0d615/README.md#L22-L25). The traced paths do not establish end-to-end packed low-bit RoPE decoding. No model or kernel was run.
