# UniQL | Does a training mask keep the same channels as deployment?

**Hung-Yueh Chiang, Chi-Chih Chang, Yu-Chen Lu, Chien-Yu Lin, Kai-Chiang Wu, Mohamed S. Abdelfattah and Diana Marculescu.** *UniQL: Unified Quantization and Low-rank Compression for Adaptive Edge LLMs*, ICLR 2026. [Paper](https://openreview.net/pdf?id=iOGu4wtDTF) · [Archived text](https://openreview.net/pdf?id=iOGu4wtDTF) · [Pinned source](https://github.com/enyac-group/UniQL/tree/92f8670504924c8384ec4b378857496f767c2416)

UniQL stores a full-width model whose channels have been ordered so smaller variants can reuse the most important ones. The Llama example sorts, trains under a sampled mask, merges the adapters, quantizes and finally builds a narrower network when loading a checkpoint. The order matters. A retained width alone does not identify which query and key channels survive, and slicing the output projection can change its quantization grid.

**Source boundary.** The local snapshot is `ptq/codebases/collection/enyac-group/UniQL/92f8670504924c8384ec4b378857496f767c2416`, recorded for commit `92f8670504924c8384ec4b378857496f767c2416`. The trace follows the README's Llama-3.1-8B commands ([README.md, L133–L166](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/README.md#L133-L166)). The snapshot contains the local Python, CUDA and Triton sources. Its `3rdparty` directory lacks the submodule contents required for the pinned PEFT fork, fast Hadamard transform and evaluation harness ([.gitmodules, L10–L18](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/.gitmodules#L10-L18), [README.md, L70–L86](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/README.md#L70-L86)). The comparisons below describe the local implementation and its calls into those dependencies.

## 1. Sort a full-width model before deciding what to remove

**Main body.** Figure 2 ([p. 3](https://openreview.net/pdf?id=iOGu4wtDTF#page=3)) separates sorting, masked fine-tuning, quantization and pruning. Section 3.2 and Figure 3 ([p. 4](https://openreview.net/pdf?id=iOGu4wtDTF#page=4)) couple matrices that share the same intermediate channels. The first shell selects 128 Alpaca examples with a 2,048-token limit ([scripts/run_structured_sorting.sh, L23–L29](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/scripts/run_structured_sorting.sh#L23-L29)). The default retention ratio is 1.0, so the first saved model keeps its full dimensions ([utils/args_utils.py, L55–L64](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/utils/args_utils.py#L55-L64), [compress/compress_model.py, L246–L274](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L246-L274), [compress/compress_model.py, L294–L302](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L294-L302)).

The dataset helper first filters on the **character count** of the response, using the requested sequence length, then tokenizes and pads the generated text. The return value of `dataset.shuffle()` is discarded before selecting the first requested records ([compress/compress_model.py, L229–L234](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L229-L234), [utils/dataset_utils.py, L115–L129](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/utils/dataset_utils.py#L115-L129), [utils/dataset_utils.py, L144–L162](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/utils/dataset_utils.py#L144-L162)). The sorting loop feeds input IDs alone. The padding positions can therefore contribute to the collected second moments ([compress/compress_model.py, L43–L57](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L43-L57)).

The driver intercepts the inputs of the down projection and query projection, advances the activation buffer through the original block and then replaces its children ([compress/compress_model.py, L78–L88](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L78-L88), [compress/compress_model.py, L98–L131](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L98-L131)). The next layer sees the pre-replacement output. For the MLP the down-projection input already contains the gate and up product, as required by Section 3.2.

[modeling/llama/llama_helper.py, L145–L148](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_helper.py#L145-L148) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    def compress_mlp(self, layer, down_x, ratio):
        reduced_intermediate_size = 128 * int(round(ratio * layer.mlp.intermediate_size / 128.))
        up_proj, down_proj, gate_proj = mlp_compression(layer.mlp.up_proj, layer.mlp.down_proj, layer.mlp.gate_proj, down_x,
                                                        reduced_intermediate_size, ridge_lambda=1)
```

The caller explicitly supplies the paper's ridge coefficient of one, overriding the helper default of `10⁻⁴`. The helper averages `XᵀX` over sequences in FP32 ([compress/compress_helpers.py, L14–L14](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L14-L14), [compress/compress_helpers.py, L32–L39](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L32-L39)).

[compress/compress_helpers.py, L43–L45](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L43-L45) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    I = torch.eye(C_sigma.shape[0], device=C_sigma.device, dtype=C_sigma.dtype)
    C_ridge_inv = torch.linalg.inv(C_sigma + ridge_lambda * I)
    scores = torch.diag(C_sigma @ C_ridge_inv)  # [d_int]
```

It takes the highest leverage scores, applies the resulting selection to the up and gate outputs and applies its transpose to the down input ([compress/compress_helpers.py, L49–L67](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L49-L67)). At full rank the selection is a permutation. It commutes with the elementwise gate product and cancels at the down projection. This avoids a Moore–Penrose pseudoinverse while still computing an ordinary regularized inverse.

## 2. Check the grouped-query attention scores

**Main body.** Section 3.2 ([p. 5](https://openreview.net/pdf?id=iOGu4wtDTF#page=5)) pairs the two halves of a rotary head and sorts them together. Appendix A, Algorithm 4 ([p. 17](https://openreview.net/pdf?id=iOGu4wtDTF#page=17)), specializes this to several queries sharing one key. It forms the key and query correlations after rotary position embedding (RoPE) and sums the per-query norm products.

Llama chooses the grouped-query routines when the attention and key/value head counts differ, rounds the retained dimension to a multiple of 16 and stores the chosen indices as bytes ([modeling/llama/llama_helper.py, L220–L248](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_helper.py#L220-L248)). Position embeddings reach the sorting routine from the first captured sample ([modeling/llama/modeling_llama.py, L274–L305](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/modeling_llama.py#L274-L305), [utils/input_catcher.py, L23–L30](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/utils/input_catcher.py#L23-L30), [compress/compress_model.py, L125–L130](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_model.py#L125-L130)).

[compress/compress_helpers.py, L382–L385](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L382-L385) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        CK = (K.transpose(1, 2) @ K).mean(dim=0)
        eigvals, eigvecs = torch.linalg.eigh(CK.to(torch.float32))  # For symmetric matrices
        sqrt_eigvals = torch.sqrt(torch.clamp(eigvals, min=1e-6))  # Stabilize tiny/negative values
        CK_sqrt = eigvecs @ torch.diag(sqrt_eigvals) @ eigvecs.T
```

The key correlation is already fixed before the loop over query heads. Even though both tensors pass through the rotary function in the loop, only the query correlation is computed afterward.

[compress/compress_helpers.py, L392–L397](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L392-L397) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
            if position_embeddings is not None:
                cos, sin = position_embeddings
                Q, K = Q.unsqueeze(1), K.unsqueeze(1) # [b, l, d] -> [b, 1, l, d]
                Q, K = rotary_fn(Q, K, cos, sin)
                Q, K = Q.squeeze(1), K.squeeze(1)
            CQ = (Q.transpose(1, 2) @ Q).mean(dim=0)
```

[compress/compress_helpers.py, L400–L401](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L400-L401) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
            CQ_sqrt = eigvecs @ torch.diag(sqrt_eigvals) @ eigvecs.T
            s_group += (CQ_sqrt.norm(dim=0) * CK_sqrt.norm(dim=0)) ** 2
```

The code takes the square root after summing the squared products. That is an L2 aggregation across query heads. Algorithm 4's sum is an L1 aggregation for these nonnegative quantities. For two coordinates with head contributions `(3,0)` and `(2,2)`, summing prefers the second, while the implemented score prefers the first. This difference can change which pairs are retained.

[compress/compress_helpers.py, L423–L426](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L423-L426) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
            s_pairs = s_group[:half] + s_group[half:]  # shape [d//2]
            topk_pair_indices = torch.topk(s_pairs, k=k_pairs, largest=True).indices  # shape [k_pairs]
            topk = torch.cat([topk_pair_indices, topk_pair_indices + half], dim=0)  # shape [rank]
            indices_list.append(topk)
```

The chosen indices are shared by the queries in a group and their corresponding key ([compress/compress_helpers.py, L430–L440](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L430-L440)). All selected first-half coordinates precede their partners. This layout becomes important when comparing training with reload.

## 3. Locate the singular values in the value/output pair

**Main body.** Figure 4 and Section 3.2 ([p. 5](https://openreview.net/pdf?id=iOGu4wtDTF#page=5)) put singular values on the value side to preserve a useful grouping for quantization. The multi-head derivation uses two SVDs. Algorithm 5 ([p. 18](https://openreview.net/pdf?id=iOGu4wtDTF#page=18)) specifies a single decomposition per shared value head for grouped-query attention.

The release forms the input correlation, floors its eigenvalues at `10⁻⁶` and builds both square-root and inverse-square-root factors ([compress/compress_helpers.py, L287–L293](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L287-L293)).

[compress/compress_helpers.py, L303–L308](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L303-L308) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        A = C_sqrt @ WV_group  # [h, h] @ [h, d] -> [h, d]
        U, S, Vh = torch.linalg.svd(A, full_matrices=False) # [h, d], [d], [d, d]
        U_k = U[:, :rank]  # [h, r]
        S_k = S[:rank]
        V_k = Vh[:rank, :]  # [r, d]
        WV_trunc = (C_inv_sqrt @ U_k @ torch.diag(S_k)).to(saved_dtype)  # [h, h] @ [h, r] @ [r, r] -> [h, r]
```

The input to the SVD is `C¹ᐟ²Wᵥ`, following the scaling of the main text. Algorithm 5 writes `CWᵥ` with `C` defined there as the correlation itself. The distinction affects the leading subspace once truncated. The implementation absorbs the singular values into the new value projection and left-multiplies each associated output block by the retained rows of `Vᵀ` ([compress/compress_helpers.py, L312–L326](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/compress_helpers.py#L312-L326)). At full rank the product reconstructs the original pair up to numerical precision. A smaller width reuses the leading directions of that shared decomposition.

## 4. Allocate and sample widths for recovery training

**Main body.** Section 3.3 ([p. 6](https://openreview.net/pdf?id=iOGu4wtDTF#page=6)) estimates block influence as one minus mean cosine similarity, then draws a global pruning configuration during five epochs of Alpaca recovery. The shell generates schedules using 128 WikiText2 sequences of length 2,048. Its file ratios range from 0.60 to 0.95 in steps of 0.05 ([scripts/run_masked_finetuning.sh, L16–L32](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/scripts/run_masked_finetuning.sh#L16-L32)). They are **retained fractions**, so the README's 0.85 example targets 15% removal.

For Llama, the normal path hooks the input to the first normalization and the output of the whole block. It computes the cosine statistic on the final token only and assigns the same score and unit weight to the block's attention and MLP ([compress/get_layer_ratio.py, L66–L93](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L66-L93), [compress/get_layer_ratio.py, L166–L180](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L166-L180), [compress/get_layer_ratio.py, L217–L240](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L217-L240)).

[compress/get_layer_ratio.py, L47–L49](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L47-L49) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    L = scores.numel()
    scaled_scores = -scores / epsilon
    phi = (L * phi_avg) * (torch.softmax(weights * scaled_scores, dim=0))
```

The allocator takes `1−ratio` as target sparsity and uses epsilon 0.1 by default. It caps individual sparsities at 0.85 without redistributing the clipped mass, then converts back to retained fractions ([compress/get_layer_ratio.py, L52–L63](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L52-L63), [compress/get_layer_ratio.py, L399–L419](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L399-L419), [compress/get_layer_ratio.py, L458–L466](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/get_layer_ratio.py#L458-L466)). Clipping and the later dimension rounding can move the realized average away from the file name. The shell checks for an existing folder before generating schedules, without checking that every file is present ([scripts/run_masked_finetuning.sh, L55–L68](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/scripts/run_masked_finetuning.sh#L55-L68)).

[compress/recovery_finetune.py, L41–L45](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L41-L45) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        self.layer_ratio_config_dict = layer_ratio_config_dict
        self.layer_ratio_config_keys = list(self.layer_ratio_config_dict.keys())
        # we assign higher weights to lower ratios
        weights_exp = np.exp(-0.1 * np.arange(len(self.layer_ratio_config_keys)))
        self.weights_exp = weights_exp / weights_exp.sum()
```

Files are sorted by increasing retention ratio. The callback samples one schedule per Trainer step with these exponential weights and applies its entries across the layers ([compress/recovery_finetune.py, L49–L71](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L49-L71), [compress/recovery_finetune.py, L75–L97](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L75-L97)). With all eight schedules, the 0.60 endpoint receives about twice the probability of 0.95. The distribution favors narrower models.

## 5. Compare the masks with the coordinates saved for reload

The recovery shell requests five epochs, LoRA and masked forwards, with an Alpaca sequence limit of 256 ([scripts/run_masked_finetuning.sh, L35–L47](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/scripts/run_masked_finetuning.sh#L35-L47)). The driver holds out 2,000 examples, freezes the model, adds adapters with defaults of rank 8, alpha 16 and dropout 0.05, and replaces available forward methods with their masked versions ([compress/recovery_finetune.py, L134–L166](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L134-L166), [compress/recovery_finetune.py, L204–L220](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L204-L220), [compress/recovery_finetune.py, L354–L363](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L354-L363)). The dataset helper copies token IDs directly into labels after fixed-length padding ([utils/dataset_utils.py, L121–L129](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/utils/dataset_utils.py#L121-L129)). No prompt-specific exclusion is visible in that preprocessing.

[modeling/llama/llama_uniql_blocks.py, L75–L80](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_blocks.py#L75-L80) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        up = self.up_proj(x)
        gate = self.gate_proj(x)
        up[..., keep_dim:] = 0
        gate[..., keep_dim:] = 0
        x = self.act_fn(gate) * up
        down_proj = self.down_proj(x)
```

The MLP computes both projections at full width before masking their tails. It rounds the retained dimension to a multiple of 128 ([modeling/llama/llama_uniql_blocks.py, L68–L74](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_blocks.py#L68-L74)). The attention mask uses one contiguous prefix per head, with its retained dimension rounded to a multiple of 16 ([modeling/llama/llama_uniql_blocks.py, L187–L197](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_blocks.py#L187-L197)).

[modeling/llama/llama_uniql_blocks.py, L199–L204](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_blocks.py#L199-L204) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        query_states[..., keep_head_dim:] = 0
        key_states[..., keep_head_dim:] = 0
        value_states[..., keep_head_dim:] = 0

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_indices(query_states, key_states, cos, sin, indices=self.indices)
```

The deployment loader below keeps a prefix of **each half** for queries and keys. For a 128-dimensional head reduced to 96, recovery retains positions 0–95 before rotation. Reload selects 0–47 and 64–111. Thus the mask keeps first-half positions 48–63 but discards their partners. Reload drops those pairs and retains both members of the leading 48 pairs. Values use an ordinary prefix in both cases. Equal widths do not make these attention configurations equivalent.

The Trainer uses BF16, accumulates the ratio of batch to microbatch size, evaluates every 200 steps and selects by validation loss. After training, PEFT merges the adapter weights before the model is saved ([compress/recovery_finetune.py, L249–L291](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L249-L291), [compress/recovery_finetune.py, L316–L331](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/compress/recovery_finetune.py#L316-L331)). The quantization stage consumes this full-width recovered model.

## 6. Track the actual four-bit scales

**Main body.** Section 3.4 ([p. 6](https://openreview.net/pdf?id=iOGu4wtDTF#page=6)) specifies four-bit symmetric groups of 128, GPTQ, normalization fusion and Hadamard transforms. The displayed linear weight step uses the positive signed endpoint, seven. The shell selects 256 WikiText2 samples of length 2,048 ([scripts/run_quantization.sh, L27–L35](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/scripts/run_quantization.sh#L27-L35)).

In Llama the setup folds the final normalization into the head and transforms the embedding and head. It absorbs block normalization weights into the up, gate, query, key and value matrices, then fuses the selected Hadamard transforms ([quantize/quantize_model.py, L223–L228](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L223-L228), [quantize/quantize_model.py, L239–L259](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L239-L259), [quantize/quantize_model.py, L271–L302](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L271-L302)). The simple modules transform the input side of those projections and the output side of the down and attention output projections ([modeling/llama/llama_simple_blocks.py, L53–L60](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_simple_blocks.py#L53-L60), [modeling/llama/llama_simple_blocks.py, L83–L95](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_simple_blocks.py#L83-L95), [quantize/quant_linear_layers.py, L159–L167](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_linear_layers.py#L159-L167)).

[quantize/quantize_model.py, L55–L59](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L55-L59) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    max_val = 16 # 4-bit max_val = 16
    zero_point = 8 # 4-bit zero_point = 8
    token_scale = embed_weight.abs().amax(dim=-1, keepdim=True) / (max_val / 2)
    embed_weight_4bit = torch.round((embed_weight / token_scale) + zero_point).clamp(0, max_val-1)
    embeddings.weight.data = ((embed_weight_4bit - zero_point) * token_scale).to(embed_dtype)
```

The embedding grid uses one scale per vocabulary row with divisor eight before decoder calibration. The packing code later estimates a fresh scale from the reconstructed row, interleaves codes and packs eight per 32-bit word ([quantize/quant_embedding_layers.py, L26–L51](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_embedding_layers.py#L26-L51)). A positive maximum originally clipped at code seven need not survive a second scale estimate unchanged.

For each decoder block the code collects the input statistics of all projections in one pass. It quantizes the projections, replays the block with rounded weights and propagates the new outputs ([quantize/quantize_model.py, L84–L122](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L84-L122)). Final normalization and a separate GPTQ pass handle the language-model head ([quantize/quantize_model.py, L126–L149](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L126-L149)). The solver averages input Gram matrices, handles dead columns, adds 1% damping and computes an upper Cholesky factor of the inverse ([quantize/gptq.py, L55–L93](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/gptq.py#L55-L93)).

[quantize/gptq.py, L18–L23](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/gptq.py#L18-L23) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
def get_per_channel_scale(w, num_bits=4):
    max_q_val = 2**num_bits - 1 # max_q_val=15 when num_bits=4
    # Compute scale for each output channel
    s = torch.max(torch.abs(w), 1, keepdim=True)[0] # w: [Dout, Din] 
    s *= 2 / max_q_val  # 2 => symmetric, 2 / 15 when num_bits=4  # s: [Dout, 1] 
    return s
```

[quantize/gptq.py, L31–L36](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/gptq.py#L31-L36) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    q_w = torch.round(w / (s + 1e-6)).int() # round([-7.5, 7.5]) -> [-8, 8], .int() will replace NaN with 0
    q_w += half_q_val # [0, 16]
    q_w = torch.clamp(q_w, 0, max_q_val) #[0, 15]
    # Compute ref (dequantized)
    w_ref = (q_w - half_q_val) * s
    return w_ref.to(w.dtype)
```

For four bits the linear step is `2·max|w|/15`, equivalent to division by 7.5. The quantizer adds a small stabilizer during division and offsets codes by eight. The solver fixes a scale for each output row at the start of each 128-column group, compensates the following columns and records both reconstructed weights and group scales ([quantize/gptq.py, L99–L135](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/gptq.py#L99-L135)). The three divisors in the paper, linear helper and embedding helper are consequential when comparing checkpoints.

## 7. Pack once, then adapt through the checkpoint loader

The W4 conversion casts the model to FP16, replaces the embedding, decoder modules and head, then saves the W4A16 directory ([quantize/quantize_model.py, L161–L198](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L161-L198), [quantize/quantize_model.py, L380–L394](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L380-L394), [quantize/quantize_model.py, L416–L425](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_model.py#L416-L425)). The linear conversion retrieves GPTQ scales, rounds the transposed weights back into codes and permutes both codes and scales for the Marlin layout ([quantize/quant_linear_layers.py, L51–L84](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_linear_layers.py#L51-L84), [quantize/quantize_helpers.py, L203–L241](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_helpers.py#L203-L241)). The packed weights use INT32 buffers and the scales use FP16 ([quantize/quant_linear_layers.py, L21–L42](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_linear_layers.py#L21-L42)). Section 4.1 ([p. 8](https://openreview.net/pdf?id=iOGu4wtDTF#page=8)) describes BF16 as the general computation dtype. The released packed route explicitly switches to FP16.

The evaluation driver reads one layer-ratio JSON and sends it to the model builder ([main.py, L27–L40](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/main.py#L27-L40), [modeling/build_models.py, L48–L66](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/build_models.py#L48-L66)). The packed decoder constructors size the MLP and attention projections from these entries ([modeling/llama/modeling_qllama.py, L77–L89](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/modeling_qllama.py#L77-L89), [modeling/llama/llama_uniql_qblocks.py, L29–L43](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L29-L43), [modeling/llama/llama_uniql_qblocks.py, L67–L96](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L67-L96)).

[modeling/llama/modeling_qllama.py, L461–L467](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/modeling_qllama.py#L461-L467) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        model = cls(config, device="cpu", **kwargs) # we always load model on cpu first to save memory
        loaded_model = load_state_dict_hf(pretrained_model_name, device="cpu", cache_dir=cache_dir)
        if kwargs.get("layer_ratio_config", None) is not None:
            model_name, model_type = model_name_and_type(pretrained_model_name)
            model_helper = ModelHelperRegistry[model_type](model_config=model.config)
            loaded_model = slice_quantized_weights(model, model_helper, loaded_model)
            model.load_state_dict(loaded_model, strict=True)
```

This example adapts on checkpoint load. It loads the full state onto CPU, slices tensors for the requested shapes and checks the result strictly. A different requested ratio would require repeating that preparation in the shown driver. No utilization monitor changes the widths on each generated token.

The loader unpacks the MLP projections and selects matching leading channels and group scales ([modeling/modeling_helpers.py, L376–L400](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L376-L400), [modeling/modeling_helpers.py, L427–L443](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L427-L443)). Queries and keys use the paired layout discussed earlier.

[modeling/modeling_helpers.py, L480–L485](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L480-L485) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    wq_full_recovered = rearrange(wq_full_recovered, 'h (n d)-> h n d', d=head_dim)  # [Din Dout] -> [h, n, d], h: hidden_size
    half = head_dim // 2
    hd_half = reduced_head_dim // 2
    loaded_wq = torch.cat([wq_full_recovered[:, :, :hd_half],
                            wq_full_recovered[:, :, half:half+hd_half]], dim=-1)
    loaded_wq = rearrange(loaded_wq, 'h n d -> h (n d)', d=reduced_head_dim).contiguous()
```

Their scales and rotary indices follow the same two slices ([modeling/modeling_helpers.py, L496–L512](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L496-L512), [modeling/modeling_helpers.py, L658–L662](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L658-L662)). Value channels take a simple prefix per head ([modeling/modeling_helpers.py, L552–L587](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L552-L587)). The output projection needs extra work because concatenating narrower heads can change which elements share an input group. The loader first reconstructs floating weights using the old scales ([modeling/modeling_helpers.py, L619–L642](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L619-L642)).

[modeling/modeling_helpers.py, L645–L647](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L645-L647) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    w_full_recovered = rearrange(w_full_recovered, '(n d) h -> n d h', d=head_dim)  # [Din Dout] -> [n d h], h: hidden_size
    loaded_wq = w_full_recovered[:, :reduced_head_dim, :]
    loaded_wq = rearrange(loaded_wq, 'n d h -> (n d) h', d=reduced_head_dim).contiguous()
```

[modeling/modeling_helpers.py, L650–L650](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/modeling_helpers.py#L650-L650) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
    _, marlin_qqq_loaded_wq, loaded_scale = w4a16_quantize(loaded_wq, num_bits, group_size, scale=None, pad_out=pad_n)
```

Passing `scale=None` computes fresh scales for the regrouped weights ([quantize/quantize_helpers.py, L98–L122](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_helpers.py#L98-L122), [quantize/quantize_helpers.py, L203–L205](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quantize_helpers.py#L203-L205)). This is a second rounding opportunity without repeating the earlier GPTQ compensation. Measuring only the accuracy of a masked full-width model would miss it.

## 8. Follow the narrower forward pass

The configured attention retains the original head dimension for its scale while using the reduced dimension for its tensor views ([modeling/llama/llama_uniql_qblocks.py, L72–L80](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L72-L80), [modeling/llama/llama_uniql_qblocks.py, L120–L133](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L120-L133), [modeling/llama/llama_uniql_qblocks.py, L145–L158](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L145-L158)). The documented Triton version selects the indexed rotary kernel ([README.md, L28–L35](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/README.md#L28-L35), [modeling/llama/llama_uniql_qblocks.py, L23–L27](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/llama/llama_uniql_qblocks.py#L23-L27)). Each group reuses one index vector across its query heads. The kernel loads first-half indices, gathers frequencies and rotates both halves in place ([modeling/rope_triton.py, L90–L102](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/rope_triton.py#L90-L102), [modeling/rope_triton.py, L106–L123](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/modeling/rope_triton.py#L106-L123)). The index buffer stores both halves even though the fused lookup needs only one.

[quantize/quant_linear_layers.py, L96–L103](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_linear_layers.py#L96-L103) · commit `92f8670504924c8384ec4b378857496f767c2416`

```python
        x = x.view(-1, x_shape[-1]).contiguous() # must squeeze the tensor first
        if self.pad_in != 0:
            x = torch.nn.functional.pad(x, (0, self.pad_in), "constant", 0)
        y = quant_linear_cuda.w4a16o16_gemm(
            x,
            self.weight,
            self.scale,
            self.workspace,
```

The packed projection pads the input when needed and trims extra output columns afterward ([quantize/quant_linear_layers.py, L104–L116](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/quantize/quant_linear_layers.py#L104-L116)). The extension infers group size from the scale tensor, checks workspace size, allocates FP16 output and launches the Marlin kernel ([csrc/linear/marlin_gemm_kernel.cuh, L1005–L1046](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/csrc/linear/marlin_gemm_kernel.cuh#L1005-L1046)). The main driver then passes the prepared model to its evaluation wrapper with a maximum length of 2,048 and the requested task list ([main.py, L43–L57](https://github.com/enyac-group/UniQL/blob/92f8670504924c8384ec4b378857496f767c2416/main.py#L43-L57)).

**Verification limits.** Source ranges and excerpts were checked against the local snapshot. Its missing submodules and lack of a local Git object database limit independent verification of the external code and revision. The coordinate example follows directly from the two indexing rules. No downloaded code, GPU kernels, training, checkpoint load, accuracy or latency tests were run. The Mamba and hybrid branches require separate traces.
