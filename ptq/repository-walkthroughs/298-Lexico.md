# Lexico | Where does a sparse cache become dense again?

**Junhyuck Kim et al.** *Lexico: Extreme KV Cache Compression via Sparse Coding over Universal Dictionaries*, ICML 2025. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf) · [Pinned source tree](https://github.com/krafton-ai/lexico/tree/25cd98aca51362ffa5061ba2b29f1f0f42911c82). The local checkout is `ptq/codebases/git-clones/krafton-ai/lexico/HEAD`.

Lexico separates the model-specific cost of learning a dictionary from the per-request cost of encoding cache rows. [§2.2, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=3) approximates a head vector k of width m by Dy, where D has N columns and y has only s active coefficients. The stored row needs the locations and magnitudes of those coefficients. The attention computation can use that representation in several ways. The distinction between storage and arithmetic is especially important in this release.

## Training the dictionary that generation expects

The README trains a Llama-3.2-3B-Instruct dictionary with N = 4,096 and s = 8, then asks for a model-specific file mapping ([README.md, L49–L65](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/README.md#L49-L65)). The checked-in mapping points to a local training output ([lexico/path_to_dictionary.json, L1–L3](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/path_to_dictionary.json#L1-L3)). The named tensor file is absent from the pinned tree. The example therefore depends on a separately produced dictionary and model weights.

[§2.3, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=4) calls for independent key and value dictionaries at every layer. The trainer loads a half-precision causal model in evaluation mode and reads its layer count, head width and KV head count ([lexico/dictionary_learning/train.py, L33–L45](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L33-L45)). It samples WikiText-103 through two buffers, with the optimizer attached to the dictionary model alone ([lexico/dictionary_learning/train.py, L47–L57](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L47-L57)). The buffer runs the original model without gradients and requests its actual KV cache ([lexico/dictionary_learning/utils.py, L21–L32](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/utils.py#L21-L32)).

[lexico/dictionary_learning/utils.py, L34–L41](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/utils.py#L34-L41)

```python
                kvs = []
                for l in range(self.cfg["num_hidden_layers"]):
                    keys, values = past_key_values[l]
                    kvs.append(keys)
                    kvs.append(values)
                kvs = torch.stack(kvs).permute(1, 3, 2, 0, 4).reshape(-1, self.cfg["num_hidden_layers"] * 2, self.cfg["head_dim"])
                mask = attention_mask.view(-1, 1).repeat(1, self.cfg["num_key_value_heads"]).view(-1)
                kvs = kvs[mask.bool()]
```

The alternating order is K₀, V₀, K₁, V₁ and so on. A training example is a token-head pair with one vector per entry of that list. Padding positions are removed before shuffling the buffer ([lexico/dictionary_learning/utils.py, L43–L57](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/utils.py#L43-L57)). Heads supply examples to the same layer-specific dictionary. “Universal” here refers to reusing the fitted atoms across prompts and tasks.

The autoencoder allocates 2L matrices of shape m × N, initializes them with Kaiming uniform draws and normalizes their columns ([lexico/dictionary_learning/model.py, L15–L22](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/model.py#L15-L22)). The encoder fixes the current dictionary while computing codes.

[lexico/dictionary_learning/model.py, L24–L30](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/model.py#L24-L30)

```python
    @torch.no_grad()
    def encode(self, k):
        DTD = torch.bmm(self.D.permute(0, 2, 1), self.D)
        indices, values, _, _, _, _ = omp_v0(self.D, k.transpose(0, 1), DTD, self.s)
        y = torch.zeros((self.L, k.size(0), self.n), device=self.cfg["device"])
        y.scatter_(-1, indices.to(torch.int64), values.squeeze(-1))
        return y.transpose(0, 1)
```

This training path expands the selected coefficients into a dense N-vector so the decoder can use a batched linear contraction. [Figure 3, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=4) alternates sparse coding and dictionary descent. The release computes mean squared reconstruction error through that decoder ([lexico/dictionary_learning/model.py, L32–L39](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/model.py#L32-L39)). The gradient reaches D through reconstruction while the pursuit choices stay fixed for the step.

[lexico/dictionary_learning/model.py, L41–L46](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/model.py#L41-L46)

```python
    @torch.no_grad()
    def normalise_decoder_weights(self):
        D_normalised = self.D / self.D.norm(dim=-2, keepdim=True)
        D_grad_proj = (self.D.grad * D_normalised).sum(-2, keepdim=True) * D_normalised
        self.D.grad -= D_grad_proj
        self.D.data = D_normalised
```

The subtracted component is parallel to the current unit atom. The training loop calls this routine between backpropagation and Adam ([lexico/dictionary_learning/train.py, L61–L68](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L61-L68)). Column normalization thus precedes the optimizer update. There is no additional normalization between the last update and saving the dictionary ([lexico/dictionary_learning/train.py, L77–L92](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L77-L92), [lexico/dictionary_learning/model.py, L53–L56](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/model.py#L53-L56)). The defaults match the manuscript’s 20 epochs, learning rate 10⁻⁴ and cosine schedule ([lexico/dictionary_learning/train.py, L17–L24](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L17-L24), [lexico/dictionary_learning/train.py, L56–L59](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/dictionary_learning/train.py#L56-L59)). An epoch here counts batches from the number of input texts, while a batch itself contains sampled KV rows.

## One pursuit step and its storage cost

[§2.2, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=3) adopts orthogonal matching pursuit. The solver initializes squared residual norms and all dictionary correlations, then allocates a small triangular factor per signal and a workspace for selected Gram rows ([lexico/omp.py, L25–L35](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L25-L35)). Each iteration selects the atom with the largest absolute residual correlation.

[lexico/omp.py, L64–L65](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L64-L65)

```python
        sets[k] = projections.abs().argmax(2)
        torch.gather(XTX, 1, sets[k, :, :, None].expand(-1, -1, XTX.shape[2]), out=D_mybest[:, :, k, :])
```

For later atoms the code uses the previous selected directions to update the inverse Cholesky factor ([lexico/omp.py, L66–L78](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L66-L78)). The following scalar correction reduces the residual norm and updates the correlations for the next choice.

[lexico/omp.py, L80–L85](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L80-L85)

```python
        temp_a_F = temp_F_k_k * torch.gather(projections, 2, sets[k, :, :, None])
    
        normr2.sub_((temp_a_F * temp_a_F).squeeze(-1))

        projections -= temp_a_F * D_mybest[:, :, k, :]
        a_F[k] = temp_a_F
```

The final coefficients come from the triangular transformation of the collected scalars ([lexico/omp.py, L86–L92](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L86-L92)). This refits the weights on the selected support. The optional tolerance path tracks the first iteration at which each signal meets its relative error bound ([lexico/omp.py, L37–L62](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L37-L62)). The example leaves that threshold unset, so every row receives the configured number of slots.

The inference wrapper computes DᵀD on each call, then converts the solver outputs to compressed sparse row form ([lexico/omp.py, L94–L104](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L94-L104)).

[lexico/omp.py, L106–L112](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/omp.py#L106-L112)

```python
    data = torch.cat([solutions[i, :lengths[i]] for i in range(y.shape[1])]).to(torch.float8_e4m3fn)
    indices = torch.cat([sets[i, :lengths[i]] for i in range(y.shape[1])]).to(torch.int16)

    indptr = torch.zeros(y.shape[1] + 1, dtype=torch.int32, device=sets.device)
    indptr[1:] = lengths.cumsum(dim=0)

    return indptr, indices, data
```

The paper’s [space analysis, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=5) counts FP8 E4M3 coefficients, 16-bit atom IDs and 16-bit row offsets, or 3s + 2 bytes per vector. The direct wrapper here uses 32-bit offsets. For M rows at fixed s its three arrays cost 3sM + 4(M + 1) bytes. With eight coefficients this is 28 bytes per row plus a terminal pointer, before the dictionary, dense buffer and temporary allocations.

The cache flattens rows in position, batch, KV-head order and splits after 20,000 vectors ([lexico/cache_utils.py, L159–L173](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L159-L173)). Above that threshold a separate concatenation path starts the column list as an empty tensor with no explicit dtype ([lexico/cache_utils.py, L175–L191](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L175-L191)). The short-prompt initialization does the same ([lexico/cache_utils.py, L98–L104](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L98-L104)). With the usual FP32 default, concatenating those placeholders with integer IDs can promote the result to floating point. The direct wrapper’s byte count therefore cannot be assumed for every cache path.

## Which cache does the example use?

The available script is `examples/generate.py`. It sets model configuration attributes and explicitly requests eager attention ([examples/generate.py, L26–L39](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/examples/generate.py#L26-L39)).

[examples/generate.py, L16–L24](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/examples/generate.py#L16-L24)

```python
compression_args = {
    "low_cpu_mem_usage": True,
    "buffer_length": 1,
    "approximation_length": 1,
    "max_sparsity": 8,
    "dictionary_size": 4096,
    "error_threshold": None,
    "dictionary_device": "cuda",
}
```

The paper uses a buffer of 128 tokens and moves the oldest one per update ([§3, hyperparameter settings, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=5)). The example keeps just one token and moves one. There are also different standalone cache defaults at [lexico/cache_utils.py, L12–L22](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L12-L22). The script constructs a cache locally but calls `generate` with only input IDs and mask ([examples/generate.py, L44–L60](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/examples/generate.py#L44-L60)). The model takes the values from its own configuration ([lexico/modeling_llama.py, L1191–L1197](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L1191-L1197)).

[lexico/modeling_llama.py, L1336–L1341](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L1336-L1341)

```python
    def generate(self, **inputs):
        inputs["generation_config"] = GenerationConfig(
            cache_implementation="lexico",
            cache_config=self.cache_config,
        )
        return super().generate(**inputs)
```

The generation configuration converts the dictionary of settings into a cache configuration, and the generation mixin constructs the active cache ([lexico/generation_utils.py, L350–L356](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/generation_utils.py#L350-L356), [lexico/generation_utils.py, L1422–L1428](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/generation_utils.py#L1422-L1428)). The model resolves the saved dictionary via model name, N and s, casts to FP16 and separates even and odd entries into the key and value lists ([lexico/modeling_llama.py, L1202–L1221](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L1202-L1221)). This exactly reverses the training buffer’s layer ordering.

## Prefill and the first buffer transfer

The eager attention module rotates Q and K before calling the cache with the two layer dictionaries ([lexico/modeling_llama.py, L389–L405](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L389-L405)). On the first update, any prefix extending beyond the buffer is encoded immediately.

[lexico/cache_utils.py, L87–L90](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L87-L90)

```python
        elif len(self.key_cache) == layer_idx:
            if key_states.shape[-2] > self.buffer_length:
                keys_crow_indices, keys_col_indices, keys_values = self._compress(key_states[:, :, :-self.buffer_length, :], key_dictionary)
                values_crow_indices, values_col_indices, values_values = self._compress(value_states[:, :, :-self.buffer_length, :], value_dictionary)
```

The cache saves the six compressed arrays ([lexico/cache_utils.py, L92–L97](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L92-L97)). The return values for the current attention call still contain the original prompt.

[lexico/cache_utils.py, L106–L108](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L106-L108)

```python
            self.key_cache.append(key_states[:, :, -self.buffer_length:, :])
            self.value_cache.append(value_states[:, :, -self.buffer_length:, :])
            return None, key_states, None, value_states
```

This realizes the full-precision prefill behavior in [§2.4, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=4), even though compression occurs before the actual attention multiplication. The suffix slices can share storage with the larger prompt tensors until a later update allocates replacements.

On the next call, the cache first constructs sparse tensors from the **previous** compressed prefix, promoting indices to INT32 and coefficients to FP16 ([lexico/cache_utils.py, L110–L127](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L110-L127)). It pairs that prefix with the old dense buffer plus the newly supplied rows.

[lexico/cache_utils.py, L129–L137](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L129-L137)

```python
            keys_to_return = [self.key_cache[layer_idx], key_states]
            values_to_return = [self.value_cache[layer_idx], value_states]

            keys_to_return = torch.cat(keys_to_return, dim=-2)
            values_to_return = torch.cat(values_to_return, dim=-2)

            if self.key_cache[layer_idx].shape[-2] >= self.buffer_length:
                keys_crow_indices, keys_col_indices, keys_values = self._compress(self.key_cache[layer_idx][:, :, :self.approximation_length], key_dictionary)
                values_crow_indices, values_col_indices, values_values = self._compress(self.value_cache[layer_idx][:, :, :self.approximation_length], value_dictionary)
```

Once the old buffer is full, the code appends the oldest rows’ sparse representations to the persistent arrays, shifts offsets by the old final offset and refreshes the dense tail ([lexico/cache_utils.py, L139–L152](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/cache_utils.py#L139-L152)). For the current query those outgoing rows still occur exactly once in the dense region. The next query sees them in the compressed prefix. The append uses concatenation and converts coefficient arrays through FP16. The implementation expresses these operations sequentially, although the paper observes that attention and transfer could overlap.

## The algebra survives, the sparse multiplication does not

[§2.4, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=5) moves the dictionary to the query side. Computing qDₖ first avoids reconstructing a full matrix of keys and allows a sparse dot product with each row of the coefficient matrix. The eager path computes ordinary scores for the dense tail ([lexico/modeling_llama.py, L407–L409](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L407-L409)), then handles the prefix.

[lexico/modeling_llama.py, L411–L417](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L411-L417)

```python
        if compressed_key_states is not None:
            query_dictionary_product = torch.matmul(query_states, key_dictionaries[self.layer_idx])
            compressed_key_states = split_csr(compressed_key_states, bsz, self.num_key_value_heads)
            compressed_key_states = repeat_kv(compressed_key_states, self.num_key_value_groups)
            compressed_attn_weights = torch.matmul(query_dictionary_product, compressed_key_states.transpose(2, 3))

            attn_weights = torch.cat([compressed_attn_weights, attn_weights], dim=-1)
```

The helper name `split_csr` hides the decisive allocation.

[lexico/modeling_llama.py, L86–L89](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L86-L89)

```python
    dense_tensor = csr.to_dense()
    dictionary_size = dense_tensor.shape[1]
    dense_tensor = dense_tensor.reshape(-1, bsz, num_kv_heads, dictionary_size)
    return dense_tensor.permute(1, 2, 0, 3)
```

It expands each sparse row to N FP16 entries before restoring batch and head axes. The following matrix multiplication therefore has an N-wide dense contraction. The paper’s O(Nm + Ls) operation count assumes that only s coefficients per historical row participate. This eager implementation can instead perform O(Nm + LN) work for those key scores per query head.

Both score regions share head-width scaling, masking and a single float32 softmax ([lexico/modeling_llama.py, L419–L427](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L419-L427)). Values take a second dense route.

[lexico/modeling_llama.py, L431–L436](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L431-L436)

```python
            value_cache = torch.matmul(compressed_value_states.to_dense(), value_dictionaries[self.layer_idx].transpose(0, 1))
            value_cache = value_cache.reshape(-1, bsz, self.num_key_value_heads, self.head_dim).permute(1, 2, 0, 3).to(value_states.dtype)
            value_cache = repeat_kv(value_cache, self.num_key_value_groups)
            value_states = torch.cat([value_cache, value_states], dim=-2)

        attn_output = torch.matmul(attn_weights, value_states)
```

The code reconstructs historical value rows, restores their position order, repeats grouped heads and concatenates the exact tail. A conventional weighted sum and output projection finish the layer ([lexico/modeling_llama.py, L438–L458](https://github.com/krafton-ai/lexico/blob/25cd98aca51362ffa5061ba2b29f1f0f42911c82/lexico/modeling_llama.py#L438-L458)). The source supports sparse persistent coefficients and the paper’s ordering of score terms. Peak memory and decode cost also depend on the dense coefficient tensors, reconstructed values and buffer copies. They cannot be inferred from the serialized CSR footprint alone.
