# 265 · ParisKV: Fast and Drift-Robust KV-Cache Retrieval for Long-Context LLMs

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf) · [amy-77/ParisKV at `db7ad7f59ebe5670f9f2e1092b1b689802dda7c5`](https://github.com/amy-77/ParisKV/tree/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5)

## Resolve the Qwen configuration

[Section 4, pp. 4–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=4) builds an index over older keys. A coarse collision count identifies candidates, a four-bit approximation reranks them and attention reads the selected original keys and values. The index accelerates selection. Its low-bit codes never replace the values in the final weighted sum.

The quick start sets up a single Qwen3-8B conversation ([README.md L120–146](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/README.md#L120-L146)) and requests `PolarANN` ([README.md L149–155](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/README.md#L149-L155)). Generation passes the optional configuration to the model-specific initializer ([model_hub/LLM.py L389–399](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/LLM.py#L389-L399), [model_hub/LLM.py L421–425](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/LLM.py#L421-L425)). Without an explicit dictionary the initializer reads the model's JSON file ([model_hub/qwen.py L249–263](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/qwen.py#L249-L263)).

[config/Qwen3-8B.json L1–13](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/config/Qwen3-8B.json#L1-L13)

```json
{
    "PolarANN": {
        "sink_size": 4,
        "local_size": 512,
        "core": 22,
        "nprobe": 150,
        "cache_unit_size": 8,
        "cache_cluster_num": 450,
        "dynamic_update_interval": 512,
        "final_topk": 2048,
        "codebook_path": "./turboquant/codebooks/codebook_d128_m8_Kr1_Kw256_rabitq_sign.json"
    }
}
```

[model_hub/qwen.py L297–305](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/qwen.py#L297-L305)

```python
                "num_gpus": self.num_gpus,
                "model_size": int(re.search(r'(\d+)[B]', self.model_name).group(1)),
                "enable_offload": polar_config.get("enable_offload", False),
                "dynamic_update_interval": polar_config.get("dynamic_update_interval", 128),
                "final_topk": polar_config.get("final_topk", 100),
            }
            
            if "codebook_path" in polar_config:
                polar_cache_kwargs["codebook_path"] = polar_config["codebook_path"]
```

This resolves two differences from a reading of the cache in isolation. The constructor specifies 100 final entries and offload enabled ([cache_hub/polar_cache.py L123–127](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L123-L127)). The supplied Qwen file sets a cap of 2,048, and the wrapper supplies false for the absent offload field. The page-six experimental setting of 100 and the CPU retrieval design in [§4.2.3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=6) therefore describe a different configuration. The base cache imported at [model_hub/qwen.py L273–280](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/qwen.py#L273-L280) is the subject here.

## Split the prompt into three regions

The Qwen wrapper distinguishes prefill from decode ([model_hub/qwen.py L350–359](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/model_hub/qwen.py#L350-L359)). In the single-sample path ([cache_hub/polar_cache.py L379–387](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L379-L387)) the cache saves original vectors and builds index arrays for the retrieval interval ([cache_hub/polar_cache.py L554–601](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L554-L601)). The initial sink is four tokens and the local window is 512. During generation an additional buffer can enlarge the always-visible local suffix.

[cache_hub/polar_cache.py L656–668](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L656-L668)

```python
        total_len = self.current_seq_len[layer_idx]
        steady_threshold = self.steady_size

        if self.input_length >= steady_threshold:
            update_buffer_size = max(0, total_len - self.input_length) % self.dynamic_update_interval
        elif total_len >= steady_threshold:
            update_buffer_size = (total_len - steady_threshold) % self.dynamic_update_interval
        else:
            update_buffer_size = 0

        local_end = max(total_len - update_buffer_size, self.sink_size)
        local_start = max(self.sink_size, local_end - self.local_size)
        retrieval_length = max(0, local_start - self.sink_size)
```

The returned local indices extend to the actual current length ([cache_hub/polar_cache.py L670–684](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L670-L684)). This explains why subtracting exactly 516 from the total length only recovers the middle length at a buffer boundary. The single-sample path maintains separate code, block-weight, packed-direction and cluster-population arrays.

[cache_hub/polar_cache.py L591–601](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L591-L601)

```python
        codebook_batch, block_weight_batch, packed4b_batch = self.batch_encode(
            keys_to_encode, layer_idx=layer_idx, return_rabitq=USE_RABITQ_RERANK)

        self.codebook_gpu[layer_idx][batch_idx, :, :, retrieval_start:retrieval_end] = codebook_batch[0]
        if USE_RABITQ_RERANK:
            self.key_block_weight_gpu[layer_idx][batch_idx, :, :, retrieval_start:retrieval_end] = block_weight_batch[0]
            self.key_4bit_packed_gpu[layer_idx][batch_idx, :, :, retrieval_start:retrieval_end, :] = packed4b_batch[0]

        # Cluster counts
        self.cluster_key_counts_gpu[layer_idx][batch_idx] = self._count_cluster_keys(
            codebook_batch, codebook_batch.device)[0]
```

## Build sign codes and a more precise direction estimate

[Equations 4–6, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=4) split a rotated key into contiguous subspaces. The implementation generates diagonal signs from a fixed seed ([cache_hub/polar_cache.py L56–64](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L56-L64)) and checks the loaded codebook dimensions ([cache_hub/polar_cache.py L70–86](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L70-L86)). It defaults to one signed Hadamard round ([cache_hub/polar_cache.py L21–22](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L21-L22)).

[cache_hub/polar_cache.py L937–947](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L937-L947)

```python
        bs, kv_heads, seq_len, head_dim = Y.shape
        key_norm = torch.linalg.vector_norm(Y, ord=2, dim=-1, keepdim=True)
        Y_normalized = Y / key_norm.clamp(min=1e-8)
        key_norm = key_norm.squeeze(-1)

        Y_rotated = Y_normalized
        for round_idx in range(DEFAULT_SRHT_ROUNDS):
            Y_rotated = Y_rotated * self.quantizer.srht_diagonal_signs[round_idx]
            Y_rotated = hadamard_transform(Y_rotated, scale=self._hadamard_scale)

        Y_blocks = Y_rotated.view(bs, kv_heads, seq_len, self.quantizer.B, self.quantizer.m)
```

[cache_hub/polar_cache.py L949–952](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L949-L952)

```python
        # Direction quantization: bitpack sign(u) directly
        bits = (Y_blocks >= 0)
        angular_codes_u8 = (bits * self._bitpack_shifts).sum(dim=-1, dtype=torch.uint8)
        codebook = angular_codes_u8.permute(0, 1, 3, 2).contiguous()
```

For head width 128 and subspace width eight, each key has sixteen sign IDs. All 256 patterns in eight dimensions have equal coordinate magnitude in the sign codebook. Maximizing their inner product chooses each sign independently. Packing the coordinate comparisons therefore implements nearest-direction assignment in this special codebook. A zero component uses the positive sign.

The reranker needs more information than the orthant. Each block is divided by its radius and the absolute unit coordinates are bucketized into eight magnitudes ([cache_hub/polar_cache.py L957–969](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L957-L969)). A sign bit and three magnitude bits make one nibble.

[cache_hub/polar_cache.py L887–893](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L887-L893)

```python
    def _pack_4bit_codes(self, signs: torch.Tensor, magnitudes: torch.Tensor) -> torch.Tensor:
        """Pack 1-bit sign + 3-bit magnitude into 4-bit (2 values per byte)."""
        v4bit = (signs.to(torch.uint8) << 3) | magnitudes
        v_even = v4bit[..., 0::2]
        v_odd = v4bit[..., 1::2]
        packed = (v_odd << 4) | v_even
        return packed.to(torch.uint8).contiguous()
```

[Equations 7–9, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=5) compensate for shrinkage. If $u$ is the block direction and $v$ its signed decoded approximation, their dot product is $\sum_j |u_j|\,|v_j|$ because the signs agree. This is the alignment used in the denominator.

[cache_hub/polar_cache.py L970–978](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L970-L978)

```python
        packed_4bit = self._pack_4bit_codes(bits, t_codes_u8)
        # alpha^(4b) = sum(a[t_j] * |u_j|)
        alpha4b = (a_vals * abs_u).sum(dim=-1, dtype=torch.float32)
        alpha4b = alpha4b.clamp(min=1e-6)
        # weight = (r / alpha) * ||k|| (RaBitQ formula)
        block_weight = (block_radii / alpha4b) * key_norm.unsqueeze(-1)
        block_weight = block_weight.permute(0, 1, 3, 2).to(torch.bfloat16).contiguous()
        packed_4bit = packed_4bit.permute(0, 1, 3, 2, 4).contiguous()
        return codebook, block_weight, packed_4bit
```

The block weight absorbs both the normalized block radius and the original key norm. The lower bound on the alignment avoids division by zero. Per 128-coordinate key the three index arrays require sixteen sign bytes, 64 packed direction bytes and 32 bytes of bfloat16 weights, before shared counts and the original KV tensors.

## Decide whether retrieval runs

At decode a single averaged query represents all query heads sharing a KV head. The algorithm uses the mean **before** normalizing and rotating it ([cache_hub/polar_cache.py L915–922](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L915-L922)). Opposing head directions can consequently cancel.

[cache_hub/polar_cache.py L1027–1036](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1027-L1036)

```python
        bs, seqlen_q, head_q, head_dim = queries.shape
        query_group = queries[:, 0, :, :]
        queries_reshaped = query_group.view(bs, self.kv_head, self.group_size, self.head_dim)
        query_avg_gpu = queries_reshaped.mean(dim=2)
        query_batch = query_avg_gpu.unsqueeze(2)

        min_total_for_retrieval = max(
            self.FULL_ATTENTION_THRESHOLD,
            self.sink_size + self.local_size + self.final_topk * 2)
        use_full_attention = (total_length < min_total_for_retrieval) or (valid_length <= 0)
```

For this file the minimum total length is $\max(2000,4+512+2\cdot2048)=4612$. Below that length, or when no valid retrieval region exists, the cache uses the full-attention path ([cache_hub/polar_cache.py L1038–1046](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1038-L1046)). A short demonstration prompt thus need not exercise approximate selection at all.

The candidate fraction and collision fraction are passed in that order ([cache_hub/polar_cache.py L1057–1070](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1057-L1070)). They depend on retrieval length, distinct from total length.

[cache_hub/polar_cache.py L1113–1124](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1113-L1124)

```python
    def _get_adaptive_ratios(self, retrieval_len):
        """Adapt candidate_ratio and collision_ratio based on retrieval zone length."""
        if retrieval_len < 5000:
            return 0.5, 0.5
        elif retrieval_len < 10000:
            return 0.25, 0.3
        elif retrieval_len < 30000:
            return 0.2, 0.25
        elif retrieval_len < 100000:
            return 0.1, 0.2
        else:
            return 0.1, 0.2
```

At a middle length of 20,000, the pair is $(0.2,0.25)$. Thus the coarse stage forwards 4,000 candidates, although the final cap is only 2,048.

## Count nested collisions and refine the shortlist

[Section 4.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=5) awards larger bonuses to closer centroid matches. The code scores each centroid against the query block, orders them and uses the population of each cluster to express the six cutoffs in numbers of keys.

[cache_hub/polar_cache.py L1214–1229](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1214-L1229)

```python
        kv_len = codebook.shape[3]

        scores = torch.matmul(q_blocks, self._V_omega_gpu_T)
        sorted_cluster_ids = scores.argsort(dim=-1, descending=True).to(torch.int64)

        cluster_key_counts = self.cluster_key_counts_gpu[layer_idx]

        tier_ratios = [0.05, 0.15, 0.30, 0.50, 0.75, 1.0]
        tier_counts = [int(math.ceil(kv_len * collision_ratio * ratio)) for ratio in tier_ratios]

        cache_cnt = self._update_cache_cnt_fused(
            sorted_cluster_ids,
            cluster_key_counts,
            codebook,
            tier_counts,
        )
```

The helper imported at [cache_hub/polar_cache.py L349–354](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L349-L354) uses cumulative bitsets. It subtracts the current cluster's own population from its cumulative count ([cache_hub/collision_fused/collision.cu L122–126](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/collision_fused/collision.cu#L122-L126)). Inclusion depends on how many keys preceded the cluster. An entire boundary cluster can enter a tier.

[cache_hub/collision_fused/collision.cu L133–139](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/collision_fused/collision.cu#L133-L139)

```cuda
    #pragma unroll
    for ( int i = 0; i < TIER_NUM; i++){
        int target_num = params.tier_counts[i];
        if (count < target_num){
            atomicOr(&(bits_tiers[i].data[index / 32]), 1u << (index % 32));
        }
    }
```

[cache_hub/collision_fused/collision.cu L213–223](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/collision_fused/collision.cu#L213-L223)

```cuda
            const int idx_0 = target_cluster_id / 32;
            const uint32_t mask = 1u << (target_cluster_id % 32);

            // Tiers are cumulative bitsets; count hits across tiers.
            #pragma unroll
            for (int t = 0; t < NUM_TIERS; t++) {
                bool hit = tier_bits_smem[ i * NUM_TIERS + t ].data[idx_0] & mask;
                // bool hit = tier_bits_smem[ 0 ].data[idx_0] & mask;
                if (hit){
                    cnt += 1;
                }
```

A sign ID in the tightest tier also hits the looser tiers. One subspace can contribute up to six votes. The subsequent radix selection requests at least one entry and otherwise rounds the candidate count upward ([cache_hub/polar_cache.py L1237–1242](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1237-L1242)).

For sixteen blocks of eight the path calls a specialized CUDA reranker ([cache_hub/polar_cache.py L1264–1279](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1264-L1279)). It retrieves the nibbles, applies their signs to the magnitude table ([cache_hub/rerank/rerank.cu L101–120](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/rerank/rerank.cu#L101-L120)), writes decoded blocks to an auxiliary array ([cache_hub/rerank/rerank.cu L122–125](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/rerank/rerank.cu#L122-L125)) and weights the block products.

[cache_hub/rerank/rerank.cu L127–136](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/rerank/rerank.cu#L127-L136)

```cuda
            __nv_bfloat16 temp_res = __float2bfloat16(0.0f);
            #pragma unroll
            for (int j = 0; j < 8; j++){
                temp_res += bit4_keys[j] * q_blocks[j];
            }
            res += temp_res * bit4_weight;
        }
        res *= q_norm;
        // store
        approx_scores_ptr[global_id] = res;
```

The alternative tensor implementation makes the same sequence explicit at [cache_hub/polar_cache.py L1281–1298](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1281-L1298). The approximate score restores the query norm once, after summing over subspaces. The final gather converts shortlist-relative ranks back to indices in the retrieval region.

[cache_hub/polar_cache.py L1300–1304](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1300-L1304)

```python
        actual_topk = min(self.final_topk, approx_scores.shape[-1])
        _, rerank_indices = torch.topk(approx_scores, k=actual_topk, dim=-1)
        final_indices = torch.gather(coarse_indices, dim=2, index=rerank_indices)

        return final_indices
```

## Read original vectors and maintain the index

The offload option supplies GPU-selected indices to a gather from pinned CPU storage ([cache_hub/polar_cache.py L1075–1088](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1075-L1088)). The selected Qwen configuration instead adds the middle-region start and gathers from resident arrays.

[cache_hub/polar_cache.py L1090–1095](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1090-L1095)

```python
                topk_indices_abs = topk_indices_batch + retrieval_start
                all_indices = torch.cat([sink_indices_exp, topk_indices_abs, local_indices_exp], dim=2)
                all_indices_exp = all_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
                concat_keys = torch.gather(self.unified_keys_gpu[layer_idx], 2, all_indices_exp)
                concat_values = torch.gather(self.unified_values_gpu[layer_idx], 2, all_indices_exp)
                del all_indices, all_indices_exp, topk_indices_abs
```

The resulting tensors go to FlashAttention with the original queries ([cache_hub/polar_cache.py L1097–1107](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L1097-L1107)). Heads sharing a shortlist can assign different probabilities. The approximate products themselves never supply those final probabilities.

The decode updater increments the shared counter at layer zero and checks the interval ([cache_hub/polar_cache.py L860–879](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L860-L879)). At a positive multiple of 512 buffered tokens it calls the index update, which encodes the newly eligible region and refreshes the arrays ([cache_hub/polar_cache.py L743–778](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L743-L778)).

[cache_hub/polar_cache.py L877–881](https://github.com/amy-77/ParisKV/blob/db7ad7f59ebe5670f9f2e1092b1b689802dda7c5/cache_hub/polar_cache.py#L877-L881)

```python
                if buffer_tokens > 0 and buffer_tokens % self.dynamic_update_interval == 0:
                    self._update_polar_index()
                    self._pending_buffer_reset = True

        return None, None
```

The numerical sizes here follow from the pinned configuration and shape rules. CUDA compilation, actual transfer overlap, recall and model execution remain unverified.
