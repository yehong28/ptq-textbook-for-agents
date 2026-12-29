# ChanMix | How can one- and three-bit channels share a byte?

**Chengxi Liao and Zeyi Wen.** *Channel-Aware Mixed-Precision Quantization for Efficient Long-Context Inference*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=yjr2jX41qO#page=1) · [Local manuscript text](https://openreview.net/pdf?id=yjr2jX41qO) · [Pinned source tree](https://github.com/cxiliao/ChanMix/tree/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6). The local checkout is `ptq/codebases/git-clones/cxiliao/ChanMix/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6`.

[§3.2, Eqs. (4)–(5), p. 4](https://openreview.net/pdf?id=yjr2jX41qO#page=4) gives a group's quantization step as its range divided by `2ᵇ−1`. At fixed precision, channels with a large range have a larger worst-case rounding error. ChanMix reallocates one bit from a low-range key channel to a high-range channel. It also grants entire retrieval heads higher precision in both keys and values. These two operations have different storage costs. One preserves the bit total, while the other increases it.

## 1. Resolve the Llama configuration

The README lists the efficiency script among the evaluation entry points ([Readme.md, L30–L47](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/Readme.md#L30-L47)). It chooses Meta-Llama-3.1-8B-Instruct and runs a context-memory script and a throughput script ([scripts/eval_efficiency.sh, L3–L10](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/scripts/eval_efficiency.sh#L3-L10)). The latter selects `chanmix` and FlashAttention 2, then exercises generation across prompt and decode calls ([eval/efficiency/memory_throughput.py, L80–L108](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/eval/efficiency/memory_throughput.py#L80-L108), [eval/efficiency/memory_throughput.py, L130–L143](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/eval/efficiency/memory_throughput.py#L130-L143), [eval/efficiency/memory_throughput.py, L40–L48](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/eval/efficiency/memory_throughput.py#L40-L48)). The shared loader dispatches to `load_model_chanmix` and loads the checkpoint in FP16 with automatic placement ([utils.py, L34–L43](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/utils.py#L34-L43), [method/load_model.py, L21–L35](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/load_model.py#L21-L35)).

[method/load_model.py, L48–L51](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/load_model.py#L48-L51)

```python
    if "Meta-Llama-3.1-8B-Instruct" in config.model_name_or_path:
        config.head_percentage = 0.3
        config.head_score_path = f"{current_dir}/ChanMix/channel_config/attn_score-Meta-Llama-3.1-8B-Instruct-len_2852_sink1.json"
        config.cache_profile_path = f"{current_dir}/ChanMix/channel_config/Meta-Llama-3.1-8B-Instruct-kvrange-wiki_1000-vt_1.pkl"
```

The loader takes overrides where provided, replaces the attention forward methods and installs a cache manager on the model configuration ([method/load_model.py, L77–L93](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/load_model.py#L77-L93), [method/load_model.py, L106–L114](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/load_model.py#L106-L114), [method/ChanMix/modeling_flash_forward_patch.py, L366–L369](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/modeling_flash_forward_patch.py#L366-L369)). This launcher supplies no alternative head proportion, bit configuration or grouping. The active settings therefore come from the Llama-specific paths and the following defaults.

[method/ChanMix/chanmix_utils.py, L22–L32](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L22-L32)

```python
        self.random_head_score = False
        self.pseudo_quantize = False # For PPL Testing
        self.k_quantize_bit = 2
        self.k_channel_group_size = 1
        self.v_quantize_bit = 2
        self.v_token_group_size = 1
        self.quantize_dtype = "f8"
        self.group_size = 32
        self.k_token_group_size = self.group_size
        self.v_channel_group_size = self.group_size
        self.residual_size = 128
```

The manager builds different group geometries for K and V. A key group contains one channel over 32 tokens, while a value group contains 32 channels of one token. Both reconstruct into FP16. The `f8` option selects `float8_e4m3fnuz` for scales and minima ([method/ChanMix/chanmix_utils.py, L191–L229](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L191-L229)). The ordinary packed route is active, with pseudo-quantization disabled.

## 2. Reserve the retrieval channels first

[§4.1, pp. 4–5](https://openreview.net/pdf?id=yjr2jX41qO#page=4) describes a repeated sentence prompt and a mask excluding attention sinks and nearby tokens. The aggregate masked attention score identifies retrieval heads ([Fig. 1, p. 5](https://openreview.net/pdf?id=yjr2jX41qO#page=5)). The shipped path starts from the saved scores. The repeated prompt, mask construction and upstream convention for the saved scores are unverified.

The channel map starts with two bits for every K and V coordinate, plus a separate zero-initialized adjustment array. Its width depends on the number of KV heads, so repeated query heads do not duplicate storage ([method/ChanMix/chanmix_utils.py, L34–L52](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L34-L52)).

[method/ChanMix/chanmix_utils.py, L54–L61](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L54-L61)

```python
    def load_retrieval_head_score():
        with open(args.head_score_path, "r") as file:
            head_score = torch.asarray(json.load(file)).flatten()

        # For GQA
        head_score = head_score.view(-1, n_group_size).max(dim=1)[0] # Ordered by max group score
        # head_score = head_score.view(-1, n_group_size).sum(dim=1)    # Ordered by sum group score
        double_head_num = int(head_score.numel() * args.head_percentage)
```

On the Llama configuration four query heads share each KV head. The release takes the maximum within each group and ranks the resulting layer/head combinations globally.

[method/ChanMix/chanmix_utils.py, L66–L73](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L66-L73)

```python
        sorted_score_idx = torch.argsort(head_score, descending=False)

        if args.random_head_score:
            shuffled_indices = torch.randperm(sorted_score_idx.numel())
            sorted_score_idx = sorted_score_idx[shuffled_indices]

        # Select top k head to double the bit
        for g_head_idx in sorted_score_idx[:double_head_num]:
```

The code uses the **smallest** stored scores. The paper describes a larger aggregate score as stronger retrieval. The direction would be consistent if the JSON recorded an inverse measure, such as excluded mass. That interpretation cannot be established from this consumer alone.

A separate arithmetic check of the [pinned Llama score JSON](https://raw.githubusercontent.com/cxiliao/ChanMix/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/channel_config/attn_score-Meta-Llama-3.1-8B-Instruct-len_2852_sink1.json) finds 32 rows of 32 scores. Taking four-way maxima gives 256 KV heads. The 30% setting selects `int(256 × 0.3) = 76`. The final selected maximum is about 505.77 at zero-based layer 5, head 6. The next is 508.33 at layer 21, head 7. This checks the actual ordering without claiming the stored values reproduce the paper's mask.

The chosen heads receive double-width storage flags and two extra bits in both K and V ([method/ChanMix/chanmix_utils.py, L74–L80](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L74-L80)). For equally sized heads the payload mean rises to `2 + 2 × 76/256 = 2.59375` bits per scalar before metadata and any dense suffix. The per-layer proportions may differ because the sort spans layers.

## 3. Trade bits between the remaining key channels

[§4.1, Eqs. (6)–(7), p. 4](https://openreview.net/pdf?id=yjr2jX41qO#page=4) computes a per-channel maximum minus minimum across offline tokens, then clusters those ranges into three classes. The release reads a saved profile, uses the key array of each layer and excludes the already promoted retrieval channels ([method/ChanMix/chanmix_utils.py, L97–L117](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L97-L117), [method/ChanMix/chanmix_utils.py, L175–L185](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L175-L185)). It never runs this range partition on V. The name of the profile refers to 1,000 WikiText examples. Its upstream maximum and minimum collection is outside the traced implementation.

[method/ChanMix/chanmix_utils.py, L87–L95](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L87-L95)

```python
        def cluster_k_cache_2bit(profile_cache):
            cache_max, cache_min = profile_cache.max(), profile_cache.min()
            cache_range = cache_max - cache_min
            init_centers = np.array([cache_min, cache_min + cache_range * 0.5, cache_max]).reshape(-1, 1)
            kmeans = KMeans(n_clusters=init_centers.shape[0], init=init_centers, n_init=1, random_state=0).fit(profile_cache.reshape(-1, 1))
            labels = kmeans.labels_

            # Compensate number of channel
            return np.where(labels == 2)[0].shape[0]
```

The middle initial center is the midpoint of the minimum and maximum ranges. The code uses the **count** assigned label two, initialized at the maximum. It then sorts the eligible channels independently of the labels. The count is capped at one tenth of all key channels in the layer.

[method/ChanMix/chanmix_utils.py, L120–L126](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L120-L126)

```python
            cmp_channel_num = min(n_channel // 10, cmp_channel_num)

            total_cmp_channel_num += cmp_channel_num
            # print(f"layer[{layer_idx}] realloc_num[{realloc_channel_num}] cmp_num[{cmp_channel_num}]")

            k_add_bit[layer_idx][realloc_channel_idx[k_profile_sorted_idx[:cmp_channel_num]]] -= 1
            k_add_bit[layer_idx][realloc_channel_idx[k_profile_sorted_idx[-cmp_channel_num:]]] += 1
```

For a positive count `m`, the smallest `m` ranges lose one bit and the largest `m` gain one. The low cluster's own size never sets the number of one-bit channels. This enforces the matched counts described in [§4.3, Fig. 3, p. 6](https://openreview.net/pdf?id=yjr2jX41qO#page=6), with an extra cap. A corner case is `m=0` because the Python slice `[-0:]` denotes the entire list. The function skips layers with no eligible channels but does not separately guard an empty high cluster.

[method/ChanMix/chanmix_utils.py, L130–L137](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L130-L137)

```python
            k_o2q_idx_map[layer_idx][:2*cmp_channel_num][::2] = realloc_channel_idx[k_profile_sorted_idx[:cmp_channel_num]]
            k_o2q_idx_map[layer_idx][:2*cmp_channel_num][1::2] = realloc_channel_idx[k_profile_sorted_idx[-cmp_channel_num:]]

            # 2. For the rest unallocated channel, append to the rest
            k_o2q_idx_map[layer_idx][2*cmp_channel_num:realloc_channel_num] = realloc_channel_idx[k_profile_sorted_idx[cmp_channel_num:realloc_channel_num-cmp_channel_num]]

            # 3. For the doubled channel, append to last
            k_o2q_idx_map[layer_idx][realloc_channel_num:] = db_channel_idx
```

The first `2m` positions alternate one-bit and three-bit channels. Ordinary channels follow, then the four-bit heads. The utility permutes the bit flags and adjustments accordingly ([method/ChanMix/chanmix_utils.py, L139–L141](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L139-L141)). The flag for each paired position stays at two even when its actual code width becomes one or three. This is how the storage kernel later knows the number of fields in a byte.

## 4. Place the compression step after attention

The patched Llama forward checks the active cache object, slices position information by the manager's stored length and forms the three projections ([method/ChanMix/modeling_flash_forward_patch.py, L48–L66](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/modeling_flash_forward_patch.py#L48-L66)). The order with respect to rotary embeddings is consequential.

[method/ChanMix/modeling_flash_forward_patch.py, L78–L83](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/modeling_flash_forward_patch.py#L78-L83)

```python
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    ################ key value cache quantization #######################
    if not self.config.pseudo_quantize:
        with torch.profiler.record_function("pre_update"):
            key_states, value_states = self.config.kv_quantize_manager.pre_update(key_states, value_states, self.layer_idx)
```

The stored keys are **post-RoPE**. When the manager has no prior tokens it transposes the current K/V and returns them directly. With history it reconstructs each cache into a tensor containing an extra final position, then inserts the new K/V there ([method/ChanMix/quantize_class_v1.py, L806–L831](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L806-L831)). The ordinary FlashAttention call consumes dense operands. Only after the output projection does the manager receive the cache for storage ([method/ChanMix/modeling_flash_forward_patch.py, L126–L146](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/modeling_flash_forward_patch.py#L126-L146)). This implements the prefill and decode order in [§4.3, p. 5](https://openreview.net/pdf?id=yjr2jX41qO#page=5). The compressor does not quantize the prompt before its own attention.

The manager flattens KV heads and head dimensions before invoking each cache's update ([method/ChanMix/quantize_class_v1.py, L834–L841](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L834-L841)). The method configuration defaults to a residual size of 128. Although the loader accepts a residual override, the factory does not pass it into the method constructors ([method/load_model.py, L84–L89](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/load_model.py#L84-L89), [method/ChanMix/chanmix_utils.py, L203–L218](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/chanmix_utils.py#L203-L218), [method/ChanMix/quantize_class_v1.py, L169–L183](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L169-L183)). Each ring has capacity equal to this size plus one token group ([method/ChanMix/quantize_class_v1.py, L99–L111](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L99-L111)).

[method/ChanMix/quantize_class_v1.py, L646–L656](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L646-L656)

```python
        elif residual_length == 0:
            if seq_len >= max_size:
                n_token_group = (seq_len - self.residual_size) // self.token_group_size
                quantized_len = n_token_group * self.token_group_size
                ori_cache = cache[:, :quantized_len, :]

                self.__quantize_store(ori_cache, layer_idx, n_token_group, n_channel_group)

                self.residual_buffer[layer_idx].append(cache[:, quantized_len:, :])
            else:
                self.residual_buffer[layer_idx].append(cache)
```

For example, a 1,001-token prompt leaves 137 dense keys and 128 dense values. The first 864 keys fill 27 complete groups. The first 873 values can each be compressed independently. On later updates the manager appends only the final token. At capacity it advances by one group and compresses the displaced entries ([method/ChanMix/quantize_class_v1.py, L116–L138](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L116-L138), [method/ChanMix/quantize_class_v1.py, L157–L166](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L157-L166), [method/ChanMix/quantize_class_v1.py, L632–L643](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L632-L643)). The two suffixes therefore cover different lengths while reconstructing the same total sequence.

## 5. Compute the quantized groups and their metadata

The runtime min/max routine views the input as batch, token group, token within group, channel group and channel within group. It permutes the two group axes together, takes minima and maxima and scatters the group statistics into reordered positions ([method/ChanMix/quantize_class_v1.py, L362–L378](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L362-L378), [method/ChanMix/quantize_class_v1.py, L380–L395](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L380-L395)). The range denominator comes from the actual bit count at the start of each channel group ([method/ChanMix/quantize_class_v1.py, L10–L11](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L10-L11), [method/ChanMix/quantize_class_v1.py, L615–L623](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L615-L623)). This works because key groups are one channel wide, and the value head promotions cover whole 32-channel groups.

[method/ChanMix/quantize_class_v1.py, L485–L496](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L485-L496)

```python
        cache_min = tl.load(cache_min_ptr + group_offsets + channel_group_offsets)
        cache_max = tl.load(cache_max_ptr + group_offsets + channel_group_offsets)
        group_quantize_range = tl.load(group_quantized_range_ptr + channel_group_offsets)

        # Calculate scale
        scale = (cache_max - cache_min) / group_quantize_range
        tl.store(scale_ptr + group_offsets + channel_group_offsets, scale)

        # Load cache and calculate quantized cache
        q2o_map = tl.load(channel_q2o_map_ptr + channel_offsets)
        cache = tl.load(cache_ptr + token_id * channel_dim + q2o_map)
        quantized_cache = tl.extra.cuda.libdevice.rint((cache - cache_min) / scale).cast(tl.uint8)
```

The gather uses the saved permutation. A one-bit key uses one interval, a three-bit key seven and a retrieval channel fifteen. The minimum is an additive real-valued offset in the coordinate system of the cache. The code rounds to a byte before packing. No explicit minimum step or special case for a constant group appears in these lines. The simple half-step error bound of Eq. (5) also presumes exact metadata.

[method/ChanMix/quantize_class_v1.py, L625–L630](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L625-L630)

```python
        self.scale[layer_idx] = torch.cat([self.scale[layer_idx], scale.to(self.quantize_dtype).view(self.quantize_store_dtype).to(self.scale[layer_idx].device)], dim=1)
        self.zero_point[layer_idx] = torch.cat([self.zero_point[layer_idx], cache_min.to(self.quantize_dtype).view(self.quantize_store_dtype).to(self.scale[layer_idx].device)], dim=1)

        packed_cache = self.__write_cache(quantized_cache, KVBuffer, kv_quant_config)

        KVBuffer.append(packed_cache)
```

The scale and minimum are converted to the configured FP8 type and viewed as raw bytes for storage ([method/ChanMix/quantize_class_v1.py, L257–L274](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L257-L274)). Each 32-element group therefore adds 16 metadata bits, or 0.5 bits per compressed scalar. For the configuration above, the average payload plus these two parameters is 3.09375 bits before dense history, indexing arrays, temporary buffers and allocation overhead. FP8 rounding also changes the reconstructed grid relative to that used during code assignment.

## 6. Pack the fields and restore the original layout

The layout constructor keeps the actual widths alongside the two- or four-bit storage flags. It derives write groups from the flags, and uses cumulative **actual** widths for field shifts and read addresses ([method/ChanMix/quantize_class_v1.py, L29–L45](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L29-L45), [method/ChanMix/quantize_class_v1.py, L47–L67](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L47-L67)).

[method/ChanMix/quantize_class_v1.py, L65–L67](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L65-L67)

```python
        self.channel_offset_bit = (8 - (self.channel_store_bit.cumsum(dim=0) % 8) )
        self.channel_offset_bit[self.channel_offset_bit == 8] = 0
        self.quantize_2_store_idx = (self.channel_quantize_bit.cumsum(dim=0) / 8 - 1 ).ceil().int()
```

For a four-position group with widths `[1,3,1,3]`, the cumulative widths are `[1,4,5,8]` and the right shifts needed to read each field are `[7,4,3,0]`. The widths consume exactly one byte, just as `[2,2,2,2]` would. The writer gathers four entries at a time for this flag, shifts by the precomputed offsets and sums the non-overlapping fields. A separate branch packs two four-bit entries per byte ([method/ChanMix/quantize_class_v1.py, L567–L599](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L567-L599)).

[method/ChanMix/quantize_class_v1.py, L687–L694](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L687-L694)

```python
        bit_width = tl.load(channel_bit_ptr + channel_offsets, mask=channel_mask)
        bit_offset = tl.load(channel_offset_bit_ptr + channel_offsets, mask=channel_mask)

        # Load packed cache
        q2s_idx = tl.load(channel_q2s_idx_ptr + channel_offsets, mask=channel_mask)
        packed_cache = tl.load(packed_cache_ptr + token_id * packed_channel_dim + q2s_idx)

        quantized_cache = (packed_cache >> bit_offset) & ((1 << bit_width)-1)
```

[method/ChanMix/quantize_class_v1.py, L701–L708](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L701-L708)

```python
        scale = tl.load(scale_ptr + token_group_offsets * channel_group_num + channel_group_offsets)
        zero_point = tl.load(zero_point_ptr + token_group_offsets * channel_group_num + channel_group_offsets)

        # Load q2o_idx_map
        o2q_map = tl.load(channel_o2q_map_ptr + channel_offsets, mask=channel_mask)

        # Calculate and write back to cache
        tl.store(cache_ptr + token_id * channel_dim + o2q_map, quantized_cache * scale + zero_point)
```

On read, the manager reinterprets the FP8 metadata and converts it to FP16. The kernel extracts each integer, applies the inverse affine map and scatters to the projection's original channel position ([method/ChanMix/quantize_class_v1.py, L717–L726](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L717-L726), [method/ChanMix/quantize_class_v1.py, L733–L751](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L733-L751)). The remaining dense suffix is copied into place, leaving the final slot for the new token. A cache short enough to have only a suffix bypasses unpacking entirely ([method/ChanMix/quantize_class_v1.py, L753–L763](https://github.com/cxiliao/ChanMix/blob/29d7b4d6ec92dbc8a083ee69dfc2b26e924e77c6/method/ChanMix/quantize_class_v1.py#L753-L763)).

This separation explains the compatibility with FlashAttention claimed on [p. 6](https://openreview.net/pdf?id=yjr2jX41qO#page=6). The packed representation persists between steps, while attention sees a reconstructed full-length tensor. The arithmetic above describes persistent code and metadata sizes. Peak memory must also account for that reconstruction. The comparison verifies the saved score ordering and source path, without deserializing the range profile, executing Triton or measuring live memory.
