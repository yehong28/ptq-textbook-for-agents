# ZipCache | Which tokens get two bits and what returns to attention?

**Yefei He et al.** *ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification*, NeurIPS 2024. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf) · [Pinned source tree](https://github.com/ThisisBillhe/ZipCache/tree/8833f675a938b019fccc531bfdf932abe6e622ad). The local checkout is `ptq/codebases/ZipCache`.

ZipCache makes two decisions at different points in the forward pass. A few prompt queries estimate which positions can tolerate aggressive compression. After attention, the cache writer separates the rows by precision and packs their codes. The next query sees all positions again. The error comes from reconstructing individual keys and values.

## Following the Llama demonstration

The README directs the reader to a local checkpoint and `zipcache_generation_demo.py` ([README.md, L12–L25](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/README.md#L12-L25)). The script loads a sample prompt, constructs `MyLlamaForCausalLM` with the compression dictionary and uses cached greedy generation for up to 128 new tokens ([zipcache_generation_demo.py, L20–L40](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache_generation_demo.py#L20-L40), [zipcache_generation_demo.py, L42–L56](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache_generation_demo.py#L42-L56)). The dictionary gives separate policies to the two sides.

[zipcache_generation_demo.py, L8–L11](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache_generation_demo.py#L8-L11)

```python
compress_config["compress_mode"] = "mixed_channelwiseQ"
compress_config["quantize_bit_important"] = 4
compress_config["quantize_bit_unimportant"] = 2
compress_config["k_unimportant_ratio"] = 0.4
```

[zipcache_generation_demo.py, L13–L18](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache_generation_demo.py#L13-L18)

```python
compress_config["v_compress_mode"] = "channel_separate_mixed_tokenwiseQ"
compress_config["v_quantize_bit_important"] = 4
compress_config["v_quantize_bit_unimportant"] = 2
compress_config["v_unimportant_ratio"] = 0.4
compress_config["stream"] = True # streaming-gear set to true to perform better efficiency
compress_config["streaming_gap"] = 100 # re-compress every N iteration
```

The ratio here describes the **low-precision** subset. [§5.1, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=8) defines the saliency ratio as the share receiving high precision. For a 1,000-token prompt this demo gives 400 positions per KV head two bits and the other 600 four bits. The payload averages 3.2 bits per coordinate before indices, quantization parameters and the streaming buffer. The example in [Table 2, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=7) uses the opposite split.

The language model instantiates the custom decoder stack ([zipcache/models/modeling_llama.py, L1932–L1934](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L1932-L1934), [zipcache/models/modeling_llama.py, L1756–L1769](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L1756-L1769)). An easily missed branch determines whether the mixed-precision logic runs.

[zipcache/models/modeling_llama.py, L1382–L1388](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L1382-L1388)

```python
        self.self_attn = (
            MixedLlamaAttention(
                config=config, compress_config=compress_config, layer_idx=layer_idx
            )
            if not getattr(config, "_flash_attn_2_enabled", False)
            else LlamaFlashAttention2(config=config)
        )
```

The default path enters `MixedLlamaAttention`, which calls FlashAttention internally. Explicitly enabling the alternative model flag instead selects the other attention class here. The default model branch also prepares a four-dimensional causal mask ([zipcache/models/modeling_llama.py, L1843–L1857](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L1843-L1857)). Both facts matter for understanding the probe calculation.

## The probes estimate saliency before any packing

[§3.1, Eqs. 1–4, p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=4) distinguishes prompt attention from a single-token decode update. In the implementation the cache length contributes to the rotary sequence length. Q and the incoming K receive RoPE before any older rows are concatenated. K and V then expand to the query-head count ([zipcache/models/modeling_llama.py, L749–L773](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L749-L773)). A multi-token call enters the probe branch.

[zipcache/models/modeling_llama.py, L775–L781](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L775-L781)

```python
        if q_len > 1: ## prefill phase, identify salient tokens
            # probe_ids = torch.randint(0, q_len, (int(q_len*0.1),)) ## use rand tokens
            # probe_ids = torch.arange(q_len-int(q_len*0.1), q_len) ## use recent tokens
            probe_ids = torch.cat([torch.arange(int(q_len-0.05*q_len), q_len), \
                torch.randint(0, int(q_len-0.05*q_len), (int(0.05*q_len), ))]) ## use rand + recent tokens
            
            probe_query_states = query_states[:,:,probe_ids,:]
```

[§4.3, Eq. 9, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=7) specifies a hybrid of 5% recent and 5% random queries. Here the suffix has length L − floor(0.95L), while floor(0.05L) independent draws come from the earlier prefix. Sampling allows duplicates. All heads and batch elements in the call use the same probe positions. Membership in that set confers no precision guarantee.

[zipcache/models/modeling_llama.py, L782–L787](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L782-L787)

```python
            attn_weights = torch.matmul(probe_query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

            probe_attention_mask = attention_mask[:,:,probe_ids,:]
            attn_weights = attn_weights + probe_attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
```

The explicit score matrix has one row per probe. The code indexes the same rows of the causal mask, normalizes over keys in float32 and converts back to the query dtype. The full prompt attention still runs in a separate FlashAttention call, including the probe queries ([zipcache/models/modeling_llama.py, L836–L848](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L836-L848), [zipcache/models/modeling_llama.py, L953–L957](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L953-L957), [zipcache/models/modeling_llama.py, L999–L1007](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L999-L1007)). The probe work is additional. Its score matrix costs P × L elements per query head for P probes, and the model also prepares the full causal mask on this path. The FlashAttention kernel receives `None` for the mask and a causal flag. The single unpadded prompt in the demo avoids relying on padding support there.

## Which denominator does a sampled column use?

[§4.2, Eq. 7, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=5) sums attention down each key column. Earlier keys have more opportunities to collect mass in a causal matrix. [Equation 8, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=6) divides by the number of nonzero entries in that column. The implementation first sums across query heads sharing a KV head, then across the sampled query rows.

[zipcache/models/modeling_llama.py, L793–L797](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L793-L797)

```python
            attn_weights_less_heads = attn_weights.reshape(bsz, self.num_heads//self.num_key_value_groups, self.num_key_value_groups, len(probe_ids), kv_seq_len).sum(2)
            token_attn_sum = torch.sum(attn_weights_less_heads, dim=[2]) ## for fullcache
            token_attn_sum = token_attn_sum / torch.flip(torch.arange(1,token_attn_sum.shape[-1]+1, device=token_attn_sum.device), dims=(0,)).unsqueeze(0).unsqueeze(0)
            self.unimportant_ids_k = token_attn_sum.topk(int(self.compress_config['k_unimportant_ratio']*q_len), dim=-1, largest=False).indices
            self.unimportant_ids_v = self.unimportant_ids_k
```

The denominator is L, L − 1, …, 1. These are the visibility counts for a full unpadded causal triangle. Substituting the sampled matrix directly into Eq. 8 would instead count probes at or after each position. For example, with L = 100 and five recent plus five random queries, the first position has ten sampled contributions but the implementation divides by 100. The last position has one contribution and divisor one. Relative to an average over sampled observations, the code further favors the recent suffix.

The ascending top-k selects the lowest-scoring positions. During prefill the value side reuses the key IDs directly. Editing only `v_unimportant_ratio` therefore leaves the prompt assignment unchanged. The two ratios are read independently when a new decoding segment is classified.

## Two different quantizers for the selected rows

The current attention output and output projection finish before cache compression ([zipcache/models/modeling_llama.py, L850–L868](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L850-L868)). The implementation removes repeated copies of each KV head, constructs two `MixedPrecisionCompressUnion` objects and passes the selected indices to them ([zipcache/models/modeling_llama.py, L871–L902](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L871-L902)). The cache object builds the complementary high-precision index list per batch member and KV head ([zipcache/models/CompressUtils/compress_class.py, L431–L442](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L431-L442)). Both index lists are needed to recover chronological order.

For K the dispatch table and object state point to channelwise quantization ([zipcache/models/CompressUtils/compress_class.py, L59–L68](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L59-L68), [zipcache/models/CompressUtils/compress_class.py, L453–L462](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L453-L462)). The encoder gathers each precision subset along the token dimension ([zipcache/models/CompressUtils/compress_function.py, L240–L244](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L240-L244)), then computes its own quantization parameters.

[zipcache/models/CompressUtils/compress_function.py, L255–L256](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L255-L256)

```python
    quantized_unimportant_data, _, min_unimportant_data, step_unimportant_data = true_channel_wise_quantize(unimportant_data, quantize_bit_unimportant)
    quantized_important_data, _, min_important_data, step_important_data = true_channel_wise_quantize(important_data, quantize_bit_important)
```

Each subset is permuted to batch × selected positions × flattened KV channels. Minima and maxima reduce over batch and positions for each channel independently.

[zipcache/models/CompressUtils/compress_function.py, L80–L86](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L80-L86)

```python
    C = shape[1] * shape[3]
    min = input.reshape(-1, C).min(dim=0, keepdim=True).values.unsqueeze(0).unsqueeze(0)
    max = input.reshape(-1, C).max(dim=0, keepdim=True).values.unsqueeze(0).unsqueeze(0)
    scale = (max - min) / (2**quantize_bit - 1)
    quantized_input = (input - min) / scale
    quantized_input = quantized_input.round_()
    quantized_input = quantized_input.to(torch.uint8)
```

[§3.2, Eq. 5, p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=4) uses a rounded zero point and a clamped integer. The implementation stores the floating minimum, then rounds (x − min)/step. Reconstruction is min + step × code. These grids coincide when the minimum is an integer multiple of the step, but can differ elsewhere. This branch contains no explicit clipping or guard for a zero range. A single selected row with batch size one, for instance, gives equal extrema for each key channel.

For V the code applies [§4.1, Eq. 6, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=5) **before** the split. The channel divisor is the square root of the largest absolute coordinate over all batch and sequence rows.

[zipcache/models/CompressUtils/compress_function.py, L652–L658](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L652-L658)

```python
    input = (
        input.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(shape[0], shape[2], shape[1] * shape[3])
    ) # bsz, seq_len, num_head*sep_dim
    channel_scale = torch.sqrt(torch.abs(input).reshape(-1, shape[1] * shape[3]).max(dim=0, keepdim=True).values.unsqueeze(0)) ## sqrt(max(abs))
    input = input / channel_scale
```

The encoder restores the head axis, gathers the two groups independently per KV head, and applies the tokenwise quantizer to each group ([zipcache/models/CompressUtils/compress_function.py, L659–L670](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L659-L670), [zipcache/models/CompressUtils/compress_function.py, L681–L686](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L681-L686)). Both groups share the channel divisor ([zipcache/models/CompressUtils/compress_class.py, L555–L566](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L555-L566)). The tokenwise quantizer flattens heads back together and uses a single range per gathered row.

[zipcache/models/CompressUtils/compress_function.py, L1437–L1446](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L1437-L1446)

```python
    input = (
        input.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(shape[0], shape[2], shape[1] * shape[3])
    ) # bsz, seq_len, num_head*sep_dim

    min, max = input.min(dim=-1).values.unsqueeze(-1), input.max(
        dim=-1
    ).values.unsqueeze(-1)
    step = (max - min) / (pow(2, quantize_bit) - 1)
```

This ordering has a consequence when two heads disagree about which positions are salient. Row j in the gathered tensor can contain different original token IDs across heads. Its min and step then describe that composite row. The return path must undo this per-head gathering as well as undoing the channel scaling.

## What persists between generation steps

Both quantizers convert rounded codes to bytes and call the packing functions ([zipcache/models/CompressUtils/compress_function.py, L87–L90](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L87-L90), [zipcache/models/CompressUtils/compress_function.py, L1448–L1458](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L1448-L1458)). The four-bit writer combines corresponding positions from two halves of the last axis ([zipcache/models/CompressUtils/compress_function.py, L50–L60](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L50-L60)). The two-bit writer combines four quarters, requiring that width to be divisible by four ([zipcache/models/CompressUtils/compress_function.py, L4–L14](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L4-L14)). The inverse operation exposes the layout.

[zipcache/models/CompressUtils/compress_function.py, L20–L25](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L20-L25)

```python
    low_end = input & 3
    mid_low_end = (input >> 2) & 3
    mid_high_end = (input >> 4) & 3
    high_end = (input >> 6) & 3
    output = torch.cat((low_end, mid_low_end, mid_high_end, high_end), dim=-1)
    return output
```

For keys each precision subset is unpacked and rescaled with its own min and step, reshaped into heads, then scattered to its original sequence positions ([zipcache/models/CompressUtils/compress_function.py, L269–L304](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L269-L304)). Values use tokenwise reconstruction first ([zipcache/models/CompressUtils/compress_function.py, L1205–L1219](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L1205-L1219), [zipcache/models/CompressUtils/compress_function.py, L696–L703](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L696-L703)). Both scatters happen before restoring the shared channel magnitudes ([zipcache/models/CompressUtils/compress_function.py, L706–L711](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L706-L711)).

[zipcache/models/CompressUtils/compress_function.py, L723–L728](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_function.py#L723-L728)

```python
    decompressed_data = (
        decompressed_data.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(shape[0], shape[2], shape[1] * shape[3])
    )
    decompressed_data *= channel_scale
```

Decoding obtains the prefix length from the cache object and removes the already processed input IDs ([zipcache/models/modeling_llama.py, L2076–L2097](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L2076-L2097)). At the next attention call the previous state returns to dense form.

[zipcache/models/modeling_llama.py, L762–L767](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L762-L767)

```python
            if self.compress_config is not None:
                prev_keys = past_key_value[0].decompress()
                prev_values = past_key_value[1].decompress()

                key_states = torch.cat([prev_keys, key_states], dim=2)
                value_states = torch.cat([prev_values, value_states], dim=2)
```

The packed representation saves persistent payload space. Each attention call still materializes reconstructed historical K and V, concatenates the incoming rows and expands grouped heads. Packed byte counts alone therefore cannot describe peak memory or kernel bandwidth.

## The hundredth decoding step

The cache counter starts at zero ([zipcache/models/CompressUtils/compress_class.py, L407–L416](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L407-L416)). Each streaming read decodes the packed prefix, appends any pending suffix and advances the counter ([zipcache/models/CompressUtils/compress_class.py, L745–L758](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L745-L758)). The subsequent write updates the logical length even when only an uncompressed suffix is saved.

[zipcache/models/CompressUtils/compress_class.py, L733–L740](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/CompressUtils/compress_class.py#L733-L740)

```python
        if self.streaming is True:
            if self.counter % self.streaming_gap == 0:
                self.buffer = None
                self.compress_function(input_tensor, unimportant_ids)
                self.input_shape = input_tensor.shape
            else:
                extract_id = self.counter % self.streaming_gap
                self.buffer = input_tensor[:, :, -extract_id:, :].clone()
```

The first write compresses the prompt. On the next 99 writes the buffer becomes a clone of the newest one through 99 rows. At the hundredth update the attention module uses the current query’s softmax, sums the grouped heads and restricts the resulting scores to positions after the previous boundary ([zipcache/models/modeling_llama.py, L798–L807](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L798-L807)).

[zipcache/models/modeling_llama.py, L808–L813](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L808-L813)

```python
            new_unimportant_ids_k = token_attn_sum.topk(int(self.compress_config['k_unimportant_ratio']*self.compress_config["streaming_gap"]), dim=-1, largest=False).indices + self.prompt_length
            new_unimportant_ids_v = token_attn_sum.topk(int(self.compress_config['v_unimportant_ratio']*self.compress_config["streaming_gap"]), dim=-1, largest=False).indices + self.prompt_length
            self.unimportant_ids_k = torch.cat([self.unimportant_ids_k, new_unimportant_ids_k], dim=-1)
            self.unimportant_ids_v = torch.cat([self.unimportant_ids_v, new_unimportant_ids_v], dim=-1)

            self.prompt_length += self.compress_config["streaming_gap"]
```

The module appends the new low-precision IDs and advances the boundary. Earlier choices stay fixed. Both cache objects receive the full current K and V again ([zipcache/models/modeling_llama.py, L903–L912](https://github.com/ThisisBillhe/ZipCache/blob/8833f675a938b019fccc531bfdf932abe6e622ad/zipcache/models/modeling_llama.py#L903-L912)), so the quantizer can recompute ranges and round already reconstructed historical entries again. The 100-token interval agrees with [§5.1, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=8). The exact update is a single-query ranking of the new segment followed by a full cache rewrite. It neither repeats the prompt probe procedure nor restricts the new quantization scales to the latest segment. This walkthrough traces the local Llama demonstration statically. It does not establish the behavior of every alternative compression mode or measure runtime memory savings.
