# 259 · PolarQuant: Leveraging Polar Transformation for Key Cache Quantization and Decoding Acceleration

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf) · [ericshwu/PolarQuant at `7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5`](https://github.com/ericshwu/PolarQuant/tree/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5)

## Identify the model before tracing the lookup

[Section 3.1, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=4) starts from paired rotary coordinates. The position rotation preserves the length of each pair and changes its direction. PolarQuant stores a radius and an angle for each pair of a **post-rotation key**. Its aim is to read those codes directly into a query-key product.

The two entry points at [README.md L30–38](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/README.md#L30-L38) need careful interpretation. In the LongBench file the ordinary auto model is active and the PolarQuant instantiation is a commented alternative.

[test4long.py L43–49](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/test4long.py#L43-L49)

```python
model = AutoModelForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16, config=config).to(distributed_state.device)

# # for polarquant
# if distributed_state.is_main_process:
#     print("test 4 polarquant")
# from models.modeling_llama_polar import LlamaPolarForCausalLM  
# model = LlamaPolarForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)  
```

The GSM8K driver also selects the ordinary auto model despite importing the polar class ([test4gsm8k.py L19–19](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/test4gsm8k.py#L19-L19)).

[test4gsm8k.py L147–151](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/test4gsm8k.py#L147-L151)

```python
model = AutoModelForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)
# model = LlamaIntForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)
# model = LlamaZipForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)
# model = LlamaKIVIForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)
# model = LlamaPolarForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16).to(distributed_state.device)  
```

The following execution order applies when `LlamaPolarForCausalLM` is selected. That class installs the polar model ([models/modeling_llama_polar.py L524–527](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L524-L527)) and a custom decoder layer for each block ([models/modeling_llama_polar.py L489–492](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L489-L492)). The layer selects the key-only variant. The mixed variant that additionally compresses values at [models/modeling_llama_polar.py L223–247](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L223-L247) is a separate option.

[models/modeling_llama_polar.py L447–454](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L447-L454)

```python
class LlamaPolarDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.config = config
        self.layer_idx = layer_idx
        self.self_attn = LlamaPolarGroupAttention(config, layer_idx)
        # self.self_attn = LlamaPolarMixedGroupAttention(config, layer_idx)
        # self.self_attn = LlamaSnapKVAttention(config, layer_idx=layer_idx)
```

[models/modeling_llama_polar.py L31–37](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L31-L37)

```python
class LlamaPolarGroupAttention(LlamaAttention):
    def __init__(self, config, layer_idx = None):
        super().__init__(config, layer_idx)
        self.rbits = 4
        self.tbits = 4
        self.group_size = 128
        self.residual_length = 128
```

## Separate full attention from the persistent cache

The model projects the three streams, reshapes the query and KV heads separately and rotates the queries and keys ([models/modeling_llama_polar.py L49–59](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L49-L59)). A multi-token call computes dense FlashAttention before deciding how much to encode ([models/modeling_llama_polar.py L102–115](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L102-L115)). For length $L$, all complete 128-token groups form the encoded prefix, with $L\bmod128$ keys held out.

[models/modeling_llama_polar.py L116–122](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L116-L122)

```python
            residual_length = kv_seq_len % self.residual_length

            if residual_length == 0:
                key_states_full, key_states_quant = None, key_states
            else:
                key_states_full = key_states if kv_seq_len < self.residual_length else key_states[:, :, -residual_length:, :]
                key_states_quant = None if kv_seq_len < self.residual_length else key_states[:, :, :-residual_length, :]
```

[models/modeling_llama_polar.py L124–128](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L124-L128)

```python
            indices, rscale, rmn, tscale, tmn = None, None, None, None, None
            if key_states_quant is not None:
                indices, rscale, rmn, tscale, tmn = self.quantize_and_pack_nbit(key_states_quant)
    
            past_key_value = (key_states_full, indices, rscale, rmn, tscale, tmn, value_states, kv_seq_len)
```

For example, a 257-token prompt leaves two encoded key groups, a single floating key and 257 floating values. A sequence of exactly 256 tokens uses the explicit zero-remainder branch. This avoids slicing with a negative zero, which would otherwise treat the entire sequence as a suffix.

The generation helper starts without a cache and recycles the returned state while feeding just the sampled token on subsequent calls ([models/modeling_llama_polar.py L631–651](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L631-L651)). The attention class chooses decode on `q_len == 1` and immediately unpacks the cache ([models/modeling_llama_polar.py L61–66](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L61-L66)). A single-token first call without state therefore cannot use this branch as written.

## Resolve the coordinate convention

[Section 3.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=5) draws the pair as $(K[2j],K[2j+1])$. The implementation views the feature dimension as two halves. For head width $2D$ it pairs $K[j]$ with $K[D+j]$. These layouts describe the same planes only after a consistent permutation of both key and query coordinates. The kernel loads queries with exactly that half-width stride ([models/kernel4group.py L64–65](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L64-L65)).

[models/modeling_llama_polar.py L137–144](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L137-L144)

```python
        B, N, L, D = key_states.shape
        assert D % 2 == 0 and L % self.group_size == 0 and self.rbits + self.tbits <= 8
        D, G = D // 2, self.group_size

        key_states = key_states.view(B, N, L // G, G, 2, D)

        phi = torch.atan2(key_states[:, :, :, :, 1, :], key_states[:, :, :, :, 0, :])
        phi = torch.where(phi < 0, phi + 2 * torch.math.pi, phi) 
```

There is also a substantive difference in the angular origin. The displayed paper equation adds $\pi$ to the two-argument arctangent. The code adds $2\pi$ only for negative angles. For the positive horizontal vector $(1,0)$ the two rules give $\pi$ and zero respectively. The printed inverse applies cosine and sine without undoing a half-turn. Taken literally, adding $\pi$ would reverse the vector before any binning error. The released convention preserves its orientation. A linear min–max fit can still span nearly the whole circle if observed angles straddle zero.

## Encode two grids in one byte

Each pair index gets separate extrema over the 128 tokens. In the angle tensor that token dimension is second from last. In the six-dimensional input the norm first reduces the coordinate-pair dimension, leaving the same token dimension for radius extrema.

[models/modeling_llama_polar.py L146–148](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L146-L148)

```python
        tmx, tmn = phi.max(-2, keepdim=True)[0], phi.min(-2, keepdim=True)[0]
        tscale = (tmx - tmn) / (2 ** self.tbits)
        theta = torch.clamp(torch.floor((phi - tmn) / tscale).to(torch.uint8), 0, 2 ** self.tbits - 1)
```

[models/modeling_llama_polar.py L150–157](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L150-L157)

```python
        radii = torch.norm(key_states, p=2, dim=-2)
        rmx, rmn = radii.max(-2, keepdim=True)[0], radii.min(-2, keepdim=True)[0]
        rscale = (rmx  - rmn) / (2 ** self.rbits)        
        rho = torch.clamp(torch.floor((radii - rmn) / rscale).to(torch.uint8), 0, 2 ** self.rbits - 1)

        indices = (rho << self.tbits) + theta

        return indices, rscale, rmn, tscale, tmn
```

The displayed zero-point definitions on [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=5) repeat the step formulas, and the printed angular numerator uses the radial offset. The implementation subtracts each variable's own minimum. Combined with the inverse below, a range $[m,M]$ gives step $s=(M-m)/2^b$ and reconstruction $m+(i+1/2)s$. A maximum initially yielding code 16 at four bits clips to 15. Thus both end bins reconstruct half a step inside the interval. A zero-width interval has no explicit division guard in this encoder.

The upper nibble holds the radius and the lower nibble the direction. For instance, radius code 9 and angle code 2 produce byte 146. The returned fields also include **four** group arrays. If each is 16 bits, they add $64/(128\cdot2)=0.25$ bits per original coordinate to the four-bit payload. The dense remainder and the value tensor have separate costs.

## Construct a query-dependent table

[Section 3.3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=6) avoids writing a Cartesian key for every past token. The wrapper creates FP32 scores for the complete groups, with one program per batch/KV-head pair and group.

[models/kernel4group.py L93–106](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L93-L106)

```python
    B, Nk, Nb, G, D = indices.shape
    N = query_states.shape[1]

    attn_weights = torch.empty(size=(B, N, 1, Nb * G), device=query_states.device, dtype=torch.float32)

    with torch.cuda.device(query_states.device):
        _kernel[(B * Nk, Nb)](
            query_states, indices, 
            rscale, rmn,
            tscale, tmn,
            attn_weights, 
            rbits, tbits,
            B, N, Nb, G, D, 
            Nk,
```

The program addresses the query heads sharing this KV head ([models/kernel4group.py L37–50](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L37-L50)). It loads the group codes and the two grids ([models/kernel4group.py L52–62](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L52-L62)). For each query pair $(a,b)$ it evaluates $a\cos\theta_i+b\sin\theta_i$ at the angular bin centers. The result depends on the current query, so it is rebuilt for this call.

[models/kernel4group.py L64–71](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L64-L71)

```python
    offsets_query = tl.arange(0, N // Nk)[:, None, None, None] * 2 * D + tl.arange(0, 2)[None, None, None, :] * D + tl.arange(0, D)[None, :, None, None]
    query = tl.load(block_start_query + offsets_query)

    phi = tscale * (tl.arange(0, 1 << tbits)[None, None, :, None] + 0.5) + tmn

    tp = tl.sum(query * tl.interleave(tl.cos(phi), tl.sin(phi)), axis=-1)

    attn = tl.gather(tp, tl.broadcast_to(indices[None, :, :] & (2 ** tbits - 1), (N // Nk, D, G)), axis=-1)
```

[models/kernel4group.py L73–79](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/kernel4group.py#L73-L79)

```python
    radii = rscale * (tl.arange(0, 1 << rbits)[None, None, :] + 0.5) + rmn

    attn *= tl.gather(radii, indices[None, :, :] >> tbits, axis=-1)

    attn = tl.sum(attn, axis=1) 

    offsets_output = pid_block * G + tl.arange(0, G)[None, :]
```

This factors a nominal $16\times16$ table into a sixteen-entry angular response and sixteen radii. The low field selects a response and the high field selects a multiplier. Summing products over pairs produces one score per token. The operation is algebraically the Cartesian dot product with the decoded key.

## Append the residual and consume values

When indices exist, the call passes all four arrays with the current queries ([models/modeling_llama_polar.py L64–75](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L64-L75)). It then scores the dense suffix including the new key and concatenates scores in time order.

[models/modeling_llama_polar.py L77–80](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L77-L80)

```python
            key_states_full = key_states if key_states_full is None else torch.cat([key_states_full, key_states], dim=2)
            
            attn_weights_full = torch.matmul(query_states, repeat_kv(key_states_full, self.num_key_value_groups).transpose(2, 3)).to(torch.float32)
            attn_weights = attn_weights_full / math.sqrt(self.head_dim) if attn_weights_quant is None else torch.cat([attn_weights_quant, attn_weights_full], dim=-1) / math.sqrt(self.head_dim)  
```

A full residual is encoded only after this calculation. All five compressed fields extend along the group dimension, and the dense suffix resets ([models/modeling_llama_polar.py L83–92](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L83-L92)). At the 128th position of a group, the current query has therefore already read that group in floating point.

[models/modeling_llama_polar.py L94–101](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L94-L101)

```python
            if attention_mask is not None:   
                attn_weights += (1. - attention_mask[:, None, None, :]) * torch.finfo(attn_weights.dtype).min
  
            attn_weights = nn.functional.softmax(attn_weights, dim=-1).to(query_states.dtype) 
            value_states_full = torch.cat([value_states_full, value_states], dim=2)
            attn_output = torch.matmul(attn_weights, repeat_kv(value_states_full, self.num_key_value_groups))    

            past_key_value = (key_states_full, indices, rscale, rmn, tscale, tmn, value_states_full, kv_seq_len + 1) 
```

Masking and normalization cover the joined time axis. The full value history grows by one and supplies the final weighted sum. The block then applies the ordinary output projection ([models/modeling_llama_polar.py L130–133](https://github.com/ericshwu/PolarQuant/blob/7fc65d8fc0d83e2fd4790d2bc610ac4bd0f132d5/models/modeling_llama_polar.py#L130-L133)). This reading establishes the optional class's arithmetic and cache transitions. It leaves execution of the two unmodified launch scripts and the Triton kernel unverified.
