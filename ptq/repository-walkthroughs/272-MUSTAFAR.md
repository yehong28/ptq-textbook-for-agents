# 272 · MUSTAFAR: Promoting Unstructured Sparsity for KV Cache Pruning in LLM Inference

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf) · [dhjoo98/mustafar at `86fa14d6f19ea6cad46567827c209f9d402336f3`](https://github.com/dhjoo98/mustafar/tree/86fa14d6f19ea6cad46567827c209f9d402336f3)

## Choose the bitmap implementation

[Sections 2–3, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=4) propose removing individual small coordinates from each token's keys and values. This leaves the token sequence intact. The problem at inference is to avoid loading a full vector of zeros while allowing a different support for every token and head.

Two similarly named Llama paths in the release have different storage consequences. The LongBench file selects a magnitude-pruning module and leaves the kernel import commented ([pred_long_bench.py L135–159](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/pred_long_bench.py#L135-L159)). The kernel instructions at [README.md L136–153](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/README.md#L136-L153) also point to `mem_spd_test.py`, which directly selects the packed implementation.

[mem_spd_test.py L7–12](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/mem_spd_test.py#L7-L12)

```python
K_SPARSITY = 0.7
V_SPARSITY = 0.7
GROUP_SIZE = 32
BATCH_SIZE = 32

MUSTAFAR_MODE = True
```

[mem_spd_test.py L17–22](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/mem_spd_test.py#L17-L22)

```python
model_name_or_path = 'meta-llama/Meta-Llama-3-8B-Instruct'
config = LlamaConfig.from_pretrained(model_name_or_path)
config.k_sparsity = K_SPARSITY
config.v_sparsity = V_SPARSITY
config.group_size = GROUP_SIZE
config.residual_length = GROUP_SIZE 
```

[mem_spd_test.py L26–35](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/mem_spd_test.py#L26-L35)

```python
if MUSTAFAR_MODE:
    from models.llama_mustafar_kernel import LlamaForCausalLM_MUSTAFAR

    print("@@@@@@@@@@@Using Mustafar")
    config.use_flash = True
    model = LlamaForCausalLM_MUSTAFAR.from_pretrained(
        pretrained_model_name_or_path=model_name_or_path,
        config=config,
        #cache_dir=cache_dir,
        low_cpu_mem_usage=True,
```

The residual length comes from a setting named `GROUP_SIZE`. This 32-token setting is distinct from the 64 elements per bitmap and 256 tokens per append. The layer constructs the FlashAttention implementation and rejects a false Flash setting ([models/llama_mustafar_kernel.py L559–569](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L559-L569)). Its attention module receives both sparsities and the residual length ([models/llama_mustafar_kernel.py L50–53](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L50-L53)).

## Compute dense prefill and select the eligible prefix

[Figure 5 and Algorithm 1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=6) separate the local window from a compressed history. Rotary embeddings are applied to the query and key before the cache branches ([models/llama_mustafar_kernel.py L249–256](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L249-L256)). The first pass computes dense attention before modifying the stored entries.

[models/llama_mustafar_kernel.py L410–420](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L410-L420)

```python
            attn_output = self._flash_attention_forward(
                query_states.transpose(1, 2), key_states.transpose(1, 2), 
                value_states.transpose(1, 2), None, q_len, dropout=0.0
            )


            compressed_length = ((kv_seq_len - self.residual_length) // 256) * 256
            if compressed_length != 0:
                
                key_states[:, :, :compressed_length, :] = self.dh_prune_key(key_states[:, :, :compressed_length, :])
                value_states[:, :, :compressed_length, :] = self.dh_prune_value(value_states[:, :, :compressed_length, :])
```

For a prompt of length $L\ge R$, the compressed prefix has length $C=256\lfloor(L-R)/256\rfloor$. The dense suffix therefore contains between $R$ and $R+255$ tokens. With $R=32$, a 1,024-token prompt yields 768 compressed and 256 dense positions. A prompt of length 287 has no compressed entries, and length 288 first moves 256 entries into the sparse representation.

The literal calculation has no lower clamp. For $L<32$ it yields $-256$, and testing for a nonzero value enters the compression branch. A short prompt below the configured residual length thus falls outside the clean partition just derived. The release's long-context example gives no guarantee for this case.

## Determine the realized sparsity per vector

The key helper merges batch, heads and tokens into a row index and keeps the head width as the selection dimension. It uses the requested sparsity to choose a one-based order statistic.

[models/llama_mustafar_kernel.py L95–103](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L95-L103)

```python
        # Compute the number of elements to keep per vector (hidden dimension)
        #num_to_keep = max(1, int((1 - target_sparsity) * D))
        num_to_keep = max(1, int((target_sparsity) * D))

        # Flatten along batch, head, and tokens, keeping only the hidden_dim axis separate
        key_states_flat = key_states.reshape(-1, D)  # Shape: [(B * H * T), D]

        # Compute pruning threshold per vector
        threshold_values, _ = torch.kthvalue(torch.abs(key_states_flat), num_to_keep, dim=-1, keepdim=True)
```

[models/llama_mustafar_kernel.py L106–113](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L106-L113)

```python
        # Create a mask: Keep only values larger than or equal to the threshold
        mask = torch.abs(key_states_flat) >= threshold_values

        # Apply the mask (zero out pruned elements)
        pruned_key_states = key_states_flat * mask

        # Reshape back to original dimensions
        return pruned_key_states.view(B, H, T, D)
```

The value helper receives the value tensor and applies the same rule ([models/llama_mustafar_kernel.py L117–120](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L117-L120), [models/llama_mustafar_kernel.py L137–153](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L137-L153)), even though its local variable is called `key_states`. Let $D$ be the head width and $k=\max(1,\lfloor sD\rfloor)$. For distinct nonzero magnitudes the threshold itself survives, so $k-1$ coordinates are removed and $D-k+1$ remain.

At the example's $s=0.7$ and $D=128$, the threshold is the 89th smallest magnitude. The vector keeps 40 entries, corresponding to 68.75% sparsity. At 50% it keeps 65. Magnitudes tied at the boundary can increase the survivor count. Entries equal to zero are subsequently absent from the bitmap even if they passed the comparison.

## Follow the two physical layouts

The conversions at [models/llama_mustafar_kernel.py L422–435](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L422-L435) flatten batch and KV head together. The key converter transposes its input. Its contiguous run of 64 elements follows one channel through time.

[kernel/compression.py L249–255](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L249-L255)

```python
def convert_key_batched(inputs: torch.Tensor):
    B, M, N = inputs.shape
    assert inputs.is_cuda
    assert inputs.dim() == 3
    assert M % 64 == 0

    inputs_t = inputs.transpose(1, 2).contiguous()  # [B, N, M]
```

[kernel/compression.py L30–36](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L30-L36)

```python
    #for key version: 
    # Calculate which 64x64 block we're in, accounting for batch
    block_row = tile_id % N
    block_col = tile_id // N
    base_idx = batch_id * stride_batch + block_row * M + block_col * 64
    offsets = tl.arange(0, 64)
    indices = base_idx + offsets
```

The value converter instead leaves the matrix in token-major order ([kernel/compression.py L341–351](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L341-L351)). The value address calculation walks 64 consecutive features of one row, with tiles scheduled by 64-row blocks.

[kernel/compression.py L86–97](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L86-L97)

```python
    #for value version: 
    tiles_per_row = N // 64 #number if 64-column segments in a row. 
    tiles_per_block = tiles_per_row * 64 
    block_idx = tile_id // tiles_per_block
    rem = tile_id % tiles_per_block
    col_tile = rem // 64
    r_in_block = rem % 64 
    row = block_idx*64 + r_in_block
    col_start = col_tile * 64 
    base_idx = batch_id * stride_batch + row * N + col_start
    offsets = tl.arange(0, 64)
    indices = base_idx + offsets
```

Pruning is per token in both cases. The storage tiles follow different axes because keys and values enter opposite sides of the attention products.

## Count the bitmap, offsets and padding

[Figure 5a, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=6) identifies a 64-bit support map and surviving numerical entries. The Triton implementation assigns the high bit to the first coordinate ([kernel/compression.py L261–267](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L261-L267)) and produces a count in units of pairs of half values.

[kernel/compression.py L40–54](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L40-L54)

```python
    vals = tl.load(input_ptr + indices)
    #bit_mask = (vals != 0.0).to(tl.int32)
    bit_mask = tl.where(vals != 0.0, 1, 0)
    shifts = tl.load(shifts_ptr + offsets)  # shifts_ptr[0:64]
    bitmap = tl.sum(bit_mask * shifts, axis=0)

    cnt = tl.sum(bit_mask, axis=0)
    #padding happens here.
    cnt = ((cnt + 7) & ~7) >> 1  # padded to nearest multiple of 8, then halved
    #cnt = (((cnt + 7) // 8) * 8) / 2

    #to address per-tile bitmap and counts. 
    flat_tile_index = batch_id * (stride_batch // 64) + tile_id
    tl.store(bitmaps_ptr + flat_tile_index, bitmap)
    tl.store(counts_ptr + flat_tile_index, cnt)
```

For $n$ nonzeros the padded slot count is $8\lceil n/8\rceil$. The stored count is half that value. A tile with nine nonzeros needs sixteen half slots, even though its bitmap has exactly nine bits set. The value counter uses the same rounding ([kernel/compression.py L100–114](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L100-L114)).

[kernel/compression.py L294–304](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L294-L304)

```python
    accum_counts = torch.cumsum(counts, dim=1).to(torch.int32)  # [B, T]
    accum_counts = torch.cat([
        torch.zeros((B, 1), dtype=counts.dtype, device=counts.device),
        accum_counts
    ], dim=1).contiguous()  # [B, T+1]

    #print("accum_counts debugged access: ", accum_counts.view(-1)[66])

    total = 2 * accum_counts[:, -1]  # [B], float16 count per batch
    offsets = torch.cumsum(total, dim=0) #per batch access offset. 
    batch_offsets = torch.cat([torch.zeros(1, dtype=torch.int32, device=inputs.device), offsets[:-1]])
```

The leading zero and cumulative counts define each tile's interval. Multiplication by two returns to individual half elements when computing per-batch base offsets. The payload is zero-initialized in FP16 ([kernel/compression.py L308–318](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L308-L318)). The packed write uses the prefix count of set bits inside the tile.

[kernel/compression.py L163–174](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/compression.py#L163-L174)

```python
    #extract the non-zero lanes. 
    shifted = bitmap >> (63 - offsets)
    bit_mask = (shifted & 1) #.to(tl.int32)

    #slot index. 
    prefix = tl.cumsum(bit_mask, axis=0) - 1
    valid_pos = bit_mask.to(tl.int1)

    batch_base_offset = tl.load(batch_offsets_ptr + batch_id)
    #store_idx = idx * 2 + prefix
    store_idx = batch_base_offset + idx * 2 + prefix
    tl.store(packed_not_ptr + store_idx, vals, mask=valid_pos)
```

The inverse kernel counts set bits ([kernel/csrc/SpMM_Kernel.cuh L55–64](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/csrc/SpMM_Kernel.cuh#L55-L64)), locates successive high bits and scatters their numerical entries into shared memory. It visits the actual support, so the alignment padding does not create spurious coordinates.

[kernel/csrc/SpMM_Kernel.cuh L137–146](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/csrc/SpMM_Kernel.cuh#L137-L146)

```python
    #pragma unroll
        for (int j = 0; j < 64; j++){
            if (j == nnz_tile){
                break; //becomes inactive thread, waits for other threads to finish. 
            }
            pos1 = __clzll(bmp); 
            bmp &= ~(0x8000000000000000 >> pos1);

            int output_idx = fuk + (pos1 << 6);
            SharedPTR[output_idx] = nz_values[j];
```

The per-tile storage includes an eight-byte bitmap, a share of the cumulative int32 offset array and a padded FP16 payload. Quoting only the fraction of zeros misses all three effects of tile layout, offsets and alignment.

## Join scores before normalization, then add value products

A cached call extracts the two representations plus their logical lengths ([models/llama_mustafar_kernel.py L256–264](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L256-L264)). The incoming key joins the dense suffix. The query is padded for the sparse extension and only the first answer row is taken.

[models/llama_mustafar_kernel.py L270–279](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L270-L279)

```python
            k_local_window = torch.cat([k_local_window, key_states], dim=2)

            if compressed_length != 0:
                padded_query = F.pad(query_states.view(total_batch_size, -1, self.head_dim), (0, 0, 0, 7), mode='constant', value=0)
                att_compressed = mustafar_package.mustafar_key_formulation(k_compressed[0], torch.cat(k_compressed[2]), k_compressed[1], k_compressed[3], padded_query, compressed_length, model_dim, total_batch_size, self.num_key_value_groups)
                att_compressed = att_compressed[:, 0:1, :].view(batch_size, self.num_heads, 1, compressed_length)
                
          
                att_local = torch.matmul(query_states, repeat_kv(k_local_window, self.num_key_value_groups).transpose(2, 3))
                att_qkfull = torch.cat([att_compressed, att_local], dim=-1) #concat along the seq_len dimension
```

The ordinary path repeats local KV heads for grouped queries. Compressed scores precede dense scores in time order. The implementation divides by the square root of head width, applies the mask and normalizes once in FP32 ([models/llama_mustafar_kernel.py L280–304](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L280-L304)). This shared denominator is essential to Algorithm 1.

[models/llama_mustafar_kernel.py L309–320](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L309-L320)

```python
            v_local_window = torch.cat([v_local_window, value_states], dim=2)
            

            if compressed_length != 0:
                padded_score = F.pad(attn_weights[:,:,:,:compressed_length].view(total_batch_size, -1, compressed_length), (0, 0, 0, 7)).contiguous()
                attn_output_compressed = mustafar_package.mustafar_value_formulation(v_compressed[0], torch.cat(v_compressed[2]), v_compressed[1], v_compressed[3], padded_score, self.Reduction_Workspace, model_dim, compressed_length, total_batch_size, self.num_key_value_groups)
                attn_output_compressed = attn_output_compressed[:, 0:1, :].view(batch_size, self.num_heads, 1, model_dim)
                attn_output_local = torch.matmul(attn_weights[:,:,:,compressed_length:], repeat_kv(v_local_window, self.num_key_value_groups))
                attn_output = attn_output_compressed + attn_output_local
            else:
                #attn_output = torch.matmul(attn_weights, v_local_window)
                attn_output = torch.matmul(attn_weights, repeat_kv(v_local_window, self.num_key_value_groups))
```

The compressed value product uses the probability prefix and a reduction workspace, while the suffix uses dense multiplication. The extension exposes separate wrappers for the two products ([kernel/kernel_wrapper/mustafar_wrapper.cu L19–35](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/kernel_wrapper/mustafar_wrapper.cu#L19-L35), [kernel/kernel_wrapper/mustafar_wrapper.cu L139–160](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/kernel_wrapper/mustafar_wrapper.cu#L139-L160), [kernel/kernel_wrapper/mustafar_wrapper.cu L248–260](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/kernel/kernel_wrapper/mustafar_wrapper.cu#L248-L260)). Outputs have the same feature shape, so they add.

## Append the next tile group after reading it

Only after producing the output does the module check whether a complete 256-token block has accumulated beyond the residual.

[models/llama_mustafar_kernel.py L324–328](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L324-L328)

```python
            if (kv_seq_len - self.residual_length - compressed_length) % 256 == 0:
                k_local_window[:, :, :256, :] = self.dh_prune_key(k_local_window[:, :, :256, :])
                v_local_window[:, :, :256, :] = self.dh_prune_value(v_local_window[:, :, :256, :])
                if compressed_length == 0:
                    k_bmps, k_idxs, k_nzs = compression.convert_key_batched(k_local_window[:, :, :256, :].reshape(total_batch_kv, -1, self.head_dim))
```

When the cache already has a compressed prefix, it adjusts the new offsets by the old endpoints and joins the bitmaps ([models/llama_mustafar_kernel.py L340–364](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L340-L364), [models/llama_mustafar_kernel.py L372–389](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L372-L389)). The local window then drops 256 positions and the compressed length advances.

[models/llama_mustafar_kernel.py L392–398](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L392-L398)

```python
                k_local_window_new = k_local_window[:, :, 256:, :].clone().contiguous()
                v_local_window_new = v_local_window[:, :, 256:, :].clone().contiguous()
                del k_local_window, v_local_window
                torch.cuda.empty_cache()
                k_local_window = k_local_window_new
                v_local_window = v_local_window_new
                compressed_length = compressed_length + 256
```

For the 1,024-token example, the first update is due at 1,056. The triggering query still reads those 256 positions densely. The next query sees the compressed block. The tuple stores the separate lengths and both representations ([models/llama_mustafar_kernel.py L438–445](https://github.com/dhjoo98/mustafar/blob/86fa14d6f19ea6cad46567827c209f9d402336f3/models/llama_mustafar_kernel.py#L438-L445)). These are shape and count deductions from the sources. No sparse extension was built or executed.
