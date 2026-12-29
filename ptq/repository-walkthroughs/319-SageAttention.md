# SageAttention | What stays in full precision when the attention scores come from INT8?

**Jintao Zhang et al.** *SageAttention: Accurate 8-Bit Attention for Plug-and-Play Inference Acceleration*, ICLR 2025. [Conference manuscript](https://openreview.net/pdf?id=OL44KtasKc#page=1) · [Local manuscript text](https://openreview.net/pdf?id=OL44KtasKc) · [Pinned source tree](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5). The local checkout is `ptq/codebases/git-clones/thu-ml/SageAttention/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`.

SageAttention computes dense attention from the current queries, keys and values. It changes the precision of the two matrix products independently. [§§3.1–4.1, Eqs. 1–5, pp. 3–4](https://openreview.net/pdf?id=OL44KtasKc#page=3) retain a running row maximum, a denominator and a weighted sum of values. Each tile of scores enters these statistics once. Only the final division needs the denominator for the entire row. The method can therefore change how the products are computed without storing a full sequence-by-sequence probability matrix.

## Which implementation does the example call?

[Table 6, p. 6](https://openreview.net/pdf?id=OL44KtasKc#page=6) names four variants. T and B distinguish token and block scales for Q and K. The v variants also quantize the unnormalized probabilities to INT8 with a fixed step of 1/127 and V to INT8 with channel scales. [Algorithm 1 and Figure 5(b), p. 7](https://openreview.net/pdf?id=OL44KtasKc#page=7) specify **SAGEAttn-B**, with per-block INT8 for Q and K and an FP16 product with V. That is the variant traced here.

The pinned README directs readers of the original V1 release to another branch ([README.md, L80–L85](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md#L80-L85)). This checkout exposes several generations of kernels through one entry point ([README.md, L112–L118](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md#L112-L118)). Its example uses batch, head, sequence, feature order and no causal mask.

[README.md, L106–L107](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md#L106-L107)

```python
from sageattention import sageattn
attn_output = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
```

The package exports both the dispatcher and its individual targets ([sageattention/__init__.py, L1–L5](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/__init__.py#L1-L5)). The dispatcher looks up the compute capability of the query device ([sageattention/core.py, L71–L76](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L71-L76), [sageattention/core.py, L149–L163](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L149-L163)). On `sm86` it takes the path below. On `sm80` it requests FP32 accumulation for the FP16 CUDA path. The branches for `sm89`, `sm90`, `sm120` and `sm121` use FP8 products with V.

[sageattention/core.py, L152–L153](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L152-L153)

```python
    elif arch == "sm86":
        return sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, smooth_k=smooth_k)
```

The distinction matters for [§4.5, pp. 6–7](https://openreview.net/pdf?id=OL44KtasKc#page=7). The paper tests each layer on several inputs and assigns vB if its cosine similarity exceeds 99.8%, retaining B otherwise. This dispatcher reads no layer identifier or fitted similarity table. Calling `sageattn_qk_int8_pv_fp16_triton` directly selects the path below with Triton quantization and key smoothing enabled by default ([sageattention/core.py, L166–L181](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L166-L181)). This comparison concerns that implementation at the pinned revision. It does not establish what ran in the earlier V1 experiments.

## Why one mean works across every key tile

[§4.2, Eq. 6, p. 5](https://openreview.net/pdf?id=OL44KtasKc#page=5) removes a common offset from each feature of the keys. Let μ be the mean key for one head. For a fixed query q, every logit loses the same scalar `q·μ/√d`. The numerator and denominator of softmax acquire the same factor, which cancels. Computing a different mean for each key tile would change the relative weights of different tiles. A shared mean preserves the exact attention probabilities before rounding and can reduce the range occupied by the keys.

The wrapper checks that Q, K and V share a CUDA device and an FP16 or BF16 dtype ([sageattention/core.py, L248–L256](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L248-L256)). It zero-pads the last dimension to 64 or 128, rejects widths above 128 and checks the inner stride ([sageattention/core.py, L264–L280](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L264-L280)). It then chooses the token axis from the layout and computes the mean once per batch element and key head.

[sageattention/core.py, L282–L286](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L282-L286)

```python
    seq_dim = 1 if tensor_layout == "NHD" else 2
    nh_dim = 2 if tensor_layout == "NHD" else 1

    if smooth_k:
        km = k.mean(dim=seq_dim, keepdim=True)
```

The wrapper retains the **original** width for softmax scaling. A head of width 80 padded to 128 still uses `1/√80`. With BF16 inputs, V becomes FP16 before it enters the attention kernel.

[sageattention/core.py, L303–L310](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L303-L310)

```python
    if dtype == torch.bfloat16 or dtype == torch.float32:
        v = v.to(torch.float16)

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    if quantization_backend == "triton":
        q_int8, q_scale, k_int8, k_scale = per_block_int8_triton(q, k, km=km, sm_scale=sm_scale, tensor_layout=tensor_layout)
```

The per-block routine subtracts the mean before computing any key scale. Its defaults fix the sizes left symbolic as `b_q` and `b_kv` in Algorithm 1.

[sageattention/triton/quant_per_block.py, L49–L54](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L49-L54)

```python
def per_block_int8(q, k, km=None, BLKQ=128, BLKK=64, sm_scale=None, tensor_layout="HND"):
    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)

    if km is not None:
        k = k - km
```

For each batch element and head the routine allocates one FP32 scale per 128 queries or 64 keys, rounding the block counts upward ([sageattention/triton/quant_per_block.py, L75–L76](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L75-L76)). The same kernel runs twice. Q receives the scale above multiplied by `log₂(e)`, while K receives a multiplier of one ([sageattention/triton/quant_per_block.py, L81–L101](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L81-L101)).

[sageattention/triton/quant_per_block.py, L85–L88](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L85-L88)

```python
        stride_bz_qo, stride_h_qo, stride_seq_qo,
        q_scale.stride(0), q_scale.stride(1),
        sm_scale=(sm_scale * 1.44269504),
        C=head_dim, BLK=BLKQ
```

Each program loads a tile across all head features. A reduction without an axis gives one maximum over the tile. After division, the signed half-step before conversion implements nearest-integer rounding with ties away from zero under truncation. The code writes both the integers and the scalar ([sageattention/triton/quant_per_block.py, L28–L47](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L28-L47)).

[sageattention/triton/quant_per_block.py, L40–L45](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L40-L45)

```python
    x = x.to(tl.float32)
    x *= sm_scale
    scale = tl.max(tl.abs(x)) / 127.
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
```

The calculation implements the block quantizer in [§3.2, p. 4](https://openreview.net/pdf?id=OL44KtasKc#page=4). A completely constant key head illustrates a boundary case. Centering can produce an all-zero tile, giving a zero scale and a division by zero. This routine has no explicit fallback for that case. The cast result on particular hardware remains unverified.

[§4.6, p. 7](https://openreview.net/pdf?id=OL44KtasKc#page=7) describes two opportunities for fusion. The query multiplier is indeed applied inside the quantizer. Here the wrapper receives already formed Q and K, subtracts the mean separately and launches two quantization grids. The example provides no evidence of the paper’s additional fusion into the preceding rotary embedding operator.

## From one query tile to an output row

The imports bind `attn_false` and `attn_true` to distinct Triton files ([sageattention/core.py, L20–L23](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L20-L23)). The example reaches `attn_false` with no explicit mask ([sageattention/core.py, L315–L330](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L315-L330)). Its launch uses the same 128-by-64 tiling as the quantizer, one program per query tile, query head and batch element ([sageattention/triton/attn_qk_int8_per_block.py, L130–L139](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L130-L139), [sageattention/triton/attn_qk_int8_per_block.py, L161–L182](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L161-L182)). For grouped queries, integer division of the query-head index by the number of queries per key head selects the shared K, V and key scales ([sageattention/triton/attn_qk_int8_per_block.py, L89–L105](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L89-L105)).

The outer program initializes three FP32 states. It loads the quantized query tile and its scale once before entering the loop over keys ([sageattention/triton/attn_qk_int8_per_block.py, L111–L121](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L111-L121)).

[sageattention/triton/attn_qk_int8_per_block.py, L111–L116](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L111-L116)

```python
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    
    q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)
```

The inner loop advances by 64 keys and one key scale per iteration ([sageattention/triton/attn_qk_int8_per_block.py, L28–L43](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L28-L43), [sageattention/triton/attn_qk_int8_per_block.py, L69–L73](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L69-L73)). K is addressed with features along the first dimension so that the dot implements QKᵀ. The scales can be applied to the completed product because they are constant across the contracted feature dimension, as required in [§4.3, p. 5](https://openreview.net/pdf?id=OL44KtasKc#page=5).

[sageattention/triton/attn_qk_int8_per_block.py, L41–L45](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L41-L45)

```python
            k_mask = offs_n[None, :] < (kv_len - start_n)
            k = tl.load(K_ptrs, mask=k_mask)
            k_scale = tl.load(K_scale_ptr)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
```

The default path adds a large negative bias at invalid tail positions ([sageattention/triton/attn_qk_int8_per_block.py, L47–L53](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L47-L53)). For valid entries, the scores already include `log₂(e)`. Consequently `exp2` of the shifted scores produces the natural exponential required by [Eqs. 1–2, p. 3](https://openreview.net/pdf?id=OL44KtasKc#page=3), up to rounding. The denominator is updated **before** probabilities are cast to half precision.

[sageattention/triton/attn_qk_int8_per_block.py, L55–L61](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L55-L61)

```python
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)
            
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
```

If the maximum rises, the contributions from all previous tiles must shrink. The factor `alpha` is the exponential of **old maximum minus new maximum**. The kernel applies it to both running sums. This agrees with Eq. 2 and resolves the reversed sign in the abbreviated [Eq. 5, p. 4](https://openreview.net/pdf?id=OL44KtasKc#page=4). The initial denominator of one also differs from the zero in §3.1. On the first finite tile the old maximum is negative infinity, so the first rescaling erases that one.

[sageattention/triton/attn_qk_int8_per_block.py, L63–L69](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L63-L69)

```python
            acc = acc * alpha[:, None]
            
            v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))
            p = p.to(tl.float16)
            
            acc += tl.dot(p, v, out_dtype=tl.float16)   
            m_i = m_ij
```

[§4.4, p. 6](https://openreview.net/pdf?id=OL44KtasKc#page=6) specifies FP16 accumulation for the probability–value product. The wrapper describes the tile product as FP16 accumulation ([sageattention/core.py, L179–L181](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L179-L181)), and the dot explicitly requests FP16 output. Its result is added to the separate FP32 buffer `acc`. The running sum across tiles therefore retains FP32 precision even though each new contribution passes through FP16. The precise instruction sequence would require inspection of compiled code.

After the last tile the program divides by the denominator and casts to the requested output dtype. This implements the inverse diagonal normalization in §3.1. The optional log normalizer is still in base two at this point.

[sageattention/triton/attn_qk_int8_per_block.py, L122–L128](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block.py#L122-L128)

```python
    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask = (offs_m[:, None] < qo_len))

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        l_i = tl.log2(l_i) + m_i
        tl.store(lse_ptrs, l_i, mask = (offs_m < qo_len))
```

## What needs the removed offset back?

Only a caller requesting the log normalizer needs the scalar discarded by Eq. 6. With key smoothing active the wrapper broadcasts the mean key to the query heads and takes its dot product with the original floating-point queries ([sageattention/core.py, L287–L301](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L287-L301)). The return path removes any padded features, converts the log normalizer to natural units and adds the scaled dot product.

[sageattention/core.py, L332–L337](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L332-L337)

```python
    o = o[..., :head_dim_og]

    if return_lse:
        return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
    else:
        return o
```

This correction reverses the known shift. It cannot reverse rounding error in the INT8 scores. In the README call the output alone is returned. The integer tiles and their scales are temporary tensors computed from this call’s inputs. The interface returns no packed key–value cache for a later decoding step.

## Where the causal path differs

The causal wrapper forbids a separate attention mask and the kernel requires equal query and key lengths ([sageattention/core.py, L315–L317](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py#L315-L317), [sageattention/triton/attn_qk_int8_per_block_causal.py, L148–L153](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L148-L153)). It runs one loop for complete earlier tiles, then one for the diagonal region, carrying the same three states across both calls ([sageattention/triton/attn_qk_int8_per_block_causal.py, L99–L117](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L99-L117), [sageattention/triton/attn_qk_int8_per_block_causal.py, L124–L127](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L124-L127)). Only the diagonal stage compares token positions.

[sageattention/triton/attn_qk_int8_per_block_causal.py, L43–L47](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L43-L47)

```python
        mask = k_mask
        if STAGE == 2:
            mask &= offs_m[:, None] >= (start_n + offs_n[None, :])
        qk += tl.where(mask, 0, float('-inf'))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
```

A short final tile needs care. The diagonal loop runs to the end of a 128-query tile in steps of 64, even when fewer tokens remain.

[sageattention/triton/attn_qk_int8_per_block_causal.py, L28–L36](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L28-L36)

```python
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
        K_scale_ptr += lo // BLOCK_N
        K_ptrs += stride_kn * lo
        V_ptrs += stride_vn * lo
    for start_n in range(lo, hi, BLOCK_N):
```

The key data load has a bound check, while the scale load has none ([sageattention/triton/attn_qk_int8_per_block_causal.py, L38–L41](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L38-L41)). For 32 tokens and one head the quantizer allocates one key scale ([sageattention/triton/quant_per_block.py, L75–L76](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/quant_per_block.py#L75-L76)). The diagonal loop visits starts 0 and 64 and advances the scale pointer after the first iteration ([sageattention/triton/attn_qk_int8_per_block_causal.py, L62–L65](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton/attn_qk_int8_per_block_causal.py#L62-L65)). The second iteration therefore addresses a scale beyond the allocated vector in this example. This is a source-level boundary condition to test on the causal path. No kernel was compiled or executed, and no runtime failure or numerical result is inferred.
