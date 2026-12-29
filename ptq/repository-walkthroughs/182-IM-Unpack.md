# IM-Unpack | What is exact after rounding, and what is actually multiplied?

**Zhanpeng Zeng, Karthikeyan Sankaralingam and Vikas Singh.** *IM-Unpack: Training and Inference with Arbitrarily Low Precision Integers*, ICML 2024. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf) · [Pinned source tree](https://github.com/vsingh-group/im-unpack/tree/75def8fd9f062a72cd619cf5875764a784db31ff). The local checkout is `ptq/codebases/git-clones/vsingh-group/im-unpack/HEAD`.

[§2, Eqs. (1)–(2), p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=2) rounds floating operands to an integer grid while retaining large outliers. [§4, pp. 5–8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=5) then asks how to evaluate **that integer product** using narrower operands. Rounding introduces approximation. Decomposing those integers into digits and combining the partial products can be exact given adequate accumulation precision. The parameters `β` and `b` answer different questions. The former sets the rounding resolution and the latter sets the width available to a digit.

The release separates model experiments, an algebraic check and a CUDA packing profiler ([README.md, L3–L6](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/README.md#L3-L6), [README.md, L10–L22](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/README.md#L10-L22)). Reading the three paths separately identifies which claims each can support.

## 1. Round without discarding large entries

For a matrix `A`, the paper defines `αₚ(A)` as a percentile of absolute values, `g_A = 0.5β/αₚ(A)` and `Aq = round(g_A A)`. It approximates `ABᵀ` by `Aq Bqᵀ/(g_A g_B)`. The ViT evaluator only installs this method when a configuration file is supplied. Otherwise the parser defaults to `None` and the pretrained model runs unchanged ([inference/vit/test_all.py, L36–L51](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/test_all.py#L36-L51), [inference/vit/test_all.py, L54–L68](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/test_all.py#L54-L68)).

The supplied `p95-d15-xa.json` configuration provides a concrete route with percentile 0.95 and `β = 15` for weights, linear inputs and attention operands ([inference/cfgs/p95-d15-xa.json, L1–L14](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/cfgs/p95-d15-xa.json#L1-L14)). The loader traverses linear and attention modules. It replaces each linear weight's data once, wraps its input processing, and replaces the attention forward method ([inference/vit/quantization.py, L65–L78](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L65-L78)).

[inference/vit/quantization.py, L9–L17](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L9-L17)

```python
    if percentile == 1:
        alpha = inp.abs().max()
    else:
        alpha = torch.topk(inp.abs().reshape(-1), k = int(inp.numel() * (1 - percentile)), dim = -1).values.min()
    if alpha.item() < 1e-20:
        alpha = 1e-20
    scale = (0.5 * num_dist_vals) / alpha
    inp = (torch.round(inp * scale).to(original_type) / scale).detach()
    return inp
```

Except at percentile one, the cutoff is the smallest of the largest `int(N(1−p))` magnitudes over the entire flattened operand. This is an order statistic shared across that tensor, including any batch and head dimensions. It has a small-value floor, although a zero top-k count would leave an empty minimum. The helper rounds and immediately divides by the multiplier. Choosing clipping is a separate branch, absent in this example ([inference/vit/quantization.py, L19–L32](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L19-L32)).

For `α = 3` and `β = 15`, an entry of 20 rounds to integer 50. Rounding back to a multiple of `1/g_A` preserves that outlier. A four-bit digit limited to magnitude seven cannot hold it. This is the issue in [§3, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4). The method leaves those large codes available for an exact decomposition later.

[inference/vit/quantization.py, L42–L46](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L42-L46)

```python
def quantize_matmul(A, B, config):
    A = quantize_fn(A, config)
    B = quantize_fn(B, config)
    C = torch.matmul(A, B)
    return C
```

The evaluator applies the two inverse scales **before** its floating matrix product. Moving the two scalar factors outside the product gives Eq. (2) in exact arithmetic. Actual rounding in the operand dtype and the floating accumulator may differ from integer accumulation followed by rescaling. The linear wrapper similarly calls `F.linear` with the rescaled input and weight ([inference/vit/quantization.py, L34–L40](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L34-L40)).

The attention wrapper projects Q/K/V, applies head normalization and query scaling, and rounds both operands of the score product. Softmax and dropout intervene before another pair of operand roundings for the value product.

[inference/vit/quantization.py, L54–L58](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/quantization.py#L54-L58)

```python
    q = q * module.scale
    attn = quantize_matmul(q, k.transpose(-2, -1), config["attention"])
    attn = attn.softmax(dim=-1)
    attn = module.attn_drop(attn)
    x = quantize_matmul(attn, v, config["attention"])
```

The LLaMA integration also requires an explicit configuration. It can additionally round embedding weights ([inference/llm/huggingface.py, L546–L555](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/llm/huggingface.py#L546-L555), [inference/llm/quantization.py, L53–L78](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/llm/quantization.py#L53-L78)). Its attention code rotates Q and K, concatenates previous K/V, constructs the cache tuple, then invokes the rounded products around masking and softmax ([inference/llm/quantization.py, L99–L115](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/llm/quantization.py#L99-L115), [inference/llm/quantization.py, L123–L135](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/llm/quantization.py#L123-L135)). Thus operand rounding here does not imply that cached K/V are stored in packed digits.

## 2. Place the rounding operations on the backward path

[§2.2, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4) retains FP32 parameters for training while rounding matrix operands for forward and backward products. The documented RoBERTa command chooses the small pre-normalized encoder ([README.md, L10–L14](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/README.md#L10-L14)).

[README.md, L12–L12](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/README.md#L12-L12)

```bash
python3 main.py --config cfgs/small/prenorm_qmm-q95n255.py
```

Relative to `training/roberta`, the driver imports the specified config, defaults to training, builds the selected task and calls the trainer with a possible checkpoint ([training/roberta/main.py, L88–L102](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/main.py#L88-L102), [training/roberta/main.py, L125–L146](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/main.py#L125-L146), [training/roberta/main.py, L59–L78](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/main.py#L59-L78)). The config selects the masked-language-model task, four encoder layers, FP32 precision and a common 95th-percentile grid with `β = 255` ([training/roberta/cfgs/small/prenorm_qmm-q95n255.py, L8–L31](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/cfgs/small/prenorm_qmm-q95n255.py#L8-L31)). The task imports the encoder by name. Its separate language-model head uses ordinary linear layers ([training/roberta/src/roberta/tasks/mlm.py, L14–L28](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/tasks/mlm.py#L14-L28), [training/roberta/src/roberta/tasks/mlm.py, L34–L56](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/tasks/mlm.py#L34-L56)). This distinction limits a literal reading of “all GEMMs” to the converted parts of the model.

[training/roberta/src/roberta/models/prenorm_qmm.py, L39–L44](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L39-L44)

```python
def quantized_matmul(A, B, config):
    A = PreMMQuantize.apply(A, config)
    B = PreMMQuantize.apply(B, config)
    C = torch.matmul(A, B)
    C = PostMMQuantize.apply(C, config)
    return C
```

The pre-multiply autograd function quantizes its argument on the forward pass, then passes the gradient straight through on backward ([training/roberta/src/roberta/models/prenorm_qmm.py, L7–L26](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L7-L26)). The post-multiply function returns the product unchanged on forward and rounds the gradient coming back from downstream.

[training/roberta/src/roberta/models/prenorm_qmm.py, L28–L37](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L28-L37)

```python
class PostMMQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, config):
        ctx._config = config
        return A

    @staticmethod
    def backward(ctx, grad_A):
        config = ctx._config
        return percentile_quantize_fn(grad_A, config["percentile"], config["num_dist_vals"]), None
```

For `C=AB`, autograd therefore sees rounded and rescaled operands `Â, B̂` and receives a rounded and rescaled upstream gradient `Ĝ`. Its matrix gradients take the forms `Ĝ B̂ᵀ` and `Âᵀ Ĝ`. The linear wrapper applies this to `X` and `Wᵀ` before adding bias. It leaves the trainable parameter object intact ([training/roberta/src/roberta/models/prenorm_qmm.py, L47–L56](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L47-L56)). The encoder applies this to Q/K/V and output projections, attention scores, the attention-value product and both feed-forward projections ([training/roberta/src/roberta/models/prenorm_qmm.py, L122–L125](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L122-L125), [training/roberta/src/roberta/models/prenorm_qmm.py, L148–L168](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/roberta/src/roberta/models/prenorm_qmm.py#L148-L168)).

The separate ViT training module illustrates the paper's option of granting gradients a different range. Its `vit_small_patch16_224_qmm_p95n31v2` factory sets 31 for forward and 1,023 for backward, with both percentiles at 0.95 ([training/vit/vision_transformer_quantize.py, L1964–L1973](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/vit/vision_transformer_quantize.py#L1964-L1973)). Its custom backward reads the second pair of settings ([training/vit/vision_transformer_quantize.py, L98–L128](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/vit/vision_transformer_quantize.py#L98-L128), [training/vit/vision_transformer_quantize.py, L642–L652](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/training/vit/vision_transformer_quantize.py#L642-L652)). These are resolution choices for rounding. None of these model calls invokes the digit-unpacking routines below.

## 3. Split the rows of the integer matrix

[§4.1, Algorithm 1 and Eqs. (3)–(4), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=6) defines the radix `s = 2^(b−1)`. Digits in `[−s+1,s−1]` fit the chosen signed range. A row containing a larger magnitude is decomposed into a remainder and a quotient carrying a multiplier `s`. The provided correctness script starts from two synthetic integer tensors and chooses `b = 4` ([check_unpack_correct.py, L6–L9](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/check_unpack_correct.py#L6-L9)).

[unpack.py, L38–L45](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L38-L45)

```python
        low_bit_vals = unpacked_A[-1] % scale
        high_bit_vals = unpacked_A[-1] // scale
    
        sparsity = torch.mean((unpacked_A[-1].abs() >= scale).float(), dim = 1)
        sparsity_mask = sparsity > 0
        count_sparsity = sparsity_mask.int().sum().item()

        if count_sparsity == 0:
```

The Python loop processes the latest group of appended rows in parallel. A positive fraction of out-of-bound entries is enough to mark the whole row. Splitting stops once every entry of the remaining high rows fits. The source row index and its multiplier encode the one nonzero per column of the paper's reconstruction matrix `Π_A`.

[unpack.py, L48–L56](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L48-L56)

```python
        unpacked_A[-1][sparsity_mask, :] = low_bit_vals[sparsity_mask, :]
        unpacked_A.append(high_bit_vals[sparsity_mask, :])
        indices.append(indices[-1][sparsity_mask])
        scales.append(scales[-1][sparsity_mask] * scale)

    unpacked_A = torch.cat(unpacked_A, dim = 0)
    indices = torch.cat(indices, dim = 0)
    scales = torch.cat(scales, dim = 0)
    return unpacked_A, indices, scales
```

For example, with `s = 8` a row containing `[50,−9]` splits into `[2,7]` and `[6,−2]`. The identity `[2,7] + 8[6,−2] = [50,−9]` recovers both signs. This finite implementation leaves the highest in-range signed digit intact. Repeated floor division of a negative value need not converge to zero, since `floor(−1/8) = −1`. The magnitude stopping condition matters when interpreting Eq. (4).

## 4. Split columns and choose between axes

[§4.1, Eq. (5), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=6) explains the difficulty with expanding the reduction dimension. Its scale falls between the two operands. [Algorithm 2, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=7) resolves the bookkeeping by duplicating the matching column in the other operand.

[unpack.py, L20–L23](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L20-L23)

```python
        unpacked_A[-1][:, sparsity_mask] = low_bit_vals[:, sparsity_mask]
        unpacked_A.append(high_bit_vals[:, sparsity_mask])
        unpacked_B.append(unpacked_B[-1][:, sparsity_mask])
        scales.append(scales[-1][sparsity_mask] * scale)
```

The column selector reduces over rows and appends only affected columns ([unpack.py, L3–L18](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L3-L18), [unpack.py, L25–L28](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L25-L28)). Each new column generates an outer product against the same partner as before, with an extra factor of `s` in the diagonal scaling vector. Thus a narrow band of extreme columns can be split without expanding every output row.

[Algorithm 4, Eq. (6), p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=7) greedily chooses the axis covering more offending entries. The names of the count arrays can be misleading.

[unpack.py, L82–L88](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L82-L88)

```python
    while True:
        sparsity_mask = unpacked_A.abs() >= scale
        col_sparsity = torch.sum(sparsity_mask.int(), dim = 1)
        row_sparsity = torch.sum(sparsity_mask.int(), dim = 0)
    
        col_val, col_idx = torch.max(col_sparsity, dim = 0)
        row_val, row_idx = torch.max(row_sparsity, dim = 0)
```

Summing dimension one counts violations **per row**. The `col_val >= row_val` branch therefore chooses a row, including on ties, and updates its parent index and multiplier ([unpack.py, L90–L106](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L90-L106)). Otherwise it splits a column, duplicates the partner column and multiplies the inherited scale ([unpack.py, L107–L120](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L107-L120)). The implementation grows temporary buffers in chunks and trims them to the two insertion pointers ([unpack.py, L58–L77](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L58-L77), [unpack.py, L122–L127](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L122-L127)). That is the mixed-axis algorithm. The paper's separate strategy comparison in [§4.2, pp. 8–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=9) also considers choosing a strategy pair by the expansion ratio. The Python dispatcher simply takes an explicit strategy ([unpack.py, L129–L138](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L129-L138)).

## 5. Combine both operands and reconstruct the product

[Algorithm 5, p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=8) unpacks `A` against `B`, then swaps the two returned operands and carries the diagonal scales into the second call. The desired product is `Π_A A_ue S B_euᵀ Π_Bᵀ`, where the middle matrices are the expanded operands. The check script imports all strategies but actually passes `unpack_row` twice.

[check_unpack_correct.py, L11–L17](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/check_unpack_correct.py#L11-L17)

```python
scales = torch.ones(A.shape[1], device = A.device, dtype = A.dtype)
Au, Be, APi_indices, APi_scales, scales_u = unpack(A, B, scales, bit_width, unpack_row)
Beu, Aue, BPi_indices, BPi_scales, scales_uu = unpack(Be, Au, scales_u, bit_width, unpack_row)

AueSuuBeu = scaled_matmul(Aue, Beu, scales_uu)
APiAueSuuBeu = pack_row(AueSuuBeu, APi_indices, APi_scales)
APiAueSuuBeuBPi = pack_transposed_row(APiAueSuuBeu, BPi_indices, BPi_scales)
```

This is significant for interpreting [Algorithm 3, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=7). The paper groups reduction columns by identical powers of the radix, runs a narrow matrix multiplication for each group, and scales the partial outputs before accumulating them. In the supplied check, neither pass modifies the initial all-ones diagonal. Even if a column strategy were supplied, the helper implements the expression differently.

[unpack.py, L140–L147](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L140-L147)

```python
def scaled_matmul(unpacked_A, unpacked_B, scales):
    return torch.matmul(unpacked_A.float() * scales.float(), unpacked_B.T.float())

def pack_row(A, indices, scales):
    A, scales = A.float(), scales.float()
    packed_A = torch.zeros(indices.max() + 1, A.shape[1], device = A.device, dtype = A.dtype)
    packed_A.index_add_(0, indices, A * scales[:, None])
    return packed_A
```

The helper converts operands to FP32 and applies the scales directly to the left operand before one matrix multiplication. Non-unit scales can increase those entries beyond the digit range. The subsequent `index_add_` operations restore the original output rows, then columns, using the separate parent and scale vectors ([unpack.py, L149–L153](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack.py#L149-L153)). These reductions implement the outer reconstruction factors without forming dense permutation matrices.

The script prints a maximum absolute difference from its integer reference ([check_unpack_correct.py, L6–L9](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/check_unpack_correct.py#L6-L9), [check_unpack_correct.py, L19–L19](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/check_unpack_correct.py#L19-L19)). It has no assertion or sweep over strategy pairs. Exact distributive algebra requires enough precision in products, scales and accumulators. A floating-point check on a single input cannot establish bit-exact equality for arbitrary integer magnitudes or exercise a grouped narrow GEMM.

## 6. Distinguish physical packing from a complete low-bit multiplication

The CUDA path loads a local extension with fixed 2-, 4- and 8-bit layouts ([unpack_kernel/kernel.py, L9–L13](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/kernel.py#L9-L13), [unpack_kernel/extension/cuda_kernel.cu, L11–L24](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L11-L24)). Distinct widths have different numbers of lanes per 32-bit word. The profiler constructs floating tensors with a controlled fraction of enlarged rows. It times a pair of ordinary floating GEMMs separately from unpacking rows or columns ([unpack_kernel/kernel.py, L39–L55](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/kernel.py#L39-L55), [unpack_kernel/profile.py, L10–L34](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/profile.py#L10-L34)).

[unpack_kernel/kernel.py, L15–L24](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/kernel.py#L15-L24)

```python
def row_unpack(inp, scale, bits = 4):
    L, D = inp.shape
    S = int(2 ** (bits - 1))
    assert D % S == 0
    
    cum_cnt = torch.cumsum(torch.ceil(torch.log2(inp.max(dim = -1).values * scale + 1) / (bits - 1)).int(), dim = -1, dtype = torch.int)
    X = cum_cnt[-1].item()
    
    out = unpack.row_unpack_fn(inp, cum_cnt, scale, X, bits)
    return out
```

The wrapper estimates each row's digit count, prefix-sums the counts and allocates the resulting number of packed rows. Unlike the Python test `abs() >= scale`, this sizing formula takes a **signed maximum** before scaling. A row containing −64 and seven entries of +1 at unit scale and four bits yields a count of one. The magnitude 64 needs three base-eight digits. This arithmetic example identifies a limitation of the allocation rule for general signed inputs. The paired column wrapper makes the same maximum choice on both sides and uses the product of their digit counts ([unpack_kernel/kernel.py, L26–L37](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/kernel.py#L26-L37)).

The four-bit kernel rounds its scaled inputs to integers, then fills each word with eight signed nibbles ([unpack_kernel/extension/cuda_kernel.cu, L424–L448](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L424-L448), [unpack_kernel/extension/cuda_kernel.cu, L519–L530](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L519-L530)).

[unpack_kernel/extension/cuda_kernel.cu, L453–L459](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L453-L459)

```cpp
    for (int idx = 0; idx < INT4R; idx++) {
      tmp_val = vals[idx] % INT4S;
      tmp_sign = tmp_val < 0;
      pack_vals = (pack_vals << INT4B) | (tmp_sign << (INT4B - 1)) | (tmp_val & 7);
      vals[idx] = vals[idx] / INT4S;
    }
    out[(offset + jdx) * T + T_idx] = pack_vals;
```

CUDA integer division truncates toward zero and its remainder carries the dividend's sign. For −9 this yields a remainder of −1 and quotient of −1, another valid decomposition when enough digits are allocated. The Python row helper used 7 and −2. The column kernels duplicate the corresponding packed words across the Cartesian product of digit indices ([unpack_kernel/extension/cuda_kernel.cu, L142–L158](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L142-L158), [unpack_kernel/extension/cuda_kernel.cu, L188–L203](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/unpack_kernel/extension/cuda_kernel.cu#L188-L203)). These outputs are inputs to a possible narrow multiplication. The profiler does not feed them into a packed GEMM and reconstruction stage.

[§4.2, p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=8) measures the extra products by `r = n′d′h′/(ndh)`. [§4.3, p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=9) points out why a diagonal pattern of extremes in attention can be expensive along either axis. A separate Huffman script counts code lengths from the empirical histogram ([inference/vit/check_bits.py, L27–L49](https://github.com/vsingh-group/im-unpack/blob/75def8fd9f062a72cd619cf5875764a784db31ff/inference/vit/check_bits.py#L27-L49)). Those lengths measure a storage model, while `r` measures expanded work. Neither quantity establishes a deployed arithmetic speedup. This comparison follows the source and independent arithmetic examples without running a model, the correctness script or the CUDA extension.
