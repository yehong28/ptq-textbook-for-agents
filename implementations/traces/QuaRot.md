# QuaRot from an orthogonal change of basis to packed attention

The two paths through this release answer different questions. The perplexity script rounds tensors and immediately restores floating-point values. The separate checkpoint converter builds a model whose linears consume packed integers. Even within the packed model, the prompt and the next token can attend to different representations of the same keys.

Static trace at `5008669b08c1f11f9b64d52d16fddd47ca754c5a` for LLaMA-2-7B. [Paper](https://arxiv.org/abs/2404.00456v2) · [Example command](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/README.md#L34-L38)

## Which transformations are free at inference?

```text
/bin/python main.py --model meta-llama/Llama-2-7b-hf --rotate --a_bits 4 --v_bits 4 --k_bits 4 --w_bits 4 --w_clip
```

Start in `fake_quant`. The release moves the learned RMSNorm channel multipliers into the input columns of the following projections. Otherwise a nonuniform diagonal scale would generally fail to commute with the rotation. The same routine also subtracts each embedding row's mean. Keep this step separate when testing equivalence. RMS normalization alone does not undo a shift. [Fusion and centering](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L47-L85)

Write hidden states as rows and linear weights as [output, input]. The default Hadamard-based orthogonal matrix Q rotates a hidden state x to xQ. A projection that reads it receives WQ. The product xQ(WQ)ᵀ equals xWᵀ. A projection writing to the residual stream gets QᵀW instead. The transforms use double precision before casting back. The residual basis is shared across blocks, so there is no dense Q multiply at every boundary. [Embeddings and attention](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L117-L147) · [MLP](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L149-L176) · [Head and block traversal](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L209-L250)

Two operations survive inside each block. The down projection sees the product of the gated and up branches. A general rotation does not commute with elementwise multiplication, so the code transforms that product online and folds the inverse into the down weight. In attention it folds a within-head transform into the value projection and a compensating full transform into the output weight. The online part mixes corresponding coordinates across heads after attention. [Wrapper selection](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L24-L45) · [Actual reshape, transform and quantization order](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L216-L255)

There is a third operation for compressed keys. **After RoPE**, the wrapper applies the same normalized Hadamard to queries and keys. For q = [3, 1] and k = [1, −2], the dot product is 1. Their transforms are [4, 2]/√2 and [−1, 3]/√2, still giving 1. Only the key then takes the cache grid. This equality says nothing about the rounded dot product. Applying an arbitrary transform before the position-dependent rotation would also need its own proof. [QKRotationWrapper](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L267-L307)

## What the perplexity command fits

The command borrows GPTQ's second-order compensation. The random basis itself receives no gradient updates. Hooks see the rotated projection inputs, in four passes per block for Q/K/V, output, up/gate and down. Earlier converted weights can affect later inputs. The low-bit activation and KV settings are applied **after** weight fitting and the optional save. Loading the float state alone does not recover those runtime settings. [Hook order](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L188-L235) · [Fit, save and configure](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L50-L124)

| Setting | Example effective behavior | Paper p. 7 |
|---|---|---|
| Linear inputs | Symmetric, ratio 1.0, LM head input exempt | Symmetric per token, ratio 0.9 |
| K and V | Symmetric, group −1, ratio 1.0 | Asymmetric, group 128, ratio 0.95 |
| Weight range | 80 candidates, 1.00 through 0.21, sum of absolute errors to power 2.4 | Search described with squared error |

[Activation arguments](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L90-L115) · [KV arguments](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L135-L153) · [Weight defaults](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L269-L283) · [Weight search](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L313-L337) · [Paper text](https://arxiv.org/abs/2404.00456v2)

For the 7B example one token has 32 heads × 128 coordinates. In the key wrapper, −1 flattens them into one 4,096-element range and 128 fits 32 independent ranges. If there are fewer KV heads than query heads, the −1 reshape still uses hidden width. With 8 KV heads and 32 query heads of equal width, that pools four tokens or fails for a nondivisible element count. Inspect this shape before extending a result to grouped-query attention.

## What the packed checkpoint changes

The [converter](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L11-L81) reloads a floating checkpoint, rotates and fits it again, drops fused block norm entries and renames two projections to account for sequential wrappers. It rounds the reconstructed weight divided by the scale and packs the codes. This is a separate fit. Its [parser](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L95-L125) spells the argument `--pretraiend_path_or_name`, forces four bits and leaves weight clipping off by default.

The [packer](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/functional/quantization.py#L42-L49) puts the earlier signed code in the low nibble. The pair [−3, 5] becomes 0x5D. A 4,096-square [Linear4bit](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/linear.py#L24-L55) uses 8,388,608 code bytes plus 8,192 for FP16 row scales. [Input quantization](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/quantization.py#L4-L13) takes the absolute maximum over the final dimension and divides by seven. The [CUDA boundary](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/__init__.py#L37-L52) requires the packed inner dimension to be divisible by 32 and dequantizes INT32 products with FP16 input and weight scales. Q/K/V share an input conversion, as do up/gate. [Model wiring](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L91-L119)

## The first token that reads compressed keys

The [INT4 subclass](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L173-L183) requests a packed cache. During initialization the cache saves the original projections, rotates K, fits independent per-head K and V ranges, writes pages, then **returns the original tensors** to prompt attention. Later calls require one added token, append it and return a callable that rotates the query and invokes paged decode. Inspect the tuple check in [attention](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L53-L84) beside the [cache update](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L175-L257) and [decode stub](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L111-L127). Prompt-only perplexity through this packed path can miss the storage error encountered during generation.

Each stored head of width 128 needs 64 bytes plus two FP16 parameters for each of K and V. That is 136 bytes per head, or 136 KiB per token across 32 heads and 32 layers, before allocation slack. [Cache allocation](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L133-L151) reserves capacity by maximum length. The [builder](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L132-L150) computes head width from the KV head count, another place to verify grouped-query shapes.

## A comparison that can distinguish the causes

For the forced-token test, explicitly supply a fresh cache with both page size and maximum length at least the prompt length plus one. Reuse it for the next step. A [bare forward call](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L152-L168) can reserve only the prompt length and [adding another page](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L158-L165) is unsupported.

On one 80 GB GPU start with a 7B block. Test raw, centered, fused and rotated outputs before rounding. Then match the basis, grids and calibration data across implementations, verify unpacked codes and compare logits separately for the final prompt query and the next forced token. Agreement on the prompt followed by a decode gap calls for a cache-only FP16 control before changing GPTQ. The paper reports five minutes for LLaMA-2-70B rotation and two further hours for GPTQ on one A100. Those figures exclude a full model sweep and do not time this test. No checkpoint, kernel or benchmark was run here.

[Compare implementations](../cache.md) · [Check the arithmetic](../checks/rotations.py)
