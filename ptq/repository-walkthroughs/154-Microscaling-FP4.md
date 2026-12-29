# Microscaling FP4 | What does MR-GPTQ fix before it reorders columns?

**Vage Egiazarian et al.** *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=zCBGe9AqJZ#page=1) · [Local manuscript text](https://openreview.net/pdf?id=zCBGe9AqJZ) · [Pinned FP-Quant tree](https://github.com/IST-DASLab/FP-Quant/tree/d2e3092f968262c4de5fb050e1aef568a280dadd). The local checkout is `ptq/codebases/FP-Quant`.

[§2 and Fig. 1, pp. 2–3](https://openreview.net/pdf?id=zCBGe9AqJZ#page=3) distinguish two representations of the same signed E2M1 grid. MXFP4 stores one E8M0 exponent per 32 consecutive values. NVFP4 stores one E4M3 value per 16 plus a tensor scale. That gives `4 + 8/32 = 4.25` and `4 + 8/16 = 4.5` bits per value before tensor-wide metadata. These formats constrain which columns can share a scale after the offline optimization.

[§3, Definitions 1–3, p. 4](https://openreview.net/pdf?id=zCBGe9AqJZ#page=4) first analyzes a simplified absmax scale without quantizing the scale itself. With exact normalization the largest magnitude lands on a grid endpoint. A rotation redistributes that error across coordinates. [Definition 4, p. 5](https://openreview.net/pdf?id=zCBGe9AqJZ#page=5) separates average relative error from the relative error of the original maximum. [§3.2, p. 6](https://openreview.net/pdf?id=zCBGe9AqJZ#page=6) then restores scale rounding. The fine E4M3 scale can preserve maxima closely even in a small unrotated group. A power-of-two scale has much coarser resolution. This motivates testing rotations and compensation jointly. The released GPTQ loop optimizes neither of those two relative metrics explicitly.

## 1. Resolve an MR-GPTQ path through the general harness

The sample shell variables default to Llama-3.2-1B-Instruct, 128 sequences, NVFP4 weights, 16-bit activations, the min–max observer, original order and identity transform. GPTQ defaults off ([README.md, L103–L120](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L103-L120), [README.md, L132–L134](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L132-L134)). Export settings enter the argument list conditionally ([README.md, L166–L173](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L166-L173)), but the command later supplies another export mode.

[README.md, L192–L197](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L192-L197)

```bash
    --save_path "${SAVE_DIR}/${MODEL_ID}-${FORMAT}-w${W_BITS}-a${A_BITS}-${METHOD_NAME}-${TRANSFORM_CLASS}-transform" \
    --export_quantized_model pseudoquant \
    --cpu_offload_activations \
    --cpu_offload_modules \
    --fuse_global_scale \
    --amp
```

The last occurrence selects pseudoquantization. The parser checks that **both** operands have four bits for either export format.

[model_quant.py, L338–L342](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L338-L342)

```python
    if args.export_quantized_model:
        assert args.save_path is not None, "`save_path` must be specified when exporting quantized model."
        assert args.format in ["nvfp", "mxfp"], "`export_quantization` is only supported for nvfp and mxfp formats."
        assert args.w_bits == 4, "`export_quantization` is only supported for 4 bit weights."
        assert args.a_bits == 4, "`export_quantization` is only supported for 4 bit activations."
```

Consequently the default example stops at argument validation under ordinary Python assertions. Merely selecting `realquant` through the environment leaves the later pseudoquant argument in place. Without export the 16-bit activation setting is a weight-only control. Without `--gptq` the main dispatcher uses RTN, whose E4M3 path still collects data for global scales ([model_quant.py, L381–L400](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L381-L400), [src/quantization/rtn.py, L23–L58](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/rtn.py#L23-L58)).

The comparison below follows explicit parser choices for the W4A4 method described in [§4.1, p. 7](https://openreview.net/pdf?id=zCBGe9AqJZ#page=7) and [§5, item 6, p. 8](https://openreview.net/pdf?id=zCBGe9AqJZ#page=8). It uses Llama-3.1-8B-Instruct, `--w_bits 4 --a_bits 4 --gptq --transform_class hadamard --quantization_order activation`. The table separates representative choices from automatic overrides.

| Choice | NVFP4 | MXFP4 |
|---|---|---|
| Format | `nvfp` | `mxfp` |
| Weight observer used in this trace | `mse` | `minmax` |
| Example transform width `k` | 16 | 32 |
| Forced group width for both operands | 16 | 32 |
| Forced scale type | E4M3 | E8M0 |

The transform width is independently selectable and defaults to 128. Matching it to the group size is a choice consistent with the discussion on p. 8. The parser enforces only the format-specific group and scale settings ([model_quant.py, L230–L251](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L230-L251), [model_quant.py, L314–L333](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L314-L333)). Weight fitting accepts either observer for either format. The activation observer is restricted to min–max ([model_quant.py, L185–L216](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L185-L216)). The main text distinguishes a static scale for rotated MXFP4 in §4.1 from the broader MSE-optimization description in §5. The MX case here uses that static convention. The release does not provide a single switch that fixes the entire MR-GPTQ recipe.

## 2. Collect curvature in the coordinates that will be rounded

The parser defaults to 1,024 sequences of length 2,048 and seed 42 ([model_quant.py, L132–L149](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L132-L149), [model_quant.py, L270–L275](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L270-L275)). Section 5 describes FineWeb for GPTQ. The README explicitly passes `fineweb-edu` and its own sequence count ([README.md, L175–L190](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L175-L190)). That loader streams the FineWeb-Edu sample-10BT training subset, shuffles with a 1,000-document buffer, skips short documents and takes a random contiguous window per accepted document ([src/utils/data_utils.py, L111–L132](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/data_utils.py#L111-L132), [src/utils/data_utils.py, L202–L222](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/data_utils.py#L202-L222)). The trace uses that loader with the parser's 1,024 count. Neither the data name nor the count follows automatically from selecting GPTQ.

The model is frozen with caching off. An input collector records positional and keyword arguments at the first decoder block and interrupts the forward pass ([model_quant.py, L346–L367](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L346-L367), [src/utils/model_utils.py, L19–L38](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/model_utils.py#L19-L38), [src/quantization/gptq.py, L263–L283](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L263-L283)). The driver handles Llama and Qwen3, installs quantized attention and MLP modules and imports their original weights ([src/utils/model_utils.py, L43–L57](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/model_utils.py#L43-L57), [src/quantization/gptq.py, L286–L321](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L286-L321)). It creates four input transforms for QKV, output, gate/up and down. The block Hadamard divides by `√k`.

[src/transforms/transforms.py, L76–L84](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/transforms/transforms.py#L76-L84)

```python
    def __init__(self, group_size: int = 128):
        super().__init__()
        self.group_size = group_size
        self.scale = 1 / math.sqrt(self.group_size)

    def forward(self, x: torch.Tensor, inv_t: bool = False, dim: int = -1):
        # Hadamard transform is it own inverse
        x_shape = x.shape
        return hadamard_transform(x.view(-1, self.group_size), scale=self.scale).view(x_shape)
```

For row inputs and weights, `(XH)(WH)ᵀ = XWᵀ` before rounding. A normalized symmetric Hadamard is its own inverse transpose, so ignoring `inv_t` in this implementation is consistent. In Llama the wrapper applies the shared transform once to the input of each projection family ([src/utils/llama_utils.py, L55–L70](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L55-L70), [src/utils/llama_utils.py, L145–L149](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L145-L149), [src/utils/llama_utils.py, L183–L184](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L183-L184)). QKV share an activation observer, as do gate and up ([src/utils/llama_utils.py, L30–L51](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L30-L51), [src/utils/llama_utils.py, L103–L123](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L103-L123)).

For calibration the replacement modules receive activation quantizers. Weight quantizers instead belong to separate GPTQ handles ([src/quantization/gptq.py, L240–L261](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L240-L261), [src/quantization/gptq.py, L298–L310](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L298-L310), [src/quantization/gptq.py, L330–L341](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L330-L341)). In its initial mode the linear transforms the weight for the operation. It computes local activation scales and rebinds `x` to the rounded and decoded tensor before applying the linear map ([src/quantization/qlinear.py, L32–L51](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/qlinear.py#L32-L51)).

[src/quantization/gptq.py, L360–L364](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L360-L364)

```python
                def update_handle_hook(name):
                    def _hook(_, inp, out):
                        gptq_handles[name].update(inp[0])
                    return _hook
                hooks[layer_name] = layer.register_forward_hook(update_handle_hook(layer_name))
```

The hook reads the module's incoming argument. Thus its curvature uses the rotated activation **before that linear's own activation rounding**. Effects of previous operations, including their activation rounding, are already present. Flattening merges sequence positions, while the running normalization counts leading batch entries ([src/quantization/gptq.py, L77–L83](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L77-L83)).

[src/quantization/gptq.py, L95–L102](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L95-L102)

```python
        input = input.float()
        # rescale and update matrix
        beta = self.num_samples / (self.num_samples + batch_size)
        alpha = 2.0 / (self.num_samples + batch_size)
        self.H.mul_(beta)
        input.mul_(math.sqrt(alpha))
        accumulate_hessian(self.H, input)
        self.num_samples += batch_size
```

The Triton kernel accumulates the corresponding input Gram matrix in an FP32 buffer and mirrors off-diagonal tiles ([src/quantization/accumulate_hessian.py, L81–L109](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/accumulate_hessian.py#L81-L109), [src/quantization/accumulate_hessian.py, L112–L142](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/accumulate_hessian.py#L112-L142)). For constant-length inputs the normalization differs from a token average by a common factor. This curvature weights the output reconstruction loss from [§4, p. 6](https://openreview.net/pdf?id=zCBGe9AqJZ#page=6). All seven projections are observed in one replay before any of that block's GPTQ weight updates. The hooks are then removed, the transforms are folded into the seven weights, and the linear modules freeze global activation tracking and disable further weight transformation ([src/quantization/gptq.py, L386–L407](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L386-L407)).

## 3. Determine the actual scale solver

For both formats, group reshaping partitions the last dimension. Symmetric extrema and a grid from −6 through 6 give initial group step `s₀ = max |x|/6` and zero offset ([src/quantization/quantizer.py, L71–L85](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L71-L85), [src/quantization/quantizer.py, L98–L115](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L98-L115), [src/quantization/quant_ops.py, L8–L23](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L8-L23)). The element map divides by the step, rounds absolute magnitudes to E2M1 and reapplies the sign. Its exact threshold convention matters for replay.

[src/quantization/quant_ops.py, L60–L67](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L60-L67)

```python
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
```

Thus normalized 0.25 maps to zero, 0.75 to one and 5 to four. The simplification in Definition 2 ignores ties. The code fixes them and multiplies by the scale to decode ([src/quantization/quant_ops.py, L70–L78](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L70-L78)).

**NVFP4.** [§4.1, ingredient 1, p. 7](https://openreview.net/pdf?id=zCBGe9AqJZ#page=7) describes minimizing squared error by alternating between group and tensor scales. The released `mse` observer starts from `s₀` and evaluates 100 factors `1 − 0.8 i/100` with `i = 0,…,99`. The last is 0.208. Each group keeps its first strict improvement ([src/quantization/quantizer.py, L87–L94](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L87-L94), [src/quantization/quantizer.py, L117–L134](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L117-L134)).

[src/quantization/quantizer.py, L121–L127](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L121-L127)

```python
            for i in range(scale_search_iters):
                scale_shrink_factor = 1 - i * max_scale_shrink_factor / scale_search_iters
                candidate_scales = scale_shrink_factor * init_scales
                candidate_zeros = torch.zeros_like(x_min) if self.symmetric else -(x_min / candidate_scales).round() 
                q = self.quant_fn(x, candidate_scales, candidate_zeros, self.q_min, self.q_max)
                x_reconstructed = self.dequant_fn(q, candidate_scales, candidate_zeros)
                quantization_error = (x - x_reconstructed).abs_().pow_(error_norm).sum(dim=-1)
```

The exponent defaults to **2.4**. Candidates are scored using their unrounded scales. E4M3 conversion occurs only after this selection. For nonzero input the global multiplier `g` is the minimum observed value of `448 × 6 / max |x|` ([src/quantization/quantizer.py, L143–L153](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L143-L153)). In paper notation the tensor factor is `1/g`. The effective step is `E4M3(clamp(gs,−448,448))/g`.

[src/quantization/quantizer.py, L156–L160](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L156-L160)

```python
                scales = (scales * self.global_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX) \
                    .to(torch.float8_e4m3fn) \
                    .to(torch.float32) \
                    .mul(get_reciprocal(self.global_scale)) \
                    .to(x.dtype)
```

The driver makes a preliminary call on each transformed weight and disables further global tracking ([src/quantization/gptq.py, L343–L358](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L343-L358)). With the README's fusion flag it then takes a common minimum for Q/K/V and another for gate/up ([src/quantization/gptq.py, L367–L383](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L367-L383)). The sweep refits local scales with this multiplier fixed. The preliminary and final calls do not alternate an optimized global objective with a rounded-scale search. The activation multiplier is tracked during calibration, then held fixed while local activation groups continue to be measured on every forward pass.

**MXFP4.** The quantizer initializes the global multiplier to three ([src/quantization/quantizer.py, L64–L69](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L64-L69)). With min–max input, `6s₀ = max |x|`. The E8M0 helper floors the base-two logarithm, clamps the exponent and subtracts two ([src/quantization/quant_ops.py, L82–L94](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L82-L94)). The result is divided by `3/4` ([src/quantization/quant_ops.py, L17–L17](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L17-L17)).

[src/quantization/quantizer.py, L165–L168](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L165-L168)

```python
            scales = cast_to_eBm0(FP4_E2M1_MAX * scales, ebits=8, emax=2) / FP4_SCALE

        # Set scales to 1 if zero
        scales[scales == 0] = 1
```

Away from underflow or clipping the effective step is `2^floor(log₂ max|x|)/3`. For a maximum of ten this gives `8/3`. Multiplication by three at export produces an E8M0 scale of eight. A power-of-two stored group scale is therefore compatible with an effective step that is not itself a power of two.

## 4. Reorder the sweep while preserving the original groups

[§4.1, ingredient 2, p. 7](https://openreview.net/pdf?id=zCBGe9AqJZ#page=7) requires fitting in the original column order. Each handle clones its already transformed weight in FP32 and counts the original groups ([src/quantization/gptq.py, L111–L140](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L111-L140)). It computes all group parameters in one call and temporarily disables automatic grouping so a single column can be quantized with a selected scale.

[src/quantization/gptq.py, L142–L148](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L142-L148)

```python
        scales, zeros = self.quantizer.get_quantization_params(self.W) 
        # Dirty hack for GPTQ quantization
        self.quantizer.group_size = None
        # Get permutation
        if self.quantization_order == QuantizationOrder.ACTIVATION:
            perm = torch.argsort(self.H.diag(), descending=True)
            group_idx = torch.arange(num_groups, device=device).repeat_interleave(group_size)[perm]
```

For original groups `[0,0,1,1]` and permutation `[2,0,3,1]`, the sweep reads groups `[1,0,1,0]`. Sorting the matrix first and refitting contiguous pairs would instead create new mixed groups. Both axes of the curvature and the columns of the weights move together ([src/quantization/gptq.py, L149–L157](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L149-L157)).

The helper identifies all-zero **weight** columns, clears corresponding curvature rows and columns, sets their diagonal to one, and adds 1% of the mean diagonal by default ([src/quantization/gptq.py, L200–L211](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L200-L211), [model_quant.py, L237–L237](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L237-L237)). A detail for sparse inputs is that it locates zero columns in `self.W` while `self.H` has already been permuted. With activation ordering those positions need not coincide. The inversion uses a Cholesky inverse followed by an upper Cholesky factor ([src/utils/linalg_utils.py, L8–L12](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/linalg_utils.py#L8-L12)).

[src/quantization/gptq.py, L213–L218](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L213-L218)

```python
        try:
            H = inv_sym(H)
            H_inv_cho = torch.linalg.cholesky(H, upper=True)
        except:
            H_inv_cho = torch.eye(self.d_col, device=H.device, dtype=torch.float32)
        return H_inv_cho
```

The exception path substitutes the identity. Then off-diagonal error propagation vanishes, even though the GPTQ driver is still running. This is a conditional source behavior, with no evidence here that the fallback occurred on any particular model.

The default 128-column blocks are independent of the 16- or 32-value scale groups ([src/quantization/gptq.py, L35–L43](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L35-L43), [src/quantization/gptq.py, L159–L173](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L159-L173)). At each column the export branch retains an E2M1 value and decodes it with the original group's step. The evaluation-only branch computes the decoded value directly ([src/quantization/gptq.py, L175–L181](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L175-L181)).

[src/quantization/gptq.py, L183–L187](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L183-L187)

```python
                err = (w_ci - w_q) / d
                w_blk[:, i:].addr_(err, H_inv_cho_blk[i, i:], alpha=-1)
                errs[:, i] = err
            # 3) Update the weights after block
            w[:, c2:].addmm_(errs, H_inv_cho[c1:c2, c2:], alpha=-1)
```

Each residual divided by the current triangular diagonal changes the remaining columns of the working block. The outer product over all collected errors then updates later blocks. No group scales are refitted in response. Finally both the decoded weight and any export codes return to original column order, while scales have stayed in their original order throughout.

[src/quantization/gptq.py, L190–L197](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L190-L197)

```python
        w = w[:, perm_inv].contiguous()
        if qweight is not None:
            qweight = qweight[:, perm_inv].contiguous()
        self.H = self.H[perm_inv][:, perm_inv]
        # Restore quantizer group size
        self.quantizer.group_size = quantizer_group_size
        
        return w.to(dtype), qweight, scales
```

The resulting input layout needs no activation-sort permutation at inference. The driver installs the decoded matrix in the working linear and replays the completed block to supply the next block's calibration data ([src/quantization/gptq.py, L410–L418](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L410-L418), [src/quantization/gptq.py, L447–L458](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L447-L458)). Direct perplexity or task evaluation uses that in-memory model ([model_quant.py, L402–L424](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L402-L424)). This corresponds to the simulated path in [§5, p. 8](https://openreview.net/pdf?id=zCBGe9AqJZ#page=8).

## 5. Store two distinct kinds of checkpoint

For either export the code materializes the selected transform from an identity matrix. Only Hadamard and identity are implemented by the export helper ([src/transforms/transforms.py, L312–L323](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/transforms/transforms.py#L312-L323)). The packed route encodes consecutive E2M1 elements as low and high nibbles.

[src/quantization/quant_ops.py, L35–L40](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L35-L40)

```python
    grid_ids = torch.bucketize(x, grid)
    lo, hi = (grid_ids - 1).clamp(min=0, max=2 ** 4 - 1), grid_ids.clamp(min=0, max=2 ** 4 - 1)
    g_lo, g_hi = grid[lo], grid[hi]
    pick_hi = (g_hi - x < x - g_lo) | (g_hi - x == x - g_lo) & (perm[hi] % 2 == 0)
    q = torch.where(pick_hi, perm[hi], perm[lo])
    return (q[:, 1::2] << 4 | q[:, ::2]).to(torch.uint8)
```

The real branch writes `qweight`, scale bytes obtained after multiplying back by the weight global multiplier, the transform matrices and both global multipliers ([src/quantization/gptq.py, L421–L435](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L421-L435), [src/quantization/quant_ops.py, L111–L118](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L111-L118)). The pseudoquantized branch writes `dqweight` and the same transform and global metadata instead of the packed codes and group scales ([src/quantization/gptq.py, L437–L444](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L437-L444)). The model exporter substitutes those fields for the original projection weights, keeps other tensors and handles a tied head separately ([model_quant.py, L41–L71](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L41-L71)). It writes indexed safetensors shards, model and generation configuration and tokenizer ([model_quant.py, L74–L119](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L74-L119), [model_quant.py, L398–L400](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L398-L400)).

[src/quantization/qconfig.py, L9–L18](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/qconfig.py#L9-L18)

```python
        return {
            "forward_dtype": f"{format}4",
            "backward_dtype": "bf16",
            "forward_method": "abs_max",
            "hadamard_group_size":hadamard_group_size,
            "modules_to_not_convert": ["lm_head"],
            "quant_method": "fp_quant",
            "store_master_weights": False,
            "pseudoquantization": pseudoquantization
        }
```

The saved forward method is `abs_max` even for a weight grid selected by search. The weights are already fitted. The online observer handles activations. The local replacement utility creates compatible linear modules except for excluded suffixes such as `lm_head` ([inference_lib/src/fp_quant/utils/replace.py, L32–L71](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/utils/replace.py#L32-L71)). The buffers provide one code byte per pair, one scale byte per group, separate global multipliers and two transform matrices ([inference_lib/src/fp_quant/module/linear.py, L80–L152](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear.py#L80-L152)). The README's external pretrained loading example is at [README.md, L51–L70](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L51-L70). Integration behavior outside this tree has not been independently exercised.

## 6. Trace the online rotation and multiplication

For a real checkpoint with BF16 backward mode and no master weights, the forward dispatch uses `FPQuant4x16NoMasterFn` ([inference_lib/src/fp_quant/module/linear.py, L316–L332](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear.py#L316-L332)). The input is flattened and passed with the transform to a fused MX or NV operation. The MX call receives its forward method while NV receives the activation global scale ([inference_lib/src/fp_quant/module/linear_fns.py, L27–L50](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L27-L50), [inference_lib/src/fp_quant/module/linear_fns.py, L496–L501](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L496-L501)).

[inference_lib/src/fp_quant/module/linear_fns.py, L503–L510](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L503-L510)

```python
        y = forward_gemm(
            x_flat_q,
            weight_q,
            x_flat_scales,
            weight_scales,
            1.0 / (weight_global_scale * act_global_scale),
            dtype,
        )
```

The reciprocal global product compensates for the scales encoded in each operand. The differential layout handling required by [§4.2, pp. 7–8](https://openreview.net/pdf?id=zCBGe9AqJZ#page=8) appears in the wrappers. MX converts blocked scale bytes to E8M0 while NV views weight bytes as E4M3 before rearrangement ([inference_lib/src/fp_quant/module/linear_fns.py, L53–L64](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L53-L64), [inference_lib/src/fp_quant/module/qutlass_ops.py, L111–L125](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/qutlass_ops.py#L111-L125), [inference_lib/src/fp_quant/module/qutlass_ops.py, L149–L163](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/qutlass_ops.py#L149-L163)). Both use the Triton layout option. The output regains its original leading dimensions and any bias ([inference_lib/src/fp_quant/module/linear_fns.py, L512–L514](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L512-L514)). The external QuTLASS package supplies the fused operations and actual matrix multiplication ([inference_lib/src/fp_quant/module/qutlass_ops.py, L5–L28](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/qutlass_ops.py#L5-L28), [inference_lib/src/fp_quant/module/qutlass_ops.py, L36–L51](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/qutlass_ops.py#L36-L51), [inference_lib/src/fp_quant/module/qutlass_ops.py, L75–L84](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/qutlass_ops.py#L75-L84)). This checkout verifies the call interface and operand order, without verifying the external device instructions.

The pseudoquantized route instead supplies `dqweight` ([inference_lib/src/fp_quant/module/linear.py, L349–L364](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear.py#L349-L364)). Its activation kernel rotates and reconstructs floating values ([inference_lib/src/fp_quant/module/pseudoquant_linear_fns.py, L19–L44](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/pseudoquant_linear_fns.py#L19-L44), [inference_lib/src/fp_quant/module/triton/nvfp4.py, L40–L55](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/triton/nvfp4.py#L40-L55)), followed by an ordinary linear product.

[inference_lib/src/fp_quant/module/pseudoquant_linear_fns.py, L148–L156](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/pseudoquant_linear_fns.py#L148-L156)

```python
        x_flat_dq, x_flat_mask = forward_pseudoquantize(
            x_flat, forward_hadamard_matrix, act_global_scale, dtype, forward_method
        )

        y = torch.nn.functional.linear(x_flat_dq, weight_dq, bias)

        y = y.unflatten(dim=0, sizes=x.shape[:-1])
        if bias is not None:
            y += bias
```

A non-null bias would be passed to the linear operation and added a second time in this branch. The distinction disappears for bias-free projections. The walkthrough establishes the released control flow, grid arithmetic and export formats. No model, downloaded code, external kernel or checkpoint reload was executed.
