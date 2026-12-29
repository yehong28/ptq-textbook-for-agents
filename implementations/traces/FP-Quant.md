# FP-Quant and what the eight scale bits represent

Local revision `d2e3092f968262c4de5fb050e1aef568a280dadd` · [Paper](https://arxiv.org/abs/2509.23202v3) · [Format definitions](https://arxiv.org/pdf/2509.23202v3#page=3) · [MR-GPTQ setup](https://arxiv.org/pdf/2509.23202v3#page=8)

**Why can two E2M1 checkpoints decode the same nibble differently?** The local FP4 alphabet is shared. The number of features sharing each scale, the encoding of that scale and the global multiplier determine its physical value. Before comparing MXFP4 and NVFP4, inspect the post-rotation groups and the exact scale supplied to the multiplier. The scale visible in the calibration loop can differ from the stored byte even in exact arithmetic.

## Select the intended path

[The README defaults](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L103-L121) describe NVFP, four-bit weights, 16-bit activations, 128 sequences, identity transform and nearest rounding. [The final invocation](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/README.md#L166-L197) appends `--export_quantized_model pseudoquant` after any earlier export selection. That last argument wins. [The parser](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L312-L343) requires both operands to be four bits for either export. Consequently the literal defaults conflict, and setting the shell variable to realquant alone cannot request a packed model.

For a reduced MR-GPTQ test, a coherent set of arguments to `model_quant.py` is

```text
--model_name_or_path meta-llama/Llama-3.2-1B-Instruct
--dataset_name_or_path fineweb-edu --num_sequences 128 --sequence_length 2048
--format mxfp --w_bits 4 --a_bits 4 --gptq --w_observer mse
--quantization_order activation --transform_class hadamard --hadamard_group_size 32
--export_quantized_model realquant --save_path ./mx-test
```

This selects mechanisms described in the paper on a smaller workload. For NVFP change the format and consider 16-wide Hadamard blocks. The parser overrides quantization group sizes and scale types by format, while [transform width](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L224-L250) is independent and defaults to 128. [The calibration entry point](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L381-L400) chooses GPTQ only when explicitly requested. The paper's GPTQ baseline uses 1,024 FineWeb sequences. Matching its reported comparison requires the actual model, samples and evaluation settings too.

## Track the input to the objective

[The block driver](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L263-L316) captures arguments and keyword arguments, then substitutes transformed attention and MLP wrappers. [Normalized Hadamard blocks](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/transforms/transforms.py#L74-L84) act on both input rows and weight rows. Their dot products are unchanged without quantization. [The MLP](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/utils/llama_utils.py#L60-L71) transforms the input shared by gate and up, then separately transforms the gated product before down.

[The projection hook](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L329-L364) receives the transformed input argument. [QLinear.forward](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/qlinear.py#L26-L51) locally rebinds x to a simulated quantization before calling the floating linear. The hook thus observes the argument before that local rounding. Earlier projections can nevertheless affect later inputs through their simulated activations. [Hessian accumulation](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L69-L102) works in FP32, flattens time and counts batch items. One d = 4,096 square accumulator takes 64 MiB. For a float32 input, inspect aliasing because `.float()` can reuse storage and the following multiplication is in place.

[After collecting all projections](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L385-L418), the driver folds weight transforms, freezes activation global scales and solves the weight problems. [Replay](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L446-L458) supplies the next block with the completed approximation.

## Decode a scale by hand

[The common codebook](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L7-L40) has magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 with both signed zeros. For a nonzero group with maximum magnitude A, [the min–max observer](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L98-L134) starts at `s=A/6`. The optional MSE observer tests 100 shrink factors from 1 to 0.208 and minimizes absolute error raised to 2.4 **before** rounding the scale to its storage format. The minimum need not survive scale compression.

- **MXFP4** groups 32 contiguous inputs. For ordinary nonzero ranges [the exponent conversion](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L81-L94) gives `s_eff=2^(floor(log₂(6s))−2)/0.75`. [The global multiplier](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L63-L69) is 3. The stored scale is therefore a power of two, `3 s_eff`, although the effective scale often is not.
- **NVFP4** groups 16 inputs. [Global tracking](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py#L143-L170) takes the smallest observed `G=448 × 6 / tensor_absmax`. The effective scale is `E4M3(min(448,sG))/G`. [Optional sharing](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L366-L383) sets one global weight multiplier across Q/K/V and another across gate/up.

For a min–max group and tensor maximum of 9, MX gives `s_eff=8/3` and stores 8. Normalizing 9 gives 3.375, rounded to 3 and decoded to 8. NV gives an encoded scale 448, effective scale 1.5 and exact reconstruction of 9. For a 4,096-square weight matrix the two packed layouts require 8.5 and 9 MiB respectively for codes and local scales alone. Include transform matrices, global scales and unconverted layers separately.

## Diagnose two kinds of discrepancy

[GPTQ](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L130-L197) fits scales once before reordering. It tracks original group IDs through activation sorting, applies error feedback in 128-column tiles and undoes the permutation for both decoded weights and codes. [Inversion](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L199-L218) catches exceptions and substitutes an identity factor, effectively suppressing feedback. Log the fallback count. Also test a synthetic all-zero weight column under a nontrivial permutation. The helper locates zero columns in the original W while H has already been permuted.

[Real export](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py#L420-L444) packs codes and casts the globally multiplied scales. Pseudo export saves decoded weights. [The exporter](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/model_quant.py#L51-L71) substitutes these entries into the state. [The packed forward](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/linear_fns.py#L482-L510) quantizes activations and passes the reciprocal product of the two global scales to the GEMM.

For a separate rounding test, arrange an NV group after rotation with maximum 6, effective scale 1 and another element 0.75. [Calibration](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quant_ops.py#L57-L78) maps that midpoint to 1. [The pseudoquant Triton branch](https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/inference_lib/src/fp_quant/module/triton/nvfp4.py#L47-L93) uses strict greater-than comparisons and maps it to 0.5. Test both neighbors as controls. This source-level distinction does not establish how external QuTLASS kernels handle ties. Packed execution, hardware throughput and benchmark accuracy remain unverified.

[Compare implementations](../formats.md) · [Check the arithmetic](../checks/formats.py)
