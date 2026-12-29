# Is Finer Better? | How a shared scale can erase an FP4 block

**Andrea Fasoli, Monodeep Kar, Chi-Chun Liu, Viji Srinivasan, Leland Chang, Naigang Wang and Swagath Venkataramani.** *Is Finer Better? The Limits of Microscaling Formats in Large Language Models*, ICLR 2026. [Paper](https://openreview.net/pdf?id=3jDSqfTSrn) · [Archived text](https://openreview.net/pdf?id=3jDSqfTSrn) · [Pinned source](https://github.com/iclr2016codeshare/microscaling/tree/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5)

A microscaling quantizer gives $N$ values one scale. Reducing $N$ often narrows each block’s range. It can also create more blocks whose scales are too small for the scale format. This study analyzes the two effects and proposes using the unused sign bit of a nonnegative scale as a fifth exponent bit. The inputs to its model path are pretrained weights and token activations. The theory scripts instead take a distribution, its width and the block size.

**Source boundary.** The release is `ptq/codebases/git-clones/iclr2016codeshare/microscaling/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5` at commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`. The launcher, CUDA arithmetic, ideal-distribution experiment and theoretical integrals are present. The exact conversion of the pretrained model is **unverified**. The commit lacks three helper modules imported by the model driver. A standalone simulation supplies a second route into the quantizer that does not rely on those model helpers.

## 1. Resolve the model sweep and locate the missing step

**Main body.** Sections 2.1 and 3 ([p. 2](https://openreview.net/pdf?id=3jDSqfTSrn#page=2), [p. 3](https://openreview.net/pdf?id=3jDSqfTSrn#page=3), [p. 4](https://openreview.net/pdf?id=3jDSqfTSrn#page=4)) compare FP4 blocks using floating scales of different precision. Sections 5.1–5.2 ([p. 8](https://openreview.net/pdf?id=3jDSqfTSrn#page=8), [p. 9](https://openreview.net/pdf?id=3jDSqfTSrn#page=9)) distinguish explicit tensor rescaling from extending the scale exponent.

**Released code.** [run_model.sh, L14–L18](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/run_model.sh#L14-L18) · [run_model.sh, L118–L156](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/run_model.sh#L118-L156) · [run_model.sh, L189–L203](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/run_model.sh#L189-L203) · [run_model.sh, L218–L256](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/run_model.sh#L218-L256)

[run_model.sh, L209–L215](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/run_model.sh#L209-L215) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```bash
                        for scale_mode in 143 53 16; do
                            w_scale_mode=$scale_mode
                            a_scale_mode=$scale_mode
                            for mm_scale_mode in 0; do
                                A_scale_mode=$mm_scale_mode
                                B_scale_mode=$mm_scale_mode
                                for e8m0_scale in -1; do
```

The script labels the run Llama 3.1 8B but forwards the path supplied as its first argument. The loop overrides the earlier 32-element defaults. It requests eight-element groups, E2M1 weights and inputs for linear layers, CUDA quantization and three scale modes in sequence. It requests no extra element format for matrix multiplications, normalization or the head. Per-tensor scaling, QuaRot and KV rotation are disabled. The task arguments select WikiText evaluation with seed 71731.

[main.py, L20–L21](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L20-L21) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
from utils.common import set_seed, str2bool, str2int, str2list
from utils.mx import get_mx_model, parse_mx_specs
```

[main.py, L99–L105](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L99-L105) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
    mx_specs_linear=parse_mx_specs(args,'linear')
    mx_specs_matmul=parse_mx_specs(args,'matmul')
    mx_specs_ln=parse_mx_specs(args,'ln')
    mx_specs_head=parse_mx_specs(args,'head')

    # NOTE: modify this to exclude selected linear layers from quantization
    exclude_keys = ["adapter"]  # never quantize LoRA adapters, if present
```

**Comparison.** The Git tree contains no `utils/common.py`, `utils/mx.py` or `utils/calib.py` and no in-tree definitions of `parse_mx_specs`, `get_mx_model` or `get_wikitext2_test`. The first two imports are unconditional. The last helper is needed on a data cache miss. The driver requests an eager model with balanced device placement and automatic dtype, then asks the missing wrapper to modify the evaluation model while excluding adapters. Without those helpers the release cannot establish the actual replacements, the resolved rounding mode, the scale floor or the tokenizer’s exact test input construction. The code below distinguishes the requested model path from the independently visible arithmetic. [main.py, L74–L96](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L74-L96) · [main.py, L107–L115](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L107-L115) · [main.py, L166–L198](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L166-L198)

## 2. Identify the exact block operator

**Main body.** Section 2.1 ([p. 2](https://openreview.net/pdf?id=3jDSqfTSrn#page=2)) sets $s=Q_{\rm scale}(\max_i|x_i|/C)$ and reconstructs $\hat x_i=sQ_{\rm elem}(x_i/s)$. Section 4.2 ([p. 6](https://openreview.net/pdf?id=3jDSqfTSrn#page=6)) fixes $C=6$, the largest finite E2M1 magnitude.

**Released code.** [microxcaling/mx/formats.py, L27–L37](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/formats.py#L27-L37) · [microxcaling/mx/formats.py, L81–L86](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/formats.py#L81-L86) · [microxcaling/mx/formats.py, L124–L126](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/formats.py#L124-L126) · [microxcaling/mx/formats.py, L145–L150](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/formats.py#L145-L150) · [microxcaling/mx/linear.py, L38–L56](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L38-L56)

[microxcaling/mx/linear.py, L87–L95](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L87-L95) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
        qis_input = quantize_mx_op(  # replace with qis_input_scaled if scaling A
            bf_in,
            mx_specs,
            elem_format=mx_specs['a_elem_format'],
            scale_mode=mx_specs['a_scale_mode'],
            scale_min=mx_specs["scale_min"],
            axes=[-1],  # quantize along the embedding_feature dimension (= w_in_feat)
            round=mx_specs["round_mx_output"],
        )
```

[microxcaling/mx/linear.py, L103–L111](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L103-L111) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
        qis_weight = quantize_mx_op(
            bf_weight,
            mx_specs,
            elem_format=mx_specs['w_elem_format'],
            scale_mode=mx_specs['w_scale_mode'],
            scale_min=mx_specs["scale_min"],
            axes=[-1],  # quantize along the in_feat dimension (= x_emb_dim)
            round=mx_specs["round_mx_output"],
        )
```

**Comparison.** The bundled linear operator starts with FP32 copies, applies any configured elementwise conversion and groups both inputs and weights along the last dimension. This is the contracted input-feature axis of $XW^\top$. An input row and a weight row have distinct maxima. The FP4 alias resolves to two exponent bits and an internal mantissa count of three, including the sign and implicit bit. Its format formula gives $2^2(2^2-1)/2=6$.

**Independent entry point.** Section 4.1 and Figure 3 ([p. 5](https://openreview.net/pdf?id=3jDSqfTSrn#page=5)) also use synthetic distributions. The supplied script initializes seed 83013, draws $1024\times1024$ tensors from five distributions, converts samples to FP32 and multiplies by each scale parameter. It uses unrounded elementwise inputs because `bfloat` and `fp` are both zero. It requests nearest rounding, custom CUDA, scale mode 143 and no positive scale minimum. The active block sizes are **2 and 4**. Figure 3’s block size of eight is commented out in that list. The apparent default of eight in the dictionary is overwritten at each iteration. [modelling_errors_from_ideal_distributions.py, L13–L32](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_ideal_distributions.py#L13-L32) · [modelling_errors_from_ideal_distributions.py, L35–L76](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_ideal_distributions.py#L35-L76) · [modelling_errors_from_ideal_distributions.py, L79–L108](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_ideal_distributions.py#L79-L108) · [microxcaling/mx/elemwise_ops.py, L245–L264](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/elemwise_ops.py#L245-L264)

[modelling_errors_from_ideal_distributions.py, L116–L125](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_ideal_distributions.py#L116-L125) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
            mx_specs["block_size"] = bs
            mx_specs['w_scale_mode'] = SCALE_MODE
            wq = quantize_mx_op(
                deepcopy(w_bf),
                mx_specs,
                elem_format=mx_specs['w_elem_format'],
                scale_mode=mx_specs['w_scale_mode'],
                axes=[-1],
                round=mx_specs["round_mx_output"],
            )
```

The script saves measured input standard deviations and mean squared differences between the reconstructed and preprocessed tensors. This keeps the horizontal axis meaningful even for distributions whose native variance differs from one. [modelling_errors_from_ideal_distributions.py, L128–L134](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_ideal_distributions.py#L128-L134)

## 3. Follow the actual CUDA dispatch

**Main body.** The group maximum in §2.1 applies only within the chosen block. The paper leaves kernel dispatch unspecified.

**Released code.** [microxcaling/mx/mx_ops.py, L334–L373](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/mx_ops.py#L334-L373) · [microxcaling/mx/mx_ops.py, L189–L224](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/mx_ops.py#L189-L224) · [microxcaling/mx/mx_ops.py, L225–L241](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/mx_ops.py#L225-L241) · [microxcaling/mx/cpp/funcs.cpp, L177–L199](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/funcs.cpp#L177-L199)

[microxcaling/mx/cpp/mx.cu, L127–L139](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cu#L127-L139) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
    // Call quantize innermost if the shared exponent axis is the
    // innermost axis and tile size is small
    if (axis == ndim-1 && axis_size % tsize == 0 &&
        tsize <= WARP_SIZE && is_power_of_two(tsize))
    {
        const long total_size = pre_axis_size * axis_size * post_axis_size;
        const long blocks = get_blocks(total_size);
        const int threads = get_threads(total_size);

        if (input.dtype() == torch::ScalarType::Half) {
            AT_ASSERTM(0, " fp16 not supported for MX");
        } else {
            quantize_mx_innermost_cuda_kernel<<<blocks, threads>>>(
```

[microxcaling/mx/cpp/mx.cuh, L131–L141](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cuh#L131-L141) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
    // allreduce to get the max value in each tile
    int shared_exp = get_biased_exponent(elem);
    float max_val = fabsf(elem); // absolute max
    for (int mask = tile_size/2; mask > 0; mask /= 2) {
        int _tmp = __shfl_xor_sync(0xFFFFFFFF, shared_exp, mask);
        shared_exp = (_tmp > shared_exp) ? _tmp : shared_exp;
        // Compare value from other thread in the warp
        float _tmp_elem = __shfl_xor_sync(0xFFFFFFFF, max_val, mask);
        max_val = (_tmp_elem > max_val) ? _tmp_elem : max_val;
    }
    bool flush_tile = (shared_exp == 0 && flush_fp32_subnorms);
```

**Comparison.** For one shared axis, a supported rounding mode and CUDA, the Python function selects the tile path for a last-axis block of at most 32. The binding forwards the mode and scale floor. With an evenly divisible last axis and power-of-two block up to a warp, the dispatcher selects the innermost kernel. The synthetic width of 1,024 satisfies these conditions. The model’s requested block of eight uses the same path if the missing wrapper forwards those settings and the input width is divisible by eight. XOR shuffles reduce the absolute maximum within a tile.

## 4. Encode the scale and reconstruct each element

**Main body.** Sections 4.3 and 5.2 ([p. 7](https://openreview.net/pdf?id=3jDSqfTSrn#page=7), [p. 9](https://openreview.net/pdf?id=3jDSqfTSrn#page=9)) identify a zero-scale interval for UE4M3. Moving from four to five exponent bits at three fraction bits lowers the least positive subnormal from $2^{-9}$ to $2^{-17}$.

**Released code.**

[microxcaling/mx/cpp/mx.cuh, L164–L181](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cuh#L164-L181) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
    } else if (scale_mode==143) {
        scale = max_val / elem_max_norm;
        scale = quantize_elemwise(
                scale, 5, 4, 480,
                rounding_mode, true, true);
        scale = (scale==0) ? 1 : scale;
    } else if (scale_mode==152) {
        scale = max_val / elem_max_norm;
        scale = quantize_elemwise(
                scale, 4, 5, 57344.0,
                rounding_mode, true, true);
    } else if (scale_mode==53) {
        scale = max_val / elem_max_norm;
        scale = quantize_elemwise(
                scale, 5, 5, 61440.0,
                rounding_mode, true, true);
    } else if (scale_mode==16) {
        scale = max_val / elem_max_norm;
```

[microxcaling/mx/cpp/mx.cuh, L187–L197](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cuh#L187-L197) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
    if ((scale_min > 0) && (scale < scale_min)) {
        scale = max_val / elem_max_norm;  // replace scale with unquantized BF16 value
    }

    T scaled_in = (flush_tile) ? 0 : elem / scale;

    T scaled_out = quantize_elemwise(
            scaled_in, elem_mbits, elem_ebits, elem_max_norm,
            rounding_mode, true, true);

    out[offset] = scaled_out * scale;
```

**Comparison.** The helper removes the sign count internally and treats the leading bit as implicit. A mantissa argument of five therefore preserves three explicit fraction bits. It rounds subnormals with reduced precision and saturates finite overflows at the supplied bound. [microxcaling/mx/cpp/quantize.cuh, L108–L149](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/quantize.cuh#L108-L149) · [microxcaling/mx/cpp/quantize.cuh, L152–L169](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/quantize.cuh#L152-L169)

| Mode | Innermost path | Consequence |
|---|---|---|
| 143 | Round $x_{\max}/6$ to E4M3 with maximum 480 and replace a zero scale by 1 | Tiny inputs then round to E2M1 zero without dividing by zero. |
| 53 | Round $x_{\max}/6$ with five exponent and three fraction bits, maximum 61,440 | The exponent extends the lower range. There is no corresponding zero-to-one substitution here. |
| 16 | Retain the floating quotient $x_{\max}/6$ | The shell calls this BF16. The kernel computes the quotient in a `float` and contains no explicit BF16 cast at that step. |

If `scale_min` is positive and the scale is smaller, the kernel substitutes the unrounded quotient before division. The synthetic path disables this intervention. When the quotient itself is zero, modes 53 and 16 can reach `elem / scale` with a zero denominator. The resulting hardware behavior has not been measured. The separate general tile kernel also lacks the explicit mode-16 branch, so widths requiring its tail path need a separate comparison. [microxcaling/mx/cpp/mx.cu, L155–L180](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cu#L155-L180) · [microxcaling/mx/cpp/mx.cuh, L273–L309](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/cpp/mx.cuh#L273-L309)

**Independent arithmetic.** With nearest rounding the first nonzero scale starts at half the smallest subnormal, up to tie handling. In input units the boundary is $3s_{\min}$. A block with maximum $0.001$ lies below the UE4M3 boundary $3/512\approx0.00586$ but above the UE5M3 boundary $3/131072\approx0.0000229$. This isolates the range effect without changing the E2M1 grid.

## 5. Trace per-tensor scaling and the model output

**Main body.** Equation (11) ([p. 8](https://openreview.net/pdf?id=3jDSqfTSrn#page=8)) defines an optional tensor multiplier $\max(\mathrm{E2M1})\max(\mathrm{UE4M3})/\max |T|$. Figure 4 ([p. 8](https://openreview.net/pdf?id=3jDSqfTSrn#page=8)) describes a hardware proposal for generating and consuming UE5M3 scales.

**Released code.** [microxcaling/mx/linear.py, L64–L84](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L64-L84) · [microxcaling/mx/linear.py, L97–L101](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L97-L101) · [microxcaling/mx/linear.py, L114–L133](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L114-L133) · [microxcaling/mx/linear.py, L24–L24](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L24-L24)

[microxcaling/mx/linear.py, L119–L127](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/microxcaling/mx/linear.py#L119-L127) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
        qis_input = qis_input.to(dtype)
        qis_weight = qis_weight.to(dtype)

        # compute output
        output = f_linear(qis_input, qis_weight)

        output = quantize_elemwise_op(
            output, mx_specs=mx_specs, round=mx_specs["round_output"]
        )
```

**Comparison.** If requested, the optional scaling path computes each multiplier dynamically, resets it to one outside $[1,10^{10}]$ and divides each reconstructed operand by its multiplier before the linear. Both switches are off in the supplied script. The standard path restores the input dtype, calls ordinary `F.linear`, applies configured output rounding and handles a bias separately. It simulates reconstructed operands. It does not implement the proposed systolic hardware or export a packed FP4 checkpoint.

The model driver would consume full 2,048-token windows from a WikiText test cache, disable KV caching, evaluate the decoder and call the language-model head. It pairs logits with the next token in each window and restores the cache flag. This is the intended consumer. The missing wrapper and loader prevent an end-to-end check from this tree alone. [main.py, L202–L236](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L202-L236) · [main.py, L248–L273](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/main.py#L248-L273)

## 6. Reconstruct the unrounded-scale error integral

**Main body.** Section 4.2, Eqs. (1)–(5) ([p. 6](https://openreview.net/pdf?id=3jDSqfTSrn#page=6)), assumes independent zero-mean Gaussian elements of standard deviation $\sigma$. Write $z=\max_i|x_i|$, $\alpha=z/(6\sigma)$. Conditional on $z$, the maximum maps to six exactly. The other $N-1$ elements follow a truncated normal. The expected error integrates their squared distance from each FP4 reconstruction over the cells and then over the maximum density.

**Released code.** [modelling_errors_from_theory_noq_scales.py, L15–L29](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_noq_scales.py#L15-L29) · [modelling_errors_from_theory_noq_scales.py, L36–L51](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_noq_scales.py#L36-L51) · [modelling_errors_from_theory_noq_scales.py, L56–L73](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_noq_scales.py#L56-L73)

[modelling_errors_from_theory_noq_scales.py, L77–L86](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_noq_scales.py#L77-L86) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
mse = {bs:np.zeros(len(sigmas)) for bs in BLOCK_SIZES}
for bs in BLOCK_SIZES:
    for j, sigma in enumerate(tqdm(sigmas, desc=f"{bs=:3}")):
        z_vals = np.linspace(0.001, 8 * sigma, 200)  # discretization of x_max
        integrand_vals = np.zeros(len(z_vals))
        for i, z in enumerate(z_vals):
            err = conditional_error(z, sigma, bs)
            fz = f_xmax(z, sigma, bs)
            integrand_vals[i] = err * fz
        mse[bs][j] = trapezoid(integrand_vals, z_vals)
```

**Comparison.** The inner integral uses $u=x/\sigma$ with ascending cell boundaries scaled by $\alpha$, divides by $\Phi(6\alpha)-\Phi(-6\alpha)$, restores $\sigma^2$ and multiplies by $(N-1)/N$. The maximum density is $2N\phi(z/\sigma)[2\Phi(z/\sigma)-1]^{N-1}/\sigma$. The outer numerical integral uses 200 grid points between **0.001 and $8\sigma$** instead of the full positive half-line. At the inserted $\sigma=0.0001$ those endpoints are 0.001 and 0.0008 in descending order. That point cannot represent the intended low-width integral. This observation follows from the bounds alone.

## 7. Account for the three terms introduced by discrete scales

**Main body.** Section 4.3, Eqs. (6)–(10) ([p. 7](https://openreview.net/pdf?id=3jDSqfTSrn#page=7)), separates the nonmaximum elements, the maximum itself and the event that the shared scale rounds to zero.

**Released code.** [modelling_errors_from_theory_fp8_scales.py, L24–L54](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L24-L54) · [modelling_errors_from_theory_fp8_scales.py, L61–L82](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L61-L82) · [modelling_errors_from_theory_fp8_scales.py, L85–L98](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L85-L98) · [modelling_errors_from_theory_fp8_scales.py, L101–L121](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L101-L121) · [modelling_errors_from_theory_fp8_scales.py, L124–L151](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L124-L151)

[modelling_errors_from_theory_fp8_scales.py, L167–L179](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L167-L179) · commit `ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5`

```python
            msez_per_si_xmax = conditional_error_xmax(s_i, a_i, b_i, sigma, bs, element_qlevels)

            # Error source #2: x_i != x_max
            msez_per_si_not_xmax_prescaling = conditional_error_not_xmax(s_i, sigma, bs)

            # Probability mass of scale s_i
            p_i = probability_s_i(a_i, b_i, sigma, bs)

            # Compute total MSE_Z for scale s_i
            msez_per_si = p_i * (msez_per_si_not_xmax_prescaling + msez_per_si_xmax)
            msez_per_si_xmax_all[bs][j] += p_i * msez_per_si_xmax
            msez_per_si_not_xmax_prescaling_all[bs][j] += p_i * msez_per_si_not_xmax_prescaling
            msez[bs][j] += msez_per_si
```

The scale density is $6f_{\max}(6s)$. For a bin $[a,b]$ with rounded scale $s_k$, its mass weights the ordinary truncated-normal error at $s_k$. The maximum’s error integrates $(s_kQ(x/s_k)-x)^2$ over $[6a,6b]$ against the maximum density. Dividing by $N$ and the bin mass, then weighting by the bin mass, recovers Eq. (8). The zero-scale branch multiplies the probability that all $N$ values lie below $3s_{\min}$ in magnitude by the corresponding truncated second moment. The script adds this term once and writes the components separately. [modelling_errors_from_theory_fp8_scales.py, L182–L199](https://github.com/iclr2016codeshare/microscaling/blob/ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5/modelling_errors_from_theory_fp8_scales.py#L182-L199)

**Comparison.** The scale-level enumeration includes the first normal value twice. Its subnormal loop ends at $2^{1-\mathrm{bias}}$ and its normal loop starts there. This splits the corresponding bin across two entries with the same reconstruction. More consequentially, the enumeration skips the highest E4M3 pattern, ending at 448, while mode 143 permits 480. This difference concerns large scales and does not move the small-scale underflow boundary.

## Source coverage and limits

The study reading covers §§2.1, 3, 4 and 5 and the corresponding analytic and simulation code. All code excerpts are literal lines at the pinned revision. The complete Git tree lacks the model-wrapping helpers named in Step 1. The theory integrals, external model, kernels and hardware were not executed. The paper’s limits and source-level predictions therefore remain distinct from measured error or throughput.
