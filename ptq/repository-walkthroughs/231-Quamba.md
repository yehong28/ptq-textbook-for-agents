# Quamba | Which errors pass from one token to the next?

**Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu and Diana Marculescu.** *Quamba: A Post-Training Quantization Recipe for Selective State Space Models*, ICLR 2025. [Paper](https://openreview.net/pdf?id=mnna9LUg7P) · [Archived text](https://openreview.net/pdf?id=mnna9LUg7P) · [Pinned source](https://github.com/enyac-group/Quamba/tree/c474646a922d176f0c6bca0d54cf0fcda8cf9c65)

Two activations motivate the original Quamba recipe. Errors in the input x enter the recurrence, so a few extremes can waste precision at every step. Outliers in the gated output y hurt the next projection, where a change of basis can spread them across features. The current Mamba1 implementation adds another decision at the boundary between prompt processing and generation. It quantizes the recurrent state itself and gives that state a separately calibrated scale.

**Source boundary.** The checkout is `ptq/codebases/git-clones/enyac-group/Quamba/c474646a922d176f0c6bca0d54cf0fcda8cf9c65` at commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`. This is a later shared release with support for both Mamba generations. The chapter traces `bash eval.sh state-spaces/mamba-2.8b w8a8` and the corresponding Mamba1 decoding kernel. Its grouped Mamba2 code serves a separate paper.

## 1. Select the Mamba1 path

**Main body.** Figure 4 ([p. 5](https://openreview.net/pdf?id=mnna9LUg7P#page=5)) and Sections 4.2–4.3 ([p. 6](https://openreview.net/pdf?id=mnna9LUg7P#page=6), [p. 7](https://openreview.net/pdf?id=mnna9LUg7P#page=7)) describe a static W8A8 Mamba block. The supplied launcher accepts a source model and precision, requests zero-shot LAMBADA and specifies a checkpoint directory ([eval.sh, L3–L21](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/eval.sh#L3-L21)).

[eval.sh, L32–L35](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/eval.sh#L32-L35) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```bash
    w8a8)
        # default --w_bits 8 --a_bits 8
        CMD+=" --quantize --quantize_embedding --quantize_lm_head"
        ;;
```

The script adds `--group_heads` only for a Mamba2 source model ([eval.sh, L24–L26](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/eval.sh#L24-L26)). The defaults supply eight-bit weights and activations. GPTQ remains off ([utils.py, L79–L102](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/utils.py#L79-L102)). The driver loads the FP16 Mamba model and GPT-NeoX tokenizer, then requests conversion ([main.py, L14–L29](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/main.py#L14-L29), [utils.py, L18–L46](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/utils.py#L18-L46)). With the standard save path an existing `ut-enyac/quamba-2.8b-w8a8` directory short-circuits calibration ([quamba/modelutils_mamba.py, L763–L795](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L763-L795)). The following steps assume the first conversion.

Before observing the network, the converter rotates the embedding, absorbs the last normalization scale into a cloned language head and rotates that head. It also folds each block's incoming norm weight into its input projection and replaces the mixer ([quamba/modelutils_mamba.py, L40–L55](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L40-L55), [quamba/modelutils_mamba.py, L58–L81](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L58-L81)). This extends the output transform of Section 4.2 to a rotated residual stream. `MambaSimple` disables the fast path, exposes the time-projection bias separately and places an identity module on the state for measurement ([quamba/qMambaLayer.py, L46–L74](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L46-L74)).

## 2. Locate the sensitive input and reproduce the clipping rule

**Main body.** Equation (2) ([p. 4](https://openreview.net/pdf?id=mnna9LUg7P#page=4)) uses signed INT8 with step size `max|X| / 127`. Sections 4.2 and 5.1 ([p. 6](https://openreview.net/pdf?id=mnna9LUg7P#page=6), [p. 7](https://openreview.net/pdf?id=mnna9LUg7P#page=7)) replace the maximum for x with the 99.999th percentile. Section 6.2 ([p. 10](https://openreview.net/pdf?id=mnna9LUg7P#page=10)) reports model-specific sensitivity including a 99.9th-percentile optimum for 2.8B on LAMBADA.

[quamba/qMambaLayer.py, L105–L110](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L105-L110) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        x = self.conv1d(x)
        x = self.act(x[...,:seqlen])
        #NOTE(brian1009): 2024/03/27 Do not squeeze the dimension of (b l), to make sure that QAct will always take the input dimension of (b, l, d)
        x_reshape = rearrange(x, "b d l -> b l d")
        x_dbl = self.x_proj(x_reshape)  # (bl d)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
```

The paper's x is already convolved and SiLU-activated. The hook on the **input** of `x_proj` observes exactly this tensor before it branches into the time, B and C projections. The other privileged tensor is observed after copying the last state of a prompt ([quamba/qMambaLayer.py, L120–L142](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L120-L142)).

[quamba/modelutils_mamba.py, L121–L124](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L121-L124) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        is_calib_ops = lambda op: isinstance(op, (torch.nn.Linear, ActIdentity))
        is_x = lambda op: op == "x_proj"
        is_ssm_state = lambda op: op == "ssm_state_act"
        percentile_alpha=0.9995 # for smaller model like 130m, use 0.99999
```

[quamba/modelutils_mamba.py, L161–L167](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L161-L167) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
                if is_x(op) or is_ssm_state(op):
                    observers[i][op + ":input"] = PerTensorPercentileObserver(
                        n_bits=a_bits,
                        clip_ratio=a_clip_ratio,
                        sym=True,
                        percentile_alpha=percentile_alpha
                    )
```

The current driver passes 0.9995 for both x and the cached state. This overrides the observer's own 0.99999 default ([quamba/observer.py, L75–L85](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L75-L85)). The effective percentile is **99.95**. That leaves a nominal upper-tail fraction of 0.05%, fifty times the 0.001% implied by the main experimental setting. The comparison concerns the chosen quantile. It does not predict the fraction of values clipped by the final scale.

[quamba/observer.py, L90–L92](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L90-L92) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        w = w.clone().to(torch.float32) # quantile() input must be float
        if self.sym:
            cur_max = torch.quantile(w.abs().reshape(-1), self.percentile_alpha)
```

[quamba/observer.py, L98–L101](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L98-L101) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        if self.w_max is None:
            self.w_max = cur_max
        else:
            self.w_max = self.w_max + self.percentile_sigma * (cur_max - self.w_max)
```

The observer computes a quantile of each individual tensor and smooths it with coefficient 0.01. If the first two observed quantiles are 4 and 10, the running estimate becomes 4.06. Reversing them yields 9.94. This dependence on sample order matters because Section 5.1 describes 512 randomly sampled sentences. The default loader indexes the first 512 records of the Pile validation file in order, truncating each to at most 512 tokens. Each example starts with a fresh cache and zero sequence offset ([utils.py, L64–L71](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/utils.py#L64-L71), [quamba/modelutils_mamba.py, L191–L219](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L191-L219)). Other inputs and outputs follow a running absolute maximum ([quamba/modelutils_mamba.py, L168–L188](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L168-L188), [quamba/observer.py, L43–L55](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L43-L55)). The scales are then frozen as FP32 values ([quamba/observer.py, L16–L31](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L16-L31), [quamba/modelutils_mamba.py, L221–L232](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L221-L232)).

## 3. Follow one number across the fused operators

**Main body.** Section 4.3 ([p. 7](https://openreview.net/pdf?id=mnna9LUg7P#page=7)) combines residual addition, RMS normalization and requantization. After calibration, Hadamard weight transforms are materialized and the W8A8 factory replaces the norm and mixer ([quamba/modelutils_mamba.py, L830–L851](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L830-L851), [quamba/modelutils_mamba.py, L516–L535](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L516-L535), [quamba/modelutils_mamba.py, L598–L611](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L598-L611)). The norm stores a floating weight and uses the observed input-projection scale. It can return the residual separately from the quantized normalized activation ([quamba/qNorm.py, L20–L36](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qNorm.py#L20-L36), [quamba/qNorm.py, L63–L81](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qNorm.py#L63-L81)).

[quamba/qLinearLayer.py, L587–L588](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L587-L588) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        qlinear.alpha = (weight_scale * input_scale / output_scale).item()
        return qlinear
```

For a projection that emits INT8, two integer operands with scales `s_w` and `s_in` yield an integer dot product requiring multiplication by `s_w s_in / s_out`. The converter stores this scalar for the single-row matrix-vector path and two factors for the matrix-matrix path ([quamba/qLinearLayer.py, L565–L587](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L565-L587), [quamba/qLinearLayer.py, L608–L622](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L608-L622)). The sequence-last variant pads the flattened input to a multiple of 16 rows, calls the transposed product and removes padding ([quamba/qLinearLayer.py, L625–L647](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L625-L647)).

The input projection emits x and the gate z at one scale. The convolution stores INT8 weights and bias with independent factors and requests a fused activation for both prompt and step calls ([quamba/qConvLayer.py, L43–L73](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qConvLayer.py#L43-L73), [quamba/qConvLayer.py, L92–L112](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qConvLayer.py#L92-L112)). Its **output** scale is the percentile-derived `x_proj:input` scale. That scale is also the input scale of the projection that produces the selection parameters ([quamba/qMambaLayer.py, L838–L868](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L838-L868)).

[quamba/qMambaLayer.py, L876–L881](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L876-L881) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
            ssm_state_scale=act_scales["ssm_state_act:input"],
            u_scale=act_scales["x_proj:input"],
            dt_scale=act_scales["dt_proj:output"],
            B_scale=act_scales["x_proj:output"],
            C_scale=act_scales["x_proj:output"],
            z_scale=act_scales["in_proj:output"],
```

The scan reuses that same number as `u_scale` for the recurrence. B and C share the range of the concatenated projection output. The time projection has its own output scale. The shared x scale means a clipping decision affects the driving signal and the parameters generated from it.

## 4. Trace the recurrence during prefill

**Main body.** Equation (1) and Section 3.1 ([p. 4](https://openreview.net/pdf?id=mnna9LUg7P#page=4)) use `exp(ΔA)` for the transition, `ΔB` for the approximate input factor and a residual `Dx`. Section 4.2 ([p. 6](https://openreview.net/pdf?id=mnna9LUg7P#page=6)) describes low-bit inputs to the SSM and a half-precision output. The implementation stores a quantized logarithmic parameter for A.

[quamba/qSelectiveScan.py, L107–L110](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L107-L110) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        A_log_quant, A_log_scale = quantize_weight_per_tensor_absmax(A_log, n_bits=8)
        A_log_quant = A_log_quant.to(torch.int8)
        qsscan.A_log = A_log_quant
        qsscan.A_scale = A_log_scale.float()
```

D and the separated time bias are also rounded with their own absolute-maximum scales ([quamba/qSelectiveScan.py, L13–L18](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L13-L18), [quamba/qSelectiveScan.py, L112–L135](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L112-L135)). The wrapper expands B and C to include a group dimension and calls the CUDA extension ([quamba/qSelectiveScan.py, L39–L48](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L39-L48), [quamba/qSelectiveScan.py, L141–L159](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L141-L159)). The host allocates an FP16 output and a signed-byte state buffer indexed by chunk, then returns a sequence-major output ([csrc/selective_scan/quant_sscan.cpp, L236–L263](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan.cpp#L236-L263)).

The kernel restores Δ from its scale and the dequantized bias, applies softplus, and reconstructs A as the negative exponential of the dequantized log parameter ([csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L120–L133](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L120-L133), [csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L155–L176](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L155-L176)). The scan represents each token's affine recurrence by two floats.

[csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L219–L221](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L219-L221) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```cpp
                    thread_data[i] = make_float2(expf(delta_vals[r][i] * A_val[r]),
                                                     !kIsVariableB ? delta_u_vals[r][i] : 
                                                        scale_B * static_cast<float>(B_vals[i]) * delta_u_vals[r][i]);
```

For variable B these are the transition multiplier and the input increment. Padding takes the identity pair (1, 0). An inclusive scan composes the pairs and carries a floating prefix from one chunk to the next ([csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L222–L234](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L222-L234)).

[csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L237–L241](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L237-L241) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```cpp
                if (threadIdx.x == 0) {
                    smem_running_prefix[state_idx] = prefix_op.running_prefix;
                    // We only store the final output (y part) as the ssm state
                    int ssm_state = int(roundf(prefix_op.running_prefix.y / scale_ssm_state));
                    x[(r * params.n_chunks + chunk) * params.dstate + state_idx] = ssm_state > 127 ? 127 : ssm_state < -128 ? -128 : static_cast<input_t>(ssm_state);
```

The same prefix is also rounded and saturated for storage. The wrapper selects the last chunk and the mixer copies it into the cache ([quamba/qSelectiveScan.py, L43–L48](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L43-L48), [quamba/qMambaLayer.py, L923–L936](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L923-L936)). Within the prefill kernel the C readout uses the floating scan result, adds to the existing skip contribution and applies the SiLU gate before conversion to half ([csrc/selective_scan/quant_sscan_fwd_kernel.cuh, L245–L275](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/csrc/selective_scan/quant_sscan_fwd_kernel.cuh#L245-L275)). The saved byte state becomes important when a subsequent call consumes it.

## 5. Compare a single-token update with the prompt scan

With positive sequence offset the mixer switches to `step`, checks for one token, updates the convolution history, computes the selection parameters and calls the Triton recurrence ([quamba/qMambaLayer.py, L903–L912](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L903-L912), [quamba/qMambaLayer.py, L943–L965](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L943-L965), [quamba/qSelectiveScan.py, L163–L180](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qSelectiveScan.py#L163-L180)). Both caches have INT8 storage. Their dimensions depend on inner width, convolution width and state size, independently of context length ([quamba/qMambaLayer.py, L967–L977](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L967-L977)).

[quamba/triton/selective_state_update.py, L83–L85](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/selective_state_update.py#L83-L85) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    x = tl.load(x_scale) * tl.load(x_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    state_scale = tl.load(state_scale)
    state = state_scale * tl.load(state_ptrs, mask=(offs_m[:, None] < dim) & (offs_n[None, :] < dstate), other=0.0).to(tl.float32)
```

[quamba/triton/selective_state_update.py, L118–L125](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/selective_state_update.py#L118-L125) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    state = state * dA + dB * x[:, None]
    qstates = tl.clamp(tl.extra.cuda.libdevice.rint((state*1e2) / (state_scale*1e2)), -128, 127).to(tl.int8) # Triton 3.0.0 required
    tl.store(state_ptrs, qstates, mask=(offs_m[:, None] < dim) & (offs_n[None, :] < dstate))
    out = tl.sum(state * C[None, :], axis=1)
    if HAS_D:
        out += x * D
    if HAS_Z:
        out *= z * tl.sigmoid(z)
```

The update restores the previous state, computes the transition and injection in floating point, and stores a saturated copy of the result. The current output uses the local floating state before that copy is read back. Consequently, repeated decoding introduces one cache rounding boundary per token. A full prompt scan can carry a floating prefix through the same positions. Equal token sequences and fixed activation scales alone do not guarantee identical arithmetic across those execution modes.

## 6. Check the basis and the exported model

**Main body.** Equation (3) ([p. 6](https://openreview.net/pdf?id=mnna9LUg7P#page=6)) folds the reciprocal output scale into the Walsh–Hadamard transform. Table 4 ([p. 10](https://openreview.net/pdf?id=mnna9LUg7P#page=10)) separates the benefit of that operation from input clipping. During calibration the reference mixer applies its transform before `out_proj`, so the observer sees the rotated distribution ([quamba/qMambaLayer.py, L136–L143](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L136-L143)). Both the prompt and step paths reuse the scale of that rotated input ([quamba/qMambaLayer.py, L885–L893](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L885-L893), [quamba/qMambaLayer.py, L939–L941](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L939-L941), [quamba/qMambaLayer.py, L960–L965](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L960-L965)).

[quamba/qHadamard.py, L30–L35](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qHadamard.py#L30-L35) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    @torch.no_grad()
    def forward(self, x):
        # TODO: fuse quantization into cuda
        # Hadamard will become an overhead when L is large (L>=512)
        qx = self.transform_fn(x, self.had_scale/self.x_H_scale) 
        return qx
```

The transform is selected by the number of features entering the output projection, with normalization `1/√d`. The implementation handles powers of two and supported 12- or 40-fold widths ([quamba/hadamard_utils.py, L33–L47](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/hadamard_utils.py#L33-L47), [quamba/qMambaLayer.py, L69–L74](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMambaLayer.py#L69-L74)). It mixes features within a token, which also works for a single-token update. Weight-side rotations are fused once ([quamba/modelutils_mamba.py, L375–L386](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L375-L386), [quamba/qLinearLayer.py, L860–L877](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L860-L877)). The actual output projection restores FP16 values using the product of input and weight scales ([quamba/qLinearLayer.py, L771–L785](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L771-L785), [quamba/qLinearLayer.py, L806–L820](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L806-L820)).

The current launcher additionally quantizes both model endpoints. The W8 embedding computes a scale per vocabulary row from the signed maximum and the final language projection consumes a quantized norm output ([quamba/qEmbedding.py, L82–L95](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qEmbedding.py#L82-L95), [quamba/modelutils_mamba.py, L585–L595](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L585-L595), [quamba/modelutils_mamba.py, L647–L662](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L647-L662)). This differs from treating every model weight as a single absolute-maximum tensor. The exporter records concrete layer classes and unties the embedding and head. The quantized loader reconstructs those classes and restores the state dictionary ([quamba/modelutils_mamba.py, L853–L872](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L853-L872), [quamba/quamba_mixer_seq.py, L78–L110](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/quamba_mixer_seq.py#L78-L110), [quamba/quamba_mixer_seq.py, L424–L449](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/quamba_mixer_seq.py#L424-L449)). Dedicated hooks preserve scalar convolution and Hadamard scales ([quamba/qConvLayer.py, L75–L90](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qConvLayer.py#L75-L90), [quamba/qHadamard.py, L18–L24](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qHadamard.py#L18-L24)).

**Verification limits.** The linked code establishes a Mamba1 W8A8 path. The example requests one task ([main.py, L41–L50](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/main.py#L41-L50)). It does not reproduce the full task suite, the separate OCTAV variant in Section 5.1 or the Jamba comparison in Section 5.5 ([p. 9](https://openreview.net/pdf?id=mnna9LUg7P#page=9)). This checkout lacks populated third-party submodules. No downloaded code, model, CUDA or Triton kernel, hardware profile or accuracy benchmark was run.
