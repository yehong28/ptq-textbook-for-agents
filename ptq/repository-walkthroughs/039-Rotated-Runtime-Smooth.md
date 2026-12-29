# Rotated Runtime Smooth | Two different scales for one activation

**Ke Yi, Zengke Liu, Jianwei Zhang, Chengyuan Li, Tong Zhang, Junyang Lin and Jingren Zhou.** *Rotated Runtime Smooth: Training-Free Activation Smoother for accurate INT4 inference*, ICLR 2025. [Paper](https://openreview.net/pdf?id=WG7GzGx3G9) · [Local text](https://openreview.net/pdf?id=WG7GzGx3G9)

For a token matrix $X$ and a projection $W$, Runtime Smooth first measures how large each input channel becomes across tokens. After dividing by these smoothing factors, it chooses a second scale for rounding each token across its features. Rotated Runtime Smooth (RRS) first spreads a localized spike across the token so that several channels can share one smoothing factor. The weights have already been quantized when the runtime factors are measured.

**Execution path.** The [two RRS examples](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/scripts/run.sh#L13-L32) in `Coco58323/Rotated_Runtime_Smooth` at [commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`](https://github.com/Coco58323/Rotated_Runtime_Smooth/tree/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7) supply the settings for this trace. The local checkout is `ptq/codebases/git-clones/Coco58323/Rotated_Runtime_Smooth/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`. The script contains path placeholders. The analysis follows the dense Llama branch of `src/main.py`, with the four-bit KV variant examined separately. The [README](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/README.md#L28-L31) identifies the release as a fake-quantization simulation.

## 1. Resolve the precision and calibration settings

**Main body.** [§§2.1–2.2, p. 3](https://openreview.net/pdf?id=WG7GzGx3G9#page=3) separate integer rounding from channel smoothing. [§4.1, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) uses symmetric rounding of activations, GPTQ on weights and 128 WikiText-2 windows of 2,048 tokens. [§4.2, p. 7](https://openreview.net/pdf?id=WG7GzGx3G9#page=7) sets the RRS smoothing group size to 128.

**Released code.**

[scripts/run.sh, L13–L14](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/scripts/run.sh#L13-L14) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```bash
# A4W4KV16 RRS (ours)
WIKI_PATH=(PATH to wikitext dataset) python main.py --model (path to model)  --rotate --a_bits 4 --v_bits 16 --k_bits 16 --w_bits 4 --w_clip --a_runtime_smooth --act_scale_g128
```

[Model loading](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/model_utils.py#L67-L76) chooses FP16 and fixes the window length. [The parser](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/utils.py#L67-L101) supplies seed zero, Hadamard rotation, no activation subgroups and a clipping ratio of one. [Weight settings](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/utils.py#L106-L130) leave GPTQ activation ordering and weight subgrouping off. [Sampling](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/data_utils.py#L6-L30) tokenizes the joined WikiText-2 training records and selects independent random windows.

**Comparison.** The script uses four-bit linear inputs and weights with 16-bit keys and values. `--act_scale_g128` controls which channels share a **smoothing factor**. The rounding scale still spans the full input width of a token. The 128-column block in the GPTQ solver below is a third, independent grouping choice.

## 2. Change the residual-stream basis offline

**Main body.** [Figure 2(a), p. 3 and §2.3, p. 4](https://openreview.net/pdf?id=WG7GzGx3G9#page=3) use $(XR)(WR)^\top=XW^\top$ for orthogonal $R$. [§3.3, Eq. (1), p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) considers a single dominant spike $O$ in a token. A normalized signed Hadamard row spreads its magnitude approximately as $|O|/\sqrt K$ across width $K$ when other contributions are small.

**Released code.** [The driver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L19-L33) first calls [norm fusion](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L45-L65). It centers embedding rows, [folds gains](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L11-L26) into the columns of Q/K/V and up/gate, and [folds the final gain](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L92-L113) into the language head. [Replacement normalization](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/model_utils.py#L218-L230) computes a gain-free RMS with default epsilon $10^{-5}$.

[src/hadamard_utils.py, L103–L108](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/hadamard_utils.py#L103-L108) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
def random_hadamard_matrix(size, device):
    # See https://cornell-relaxml.github.io/quip-sharp/ , Section "Randomized Hadamard Transformation"
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float64)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    return matmul_hadU(Q).to(device)
```

[The rotation selector](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L135-L141) uses this random sign diagonal followed by a normalized Hadamard transform. [Embeddings and attention inputs](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L145-L160), [MLP inputs](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L179-L202) and [the head](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L273-L279) receive right multiplication. [Attention output](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L161-L178) and [down projection](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L230-L242) receive left multiplication by the transpose.

**Comparison.** One matrix is [shared across blocks](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L295-L317), so residual additions combine vectors in a common basis. The orthogonal identity explains rotation cancellation in exact arithmetic. It does not by itself guarantee that centering the original embeddings or replacing an architecture's normalization epsilon preserves its output.

## 3. Complete the rotations that cross attention or an MLP nonlinearity

**Main body.** [§3.3, pp. 5–6](https://openreview.net/pdf?id=WG7GzGx3G9#page=5) places online rotations before attention output and MLP down projections. A rotation cannot in general be moved through an arbitrary nonlinear activation.

**Released code.** [The weight preparation](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L280-L292) transforms each value head's output channels and all input channels of the output projection. The down projection receives [a full input transform](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L236-L239).

[src/rotation_utils.py, L291–L292](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L291-L292) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)
```

[The driver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L32-L47) marks `o_proj` for a partial online transform and `down_proj` for a full one. [The wrapper](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L232-L256) executes these before either smoothing or activation rounding.

[src/quant_utils.py, L235–L240](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L235-L240) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
        if self.online_full_had:
            
            if self.fp32_had: # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(x_dtype)
            else: # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
```

**Comparison.** V already contributes the within-head transform. The output wrapper mixes the head axis at fixed within-head coordinate. The down wrapper mixes the entire intermediate axis after the gated MLP product. [The Hadamard implementation](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/hadamard_utils.py#L110-L119) uses a fast normalized transform and, where needed, a small additional matrix. The offline [weight helper](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/hadamard_utils.py#L126-L172) converts to FP32 for that operation and restores the stored dtype. The example leaves the online FP32 override off.

## 4. Fit GPTQ while runtime quantization is disabled

**Main body.** [§3.3 and §4.1, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) place GPTQ on rotated weights before performing Runtime Smooth on incoming activations.

**Released code.** [The wrappers](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L201-L218) initially have smoothing disabled. Their [activation quantizers](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L99-L116) start at 16 bits. [The driver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L52-L81) invokes GPTQ before configuring the four-bit activation path. [The first-block interceptor](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L145-L183) captures one input per calibration sequence and retains the last attention mask and position IDs.

[src/gptq_utils.py, L210–L216](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L210-L216) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
    else:
        sequential = [
                ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
                ['self_attn.o_proj.module'],
                ['mlp.up_proj.module', 'mlp.gate_proj.module'],
                ['mlp.down_proj.module']
            ]
```

[The solver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L217-L262) hooks each group and runs the decoder block again before quantizing that group. [The input collector](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L25-L38) accumulates $H=2X^\top X/N$ for tokens in rows and $N$ calibration sequences. [The block replay](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L264-L277) propagates the effects of newly decoded weights to the next block.

**Comparison.** Calibration sees the rotations and earlier weight errors. It does not see the final four-bit activation noise. Even with runtime smoothing enabled in the command, the data-dependent smoothing factors do not enter the offline weight fit.

## 5. Determine exactly which weight values reach inference

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) identifies per-channel symmetric GPTQ. The script additionally selects a clipping search.

**Released code.** [The configuration](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L333-L349) sets exponent 2.4, grid size 100 and maximum shrink fraction 0.8. [Each output row](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L350-L387) starts from its maximum absolute weight floored at $10^{-5}$. It tests 80 multipliers, from 1.00 down to 0.21, and divides the resulting bound by seven.

[src/quant_utils.py, L394–L402](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L394-L402) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
```

**Comparison.** Despite the option name `mse`, the score sums absolute errors raised to 2.4. The selected step is fixed for the row. [The solver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L40-L53) fits it before removing dead columns. [Damping and factorization](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L72-L88) add 1% of the mean diagonal after replacing zeros by one, then produce an upper factor of the inverse.

[src/gptq_utils.py, L104–L110](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L104-L110) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[The delayed update](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/gptq_utils.py#L112-L122) sends correction from each 128-column block into the remaining columns and writes decoded weights in the original dtype. The runtime smoothing scale never multiplies this stored weight.


## 6. Measure channel maxima in the current forward call

**Main body.** [§3.1, p. 4](https://openreview.net/pdf?id=WG7GzGx3G9#page=4) sets $s_j=\max_t |X_{tj}|$ and rounds $X\operatorname{diag}(s)^{-1}$. [§3.3, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) describes applying the procedure to the rotated inputs of linear layers.

**Released code.** [The driver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L81-L108) now activates input rounding. The runtime switch has narrower coverage.

[src/main.py, L99–L108](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L99-L108) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
            if 'lm_head' in name: #Skip lm_head quantization   
                layer_input_bits = 16

            if 'q_proj' not in name and 'k_proj' not in name and 'v_proj' not in name:
                qlayers[name].runtime_smooth = args.a_runtime_smooth
            qlayers[name].act_scale_g128 = args.act_scale_g128
            qlayers[name].quantizer.configure(bits=layer_input_bits,
                                                groupsize=layer_groupsize,
                                                sym=layer_a_sym,
                                                clip_ratio=layer_a_clip)
```

[src/quant_utils.py, L258–L264](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L258-L264) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
        if self.quantizer.bits < 16: #Quantize, if needed
            if self.runtime_smooth:
                if len(x.shape) == 2:
                    act_scales = x.abs().max(dim=0,keepdim=True)[0]
                else:
                    act_scales = x.abs().max(dim=1,keepdim=True)[0]
                act_scales.clamp_(min=1e-5)
```

**Comparison.** Q, K and V projections get the configured four-bit input quantizer but skip Runtime Smooth. Attention output, gate, up and down projections use it. The language head stays at 16 bits. For an ordinary $[B,T,K]$ input the reduction produces $[B,1,K]$, one vector per example over that call's tokens. For a two-dimensional input, all rows participate in one vector. The $10^{-5}$ floor avoids division by zero.

A one-token call has no earlier tokens in this reduction. In the ungrouped RS case every nonzero entry above the floor would become a sign after division. Grouped RRS instead divides by a shared maximum. A full-sequence perplexity pass and incremental generation can therefore expose the same token to different smoothing scales.

## 7. Share the smoothing factor without moving any weight columns

**Main body.** [§3.2, Figure 4, p. 5](https://openreview.net/pdf?id=WG7GzGx3G9#page=5) sorts channels by activation maxima, permutes the two operands together, and shares a maximum across a GEMM tile. [§4.2, p. 7](https://openreview.net/pdf?id=WG7GzGx3G9#page=7) chooses tiles of 128 for RRS.

**Released code.**

[src/quant_utils.py, L266–L269](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L266-L269) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
                if self.act_scale_g128:
                    index = torch.argsort(act_scales, dim=-1, descending=True)
                    act_scales = torch.gather(act_scales, -1, index)
                    sg = 128
```

[src/quant_utils.py, L274–L280](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L274-L280) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
                    else:
                        act_scales = act_scales.reshape(x.shape[0],1,x.shape[2]//sg,sg)
                        act_scales = act_scales.max(dim=-1,keepdim=True)[0].repeat(1,1,1,sg)
                        act_scales = act_scales.reshape(x.shape[0],1,-1)
                    reverse_index = torch.argsort(index, dim=-1)
                    act_scales = torch.gather(act_scales, -1, reverse_index)
                x = x / act_scales
```

**Comparison.** In the three-dimensional branch, descending sorted scales become $[B,1,K/128,128]$. The largest in each group is repeated 128 times. The inverse permutation sends each repeated maximum back to its original channel. [The two-dimensional branch](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L270-L273) does the same without the batch axis. This reshape needs $K$ divisible by 128.

Only the vector of scales is permuted. A tokenwise maximum used for the next rounding step is invariant to a feature permutation, so sorting both operands and undoing the sort on the scale vector induce the same smoothing assignments. The [standalone RS example](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/scripts/run.sh#L7-L8) omits `--act_scale_g128` and uses individual maxima.

## 8. Round one token and restore the channel scales

**Main body.** [§§3.1–3.2, pp. 4–5](https://openreview.net/pdf?id=WG7GzGx3G9#page=4) keep quantized weights independent of runtime scales. The fused design multiplies each dequantized tile result by its smoothing factor before summing across tiles.

**Released code.** After division, [the activation quantizer](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L155-L181) flattens all leading axes and uses the last axis for each rounding range.

[src/quant_utils.py, L175–L181](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L175-L181) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
```

[src/quant_utils.py, L282–L288](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L282-L288) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            if self.runtime_smooth:
                x = x * act_scales
            self.quantizer.free()

        x = self.module(x).to(x_dtype)
```

**Comparison.** For $z_t=x_t/s$, the step is $a_t=\max_j|z_{tj}|/7$, or one for an all-zero token. [The signed helper](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L42-L50) rounds, clamps to $[-8,7]$ and immediately multiplies by $a_t$. The wrapper restores $s$ before calling the underlying floating-point projection.

For decoded weights $\widehat W$ and decoded smoothed inputs $\widehat Z$, the code computes
$$
(\widehat Z\operatorname{diag}(s))\widehat W^\top
=\sum_g s_g\,\widehat Z_{:,g}\widehat W_{:,g}^{\top},
$$
where $g$ ranges over the groups from step 7. This is the bias-free identity behind Figure 4. The code executes the left side. The paper's fused kernel executes the grouped reduction on the right. Different accumulation and rounding orders can change finite-precision outputs. This simulation cannot establish the performance of the fused kernel.

## 9. Inspect the optional four-bit KV path

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) describes symmetric KV subgroups of size 128.

**Released code.**

[scripts/run.sh, L31–L32](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/scripts/run.sh#L31-L32) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```bash
# A4W4KV4 RRS (ours)
WIKI_PATH=(PATH to wikitext dataset) python main.py --model (path to model)  --rotate --a_bits 4 --v_bits 4 --k_bits 4 --w_bits 4 --k_groupsize 128 --w_clip --a_runtime_smooth --act_scale_g128
```

[The V branch](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L93-L97) configures the output of `v_proj`. [The K branch](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L110-L123) installs a wrapper after the rotary embedding call. [Its constructor](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L334-L353) requires a power-of-two head width and allows either a full token or one head as a group.

[src/rotation_utils.py, L355–L360](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L355-L360) · commit `100aa5ffdf11dd32ea3017f2734e703c1e28a5a7`

```python
    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        q = hadamard_transform(q.float(), scale=1/math.sqrt(q.shape[-1])).to(dtype)
        k = hadamard_transform(k.float(), scale=1/math.sqrt(k.shape[-1])).to(dtype)
        (bsz, num_heads, seq_len, head_dim) = k.shape
```

**Comparison.** [The K quantizer](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/rotation_utils.py#L362-L373) reshapes each head to one row for this command, which requires a head width of 128. Q receives the same orthogonal transform to preserve its dot product with K before rounding. The script sets `--k_groupsize 128` but leaves [`--v_groupsize` at −1](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/utils.py#L134-L151). [V output rounding](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/quant_utils.py#L290-L318) therefore spans the last axis of the unsplit projection. For multiple value heads that width exceeds 128. The V branch also skips the output smoothing condition because step 6 excluded `v_proj`. Both K and V return decoded tensors.

## 10. Identify what is evaluated and saved

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=WG7GzGx3G9#page=6) distinguishes WikiText-2 perplexity and task evaluation. [§4.5, p. 9](https://openreview.net/pdf?id=WG7GzGx3G9#page=9) separately studies the fused kernel.

**Released code.** [The evaluator](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/eval_utils.py#L11-L61) disables caching, discards the incomplete final window and batches complete 2,048-token windows. [Layer replay and scoring](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/eval_utils.py#L63-L105) apply the final norm, language head and shifted cross entropy. [The driver](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L126-L148) exits before downstream tasks unless `--lm_eval` is supplied. The examples omit that flag.

**Comparison.** [Optional save and reload](https://github.com/Coco58323/Rotated_Runtime_Smooth/blob/100aa5ffdf11dd32ea3017f2734e703c1e28a5a7/src/main.py#L52-L77) handle the model state and offline quantizers before the activation configuration. The default scripts request neither. Loaded weights still need the runtime wrapper setup and new scales computed from each input. The release contains no end-to-end fused INT4 inference path for these commands.

**Verification boundary.** The script options, source order and algebra above were checked statically. No model, dataset or CUDA extension was loaded. Actual calibration quality, cache storage savings, incremental decoding and fused-kernel latency remain unverified.
