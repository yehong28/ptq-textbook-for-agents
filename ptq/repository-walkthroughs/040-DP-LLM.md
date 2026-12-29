# DP-LLM | From an average bit budget to one decision per token

**Sangwoo Kwon, Seong Hoon Seo, Jae W. Lee and Yeonhong Park.** *DP-LLM: Runtime Model Adaptation with Dynamic Layer-wise Precision Assignment*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf)

DP-LLM assigns a maximum precision to each linear projection under a memory budget. It then learns a lower **average** precision $p_i$ for that projection. During decoding the projection chooses between adjacent integer bit widths. Its decision depends on the estimated norm of the output change $\|(W_h-W_l)x\|_2$ for the incoming token. The paper calls this relative error, though the formula has no denominator.

**Execution path.** This trace follows the staged [Llama-3-8B example](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/README.md#L65-L144) in `SNU-ARC/DP-LLM` at [commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`](https://github.com/SNU-ARC/DP-LLM/tree/ad7b8964bc69777311c69e4ed44fb1733f9d66c8). The local checkout is `ptq/codebases/git-clones/SNU-ARC/DP-LLM/ad7b8964bc69777311c69e4ed44fb1733f9d66c8`. The example uses available precisions 3–6, a five-bit memory budget and a 3.5-bit target. The staged source contains some interface inconsistencies, identified below. The [README](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/README.md#L3-L7) distinguishes performance evaluation from the unreleased latency measurement code.

## 1. Prepare one weight representation supporting several precisions

**Main body.** [§3, p. 4 and Figure 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=4) require two candidate weights per decision. [§6, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=7) uses Any-Precision LLM for the underlying multi-precision representation.

**Released code.** [The quantization entry point](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/quantize.py#L4-L35) defaults to packing, passing only specified values onward. [The library defaults](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/config.py#L1-L6) span three-bit seed through eight-bit parent, using 100 C4 examples of length 512. [The pipeline](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/main.py#L72-L107) separates gradient, quantized and packed artifacts. [Gradient hooks](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/gradients.py#L38-L69) square each weight gradient before accumulation.

[Row construction](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/quantize.py#L104-L165) sorts the weights and sensitivity values together, computes weighted prefix sums and fits the seed centroids via one-dimensional clustering. [Higher precisions](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/quantize.py#L12-L77) refine the partition.

[any_precision/quantization/pack.py, L90–L99](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/pack.py#L90-L99) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
        qweight_flattened = layer_weights[name].flatten()
        bitarray = np.empty((parent_precision, len(qweight_flattened) // 8), dtype=np.uint8)
        mask = 1 << (parent_precision - 1)  # MSB first
        for bit in range(parent_precision):
            curbitpack = np.packbits((qweight_flattened & mask).astype(bool))
            bitarray[bit] = curbitpack
            mask >>= 1

        bitarray = bitarray.reshape((parent_precision, N, K // 8))
        weighttensor = _permute_bitmaps_int32(bitarray)
```

**Comparison.** [The packer](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/pack.py#L101-L112) writes most-significant-first bit planes and a separate lookup table per row and precision. The decoder can read a prefix of planes with the matching table. A parent of eight bits supplies the representation for the 3–6 bit experiment. The lower memory cap assigned later and the expected bits consumed per token are distinct from that parent width.

## 2. Solve for maximum available precision

**Main body.** [§4, Figure 5(a) and Algorithm 1, phase 1, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=5) describe static sensitivity and integer programming. [Appendix A, Eqs. (4)–(6), p. 19](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=19) drops the first-order and cross-weight terms and substitutes accumulated squared gradients for the diagonal Hessian.

**Released code.** [The configuration stage](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/0_set_configs.py#L13-L40) instantiates one decoder block and saves each projection's weight count divided by hidden width as an integer. [The assignment script](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/1_find_maxmem.py#L41-L71) repeats those sizes across blocks and loads the squared-gradient artifact via `--hessian_path`. For each projection it compares original and decoded weights.

[1_find_maxmem.py, L84–L90](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/1_find_maxmem.py#L84-L90) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
        for bit in bits_arr:
            # Load fake quantized weights
            linear = model_ap.model.model.layers[l]._modules[parent_module]._modules[n]
            wq = dequant_kbit(linear.qweight, linear._buffers[f'lut{bit}'], bit).float().cpu()

            # Calculate loss difference
            s_arr_d[bit].append((g * ((w16-wq)**2)).sum().item())
```

[Boolean variables and the objective](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/1_find_maxmem.py#L130-L162) select the sensitivity cost for each candidate width. [The constraints and solver](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/1_find_maxmem.py#L172-L205) require exactly one choice per projection and cap the size-weighted sum. GLPK_MI minimizes the cost.

**Comparison.** The implementation follows the diagonal approximation. It adds a lower bound starting at zero and increases it by 0.01 bit whenever the optimum is more than 0.01 bit below the requested budget. That extra criterion tries to use the budget fully. If no discrete assignment reaches the tolerance, this loop has no explicit infeasibility handling. [The saved list](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/1_find_maxmem.py#L210-L221) contains the layer maxima $B_i$. The code's [gradient cache](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/quantization/main.py#L72-L83) is under `cache/gradients`, while [the README example](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/README.md#L90-L96) places `gradients` under `packed`.

## 3. Learn continuous average precisions

**Main body.** [§4, Algorithm 1, phase 2, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=5) replaces a linear output by an interpolation between precisions $l=\lfloor p\rfloor$ and $h=\lceil p\rceil$. With $r=1-(p-l)$ the mixed result is $rW_lx+(1-r)W_hx$. The calibration pass can differentiate through $r$.

**Released code.** [The example](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/README.md#L98-L107) selects a five-bit maximum-memory configuration and target 3.5. [The driver](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L105-L149) fixes random seeds at zero, loads the maxima and draws a uniform initial fraction for each projection. [The linear class](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear_Finetune.py#L87-L93) maps that fraction to a logit $z$.

[any_precision/modules/DPLLM_Linear_Finetune.py, L103–L113](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear_Finetune.py#L103-L113) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
        prange_len = self.maxmem - self.min_prec
        if self.maxmem > self.min_prec:
            p = self.sigmoid(self.z)*prange_len + self.min_prec
            bl = math.floor(p.item())
            bh = math.ceil(p.item())
            r = 1 - (p - bl)
            yl, yh = func(self.qweight, self._buffers[f'lut{bl}'], self._buffers[f'lut{bh}'], x, bl, bh)
            y = yl * r + yh * (1-r)
        else:
            bl = self.min_prec
            y, _ = func(self.qweight, self._buffers[f'lut{bl}'], self._buffers[f'lut{bl}'], x, bl, bl)
```

**Comparison.** The bounded parameterization is $p=3+(B_i-3)\sigma(z)$. A layer capped at three has no free width. For a hypothetical $p=3.2$, the calibration output uses 80% of the three-bit result and 20% of the four-bit result. A runtime token will use just one. [The custom autograd operator](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear_Finetune.py#L14-L44) decodes both weights, returns both products and propagates gradients to the input without updating either table.

## 4. Constrain the parameter-weighted average

**Main body.** [§4, Eq. (1), p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=6) adds $\alpha(\sum_i M_ip_i/\sum_i M_i-b_{\rm targ})^2$ to the model loss. Here $M_i$ is the number of weights in a projection.

**Released code.** [The training defaults](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L27-L45) specify 1,000 C4 windows of 512 tokens, five epochs, learning rate 0.01 and $\alpha=1$. [The loader](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/dp_llm_utils/dataset_tokenize.py#L39-L67) keeps full-length segments, selects the first requested count and batches one at a time. [The driver](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L148-L193) freezes the existing parameters, creates $z$ values and trains the resulting parameter set with AdamW using token IDs as labels.

[2_finetune.py, L204–L210](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L204-L210) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                        p = sigmoid(name2module(model, l, parent, n).z).to(loss.device)*prange_len + min_prec
                        bl = math.floor(p.item())
                        bh = math.ceil(p.item())
                        r = 1 - (p - bl)

                        sum += (r) * name_to_mem[n] * bl
                        sum += (1-r) * name_to_mem[n] * bh
```

[2_finetune.py, L218–L220](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L218-L220) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
            loss += alpha *((sum/param_sum-targ_bits)**2)
            loss.backward()
            optimizer.step()
```

**Comparison.** The weighted sum uses $rl+(1-r)h=p$ for neighboring integers. Dividing every size by [the common divisor](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L76-L81) cancels from the ratio. The loss penalizes deviations from the target without requiring every projection to use the same $p$. [The output](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L224-L240) stores the averages and maxima separately. If $B_i=3$, it writes a sentinel $p_i=-1$ instead of the fixed value used inside the loss. This affects a later lookup.

## 5. Compute the true calibration error and choose a predictor

**Main body.** [§4, phase 3 and §5.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=6) require the distribution of $\|\Delta W_i x\|_2$ and a way to estimate it cheaply at runtime. The first estimator fits a scalar slope and intercept to $\|x\|_2$.

**Released code.** [The README's next two commands](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/README.md#L109-L135) use `--arr_path`. Both [the estimator parser](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L5-L20) and [threshold parser](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/4_save_th.py#L4-L17) require `--finetuned_result`. The trace below follows those actual arguments with the file from step 4.

[The estimator](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L76-L120) loads the original and packed models. On a fresh run, [hooks](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/dp_llm_utils/record_x.py#L81-L111) cache inputs from the original model. [For distinct candidate widths](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L124-L151) the script decodes both versions and caches the exact per-token norms.

[3_save_estimator.py, L144–L151](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L144-L151) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                        w_l = dequant_kbit(qweight, lut_l, b_l)
                        w_h = dequant_kbit(qweight, lut_h, b_h)
                        err = (w_h-w_l).float()

                        # Record relative error distribution
                        yerr = x @ err.T
                        yerr_n = yerr.norm(dim=-1).cpu().view(-1)
                        torch.save(yerr_n, yerr_n_path)
```

[3_save_estimator.py, L160–L164](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L160-L164) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                    xlist = x.norm(dim=-1).cpu().view(-1).tolist()
                    ylist = yerr_n.tolist()
                    slope, intercept, r_value, _, _ = scipy.stats.linregress(xlist, ylist)
                    if r_value ** 2 >= rsq_th:
                        linear_reg_d[(layer, name)] = (slope, intercept, r_value, b_l, b_h)
```

**Comparison.** The regression branch accepts equality at the [default cutoff of 0.9](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L24-L36), where the text says exceeds. The original-model inputs train the estimator independently of the continuously mixed model. Phase 3 describes reusing the average-precision data. Here the default error sample is 40 C4 windows, a prefix of the 1,000 windows used for the averages if tokenization is identical. [The cache key](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L132-L137) includes layer, projection and precision pair but omits sample count and dataset. An existing cache can bypass that computation.


## 6. Fit a low-dimensional estimator for the remaining projections

**Main body.** [§5.1, Eqs. (2)–(3), pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=7) approximate the output error by $\|Gx\|_2$ with $G=A\Delta W$. The $k\times d_{\rm out}$ Gaussian matrix $A$ has entry standard deviation $1/\sqrt{k}$. The paper chooses $k=64$ and allows calibration of $G$.

**Released code.** [The second pass](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L181-L218) skips layers assigned a regression estimator. For a noninteger $p$, a fresh run obtains the same high-minus-low decoded difference as before.

[3_save_estimator.py, L221–L223](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L221-L223) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                    A = torch.normal(0.0, 1.0, (k, err.size(0))).to(err.device)
                    A = A / math.sqrt(k)
                    G = (A @ err).half()
```

[The defaults](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L11-L20) enable fine-tuning with 10,000 SGD updates at 0.001. [The setup](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L231-L243) fixes the target norm using the calibration inputs and allows gradients on $G$.

[3_save_estimator.py, L245–L250](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L245-L250) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                        for train_i in range(args.iterations):
                            opt.zero_grad()
                            jl_err = (x @ G.T).norm(dim=-1)
                            loss = ((jl_err-real_err)**2).mean()
                            loss.backward()
                            opt.step()
```

**Comparison.** This is an additional optimization over $G$ after the bit-budget training over $z$. The objective is scalar norm error, leaving directions of the projected vectors unconstrained. The random projection argument describes initialization. The final learned matrix has undergone data-dependent adjustment. [The stored JL dictionary](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/3_save_estimator.py#L253-L270) also supplies zero matrices for equal candidate widths.

## 7. Translate a desired frequency into a threshold

**Main body.** [Algorithm 1, phase 3, p. 5 and §4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=6) set the threshold $T_i$ to the $r_i$ quantile of the true error distribution, with $r_i=1-(p_i-l_i)$.

**Released code.** [The threshold stage](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/4_save_th.py#L62-L79) reads the earlier cached norm vector for each distinct pair. It requires the estimator stage to have supplied these vectors first.

[4_save_th.py, L82–L89](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/4_save_th.py#L82-L89) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                T = yerr_n.quantile(r)
                if r > 0.99: T[()] = torch.inf
                if r < 0.01: T[()] = -torch.inf
            else:
                # Dummy threshold
                T = torch.tensor(r)

            T_d[(layer, name)] = (b_l, b_h, T)
```

**Comparison.** For $p=3.2$, the threshold is the 80th percentile of the **true** error. At runtime a predicted error strictly above that threshold selects four bits. Ties, estimator error and distribution shift can all change the realized fraction. The code forces low precision for $r>0.99$ and high precision for $r<0.01$ under finite estimates. These saturation rules supplement the quantile description.

If a layer was capped at the minimum, the [stored −1](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/2_finetune.py#L224-L233) gives $l=h=-1$ here. [Threshold serialization](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/4_save_th.py#L85-L93) and [module construction](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLMForCausalLM.py#L215-L245) pass that pair through unchanged. The [lookup tables](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L29-L38) only cover supported positive widths. A generated configuration containing that sentinel would request `lut-1` on the dynamic path. Whether the example assignment produces any such layers depends on the saved maximum-precision file.

## 8. Reload the selector and identify the estimator input

**Main body.** [§5.2, Figure 6, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=7) proposes estimating precision from an earlier residual so the estimate can overlap other computation.

**Released code.** [The perplexity loader](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/test_pp.py#L24-L34) joins the base checkpoint with `max_mem_dict.pt`, `linear_reg_d.pt`, `jl_d.pt` and `T_d.pt`. [The wrapper](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLMForCausalLM.py#L74-L109) records inputs to normalization, installs the dynamic projection classes and loads packed tensors. [Precision pruning](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L69-L74) slices the available bit planes to the smaller of the requested maximum and local cap. The table deletion loop uses the requested list before restricting it to the local cap, so some extra tables can remain.

[any_precision/modules/DPLLM_Linear.py, L79–L89](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L79-L89) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
        if self.est_async:
            x_for_err = self.my_layernorm.orig_fn(self.residual_layernorm.recorded_hidden_states)
        else:
            x_for_err = x
        
        # Use linear regression or JL
        if self.est_linear:
            e = x_for_err.norm(dim=-1) * self.lin_slope + self.lin_inter
        else:
            e = (x_for_err @ self.jl.T).norm(dim=-1)
        mask = e > self.est_T
```

[The mapping](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/dp_llm_utils/model_def.py#L4-L17) and [layer construction](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLMForCausalLM.py#L194-L214) determine which tensor enters the estimator.

| Projection | Estimator input |
|---|---|
| Q/K/V in the first decoder block | Actual incoming projection input |
| Q/K/V in later blocks | Previous block's residual before post-attention normalization, normalized by this block's input norm |
| Gate and up | This block's residual before input normalization, normalized by this block's post-attention norm |
| Attention output and MLP down | Actual incoming projection input |

**Comparison.** Only the predictor substitutes an earlier vector. The matrix product still uses the true current input. The shown forward method computes the estimate inline. Its choice of an earlier residual demonstrates the information dependency needed by Figure 6, but does not show asynchronous GPU scheduling or measured overlap.

## 9. Separate perplexity evaluation from single-token decoding

**Main body.** [§3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=4) describes selecting one matrix-vector product per token. [§6.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=7) evaluates perplexity and decoding. [Appendix B.1, pp. 19–20](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf#page=19) treats perplexity as teacher-forced decoding and describes separate timing controls.

**Released code.** The [perplexity entry](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/test_pp.py#L26-L34) passes `prefill_by_decode=True`. For more than one input vector the evaluation path computes both products and keeps different token rows under complementary masks.

[any_precision/modules/DPLLM_Linear.py, L97–L106](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L97-L106) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
                w_l = dequant_kbit(self.qweight, self._buffers[f'lut{self.b_l}'], self.b_l)
                y_l = torch.matmul(x, w_l.T)
                y[~mask] = y_l[~mask]
                b_l_count = (~mask).count_nonzero().item()

                # Prefill high precision tokens
                w_h = dequant_kbit(self.qweight, self._buffers[f'lut{self.b_h}'], self.b_h)
                y_h = torch.matmul(x, w_h.T)
                y[mask] = y_h[mask]
                b_h_count = mask.count_nonzero().item()
```

[The alternative prefill path](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L108-L116) uses the layer maximum for all vectors when `prefill_by_decode=False`. The branch condition counts input vectors across all leading dimensions, so a batch of several one-token inputs also takes a prefill path. A single vector enters the following branch.

[any_precision/modules/DPLLM_Linear.py, L118–L124](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLM_Linear.py#L118-L124) · commit `ad7b8964bc69777311c69e4ed44fb1733f9d66c8`

```python
        else: # Decode phase
            b_now = self.b_h if mask else self.b_l
            y = matmul_kbit(x, self.qweight, self._buffers[f'lut{b_now}'], b_now)
            self.comp_count[b_now] += 1

        if self.bias is not None:
            y += self.bias
```

**Comparison.** [The CUDA extension](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/kernels/main.cu#L93-L142) dispatches a packed multiplication for the chosen width. For perplexity, [the separate decoder](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/kernels/main.cu#L60-L90) materializes each matrix in FP16. [Counting](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/any_precision/modules/DPLLMForCausalLM.py#L251-L266) weights selected token counts by matrix sizes. It describes the selected average precision even when the evaluator actually computed both products. [The evaluator](https://github.com/SNU-ARC/DP-LLM/blob/ad7b8964bc69777311c69e4ed44fb1733f9d66c8/test_pp.py#L63-L100) takes complete 2,048-token windows and exponentiates the mean model loss. The count cannot be read as elapsed time or the number of products executed in that evaluation.

**Verification boundary.** This is a static comparison of the staged scripts, lookup-table storage and two inference branches. The README argument and gradient-path differences and the conditional fixed-width sentinel issue remain material for reproduction. The paper's separate latency procedure and actual GPU scheduling, selected widths, memory usage and quality were not tested.
