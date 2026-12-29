# LogART | How does each output channel choose a grid before learning the rounding decisions?

**Jiawei Xu, Yi Zheng, Chenghe Sun, Taiyu Zhou, Zuqi Zhang, Jie Li, Lirong Zheng and Zhuo Zou.** *LogART: Pushing the Limit of Efficient Logarithmic Post-Training Quantization*, ICLR 2026. [Published manuscript](https://openreview.net/pdf?id=V85HbymBLW#page=1) · [Local extracted text](https://openreview.net/pdf?id=V85HbymBLW) · [Pinned source tree](https://github.com/logart-lab/logart/tree/c6a9da547da1415895660df9be85552c914f84d5)

[§2.2, Eqs. 1–4, p. 3](https://openreview.net/pdf?id=V85HbymBLW#page=3) represents a weight magnitude by a scale times a power of 2 or √2. With few bits, base 2 spans a wider dynamic range and √2 gives finer steps near large magnitudes. [Fig. 2 and §3.1, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4) separate two decisions. Search chooses the base allocation, asymmetry and clipping of each grid. Learned rounding then decides where each weight lands on its grid, using calibration inputs to measure the change in the layer's output.

**Execution path.** The main path here is the dynamic three-bit, weight-only OPT-125M recipe in `ptq/codebases/git-clones/logart-lab/logart/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM`. The published command contains two option mismatches.

[README.md, L91–L91](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/README.md#L91-L91)

```bash
python main.py --model_path facebook/opt-125m --calib_data c4 --nsamples 32 --seqlen 2048 --seed 0 --w_bits 3 --num_iters 500 --lr 0.05 --w_method log_dynamic -scale_search --rrweight 1 [--hardware_approx] --learn_rounding [--test_with_hardware_approx]
```

The parser registers `--scale_search` and `--round_weight` ([LogART-LLM/utils.py, L32–L38](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L32-L38), [LogART-LLM/utils.py, L49–L55](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L49-L55)). The following reconstruction of the command uses those spellings and selects both optional hardware flags to expose calibration and final decoding. It is a source-based correction.

    python main.py --model_path facebook/opt-125m --calib_data c4 --nsamples 32 --seqlen 2048 --seed 0 --w_bits 3 --num_iters 500 --lr 0.05 --w_method log_dynamic --scale_search --round_weight 1 --hardware_approx --learn_rounding --test_with_hardware_approx

The parser leaves symmetry, block-level value reconstruction, Z-Fold, OPTQ initialization and activation ordering off. Group size −1 keeps the full input width of each output channel. The driver separates grid settings, rounding options and Hessian stabilization before calling `aespa_fwrd` ([LogART-LLM/utils.py, L32–L58](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L32-L58), [LogART-LLM/utils.py, L63–L82](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L63-L82), [LogART-LLM/main.py, L11–L31](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/main.py#L11-L31)).

## 1. Build a calibration stream and initialize each linear layer

[§4.1, p. 7](https://openreview.net/pdf?id=V85HbymBLW#page=7) uses 32 language segments, each 2,048 tokens. On a cache miss the loader seeds Python's sampler, picks documents from the first English C4 training shard and slices one window per sample ([LogART-LLM/data_utils.py, L114–L141](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/data_utils.py#L114-L141), [LogART-LLM/data_utils.py, L50–L67](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/data_utils.py#L50-L67)). The driver loads OPT in its automatic dtype and walks decoder blocks ([LogART-LLM/model_utils.py, L9–L13](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/model_utils.py#L9-L13), [LogART-LLM/model_utils.py, L44–L68](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/model_utils.py#L44-L68)). A temporary first-block wrapper records hidden states and the first sample's keyword arguments, then interrupts the forward pass. Only the input tokens are consumed ([LogART-LLM/quantize.py, L99–L114](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L99-L114), [LogART-LLM/quantize.py, L121–L142](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L121-L142)).

The outer loop disables the model cache, converts the current block to FP32 and finds its linear layers. Each gets a separate wrapper and a per-output-channel quantizer ([LogART-LLM/quantize.py, L23–L51](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L23-L51)).

[LogART-LLM/quantize.py, L53–L55](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L53-L55)

```python
            wrappers[name].quantizer = MinMaxQuantizer()
            wrappers[name].quantizer.configure(qconfigs['w_bits'], per_channel=True, sym=qconfigs['w_sym'], scale_search=qconfigs['scale_search'], method=qconfigs['w_method'], group_size=qconfigs['group_size'], hardware_approx=qconfigs['hardware_approx'])
            wrappers[name].quantizer.find_params(wrappers[name].layer.weight.data)
```

The initial fit uses just the weights. It flattens each output row, includes zero in the extrema and rejects an entirely zero row ([LogART-LLM/quantizer.py, L200–L229](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L200-L229)). Its dynamic branch tries base-2 counts 4, 2 and 0 at scale multiplier 1, reconstructs with nearest rounding, and retains each row's minimum squared weight error ([LogART-LLM/quantizer.py, L291–L312](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L291-L312), [LogART-LLM/quantizer.py, L133–L169](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L133-L169)). The pure-base cases receive explicit all-true or all-false selectors here ([LogART-LLM/quantizer.py, L9–L44](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L9-L44)). The resulting maps, scales and unit `zeta` are frozen parameters ([LogART-LLM/quantizer.py, L326–L338](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L326-L338)). The later activation-weighted search can replace all these grid choices.

## 2. Precompute the reconstruction metric

[Eq. 8, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4) writes the squared output change as a trace involving the input second moment. Hooks collect the current block's linear inputs before the rounding updates. Q and K share the V input, so one hook suffices for all three. With `block_v` off, the block runs normally during this pass ([LogART-LLM/quantize.py, L191–L198](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L191-L198), [LogART-LLM/quantize.py, L228–L242](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L228-L242), [LogART-LLM/quantize.py, L256–L264](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L256-L264)).

[LogART-LLM/aespa.py, L31–L35](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L31-L35)

```python
        n_current = inp.shape[-1]
        self.H *= self.n_data_in / (self.n_data_in + n_current)
        self.n_data_in += n_current
        inp = math.sqrt(2 / self.n_data_in) * inp.float()
        self.H += inp.matmul(inp.t())
```

For `T` tokens stored as columns of `X`, this recurrence gives `H = 2XXᵀ/T`. The factor two preserves a grid ranking by reconstruction alone and changes the relative strength of the regularizer in Eq. 7. The implementation also collects headwise output moments for queries and keys when learned rounding is on ([LogART-LLM/quantize.py, L211–L214](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L211-L214), [LogART-LLM/aespa.py, L38–L51](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L38-L51)). OPT has no rotary transform here, so the following assignment applies.

[LogART-LLM/quantize.py, L271–L273](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L271-L273)

```python
        if rot_emb is None:
            wrappers[QKV_NAMES["query"]].cov_G = wrappers[QKV_NAMES["key"]].cov_out
            wrappers[QKV_NAMES["key"]].cov_G = wrappers[QKV_NAMES["query"]].cov_out
```

A query perturbation is therefore weighted by the key's output moment during rounding, and vice versa. This is additional information beyond the single-layer expression in Eq. 8. The grid search below receives `H` alone.

The non-Z-Fold branch refines each wrapper separately ([LogART-LLM/quant_utils.py, L663–L685](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L663-L685), [LogART-LLM/aespa.py, L54–L82](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L54-L82)). It zeros weight columns invisible to calibration, replaces the corresponding zero Hessian diagonal entries by 1/2,048, then adds 1% of the updated mean diagonal to each diagonal entry ([LogART-LLM/utils.py, L57–L58](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L57-L58), [LogART-LLM/quant_utils.py, L132–L162](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L132-L162)). The rounding fit later repeats this preparation from the original layer and a fresh clone of its moment ([LogART-LLM/aespa.py, L99–L117](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L99-L117)).

## 3. Search base counts, clipping and asymmetry together

[§3.2, Eqs. 9–13, p. 5](https://openreview.net/pdf?id=V85HbymBLW#page=5) assigns `n₁` codes to √2 above a threshold and `n₂` codes to 2 below it. [§3.3, Eq. 18, p. 6](https://openreview.net/pdf?id=V85HbymBLW#page=6) couples dynamic base and scale search using calibration error. In the LLM implementation, `find_quant_params` recomputes row extrema and dispatches to the following loop ([LogART-LLM/quant_utils.py, L538–L557](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L538-L557), [LogART-LLM/quant_utils.py, L565–L578](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L565-L578)).

[LogART-LLM/quant_utils.py, L434–L438](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L434-L438)

```python
    elif method == 'log_dynamic':
        search_th = 0.0 if scale_search else 0.999
        for code_no_2 in range(int(2 ** (n_bits - 1)), -1, -2):
            for clip_ratio in torch.arange(1.0, search_th, -0.01):
                code_no_root2 = math.pow(2, (n_bits - 1)) - code_no_2
```

The paper gives `n₁ + n₂ = 2^(N−1) − 1`. The source's nominal counts sum to `2^(N−1)` and the base-2 count steps by two. At three bits only `(n₁,n₂) = (0,4), (2,2), (4,0)` are tried. Those counts describe the exponent tables. A separate rule below can map a small magnitude to zero. The code alone does not demonstrate a one-to-one packed bit assignment for the resulting values. With scale search on, each split tests multipliers from 1.00 down to 0.01 in steps of 0.01.

The code rounds both signs' peak magnitudes into half-power units and takes the larger exponent `m` ([LogART-LLM/quant_utils.py, L440–L442](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L440-L442)). The smallest √2-region exponent in log₂ units is `(m − n₁ + 1)/2`, and the largest base-2 exponent is `⌊(m − n₁)/2⌋`.

[LogART-LLM/quant_utils.py, L444–L448](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L444-L448)

```python
                min_val_root2 = max_val_root2 - code_no_root2 + 1
                max_val_2 = (max_val_root2 - code_no_root2) // 2
                min_val_2 = max_val_2 - code_no_2 + 1
                sl_index = (min_val_root2 / 2 + max_val_2) / 2
                sl = torch.pow(2, sl_index)
```

Taking their midpoint in log₂ space gives the geometric boundary in Eq. 10. Selection uses the original absolute weight and the test `≤` for base 2 ([LogART-LLM/quant_utils.py, L450–L459](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L450-L459)), so a tie belongs to the opposite side from Eq. 11. The switch is independent of the clipping multiplier. The refinement loop applies this formula even at the extreme splits, where a region has zero nominal levels. It lacks the initial fit's explicit single-base cases.

[Fig. 3 and Eqs. 14–16, p. 5](https://openreview.net/pdf?id=V85HbymBLW#page=5) count unused positions from the smaller of the positive and negative peaks. The active asymmetric calculation uses the base appropriate to this smaller peak.

[LogART-LLM/quant_utils.py, L464–L467](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L464-L467)

```python
                    small_max = torch.minimum(torch.abs(w_min), w_max)
                    small_max_val = torch.where(small_max > sl, torch.floor(2 * (torch.log2(small_max + 1e-32)) + 0.5), torch.floor(torch.log2(small_max + 1e-32) + 0.5))
                    asym_map = torch.where(small_max > sl, (torch.abs(max_val_root2 - small_max_val)), (code_no_root2 + torch.abs(max_val_2 - small_max_val)))
                    asym_map = torch.clamp(asym_map, max=math.pow(2, n_bits))
```

The stored count is capped at eight for this recipe. The implementation uses half that count directly in a lower clamp for base-2 entries, with an extra step for the zero boundary. In contrast, Eq. 14 floors the half count and Eq. 15 extends the upper **attenuation** index. This distinction matters because the code directly represents **increasing powers**. Its `zero` tensor holds each region's minimum exponent, and `level_map` holds its nominal count.

## 4. Score rounded candidates and preserve the winning maps

For multiplier `p` the search forms `log_B(|w/p| + 10⁻³²)` and rounds to the nearest integer ([LogART-LLM/quant_utils.py, L470–L485](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L470-L485)). Writing `z` for the chosen minimum exponent, `L` for its count and `a` for the asymmetry count, the lower limit on the relative exponent is `−(1 + a/2)` for base 2 or zero for √2. The upper limit is `L − 1`.

[LogART-LLM/quant_utils.py, L487–L491](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L487-L491)

```python
                    x_clamp_1 = torch.clamp(x_int - real_zero, (0 - (1 + asym_map1.expand(w_flat.shape) / 2) * code_map1), math.inf * torch.ones_like(w_flat))
                    # Clamp High
                    x_clamp = torch.clamp(x_clamp_1 - real_level_map, -math.inf, -1)

                    x_quant = torch.pow(real_code_map, x_clamp + real_level_map + real_zero)
```

After exponentiation the selected hardware approximation modifies √2 values. The base-2 lower boundary maps to exact zero and the sign and multiplier are restored ([LogART-LLM/quant_utils.py, L493–L510](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L493-L510)). Thus `p` implements the searchable outlier scale of [Eq. 17, p. 6](https://openreview.net/pdf?id=V85HbymBLW#page=6). The literal lower bound `lₐ` in that equation has no single matching clamp across both regions here. The inner loop also tries two `set_zero` signs ([LogART-LLM/quant_utils.py, L476–L477](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L476-L477)). Their only sign-specific masking expression is commented out at [LogART-LLM/quant_utils.py, L504–L508](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L504-L508), leaving identical candidate scores.

[LogART-LLM/quant_utils.py, L512–L517](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L512-L517)

```python
                    delta_w = (q - w_flat) * zeta
                    score = torch.sum((delta_w @ H) * delta_w, dim=-1, keepdim=True)

                    best_scale = torch.where(score < best_score, scale1, best_scale)
                    best_zero_point = torch.where((score < best_score).unsqueeze(0), zero1, best_zero_point)
                    best_code_map = torch.where(score < best_score, code_map1, best_code_map)
```

With unit `zeta`, the last-axis reduction returns one quadratic error per output row. The remaining maps follow the same strict improvement test, retaining the earlier candidate on ties ([LogART-LLM/quant_utils.py, L518–L526](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L518-L526)). The wrapper replaces its grid state directly. Its before/after loss difference is diagnostic and does not veto the update ([LogART-LLM/aespa.py, L76–L93](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L76-L93)). This is a layer-local realization of [§3.3, p. 6](https://openreview.net/pdf?id=V85HbymBLW#page=6), which allows varying search granularity. Even though the outer loop walks blocks, this score never runs the entire attention or decoder block afresh for each grid.

## 5. Turn each logarithmic fraction into a trainable rounding variable

[§3.1, Eqs. 5–7, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4) replaces nearest rounding by a learned choice between neighboring exponents. The trainer reshapes the weight and maps to match the available heads, bypasses the optional OPTQ update and calls `adaround` with the prepared floating-point weight ([LogART-LLM/aespa.py, L114–L121](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L114-L121), [LogART-LLM/aespa.py, L131–L152](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L131-L152)). Gradients are re-enabled locally inside the outer no-grad pass.

[LogART-LLM/aespa.py, L345–L349](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L345-L349)

```python
                real_code_map = torch.where(code_map, 2, math.sqrt(2))
                x_log = torch.div(torch.log(torch.abs(W_update / scale) + 1e-32), torch.log(real_code_map))
                x_floor = torch.floor(x_log)
                rest = x_log - x_floor
                sb = nn.Parameter(sigm.inverse(rest)) 
```

The clipped sigmoid is `σ(s) = clamp(1.2 sigmoid(s) − 0.1, 0, 1)` ([LogART-LLM/aespa.py, L332–L337](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L332-L337), [LogART-LLM/aespa.py, L439–L449](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L439-L449)). Initializing with its inverse gives the original fractional exponent before clipping, zero masking or hardware approximation. Adam receives only `sb`. The grid selection is fixed for all 500 steps.

[LogART-LLM/aespa.py, L270–L275](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L270-L275)

```python
            real_code_map = torch.where(code_map, 2, math.sqrt(2))
            x_log = torch.div(torch.log(torch.abs(W / scale.expand(W.shape)) + 1e-32), torch.log(real_code_map))

            real_zero = torch.where(code_map, zero[0].expand(W.shape), zero[1].expand(W.shape))
            real_level_map = torch.where(code_map, level_map[0].expand(W.shape), level_map[1].expand(W.shape))
            x_int = torch.floor(x_log) + rd
```

The dynamic branch uses the same lower and upper clamps, exponentiation, signed restoration and exact-zero rule as the search ([LogART-LLM/aespa.py, L277–L305](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L277-L305), [LogART-LLM/aespa.py, L312–L314](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L312-L314)). [Eqs. 12–13, p. 5](https://openreview.net/pdf?id=V85HbymBLW#page=5) express the decision with a negative log and a decaying power. The source takes a positive log and raises the base to the resulting exponent. Increasing the learned bit therefore **increases** the reconstructed magnitude. For a non-integral exponent the two conventions describe the same adjacent choices when the bit is complemented and the origin is shifted to the region's upper exponent. That change of coordinates alone does not account for the different counts and bounds above.

## 6. Simulate the hardware approximation during learning

[§3.4, Eq. 19, p. 6](https://openreview.net/pdf?id=V85HbymBLW#page=6) gives a signed sum of dyadic terms. The two-term example on [p. 7](https://openreview.net/pdf?id=V85HbymBLW#page=7) replaces √2 by `1 + 1/2`. The selected path multiplies a computed power by `1.5/√2` on the following mask ([LogART-LLM/aespa.py, L285–L286](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L285-L286)).

[LogART-LLM/aespa.py, L289–L291](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L289-L291)

```python
                sqrt2_flag = (code_map == False) & ((x_clamp + real_level_map 
                                                    + real_zero) % 2 != 0)
                x_quant = torch.where(sqrt2_flag, x_quant * approx_factor , x_quant)
```

For a hard odd exponent `2k+1`, the corrected value is `1.5 × 2ᵏ`. Even exponents already give powers of two. The same factor appears in the initial fit and the Hessian search ([LogART-LLM/quantizer.py, L149–L155](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantizer.py#L149-L155), [LogART-LLM/quant_utils.py, L493–L499](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quant_utils.py#L493-L499)). During soft optimization the exponent can be fractional. The test is a nonzero remainder modulo two, so it also changes most fractional √2 powers. This is the differentiable candidate's forward value under that mask, with the same discontinuous selection test as the hard grid. The source simulates the numerical effect using floating arithmetic.

## 7. Penalize undecided bits and harden once

[LogART-LLM/aespa.py, L364–L367](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L364-L367)

```python
                e = q - W_org
                recon_loss = ((e @ H) * e).sum() if cov_G is None else (cov_G * (e @ H @ e.transpose(-1, -2))).sum()
                round_loss = round_loss_func(i, sigm(sb))
                total_loss = recon_loss + round_weight * round_loss
```

For ordinary layers the sum equals `tr(e H eᵀ)`, invariant to reversing the residual sign in [Eq. 8, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4). For Q and K the second branch contracts each head's output error matrix with the opposite projection's moment. The regularization coefficient is 1.5 for Q, K **and V** and 1 elsewhere ([LogART-LLM/aespa.py, L318–L320](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L318-L320), [LogART-LLM/utils.py, L52–L55](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L52-L55)). V uses the ordinary reconstruction term in this recipe.

[LogART-LLM/aespa.py, L427–L431](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L427-L431)

```python
        if iter_count < self.loss_start:
            return 0
        else:
            self.b = self.temp_decay(iter_count)
            return (1 - (2*sb - 1).abs().pow(self.b)).sum()
```

The first 100 steps have no rounding cost. Subsequently the exponent β decreases linearly from 20 toward 2, as the cosine schedule lowers Adam's learning rate from 0.05 toward 0.015 ([LogART-LLM/aespa.py, L356–L371](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L356-L371), [LogART-LLM/aespa.py, L397–L421](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L397-L421)). A soft value of 0.5 incurs the full per-weight penalty, while 0 and 1 incur none. This implements [Eq. 7, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4).

[LogART-LLM/aespa.py, L383–L386](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L383-L386)

```python
        if opts['test_with_hardware_approx']:
            hardware_approx = True
            
        Q = self.quantize_adaround(W_update, (sb >= 0).float(), scale, zero, zeta, code_map, level_map, asym_map, set_zero, hardware_approx, method, group_size, n_bits)
```

The threshold `sb ≥ 0` corresponds to `σ(sb) ≥ 0.5`. Here the hardware flag stays enabled. Setting only `--test_with_hardware_approx` would apply the approximation to hardening after learning without it. Setting only `--hardware_approx` would also leave it on for hardening, since this branch never resets the incoming flag.

## 8. Propagate the quantized block and evaluate

Each wrapper writes the decoded tensor into the layer's weight and releases its covariance state ([LogART-LLM/aespa.py, L154–L158](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L154-L158), [LogART-LLM/aespa.py, L390–L394](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/aespa.py#L390-L394), [LogART-LLM/quantize.py, L74–L83](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L74-L83)). Only after all linear layers in this block have been updated does the following replay prepare the next block's input.

[LogART-LLM/quantize.py, L86–L90](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/quantize.py#L86-L90)

```python
        print(f">>> Update inputs for the next Transformer block")
        for j in range(len(inps)):
            inps[j] = transformer_block(inps[j].unsqueeze(0), **block_kwargs)[0]
        
        transformer_blocks[idx_block] = transformer_block.to(device="cpu", dtype=org_dtype)
```

Later layers within a block thus reuse statistics collected before its updates, whereas later blocks receive the changes made upstream. The evaluator runs the modified decoder blocks, final normalization and language head in sequence ([LogART-LLM/eval_utils.py, L8–L19](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/eval_utils.py#L8-L19), [LogART-LLM/eval_utils.py, L106–L137](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/eval_utils.py#L106-L137), [LogART-LLM/eval_utils.py, L140–L151](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/eval_utils.py#L140-L151)). The example saves measurements. The optional `--save_model` branch would call `save_pretrained` on the modified model ([LogART-LLM/main.py, L36–L50](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/main.py#L36-L50), [LogART-LLM/utils.py, L22–L23](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-LLM/utils.py#L22-L23)). The returned quantizer dictionary is separate. This path supplies fake-quantized floating weights and no packed logarithmic checkpoint reader or shift-add inference kernel.

## 9. Where the vision recipes change the reconstruction unit

[§3.1, p. 4](https://openreview.net/pdf?id=V85HbymBLW#page=4) allows block reconstruction and [§4.1, p. 7](https://openreview.net/pdf?id=V85HbymBLW#page=7) specifies 2,048 calibration images for vision. Both vision launchers distinguish the smaller search set from the reconstruction set. Their implementation also illustrates why the granularity of Eq. 18 must be read at the actual error calculation.

### ResNet-18

The CNN example at [README.md, L112–L126](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/README.md#L112-L126) requests four-bit channelwise dynamic weights and `layer_wise` search. The parser expects `--seed` where the example prints `-seed`. Search uses 32 images, then reconstruction requests 2,048 images and 2,000 iterations ([LogART-CNN/main.py, L140–L180](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L140-L180), [LogART-CNN/main.py, L202–L217](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L202-L217), [LogART-CNN/main.py, L254–L261](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L254-L261)). The recursive search distinguishes standalone layers from residual blocks ([LogART-CNN/main.py, L220–L244](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L220-L244)). Inside each block it caches each constituent layer's inputs and outputs and enumerates clipping and base counts ([LogART-CNN/quant/block_search.py, L47–L68](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_search.py#L47-L68), [LogART-CNN/quant/block_search.py, L89–L103](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_search.py#L89-L103)). A candidate replaces the original weight temporarily, with the normal quantizer disabled to avoid a second rounding ([LogART-CNN/quant/block_search.py, L121–L136](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_search.py#L121-L136)).

[LogART-CNN/quant/block_search.py, L138–L141](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_search.py#L138-L141)

```python
                            err = quantized_out - layer_outs[name]
                            err.abs_()
                            err.pow_(2)
                            err = torch.sum(err, dim=[0, 2, 3]).unsqueeze(1) # err shape: [num_channels, 1]
```

This leaves one score per output channel. Standalone layers also support classifier outputs ([LogART-CNN/quant/layer_search.py, L110–L145](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/layer_search.py#L110-L145)). Within the residual-block search, requesting `block_wise` would reach an explicit unsupported branch ([LogART-CNN/quant/block_search.py, L143–L166](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_search.py#L143-L166)). The subsequent **rounding** pass does run whole residual blocks, with separate layer reconstruction at the boundaries ([LogART-CNN/main.py, L263–L286](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L263-L286), [LogART-CNN/quant/layer_recon.py, L42–L53](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/layer_recon.py#L42-L53), [LogART-CNN/quant/layer_recon.py, L85–L96](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/layer_recon.py#L85-L96)). It collects all participating rounding parameters in an Adam optimizer, uses cached block targets with MSE plus the relaxation penalty, then disables soft targets ([LogART-CNN/quant/block_recon.py, L42–L57](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_recon.py#L42-L57), [LogART-CNN/quant/block_recon.py, L76–L109](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_recon.py#L76-L109), [LogART-CNN/quant/block_recon.py, L151–L176](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/block_recon.py#L151-L176)). The weight-only validation pass evaluates the hardened logarithmic rule through the wrapped convolution or linear operation ([LogART-CNN/quant/adaptive_rounding.py, L48–L58](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/adaptive_rounding.py#L48-L58), [LogART-CNN/quant/adaptive_rounding.py, L87–L114](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/adaptive_rounding.py#L87-L114), [LogART-CNN/quant/quant_layer.py, L428–L445](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/quant/quant_layer.py#L428-L445), [LogART-CNN/main.py, L289–L301](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-CNN/main.py#L289-L301)).

### ViT-Base

The four-bit example at [README.md, L136–L152](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/README.md#L136-L152) prints `-seed` and `-search_method`. The corresponding parser options are `--seed` and `--search_method` ([LogART-ViT/main.py, L93–L109](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/main.py#L93-L109)). With the example's optional `--optimize` selected, the configuration provides 128 search images, 2,048 optimization images, 32-bit activations and the perturbation-based reconstruction metric ([LogART-ViT/configs/4bit/best.py, L5–L28](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/configs/4bit/best.py#L5-L28), [LogART-ViT/main.py, L191–L206](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/main.py#L191-L206)). The driver keeps separate reference and search copies, wraps the target and launches search before optimization ([LogART-ViT/main.py, L228–L247](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/main.py#L228-L247), [LogART-ViT/main.py, L260–L278](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/main.py#L260-L278)).

The `block_wise` option collects inputs and outputs by hooking each convolution and linear layer within a block ([LogART-ViT/utils/hyperparameter_search.py, L103–L140](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/hyperparameter_search.py#L103-L140)). The dispatcher calls `layer_wise` for patch embedding, head, QKV, attention output and both MLP maps ([LogART-ViT/utils/search_utils.py, L6–L27](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/search_utils.py#L6-L27), [LogART-ViT/utils/search_utils.py, L42–L62](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/search_utils.py#L42-L62)). Its candidate evaluation is explicit.

[LogART-ViT/utils/search_utils.py, L282–L288](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/search_utils.py#L282-L288)

```python
                    elif search_method == 'block_wise':
                        wrappers[name].layer.weight.data = q
                        # quantized_out = torch.zeros_like(layer_outs)
                        err.zero_()
                        for i in range(int(layer_inps.size(0) / batch_size)): 
                            quantized_out = wrappers[name].layer(layer_inps[i * batch_size:(i + 1) * batch_size])
                            temp_err = quantized_out - layer_outs[i * batch_size:(i + 1) * batch_size]
```

Each trial scores that one layer's output over cached minibatches. It reduces squared errors per output channel and saves the winning maps ([LogART-ViT/utils/search_utils.py, L253–L269](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/search_utils.py#L253-L269), [LogART-ViT/utils/search_utils.py, L293–L322](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/search_utils.py#L293-L322)). Search copies the maps into the target network and runs the modified search model to recover the next block's inputs ([LogART-ViT/utils/hyperparameter_search.py, L151–L193](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/hyperparameter_search.py#L151-L193)).

During rounding, each block instead receives an elementwise mixture of the reference and upstream-quantized inputs, with probability 0.5 of taking the latter ([LogART-ViT/configs/4bit/best.py, L27–L28](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/configs/4bit/best.py#L27-L28), [LogART-ViT/utils/block_recon.py, L315–L325](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L315-L325)). Two perturbed reference passes provide the absolute difference between output gradients, averaged over samples ([LogART-ViT/utils/block_recon.py, L235–L255](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L235-L255)). The body uses this to weight squared output error. The classifier head uses KL divergence ([LogART-ViT/utils/block_recon.py, L311–L313](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L311-L313), [LogART-ViT/utils/block_recon.py, L433–L453](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L433-L453)). The optimizer updates weight rounding parameters and hardens them before validation ([LogART-ViT/utils/block_recon.py, L289–L307](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L289-L307), [LogART-ViT/utils/block_recon.py, L335–L380](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/utils/block_recon.py#L335-L380)). Hard decisions feed floating-point simulated weights to the ordinary linear operation ([LogART-ViT/quantizers/adaround.py, L54–L63](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/quantizers/adaround.py#L54-L63), [LogART-ViT/quantizers/adaround.py, L90–L112](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/quantizers/adaround.py#L90-L112), [LogART-ViT/quant_layers/linear.py, L56–L59](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/quant_layers/linear.py#L56-L59), [LogART-ViT/quant_layers/linear.py, L109–L111](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/quant_layers/linear.py#L109-L111), [LogART-ViT/main.py, L286–L292](https://github.com/logart-lab/logart/blob/c6a9da547da1415895660df9be85552c914f84d5/LogART-ViT/main.py#L286-L292)).

**Verification boundary.** This is a static comparison of the published main-body methods with the three selected recipes at the pinned revision. The option corrections follow the parsers. No repository code, training run, checkpoint round trip or hardware implementation was executed.
