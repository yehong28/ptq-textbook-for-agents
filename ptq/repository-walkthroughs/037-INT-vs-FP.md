# INT vs. FP | Which details determine a fair low-bit comparison?

**Mengzhao Chen, Meng Wu, Hui Jin, Zhihang Yuan, Jing Liu, Chaoyi Zhang, Yunshui Li, Jie Huang, Jin Ma, Zeyue Xue, Zhiheng Liu, Xingyan Bin and Ping Luo.** *INT vs. FP: A Comprehensive Study of Fine-Grained Low-bit Quantization Formats*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf) · [Pinned source tree](https://github.com/ChenMnZ/INT_vs_FP/tree/cc9a2d174e495b81c04f72246140eab26ab8a57c)

The study compares integer and floating-point values at matched bit width, block size and scale format. It asks three distinct questions. How does a block's peak relative to its RMS predict numerical error? What error do the operands of actual model multiplications incur? How much does quantizing both operands change the model's output distribution?

**Execution path.** [README.md, L17–L31](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/README.md#L17-L31) gives three programs. This trace follows the analytical curves, the tensor measurement script and the Llama-3.2-1B direct-cast evaluation in `ptq/codebases/git-clones/ChenMnZ/INT_vs_FP/cc9a2d174e495b81c04f72246140eab26ab8a57c`. The released quantizers return reconstructed floating tensors. Their results concern numerical simulation.

## 1. Translate the analytical predictions into curves

**Main body.** [§5.1, Eq. 10, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=4) defines quantization signal-to-noise ratio (QSNR) as $-10\log_{10}(\|X-X_q\|_F^2/\|X\|_F^2)$. [Eqs. 11–14, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=5) use crest factor $\kappa=\max |X|/\sigma$ for an ideal Gaussian block and scale overhead $\rho=s'/s$. A larger crest factor spreads the same number of integer levels across a wider range. FP error depends separately on mantissa width and on the fraction falling into the subnormal region.

**Released code.** The MX integer approximation is algebraically the paper's $4.78+6.02b-20\log_{10}(\rho\kappa)$ in dB.

[theoretical_comparisons.py, L36–L38](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L36-L38)

```python
def qsnr_int(kappa, b, rho=1.5):
    kappa = np.asarray(kappa, dtype=np.float64)
    return 10.8 + 6.02 * (b - 1) - 20.0 * np.log10(rho) - 20.0 * np.log10(kappa)
```

The FP routine integrates the Gaussian mass between two thresholds, accounts for normal energy and adds an explicit term for energy rounded to zero. The compact Eq. 14 displays only the normal and subnormal terms. [theoretical_comparisons.py, L7–L31](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L7-L31) [theoretical_comparisons.py, L40–L55](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L40-L55)

[theoretical_comparisons.py, L58–L59](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L58-L59)

```python
    err_power = alpha_M * wnorm + beta * (rho * kappa) ** 2 * psub + wzero
    return -10.0 * np.log10(err_power)
```

For NV the integer routine discounts one maximum out of 16. The FP routine subtracts $\kappa^2/16$ from the normal-energy fraction with a floor at zero. The plot uses $\rho=1.5$ for MX as in [§5.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=5), but uses **1.05** for NV where [§5.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=5) approximates it by one. With other inputs fixed, that alone moves the NV integer prediction by $-20\log_{10}(1.05)\approx-0.424$ dB. [theoretical_comparisons.py, L64–L92](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L64-L92) [theoretical_comparisons.py, L122–L155](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L122-L155)

[theoretical_comparisons.py, L133–L135](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L133-L135)

```python
    ("INT4",      "INT", 4, {"b": 4},                        1.05, "E4M3"),
    ("FP4 E2M1",  "FP",  4, {"M": 1, "B": 1, "Qmax": 6.0},   1.05, "E4M3"),
]
```

The plot samples 600 crest factors from 1 to 12 and linearly interpolates sign changes of the INT-minus-FP curve. These are approximate model crossings. No model checkpoint enters this calculation. [theoretical_comparisons.py, L140–L155](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L140-L155) [theoretical_comparisons.py, L226–L245](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/theoretical_comparisons.py#L226-L245)

## 2. Match the value format and the scale format

**Main body.** [§§3.2–3.4, pp. 2–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=3) separates the bits used for a value from those shared as a scale. [§4.2, Eqs. 7–9, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=4) first sets $s=\max |X|/Q_{\max}$ within a group. The selected MX convention rounds that scale upward to a power of two to avoid additional clipping.

**Released code.** [README.md, L33–L64](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/README.md#L33-L64) gives the direct-cast pairs. Each listed recipe sets the same width for forward activations and weights. Integer is the parser default. FP requires an explicit exponent and mantissa. [cal_kl_ppl.py, L13–L35](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L13-L35)

| Comparison | Group size | FP values | Scale path |
|---|---:|---|---|
| MXINT8 / MXFP8 | 32 | E4M3 | `--e8_scale --e8_scale_op ceil` |
| MXINT6 / MXFP6 | 32 | E2M3 | Same MX path |
| MXINT4 / MXFP4 | 32 | E2M1 | Same MX path |
| NVINT4 / NVFP4 | 16 | E2M1 | `--scale_quant` |

[README.md, L55–L55](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/README.md#L55-L55)

```bash
CUDA_VISIBLE_DEVICES=0 python3 cal_kl_ppl.py --model_path ./hf_models/Llama-3.2-1B --quant_type fp --e_bit 2 --m_bit 1 --q1_x 4 --q1_w 4 --group_size 32 --e8_scale --e8_scale_op ceil
```

For MX, both quantizers take the ceiling of the log of the continuous scale and clamp the exponent to $[-127,127]$. The separate `ocp` option takes the difference of two floors, Eq. 8. The plain `floor` option floors the log of the ratio, a different operation in general. [quant/quant_func.py, L48–L61](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L48-L61) [quant/quant_func.py, L160–L172](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L160-L172)

[quant/quant_func.py, L160–L164](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L160-L164)

```python
    s = xmax/qmax
    assert (e8_scale and scale_quant) is False
    if e8_scale:
        if e8_scale_op == "ceil":
            s = (2**(s.log2().ceil().clamp(-127, 127))).to(dtype=x.dtype)
```

For NV, one tensor-wide multiplier places the largest block scale at 448. The intermediate block scales are cast to E4M3 and restored through BF16. This is a conversion to the representable FP8 grid, with no explicit upward rounding as used for MX. The second scale-quantization flag is inactive in the examples. [quant/quant_func.py, L62–L75](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L62-L75) [quant/quant_func.py, L173–L185](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L173-L185)

[quant/quant_func.py, L173–L177](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L173-L177)

```python
    if scale_quant:
        # E4M3 quant for scale, follow NVFP4
        s_of_s = s.abs().max().float()/ 448
        quant_s = (s/s_of_s).to(torch.float8_e4m3fn)
        s = s_of_s * quant_s.bfloat16()
```

## 3. Round the values inside each group

**Main body.** [§3.1, Eq. 1, p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=2) specifies nearest integer rounding, clipping and rescaling. [§4.2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=4) excludes the extra negative endpoint to avoid a gradient bias. [§3.2, Eqs. 2–3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=3) distinguishes normal and subnormal FP values.

**Released code.** The integer routine reshapes the selected axis into groups and requires exact divisibility. With the default symmetric setting, four bits use $[-7,7]$ and eight use $[-127,127]$. The reconstructed output has the original shape. [quant/quant_func.py, L132–L157](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L132-L157) [quant/quant_func.py, L185–L192](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L185-L192)

[quant/quant_func.py, L135–L139](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L135-L139)

```python
    qmax = 2**(bit - 1) - 1
    if clip_style == "sym":
        qmin = -qmax
    elif clip_style == "asym":
        qmin = -2**(bit - 1)
```

The FP routine moves the selected axis to the last dimension, groups it, and uses $Q_{\max}=448$ for E4M3, 7.5 for E2M3 and 6 for E2M1. It divides by the reconstructed scale, bounds the exponent and rounds the mantissa, allowing a carry into the next exponent. [quant/quant_func.py, L15–L48](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L15-L48) [quant/quant_func.py, L75–L89](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L75-L89)

The fixed-exponent mantissa calculation is in [quant/quant_func.py, L92–L95](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L92-L95).

[quant/quant_func.py, L97–L102](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L97-L102)

```python
    y = torch.where(
        is_subnormal,
        sign * (2 ** expo_sub) * mantissa_sub_q,
        sign * (2 ** expo_adj) * (1 + mantissa_norm_q)
    )
    y = y.clamp(Qmin, Qmax) * s
```

The subnormal branch uses exponent $1-\mathrm{bias}$ with no implicit leading one. After clamping, the routine restores the group shape and axis order. [quant/quant_func.py, L105–L113](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L105-L113) This is why substituting a native E4M3 cast for the entire value quantizer would miss the selected scale convention and the lower-width formats.

## 4. Reconstruct six tensor measurements from one reference pass

**Main body.** [§4.1, Eqs. 4–6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=4) identifies two low-precision operands in each of the forward, input-gradient and weight-gradient products. The reduction dimension changes across these products. [§6.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=6) specifies eight 4,096-token WikiText-2 examples with Llama-3.1-8B.

**Released code.** The README commands instead select Llama-3.2-1B. The script defaults to eight examples and 2,048 input tokens each. It slices the beginning of the concatenated WikiText-2 test set into windows one token longer, shifts labels by one, runs a BF16 model with hooks on linear layers and backpropagates ordinary cross-entropy. [README.md, L69–L87](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/README.md#L69-L87) [cal_qsnr.py, L128–L141](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L128-L141) [eval/data.py, L13–L19](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/eval/data.py#L13-L19) [cal_qsnr.py, L149–L176](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L149-L176)

[cal_qsnr.py, L163–L170](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L163-L170)

```python
datas = get_wikitext2_test_sep(tokenizer, n_samples=args.n_samples, seqlen=args.seqlen+1)
datas = datas.to(model.device)
inputs = datas[:, :-1]  # [batch_size, seq_len-1]
targets = datas[:, 1:]  # [batch_size, seq_len-1]

criterion = nn.CrossEntropyLoss()
model.train()
outputs = model(inputs)[0]
```

The captured quantities are the input activation, weight and output gradient. Each is reused along two axes. The gradient hook names its positional arguments in reverse order, so `grad_input[0]` inside that callback is the output-gradient argument in the hook protocol. [cal_qsnr.py, L38–L54](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L38-L54)

[cal_qsnr.py, L182–L189](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L182-L189)

```python
sections = [
    ("Input Activation (per-row)", input_activation.items(), lambda x: x, -1),
    ("Weight (per-column)", model.named_modules(), lambda layer: layer.weight, -1),  # weight will transpose during computation
    ("dy (per-row)", gradients.items(), lambda x: x['dy'], -1),
    ("Weight (per-row)", model.named_modules(), lambda layer: layer.weight, 0),
    ("Input Activation (per-column)", input_activation.items(), lambda x: x, 1),
    ("dy (per-column)", gradients.items(), lambda x: x['dy'], 1),
]
```

The weight is stored as $[\mathrm{out},\mathrm{in}]$. The first weight case groups the input dimension and the other groups the output dimension. For the rank-three activation and output gradient, the second case groups the sequence axis within each batch entry.

The script sweeps the full dimension and 256, 128, 64, 32 and 16 elements, independent of the parsed single-group option. It optionally rotates along the measurement axis, then quantizes the captured tensor and takes the ratio of its mean squared noise to mean squared signal. The element counts cancel as in Eq. 10. [cal_qsnr.py, L14–L30](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L14-L30) [cal_qsnr.py, L180–L181](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L180-L181) [cal_qsnr.py, L191–L210](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L191-L210)

[cal_qsnr.py, L29–L31](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L29-L31)

```python
    elif metric_type == "qsnr":
        qsnr = -10 * torch.log10(torch.mean((quant_data.float() - data.float())**2) / (torch.mean(data.float()**2)))
        return qsnr
```

It averages decibel scores over layers of a projection type and then equally over seven types. Pooling every squared residual into a single global ratio would weight projections differently. The script writes detailed and summary spreadsheets. [cal_qsnr.py, L57–L83](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L57-L83) [cal_qsnr.py, L94–L108](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L94-L108) [cal_qsnr.py, L216–L229](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L216-L229) [cal_qsnr.py, L236–L257](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L236-L257)

## 5. Quantize both operands in a model forward

**Main body.** [§6.2, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=6) compares direct casts from BF16, optionally applying a matched random Hadamard transform to the two operands. The main text describes quantizing all forward GEMMs.

**Released code.** The separate model evaluator takes full 4,096-token contexts, caches BF16 reference logits and indices on CPU, and wraps the **same model object**. The message reporting that the reference model was unloaded is misleading. [cal_kl_ppl.py, L56–L89](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L56-L89) [cal_kl_ppl.py, L92–L116](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L92-L116) [cal_kl_ppl.py, L153–L166](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L153-L166)

[cal_kl_ppl.py, L113–L116](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L113-L116)

```python
    print("\n--- Stage 2: Evaluating Quant model for PPL and KL ---")
    wrap_to_quant_model(fp_model, quant_args)
    quant_model = fp_model
    quant_model.eval()
```

The wrapper replaces `nn.Linear` modules except `lm_head`. Raw attention matrix products outside those modules are outside this replacement mechanism. The normal path copies the original weights and rounds on each call. The unused `--w_quant_inplace` branch directly invokes `int_quant` even when the selected format is FP. [quant/utils.py, L19–L32](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/utils.py#L19-L32) [quant/quant_linear.py, L170–L195](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L170-L195)

For optional rotation the wrapper constructs a random signed Hadamard matrix and uses the same right multiplication on $X$ and on stored weight rows. For an orthogonal $R$, $(XR)(WR)^\top=XW^\top$ before rounding. The README calls omit rotation. A rotated run must select a dimension of 32 for MX or 16 for NV to follow [§6.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=7). [quant/quant_linear.py, L124–L131](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L124-L131) [quant/hadamard.py, L92–L104](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/hadamard.py#L92-L104) [quant/hadamard.py, L116–L126](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/hadamard.py#L116-L126)

[quant/quant_linear.py, L197–L204](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L197-L204)

```python
    def forward(self, x):
        if self.quant_params.rotate_dim > 0:
            x = hadamard_rotate(x, self.rotate_h)
            weight = hadamard_rotate(self.weight, self.rotate_h)
        else:
            weight = self.weight
        if self.quant_params.quant_type == "fp":
            return FPQuantLinearFunction.apply(x, weight, self.bias, self.quant_params, self.rotate_h)
```

Both branches reconstruct input and weight values, then pass them to `F.linear` with the original bias. The evaluator simulates value and scale errors without saving an integer checkpoint or invoking a dedicated low-bit GEMM. [quant/quant_linear.py, L31–L42](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L31-L42) [quant/quant_linear.py, L60–L71](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L60-L71)

## 6. Identify the support and reduction of the reported divergence

**Main body.** [§6.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=7) restricts the output distributions to the reference model's 25 highest logits. [Appendix, Table 12, p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=19) describes a token average scaled by $10^6$.

**Released code.** The caller supplies `topk=25` from the parser, overriding the helper's signature default of 100. It gathers quantized logits at the reference IDs and renormalizes both distributions on this common support. [cal_kl_ppl.py, L37–L50](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L37-L50) [cal_kl_ppl.py, L100–L105](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L100-L105) [cal_kl_ppl.py, L157–L166](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L157-L166)

[cal_kl_ppl.py, L136–L139](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L136-L139)

```python
        quant_topk_logits = torch.gather(quant_logits, dim=-1, index=topk_ids)
        
        kl_div = F.kl_div(quant_topk_logits.log_softmax(dim=-1),fp_topk_logits.softmax(dim=-1))
        kls.append(kl_div.item()*1e6)
```

The argument order gives $D_{\rm KL}(p_{\rm BF16}\|p_{\rm quant})$ on that support. With PyTorch's default `mean` reduction, the elementwise contributions are averaged over the 25 classes as well as tokens. Thus the printed quantity is $10^6/25$ times the conventional mean of class-summed per-token KL for this default command. This constant leaves a fixed-$k$ ranking unchanged but matters for absolute comparisons. Perplexity instead comes from the full-vocabulary language-model loss over equal-length contexts. [cal_kl_ppl.py, L121–L150](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L121-L150) [cal_kl_ppl.py, L168–L174](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L168-L174)

## 7. Bound the training claim

**Main body.** [§6.3, p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26fa/chen26fa.pdf#page=8) studies MXINT8 and MXFP8 in pretraining. That experiment requires a working quantized backward pass.

**Released code.** The tensor diagnostic backpropagates through the original BF16 model, while the direct-cast evaluator is under `torch.no_grad()`. Neither exercises the custom integer backward implementation. [cal_qsnr.py, L149–L176](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_qsnr.py#L149-L176) [cal_kl_ppl.py, L49–L55](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/cal_kl_ppl.py#L49-L55) In that implementation the input operand for the weight-gradient multiplication uses a keyword absent from the function definition. The preceding transposed-gradient call also omits the selected group size. [quant/quant_linear.py, L49–L54](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L49-L54)

[quant/quant_linear.py, L53–L53](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L53-L53)

```python
        quantized_x =  int_quant(x, bits=quant_params.q3_x, dim=1, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
```

[quant/quant_func.py, L132–L132](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py#L132-L132)

```python
def int_quant(x, bit, dim=-1, group_size=-1, e8_scale=False, e8_scale_op="ceil", clip_style="sym", scale_quant=False, scale_quant_2=False):
```

The signature takes `bit`, so the displayed `bits=` call would raise a keyword error if reached. The FP backward uses positional widths and passes group size for both operands. [quant/quant_linear.py, L84–L95](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_linear.py#L84-L95)

**Verification boundary.** The static trace covers the three advertised programs and the custom backward call sites. No downloaded code, model evaluation, workbook generation or pretraining was run. The keyword discrepancy and reduction factor follow from the source. The study's measured results remain unverified here.
