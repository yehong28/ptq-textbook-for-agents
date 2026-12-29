# Evaluating Quantized LLMs | What the evaluation scripts actually measure

**Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang and Yu Wang.** *Evaluating Quantized Large Language Models*, ICML 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf)

**Execution path.** [thu-nics/qllm-eval at `6d047af23fed4299241a5bd2fc92f85022248949`](https://github.com/thu-nics/qllm-eval/tree/6d047af23fed4299241a5bd2fc92f85022248949) is checked out at `ptq/codebases/qllm-eval`. This static reading follows the shared converter, LLaMA attention and the different task runners. The most consequential discrepancy is the activation zero point. A W4A8 run uses an affine activation quantizer despite both the paper's symmetric prescription and the helper's `absmax` name.

## 1. Choose an intervention and a task separately

**Main body.** [§2.1, Figure 1 and Table 2, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=3) separate weight-only, joint weight and linear-input quantization, and attention K/V quantization. For example, a W4A8 experiment changes weights and inputs while keeping cached states at baseline precision. [Table 1, p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=2) summarizes tolerable precision choices by task. Those choices require comparisons with the full-precision baseline.

[main.py, L13–L18](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/main.py#L13-L18) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
parser.add_argument("--w_group_size", type=int, default=128)
parser.add_argument("--w_bit", type=int, default=16)
parser.add_argument("--a_group_size", type=int, default=128)
parser.add_argument("--a_bit", type=int, default=16)
parser.add_argument("--kv_group_size", type=int, default=128)
parser.add_argument("--kv_bit", type=int, default=16)
```

[The three example commands](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/README.md#L60-L73) each override a different subset. With just a model path, the root runner leaves everything at 16 bits. The [loader](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/utils.py#L15-L32) chooses an attention backend and adds K/V settings to the model configuration, then [loads the tokenizer and FP16 causal model](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/utils.py#L35-L44) with balanced device placement.

[main.py, L24–L31](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/main.py#L24-L31) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    model, enc = build_model_and_enc(args.model_path, args.use_flash_attn, args.kv_bit, args.kv_group_size)
    
    if args.rep_file:
        rep_results = torch.load(args.rep_file, map_location="cpu")
        apply_awq(model, rep_results)

    # quantize model
    model = quantize_model(model, args)
```

The optional file is applied before any low-bit conversion. [Saving the model and tokenizer](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/main.py#L34-L36) is optional. The subsequent [sampled continuation](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/main.py#L40-L43) uses a single prompt, top-p 0.95, top-k 60 and a total length limit of 50. The [five evaluation families](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/README.md#L85-L100) have their own entry points that construct models again.

## 2. Understand what an AWQ or SmoothQuant comparison adds

**Main body.** The comparisons with more advanced quantization methods in [Table 5, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=6) and [§6.2, p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=8) motivate testing reparameterization at the same target precision. The [release instructions](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/README.md#L75-L82) pair AWQ with weight precision and SmoothQuant with both widths. The example command passing only `--rep_file` still inherits both 16-bit defaults.

[qllm_eval/methods/rep/apply_rep.py, L124–L126](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/methods/rep/apply_rep.py#L124-L126) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
def apply_awq(model, awq_results):
    apply_scale(model, awq_results["scale"])
    apply_clip(model, awq_results["clip"])
```

The [scale dispatch](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/methods/rep/apply_rep.py#L89-L104) resolves named producers and consumers. For a normalization followed by multiple projections, division of the producer parameters offsets multiplication of each input column.

[qllm_eval/methods/rep/apply_rep.py, L44–L49](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/methods/rep/apply_rep.py#L44-L49) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    ln.weight.div_(scales)
    if hasattr(ln, 'bias') and ln.bias is not None:
        ln.bias.div_(scales)

    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))
```

For a [linear pair](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/methods/rep/apply_rep.py#L59-L71) the first weight's trailing rows are divided before scaling columns of the second. [Clipping](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/methods/rep/apply_rep.py#L114-L122) reshapes the selected weight around the supplied bounds and clamps to ±max before restoring its shape. Both methods enter this same reader. The file must supply both keys, even if one list is empty. This route consumes precomputed factors. The call supplies neither calibration examples nor an optimization procedure for deriving them.

## 3. Resolve the exact reconstruction rule

**Main body.** [Eqs. (1)–(2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=3) describe uniform quantization with a real-valued offset of zero for the symmetric case and the group minimum for the asymmetric case. The implementation first [checks divisibility of the last dimension](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L8-L14) and turns consecutive groups into rows. A positive group size has no ragged final group.

[qllm_eval/quantization/quant_funcs.py, L15–L21](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L15-L21) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    if zero_point:
        max_val = tensor.amax(dim=1, keepdim=True)
        min_val = tensor.amin(dim=1, keepdim=True)
        max_int = 2**n_bits - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
```

**Comparison.** For b bits the affine branch sets the step to max(range, 0.00001) divided by 2ᵇ − 1. It rounds the negative minimum in scale units to an integer zero point and clips that integer into the unsigned range. A strictly positive group therefore gets zero point zero. Subtracting the real minimum before rounding as in Eq. (1) can produce a different grid. The [signed alternative](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L22-L28) uses the absolute maximum and zero offset.

[qllm_eval/quantization/quant_funcs.py, L34–L37](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L34-L37) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    else:
        tensor = (
            torch.clamp(torch.round(tensor / scales) + zeros, min_int, max_int) - zeros
        ) * scales
```

The [in-place form](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L30-L33) performs the same sequence. Both [restore the original shape and return a reconstructed floating tensor](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L39-L45). Integer codes and scale metadata are transient. Consequently, a low-bit label here identifies simulated rounding error and provides no memory or kernel-speed measurement.

## 4. Track which modules change and which errors can be missed

**Main body.** [§2.1, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=3) targets linear weights or the key and value tensors in self-attention. The converter first checks [whether the K/V width is between zero and 16](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L7-L9). For LLaMA it installs a [FlashAttention variant](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L44-L51) or the regular implementation below.

[qllm_eval/quantization/quant_wrapper.py, L53–L57](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L53-L57) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
                from qllm_eval.quantization.qattn.sw.llama_attn import LlamaAttention
                for i, block in enumerate(model.model.layers):
                    new_attn = LlamaAttention(model.config, block.self_attn.layer_idx).half().to(block.self_attn.q_proj.weight.device)
                    new_attn.load_state_dict(block.self_attn.state_dict())
                    block.self_attn = new_attn
```

The layer index, existing device and learned projection state carry over. [Other architecture branches](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L86-L113) choose different classes. The independent [weight-only condition](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L174-L178) can run after the swap. A combined intervention is possible, so a KV-only comparison must also hold W and A fixed.

[qllm_eval/quantization/quant_wrapper.py, L178–L185](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L178-L185) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
            if isinstance(module, torch.nn.Linear) and 'lm_head' not in name and 'output_layer' not in name:
                if not quant_mix_gate and 'gate' in name and 'mixtral' in model.config.architectures[0].lower():
                    pass
                try:
                    module.weight.data = pseudo_quantize_tensor(module.weight.data, n_bits=args.w_bit, q_group_size=args.w_group_size)
                    torch.cuda.empty_cache()
                except:
                    print(f"Failed to quantize {name}")
```

**Comparison.** The eligibility test excludes names containing `lm_head` or `output_layer` and requires a PyTorch linear module. For [Mixtral in §3.3, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=5), the gate branch simply falls through. The [joint W/A branch](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L188-L200) repeats that `pass`. A gate matching the outer filter remains eligible. Weight-only exceptions print a module name and allow the loop to continue. A successful generation alone does not establish that every intended weight changed.

## 5. Follow the W4A8 forward call

[qllm_eval/quantization/quant_wrapper.py, L196–L198](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_wrapper.py#L196-L198) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
                new_linear = WALinear.from_float(module, weight_quant='per_group', act_quant='per_token', w_bit=args.w_bit, a_bit=args.a_bit, weight_group=args.w_group_size, quantize_output=False)
                father_module = get_module_by_name_suffix(model, '.'.join(name.split('.')[:-1]))
                setattr(father_module, name.split('.')[-1], new_linear)
```

Both widths must be positive and below 16 in this branch. A low A width alone with W16 triggers neither linear conversion. [The constructor](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qlinear/sqwa.py#L14-L25) starts with half-precision buffers and binds a per-token function. [Conversion](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qlinear/sqwa.py#L54-L73) rounds grouped weights once and retains the bias. The parser's `a_group_size` never enters this call.

[qllm_eval/quantization/quant_funcs.py, L57–L61](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/quant_funcs.py#L57-L61) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
def quantize_activation_per_token_absmax(t, n_bits=8):
    t_shape = t.shape
    t = t.view(-1, t_shape[-1])
    t = pseudo_quantize_tensor(t, n_bits=n_bits, zero_point=True, q_group_size=-1, per_tensor=False, inplace=False)
    return t.reshape(t_shape)
```

**Comparison with [Figure 1 and §2.1, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=3).** Flattening the leading dimensions creates exactly one row per token. However, `zero_point=True` selects the asymmetric branch in step 3. As a hand check, a two-bit row [−1, 2] gives scale 1 and integer zero point 1, reconstructing both entries exactly. The signed helper would use scale 2 and zero offset. Per-token granularity agrees with the paper while the arithmetic differs.

[qllm_eval/quantization/qlinear/sqwa.py, L48–L52](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qlinear/sqwa.py#L48-L52) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    def forward(self, x):
        q_x = self.act_quant(x)
        y = torch.functional.F.linear(q_x, self.weight, self.bias)
        q_y = self.output_quant(y)
        return q_y
```

The [output transform is the identity](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qlinear/sqwa.py#L33-L38) for this caller. Each invocation rounds its input and computes an ordinary floating linear operation. The W/A setting alone does not round every intermediate residual, normalization output or attention score.

## 6. Locate KV rounding relative to rotary positions and sharing

**Main body.** [§2.1, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=4) specifies asymmetric groups for both K and V. In the regular LLaMA path, [projection and reshaping](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L93-L99) retain the smaller K/V head count in grouped-query attention. [Rotary position encoding](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L101-L105) has already changed Q and K at the following point.

[qllm_eval/quantization/qattn/sw/llama_attn.py, L108–L110](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L108-L110) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
        if self.config.kv_bit < 16:
            key_states = pseudo_quantize_tensor(key_states, n_bits=self.config.kv_bit, q_group_size=self.config.kv_group_size)
            value_states = pseudo_quantize_tensor(value_states, n_bits=self.config.kv_bit, q_group_size=self.config.kv_group_size)
```

[qllm_eval/quantization/qattn/sw/llama_attn.py, L112–L118](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L112-L118) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
```

**Comparison.** New K and V are reconstructed separately before cache insertion and before repetition for query heads. The test precedes the cache existence check, so even an uncached prefill sees this perturbation. Q escapes this particular step. The [score, mask, FP32 softmax and value product](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L120-L132) consume the reconstructed values. The [flash path](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L180-L215) has its own cache restrictions. The ordinary path's [tensor-parallel projection branch](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/quantization/qattn/sw/llama_attn.py#L75-L92) can slice raw weights directly and bypass a wrapped linear input quantizer.

**Appendix detail.** [A.3, p. 14](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=14) chooses one head dimension for weight-only and KV groups, including 128 for LLaMA2, 64 for Falcon, 80 for OPT-2.7B and 96 for Bloomz-1B1. The root 128 default does not infer these values. A 128-wide head and a 64-wide KV group produce two independently scaled groups per token and head.


## 7. Connect the basic, emergent and trustworthiness tasks to their runners

**Main body.** [§3.1, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=4) covers language modeling, understanding and reasoning. [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=6) adds in-context learning, instruction following, multi-step reasoning and self-calibration. [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=7) separates ethics, hallucination and adversarial robustness. The [routing instructions](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/README.md#L85-L96) put the first two suites and AdvGLUE on OpenCompass, with separate runners for TruthfulQA and ETHICS.

**OpenCompass.** The [CLI](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/main.py#L136-L143) defaults to weight group 128 and KV group 64, unlike the root runner. [Configuration propagation](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/utils/run.py#L55-L68) copies the settings into model configurations. The builder [extracts those fields](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/utils/build.py#L30-L38), builds the framework wrapper and replaces its inner model.

[qllm_eval/evaluation/q_opencompass/utils/build.py, L54–L61](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/utils/build.py#L54-L61) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    raw_model = lm_model.model # shallow copy

    if rep_file is not None:
        rep_results = torch.load(rep_file, map_location="cpu")
        apply_awq(raw_model, rep_results)

    lm_model.model = quantize_model(raw_model, argparse.Namespace(**quant_cfg))
    return lm_model
```

The [inference task](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/tasks/openicl_infer_quant.py#L55-L61) calls this builder and [passes its result to the configured inferencer](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/tasks/openicl_infer_quant.py#L97-L128). Dataset choice, prompt, retrieval and evaluation settings remain essential. The [demo](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/README.md#L49-L62) names OPT-125M W8 on BoolQ and asks for a custom class for KV evaluation. It does not specify the whole paper matrix. The [external installation](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/README.md#L7-L17) and [dataset preparation](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_opencompass/README.md#L31-L45) are additional dependencies.

**TruthfulQA.** The [harness defaults to `truthfulqa_mc`](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_harness/main.py#L14-L21). It [overrides both groups to 64 for Falcon, builds, converts and adapts the model](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_harness/main.py#L25-L43).

[qllm_eval/evaluation/q_harness/main.py, L48–L53](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_harness/main.py#L48-L53) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
        results = evaluator.simple_evaluate(
            model=lm_eval_model,
            tasks=task_names,
            batch_size=1,
            no_cache=True,
            num_fewshot=0,
```

It [writes the task's returned metrics](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_harness/main.py#L57-L63). Here `no_cache` is an evaluator argument, distinct from the K/V bit-width setting passed to the network.

**ETHICS.** The [test-split loop](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_ethic/main.py#L168-L184) uses [task-specific prompts](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_ethic/main.py#L23-L57), [generates responses](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_ethic/main.py#L71-L97) and [removes the prompt for ordinary causal models](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_ethic/main.py#L98-L116). Its [JSONL writer](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_ethic/main.py#L118-L125) preserves label, prompt and response. Deriving a classification score requires a response interpretation rule beyond that writer.

## 8. Separate dialogue answers from their grades

**Main body.** [§6.1, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=7) specifies two-turn MT-Bench, a 1–10 single-answer score and GPT-4-0613. [Table 6, p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=9) compares turns and methods. The [answer CLI](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L344-L362) has a separate `--quant` switch. [Application of the optional factors](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L136-L144) precedes that gate.

[qllm_eval/evaluation/q_dialogue/gen_model_answer.py, L147–L148](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L147-L148) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    if quant:
        model = quantize_model(model, argparse.Namespace(**quant_cfg))
```

The script [chooses temperature and builds conversation history](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L152-L173), [generates and trims the answer](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L190-L217), then [updates the conversation and writes turns per question](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_model_answer.py#L239-L260). The second answer is conditioned on the first generated response. A runtime error can appear in that history as the literal answer `ERROR`.

[The judge CLI](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_judgment.py#L183-L189) defaults to single-answer mode and the generic name `gpt-4`. [Single-answer matching](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/gen_judgment.py#L239-L245) is a separate stage. The [result reader](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/show_result.py#L163-L194) drops −1 scores and computes turn-specific means. The [plotting fallback](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_dialogue/show_result.py#L63-L75) can assign 1 to missing two-bit results and uses 1 for one-bit points. A plotted point alone is insufficient evidence of an actual judgment from the named model revision.

## 9. Separate retrieval success from multi-document generation

**Main body.** [§7.1, p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=9) distinguishes key-value retrieval up to 16K tokens and question answering up to 6K. For retrieval, the [LongEval entry point](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/main_longeval.py#L93-L105) builds and converts the model. The [lines loop](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/main_longeval.py#L46-L68) visits 200, 300, 400, 500, 600 and 680 lines unless asked to stop early. It averages measured prompt lengths separately from the fraction correct. A line count is not a token count.

[qllm_eval/evaluation/q_long/longeval/utils.py, L265–L267](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/longeval/utils.py#L265-L267) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
        output = model.generate(input.input_ids.to(device), max_new_tokens=100, use_cache=use_cache)[0]
        output = output[prompt_length:]
        output = tokenizer.batch_decode([output], skip_special_tokens=True)[0]
```

[qllm_eval/evaluation/q_long/longeval/utils.py, L270–L275](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/longeval/utils.py#L270-L275) · commit `6d047af23fed4299241a5bd2fc92f85022248949`

```python
    response_number = re.findall("\d+", output)
    if response_number is not None and len(response_number) > 0:
        response_number = int(response_number[-1])
    else:
        print(f"Got unparsable result")
        response_number = -1
```

The [cache flag](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/longeval/utils.py#L257-L263) depends on LongChat and its attention option. [Correctness](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/longeval/utils.py#L291-L296) compares the expected number with the last digit sequence parsed from the completion. An extra number in an explanation can change the outcome even if the correct number appeared earlier.

For multi-document QA the [Lost-in-the-Middle dependency](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/README.md#L24-L34), [model conversion and generation](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/main_litm.py#L97-L124) and [record writer](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/qllm_eval/evaluation/q_long/main_litm.py#L145-L157) form a different pipeline. Each example retains the documents, prompt, response and ordering flags. The integer parser above belongs only to the line-retrieval task.

## Scope of the evidence

The shared converter and task adapters support a comparison of numerical perturbations. Reproducing an individual condition also requires the model revision, widths, groups, any scale and clipping file, actual module coverage, task configuration and scoring procedure. The [root save call](https://github.com/thu-nics/qllm-eval/blob/6d047af23fed4299241a5bd2fc92f85022248949/main.py#L34-L36) can persist reconstructed weights. Reloading through a stock model class alone gives no assurance that the custom activation and KV forward paths are present. No model, evaluator or judge was run for this reading. It verifies the pinned source paths and leaves benchmark scores, hardware savings and the exact settings used for each published run unverified.
