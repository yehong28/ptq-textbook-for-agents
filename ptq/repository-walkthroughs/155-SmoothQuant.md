# SmoothQuant | Which scales can be folded away before INT8 inference?

**Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth and Song Han.** *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML 2023. [Conference manuscript](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=1) · [Local PDF](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf) · [Pinned source tree](https://github.com/mit-han-lab/smoothquant/tree/c61476d728e42ae0d8a35e7e78494edcac3237b5). The local checkout is `ptq/codebases/smoothquant`.

[§2, Eq. (1), p. 2](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=2) maps a tensor to symmetric INT8 using `Δ = max|x|/127`. A large activation in one input channel can set the step for many smaller entries. [§3, Fig. 3 and Eq. (2), p. 3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3) explains the hardware constraint. In `X[T,Cin] W[Cin,Cout]`, independent scales for tokens or output channels can multiply the final product along its outer dimensions. An activation scale for every input channel would sit inside the reduction.

[§4, Eq. (3), p. 3](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3) instead inserts `D⁻¹D` between the operands, giving `(X D⁻¹)(D W)` for a positive diagonal `D`. The preceding normalization absorbs `D⁻¹` and the projection weights absorb `D`. The release subsequently computes new scalar INT8 steps on the transformed model. These are distinct quantities, fitted at distinct times.

## 1. Select matching model and calibration inputs

The README links two scripts for the PyTorch INT8 route ([README.md, L43–L54](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L43-L54), [README.md, L58–L69](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L58-L69)). The scale generator defaults to `facebook/opt-1.3b` and `act_scales/opt-1.3b.pt` ([examples/generate_act_scales.py, L20–L30](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L20-L30)). The exporter defaults to a larger model.

[examples/export_int8_model.py, L18–L24](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L18-L24)

```python
    parser.add_argument("--model-name", type=str, default='facebook/opt-13b')
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--act-scales", type=str,
                        default='act_scales/opt-13b.pt')
    parser.add_argument("--output-path", type=str, default='int8_models')
    parser.add_argument('--dataset-path', type=str, default='dataset/val.jsonl.zst',
```

The trace uses the exporter's OPT-13B and a matching scale file, so the generator's model and output options must agree with it. Running both unmodified defaults does not produce a matched pair. The tracked scale directory points to externally hosted tensors ([act_scales/README.md, L3–L3](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/act_scales/README.md#L3-L3)). The local generation route requires a Pile validation file and checks for its presence ([examples/generate_act_scales.py, L31–L38](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L31-L38), [examples/generate_act_scales.py, L48–L54](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L48-L54)).

[§5.1, p. 5](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=5) describes 512 random Pile samples for calibration and a separate choice of migration strength. The generator loads FP16 weights with sequential placement and invokes `get_act_scales` under no-grad ([examples/generate_act_scales.py, L13–L17](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L13-L17), [examples/generate_act_scales.py, L43–L46](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L43-L46), [examples/generate_act_scales.py, L56–L61](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L56-L61)). The JSON loader names its split `train` even when the supplied file is validation data. It shuffles with seed 42 and tokenizes the first 512 texts individually, truncating each to at most 512 tokens ([smoothquant/calibration.py, L39–L46](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L39-L46)). These are variable-length records.

## 2. Measure maxima on the unsmoothed model

The first calibration registers forward hooks on all linear modules. Each hook extracts the incoming tensor, flattens all axes except the feature dimension and updates one CPU FP32 vector per module name ([smoothquant/calibration.py, L13–L37](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L13-L37)).

[smoothquant/calibration.py, L18–L25](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L18-L25)

```python
    def stat_tensor(name, tensor):
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).abs().detach()
        comming_max = torch.max(tensor, dim=0)[0].float().cpu()
        if name in act_scales:
            act_scales[name] = torch.max(act_scales[name], comming_max)
        else:
            act_scales[name] = comming_max
```

For entry `j` the result is `aⱼ = max_{sample,token}|X[:,j]|`. It is an absolute maximum over the whole observed set, with no token average, clipping percentile or division by 127. Hooks are removed, then the named vectors are serialized ([smoothquant/calibration.py, L48–L51](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L48-L51), [examples/generate_act_scales.py, L56–L61](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L56-L61)). Only certain entries are read during smoothing.

The exporter reloads the FP16 model and the vector dictionary. It fixes the OPT migration strength at 0.5, in agreement with [§4, Eq. (4) and Fig. 5, p. 4](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=4). The grid search mentioned in §5.1 is outside this command.

[examples/export_int8_model.py, L28–L32](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L28-L32)

```python
    model = OPTForCausalLM.from_pretrained(
        args.model_name, device_map="auto", torch_dtype=torch.float16)
    act_scales = torch.load(args.act_scales)
    smooth_lm(model, act_scales, 0.5)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
```

## 3. Construct one diagonal for every set of consumers

For OPT, `self_attn_layer_norm` feeds three projections. The code reads only the query input vector because query, key and value receive the same normalized activation. It passes all three weight matrices to one smoothing call. The final normalization and `fc1` form the second pair ([smoothquant/smooth.py, L75–L90](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L75-L90)).

[smoothquant/smooth.py, L79–L85](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L79-L85)

```python
            qkv = [
                module.self_attn.q_proj,
                module.self_attn.k_proj,
                module.self_attn.v_proj,
            ]
            qkv_input_scales = scales[name + ".self_attn.q_proj"]
            smooth_ln_fcs(attn_ln, qkv, qkv_input_scales, alpha)
```

PyTorch stores a projection as `[Cout,Cin]`, the transpose of the paper's weight. Reducing dimension zero therefore yields one maximum per input channel. A second maximum combines consumers of the same normalized tensor. The helper checks the input dimensions and casts the calibration vector to the first projection's device and dtype ([smoothquant/smooth.py, L19–L28](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L19-L28)).

[smoothquant/smooth.py, L29–L38](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L29-L38)

```python
    weight_scales = torch.cat(
        [fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0
    )
    weight_scales = weight_scales.max(dim=0)[0].clamp(min=1e-5)

    scales = (
        (act_scales.pow(alpha) / weight_scales.pow(1 - alpha))
        .clamp(min=1e-5)
        .to(device)
        .to(dtype)
```

In [Eq. (4), p. 4](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=4), `sⱼ = aⱼ^α / bⱼ^(1−α)`. Here `bⱼ` is the largest absolute weight in column `j` across the full consumer set. The code floors both the weight maximum and the final ratio at `10⁻⁵`. Away from these floors, when `α=0.5`, the transformed activation peak and the largest transformed weight peak both equal `√(aⱼ bⱼ)`. For instance, activation peak 64 and weight peak 0.25 give `sⱼ=16` and transformed peaks of four. Individual projections can have lower peaks than that joint maximum.

[smoothquant/smooth.py, L41–L45](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L41-L45)

```python
    ln.weight.div_(scales)
    ln.bias.div_(scales)

    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))
```

Dividing both the LayerNorm gain and offset scales its entire output, including the additive component. Each projection multiplies its input columns by the same vector. Its own output bias remains unchanged. Applying separate diagonals to query, key and value while editing the shared normalization three times would break the identity. These edits occur once in place. No division by the channel vector appears in the later matrix multiplication.

In this OPT path the smoothed inputs are QKV and `fc1`. Attention output and `fc2` still undergo quantization. They receive no direct normalization fold in this dispatch. The paper's possible extra rescaling on a residual branch is also absent here.

## 4. Measure static quantization steps on the smoothed model

[Table 2, p. 5](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=5) distinguishes O1 dynamic per-token activations, O2 dynamic per-tensor activations and O3 static per-tensor activations. All three list per-tensor weight quantization. The real OPT exporter follows the static activation pattern. It makes a second pass after the parameter changes.

[examples/export_int8_model.py, L40–L44](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L40-L44)

```python
    decoder_layer_scales, raw_scales = get_static_decoder_layer_scales(model,
                                                                       tokenizer,
                                                                       args.dataset_path,
                                                                       num_samples=args.num_samples,
                                                                       seq_len=args.seq_len)
```

This pass tracks scalar absolute maxima of both inputs and outputs for each linear over the replayed samples ([smoothquant/calibration.py, L67–L83](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L67-L83)). It uses the same seed and truncation policy as the first pass, then removes its hooks ([smoothquant/calibration.py, L85–L102](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L85-L102)). Its per-layer conversion dictionary divides each required maximum by 127.

[smoothquant/calibration.py, L107–L115](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L107-L115)

```python
        scale_dict["attn_input_scale"] = (
            act_dict[f"model.decoder.layers.{idx}.self_attn.q_proj"]["input"] / 127
        )
        scale_dict["q_output_scale"] = (
            act_dict[f"model.decoder.layers.{idx}.self_attn.q_proj"]["output"] / 127
        )
        scale_dict["k_output_scale"] = (
            act_dict[f"model.decoder.layers.{idx}.self_attn.k_proj"]["output"] / 127
        )
```

The remaining entries are the value output, attention output-projection input, `fc1` input and `fc2` input ([smoothquant/calibration.py, L116–L130](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L116-L130)). Seven scalar steps per decoder layer connect the operations as follows.

| Observed tensor | Where its step is consumed |
|---|---|
| Query input | Attention LayerNorm output and all QKV inputs |
| Query and key outputs | The two operands of the score product, including the folded query multiplier |
| Value output | Value operand of the probability–value product |
| Output-projection input | Requantized context and input to the output projection |
| First and second feed-forward inputs | Feed-forward LayerNorm output and the intermediate after fused ReLU |

These steps depend on the new ranges after smoothing. Reusing the original channel vectors as static INT8 steps would have the wrong shape, units and measurement point.

## 5. Attach the steps to real OPT operators

The default export calls `Int8OPTForCausalLM.from_float`. Its decoder iterates in layer order, unpacking the matching seven entries for each module ([examples/export_int8_model.py, L53–L56](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L53-L56), [smoothquant/opt.py, L465–L470](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L465-L470), [smoothquant/opt.py, L441–L447](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L441-L447), [smoothquant/opt.py, L378–L389](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L378-L389)). The release imports its quantized linear, normalization and batched matrix multiplication primitives from `torch_int` ([smoothquant/opt.py, L15–L18](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L15-L18)). The local code establishes their arguments and ordering. Internal weight rounding, saturation and device instructions belong to that separate dependency.

The attention conversion folds the original attention scaling factor into the query weight, bias and output step together.

[smoothquant/opt.py, L64–L69](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L64-L69)

```python
        q_output_scale = q_output_scale * module.scaling
        module.q_proj.weight *= module.scaling
        module.q_proj.bias *= module.scaling
        int8_module.q_proj = W8A8B8O8Linear.from_float(
            module.q_proj, input_scale, q_output_scale
        )
```

For a positive multiplier `c`, changing `q` and `Δq` to `cq` and `cΔq` leaves the normalized query code unchanged in exact arithmetic. The real-valued dot product nevertheless receives the required factor through its scale. Key and value keep the common input step but use separate output steps. The output projection requests a floating result ([smoothquant/opt.py, L70–L78](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L70-L78)).

[smoothquant/opt.py, L79–L84](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L79-L84)

```python
        int8_module.qk_bmm = BMM_S8T_S8N_F32T.from_scale(q_output_scale, k_output_scale)

        # alpha = s_prob * s_v / s_out, where s_prob = 1 / 127
        int8_module.pv_bmm = BMM_S8T_S8N_S8T.from_scale(
            1.0 / 127, v_output_scale, out_input_scale
        )
```

At inference the query, key and value projections operate on normalized inputs. In autoregressive self-attention the module concatenates earlier projected keys and values along the sequence dimension before reshaping for the score product ([smoothquant/opt.py, L109–L141](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L109-L141)). The score product requests floating output. Masking and softmax occur in that domain ([smoothquant/opt.py, L149–L163](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L149-L163)). The probability grid is fixed by the unit interval.

[smoothquant/opt.py, L189–L193](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L189-L193)

```python
        attn_probs.mul_(127).round_()
        attn_probs = attn_probs.to(torch.int8)

        value_states = value_states.transpose(1, 2).contiguous()
        attn_output = self.pv_bmm(attn_probs, value_states)
```

The probability–value operator receives the constant probability step `1/127`, the learned value step and the next projection's expected input step. The context returns to token-major layout and passes through the output projection ([smoothquant/opt.py, L201–L209](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L201-L209)). This traces both BMMs of [Fig. 6, p. 5](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=5) and identifies the floating softmax boundary. The wrapper names explicitly request FP32 outputs for several operations, so the schematic's FP16 labels should not be used to infer every intermediate dtype.

The decoder maps each normalization to `LayerNormQ`. It requests a fused first linear and ReLU, then a second linear with floating output ([smoothquant/opt.py, L239–L257](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L239-L257)). Both attention and feed-forward results return to the residual dtype before addition.

[smoothquant/opt.py, L298–L306](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L298-L306)

```python
        residual.add_(hidden_states.to(residual.dtype))

        hidden_states = self.final_layer_norm(residual)

        hidden_states = self.fc1(hidden_states)

        hidden_states = self.fc2(hidden_states)

        residual.add_(hidden_states.to(residual.dtype))
```

## 6. Save and reload the intended representation

The default branch calls `save_pretrained` on the converted model at a path ending in `-smoothquant.pt`. This is a pretrained directory despite the suffix. The other branch saves the smoothed floating model and a separate raw calibration dictionary for FasterTransformer.

[examples/export_int8_model.py, L45–L55](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L45-L55)

```python
    output_path = Path(args.output_path) / (Path(args.model_name).name + "-smoothquant.pt")
    if args.export_FT:
        model.save_pretrained(output_path)
        print(f"Saved smoothed model at {output_path}")

        output_path = Path(args.output_path) / (Path(args.model_name).name + "-smoothquant-scales.pt")
        torch.save(raw_scales, output_path)
        print(f"Saved scaling factors at {output_path}")
    else:
        int8_model = Int8OPTForCausalLM.from_float(model, decoder_layer_scales)
        int8_model.save_pretrained(output_path)
```

The raw dictionary holds maxima before division by 127. The converted PyTorch model instead carries the operator-specific scales. The README reloads the latter class using `Int8OPTForCausalLM.from_pretrained` ([README.md, L45–L50](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L45-L50)). Token and position embeddings, the final normalization and the language-model head are retained from the original model ([smoothquant/opt.py, L379–L389](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L379-L389), [smoothquant/opt.py, L466–L479](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L466-L479)). Input lengths are padded to multiples of 16 and the final hidden state is sliced back to the original length ([smoothquant/opt.py, L404–L426](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L404-L426)). The wrapper does not show corresponding trimming of returned cache tensors. Cached decoding with padding requires separate runtime verification.

## 7. Distinguish the later simulated W8A8 path

The README's perplexity entry point ([README.md, L77–L86](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L77-L86)) also supports architectures outside the paper's original OPT example. For Llama-2-7B the shell supplies `α=0.85` and enables both switches ([examples/ppl_eval.sh, L2–L7](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/ppl_eval.sh#L2-L7)). The RMSNorm helper divides only its gain, with no LayerNorm bias. QKV are grouped together and gate/up share another diagonal ([smoothquant/smooth.py, L49–L71](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L49-L71), [smoothquant/smooth.py, L126–L141](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L126-L141)). Mixtral extends that second consumer set to the router and both input projections of every expert ([smoothquant/smooth.py, L142–L160](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L142-L160)).

The evaluator loads BF16 weights and explicitly overrides the quantization granularity.

[smoothquant/ppl_eval.py, L73–L82](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/ppl_eval.py#L73-L82)

```python
if args.smooth:
    act_scales = torch.load(act_scales_path)
    smooth_lm(model, act_scales, alpha)
if args.quantize:
    model = quantize_model(
        model,
        weight_quant="per_channel",
        act_quant="per_token",
        quantize_bmm_input=True,
    )
```

Each weight row uses a separate step, and each token uses the maximum over its final dimension. Both helpers floor the maximum, divide by 127, then round and immediately multiply by the step in place ([smoothquant/fake_quant.py, L7–L13](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L7-L13), [smoothquant/fake_quant.py, L27–L34](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L27-L34)). These weight settings differ from all three per-tensor weight entries of Table 2. The activation choice corresponds to O1. The Llama wrapper applies output quantization to Q, K and V, while the MLP and output projection receive ordinary input quantization ([smoothquant/fake_quant.py, L196–L230](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L196-L230), [smoothquant/fake_quant.py, L313–L336](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L313-L336)).

[smoothquant/fake_quant.py, L103–L108](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L103-L108)

```python
    @torch.no_grad()
    def forward(self, x):
        q_x = self.act_quant(x)
        y = torch.functional.F.linear(q_x, self.weight, self.bias)
        q_y = self.output_quant(y)
        return q_y
```

The linear operation consumes decoded floating operands. The output flag simulates quantization of selected BMM inputs, without installing the OPT integer score and probability–value operators above. The script evaluates shifted language-model loss on complete 2,048-token WikiText-2 windows ([smoothquant/ppl_eval.py, L44–L67](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/ppl_eval.py#L44-L67), [smoothquant/ppl_eval.py, L84–L85](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/ppl_eval.py#L84-L85)). This path verifies the simulated arithmetic intended by the release. Neither external kernels nor model conversion, evaluation or reload were executed for this comparison.
