# KVTuner | How does an offline decision reach the KV cache?

**Xing Li et al.** *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf) · [Pinned source](https://github.com/cmd2001/KVTuner/tree/96dd05eb2fe350c72c1a3dfdca04e878506f7c17)

KVTuner makes a precision choice for each group of layers offline. At generation time a layer index selects the precision of its keys and values. The actual cache still has to compute scales and update the stored tensors. Following the first two attention calls reveals when the precision choice first affects the output.

**Source boundary.** The checkout is `ptq/codebases/KVTuner` at commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`. The trace uses the adaptive Optuna search, a released Llama-3.1-8B-Instruct per-token preset, and the local Vanilla cache. The standard README example runs a uniform KV4 baseline ([README.md, L12–L17](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/README.md#L12-L17), [README.md, L64–L72](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/README.md#L64-L72)). The adaptive program imports the modified evaluation harness ([search_optuna_adaptive.py, L7–L10](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L7-L10), [README.md, L51–L53](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/README.md#L51-L53)). Its [submodule](https://github.com/cmd2001/lm-evaluation-harness-X/tree/6ec76a6e28056f5b27715b8a233c13018a6967cc) is recorded in the tree but absent from this checkout ([.gitmodules, L1–L3](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/.gitmodules#L1-L3)). The search arguments and local cache semantics can be inspected separately. The adapter between them remains unverified.

## 1. Sensitivity has already been converted into tables

**Main body.** Equation (3) ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=4)) describes error propagated through earlier layers and earlier generation steps. Sections 5.2–5.3 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=6), [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=7)) first discard precision pairs dominated in both relative attention output error and bit cost. Layers with matching candidate sets can then be clustered by their errors. The final task evaluation tests entire configurations.

The adaptive script starts from stored groups and menus. It looks up the model suffix after dropping `-AWQ` and indexes by quantization scheme ([search_optuna_adaptive.py, L169–L175](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L169-L175)). Llama-3.1-8B has six groups for the per-token case.

[search_optuna_adaptive.py, L21–L22](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L21-L22) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
    'Meta-Llama-3.1-8B-Instruct': {
        'per-token-asym': [[0], [1, 2, 3, 4, 7, 13, 18, 25, 27, 31], [5, 6, 12, 21, 26, 28], [8, 9, 10, 11, 14, 15, 16, 17, 20, 30], [19, 22], [23, 24, 29]],
```

[search_optuna_adaptive.py, L118–L118](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L118-L118) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
STANDARD_KV_QUANT_CONFIG = ['KV8', 'K8V4', 'KV4', 'K4V2', 'KV2']
```

Table 4 ([p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=7)) identifies an exception at layer zero. K4V8 and K8V4 cost the same, but moving bits toward V can give lower attention error in this layer.

[search_optuna_adaptive.py, L47–L51](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L47-L51) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
SPECIAL_LAYERS = {
    'Meta-Llama-3.1-8B-Instruct': {
        'per-token-asym': {
            (0,): ['KV8', 'K4V8', 'KV4', 'K4V2', 'KV2'],
        },
```

The script checks that a group intersecting a special set is contained in it ([search_optuna_adaptive.py, L177–L188](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L177-L188)). For the default Llama mode the resulting six menus of five choices yield 5⁶ = 15,625 candidates. The script consumes the pruning and clustering results directly. A new model would need comparable tables or a separate search such as the independent per-layer suggestions in [search_optuna_vanilla.py, L85–L95](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_vanilla.py#L85-L95).

There are limits to treating these constants as partitions. In the per-channel Qwen2.5-14B list, layer 25 occurs twice. The Qwen2.5-32B list repeats layers 22, 24 and 25 ([search_optuna_adaptive.py, L37–L44](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L37-L44)). In the latter case, the group beginning with layer 5 also contains 22, which is absent from its special set ([search_optuna_adaptive.py, L96–L104](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L96-L104)). This triggers the containment check. These issues concern those specific modes and leave the Llama example intact.

## 2. The optimizer scores a whole configuration

**Main body.** Section 5.1, Equation (4) ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=6)), minimizes equivalent precision and accuracy loss relative to a fixed half-precision reference, subject to bounds on both. The adaptive script suggests an integer selecting a menu entry per group ([search_optuna_adaptive.py, L232–L238](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L232-L238)). It parses `KV4` as two fours and `K4V2` as four and two ([search_optuna_adaptive.py, L161–L167](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L161-L167)).

[search_optuna_adaptive.py, L222–L229](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L222-L229) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
    for i, config in enumerate(config_list):
        layers = current_layer_grouping[i]
        quant_config = parse_quant_config(current_grouping_quant_template[i][config])
        for layer in layers:
            per_layer_config[layer] = quant_config
        tot_scale += (quant_config['nbits_key'] + quant_config['nbits_value']) * len(layers)
    tot_scale /= current_tot_layers * 2
    return per_layer_config, tot_scale
```

Each layer gets equal weight. A group of ten layers affects the mean ten times as much as a singleton. The formula assumes equal K and V element counts and ignores metadata. A repeated layer would be overwritten in the dictionary but counted twice in the numerator.

[search_optuna_adaptive.py, L242–L248](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L242-L248) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
    c = tot_scale - max_per_layer_scale
    print('c = ', c)
    
    if not debug_constraint:
        trial.set_user_attr('constraints', (c, ))
    
    accuracy = run_gsm8k(per_layer_config,  model, num_fewshots, limit, device)
```

The precision constraint is the difference between this mean and the allowed upper bound. The script still performs evaluation. It returns the measured GSM8K flexible-extraction exact match and the mean precision. Maximizing accuracy is equivalent to minimizing loss against a constant reference for ranking candidates ([search_optuna_adaptive.py, L210–L216](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L210-L216), [search_optuna_adaptive.py, L250–L260](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L250-L260)).

[search_optuna_adaptive.py, L275–L277](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L275-L277) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
    storage_name = "sqlite:///{}.db".format(study_name)
    sampler = optuna.samplers.NSGAIISampler(constraints_func=constraints)
    study = optuna.create_study(directions=["maximize", "minimize"], study_name=study_name, storage=storage_name, sampler=sampler)
```

The ordinary run records only the bit constraint. Debug mode drops KV2 from the menus and adds a fixed accuracy floor of 0.6. This differs from a user-specified maximum loss against a measured BF16 baseline. Figure 5 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=8)) uses the first 200 four-shot prompts. The parser defaults to four shots, 20 prompts, an eight-bit cap and 100 trials ([search_optuna_adaptive.py, L144–L157](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L144-L157), [search_optuna_adaptive.py, L262–L270](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L262-L270), [search_optuna_adaptive.py, L279–L287](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L279-L287)).

## 3. Audit one preset without rerunning the search

The study writes to SQLite. The preset launcher instead accepts existing YAML files and builds evaluation commands for per-token or KIVI-style operation ([helper_scripts/sh_gen_presets.py, L1–L6](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/helper_scripts/sh_gen_presets.py#L1-L6), [helper_scripts/sh_gen_presets.py, L96–L109](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/helper_scripts/sh_gen_presets.py#L96-L109), [helper_scripts/sh_gen_presets.py, L143–L156](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/helper_scripts/sh_gen_presets.py#L143-L156)). The following entries are from the released per-token `KVTuner4_0` configuration.

[calibration_presets/Meta-Llama-3.1-8B-Instruct_pertoken_KVTuner4_0.yaml, L1–L6](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/calibration_presets/Meta-Llama-3.1-8B-Instruct_pertoken_KVTuner4_0.yaml#L1-L6) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```yaml
0:
  nbits_key: 4
  nbits_value: 8
1:
  nbits_key: 4
  nbits_value: 2
```

Reading all 32 rows ([calibration_presets/Meta-Llama-3.1-8B-Instruct_pertoken_KVTuner4_0.yaml, L1–L96](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/calibration_presets/Meta-Llama-3.1-8B-Instruct_pertoken_KVTuner4_0.yaml#L1-L96)) yields one K4V8 layer, 15 K4V2 layers and 16 K4V4 layers. The assignments are constant within the six groups above. Applying the same arithmetic as the preset parser ([helper_scripts/preset_parser.py, L11–L21](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/helper_scripts/preset_parser.py#L11-L21)) gives **(12 + 15 × 6 + 16 × 8) / 64 = 3.59375 bits**. The filename denotes a budget class. The checkout does not link this YAML to a particular study trial.

A direct local consumer passes a per-layer path to the cache constructor and supplies the resulting cache to `model.generate` ([benckmarks/gaokao_bench_obj.py, L121–L136](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/benckmarks/gaokao_bench_obj.py#L121-L136)). For a search trial, the caller supplies the dictionary itself. The constructor accepts both forms, rules out simultaneous head and layer selection, and passes the table to the cache ([flexible_quant/flexible_quant/flexible_quantized_cache.py, L89–L104](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L89-L104), [flexible_quant/flexible_quant/flexible_quantized_cache.py, L131–L152](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L131-L152)).

[flexible_quant/flexible_quant/flexible_quantized_cache.py, L170–L172](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L170-L172) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
        if not self.per_head_quant:
            nbits_key = self.nbits_key if not self.per_layer_quant else self.per_layer_config[layer_idx]['nbits_key']
            nbits_value = self.nbits_value if not self.per_layer_quant else self.per_layer_config[layer_idx]['nbits_value']
```

There is no online sensitivity estimation at this lookup. Different generations can share the same table while holding different cached values.

## 4. The prefill switch changes the experiment

**Main body.** Section 5.3's calibration design ([p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=7)) uses dequantized keys and values for attention during prefill to accumulate errors through depth. The adaptive search supplies the following flags to `hf-quant`.

[search_optuna_adaptive.py, L202–L206](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L202-L206) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
            'dtype': torch.bfloat16,
            'force_quant': False,
            'per_layer_quant': True,
            'per_layer_config': per_layer_config,
            'quantilizer': 'vanilla',
```

The per-channel choice additionally requests a 32-token residual and groups of 32, transposing keys while retaining the value axis. Per-token mode supplies zero residual, group size −1 and axis zero on both sides ([search_optuna_adaptive.py, L190–L201](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py#L190-L201)). These choices are derived from the scheme even though separate axis flags also appear in the parser.

The local implementation has two distinct first-call paths. With forced quantization enabled it quantizes the prefix, keeps any residual, then returns the concatenation of reconstructed and retained tensors ([flexible_quant/flexible_quant/flexible_quantized_cache.py, L173–L191](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L173-L191)). With the search's false setting it does the following.

[flexible_quant/flexible_quant/flexible_quantized_cache.py, L192–L197](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L192-L197) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
                else:
                    self._quantized_key_cache.append(self._quantize(key_states.contiguous(), axis=self.axis_key, nbits=nbits_key))
                    self._quantized_value_cache.append(self._quantize(value_states.contiguous(), axis=self.axis_value, nbits=nbits_value))
                    self.key_cache.append(torch.zeros(0, dtype=key_states.dtype, device=key_states.device))
                    self.value_cache.append(torch.zeros(0, dtype=key_states.dtype, device=key_states.device))
                    keys_to_return, values_to_return = key_states, value_states
```

The quantized history is **stored immediately**, but current attention receives the original tensors. Assuming the external adapter forwards the flag unchanged, this preserves full-precision prefill attention. It therefore suppresses the cross-layer prefill error used in the paper's calibration design. The same false flag is present in the preset templates.

## 5. Decode reconstructs the prefix and occasionally quantizes it again

Subsequent updates reconstruct the stored prefix, append the residual and the current inputs, and return those tensors to attention ([flexible_quant/flexible_quant/flexible_quantized_cache.py, L199–L205](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L199-L205), [flexible_quant/flexible_quant/flexible_quantized_cache.py, L272–L272](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L272-L272)). The decision about what to keep for the next step happens after constructing that return value.

[flexible_quant/flexible_quant/flexible_quantized_cache.py, L206–L210](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L206-L210) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
                if (
                    self.key_cache[layer_idx].dim() == 4
                    and self.key_cache[layer_idx].shape[-2] + 1 >= self.residual_length
                ):
                    self._quantized_key_cache[layer_idx] = self._quantize(keys_to_return.contiguous(), axis=self.axis_key, nbits=nbits_key)
```

When the test succeeds the cache requantizes the complete concatenation on both sides and resets the residual to one-dimensional empty tensors. Otherwise it appends the new states to the residual ([flexible_quant/flexible_quant/flexible_quantized_cache.py, L211–L218](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L211-L218)). Even with residual length zero, the first single-token update after an empty reset fails the rank-four test. It retains that token until the next update. The numerical policy thus depends on both the configured length and the current residual shape.

The Vanilla backend reuses quantizer objects by bit width and axis ([flexible_quant/flexible_quant/flexible_quantized_cache.py, L445–L464](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/flexible_quantized_cache.py#L445-L464)). Axis one transposes the last two dimensions before grouping, while size −1 takes the full feature width on axis zero ([flexible_quant/flexible_quant/vanilla_quantizer.py, L53–L60](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/vanilla_quantizer.py#L53-L60)). For an asymmetric group, the scale is the clamped range divided by the number of intervals.

[flexible_quant/flexible_quant/vanilla_quantizer.py, L64–L68](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/vanilla_quantizer.py#L64-L68) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
        if self.meta.asym:
            _max, _min = rs.max(dim=1).values, rs.min(dim=1).values
            scale = (_max - _min).clamp(min=1e-5).div(q_max - q_min)
            zeros = (_min / scale).round() - q_min
            quant = quant_asym(rs, scale, zeros, self.meta.nbits)
```

[flexible_quant/flexible_quant/vanilla_quantizer.py, L12–L17](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/vanilla_quantizer.py#L12-L17) · commit `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`

```python
def quant_asym(x: torch.tensor, scaling: torch.tensor, zeros: torch.tensor, nbits: int):
    q_max, q_min = 2 ** (nbits - 1) - 1, -2 ** (nbits - 1)
    return (torch.round(x / scaling.unsqueeze(1) - zeros.unsqueeze(1))).clip(q_min, q_max).to(torch.int8)
    
def dequant_asym(x: torch.tensor, scaling: torch.tensor, zeros: torch.tensor, target_dtype: torch.dtype):
    return (x + zeros.unsqueeze(1)) * scaling.unsqueeze(1).to(target_dtype)
```

At two bits the signed code range is −2 through 1. The release subtracts the rounded offset at encoding and adds it at decoding. It restores the original layout after dequantization ([flexible_quant/flexible_quant/vanilla_quantizer.py, L29–L47](https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/flexible_quant/flexible_quant/vanilla_quantizer.py#L29-L47)). All widths in this path store codes as `torch.int8` alongside scales and offsets. A two-bit choice changes representable values, yet still consumes a byte per stored code here. The 3.59375-bit calculation characterizes the optimization objective. Actual packed storage and throughput require separate evidence.

**Verification limits.** The preset calculation and group checks use the pinned text. The missing harness, study database, calibration prompts, accuracy and device performance were not verified. No downloaded code was run.
