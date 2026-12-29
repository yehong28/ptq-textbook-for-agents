# 293 · PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs

[ICLR 2026 manuscript](https://openreview.net/pdf?id=Vem6FQvRvq) · [Local manuscript text](https://openreview.net/pdf?id=Vem6FQvRvq) · [thu-nics/PM-KVQ at `c8a2bff80628a3c476c057aa42e13d5e5c55196f`](https://github.com/thu-nics/PM-KVQ/tree/c8a2bff80628a3c476c057aa42e13d5e5c55196f)

## Decide a terminal budget before generation

[Section 3.1, p. 4](https://openreview.net/pdf?id=Vem6FQvRvq#page=4) treats a block's final bit width as a capacity constraint at maximum sequence length. Space for 32,768 positions at two bits can also hold 4,096 positions at sixteen bits, before protected regions and metadata. The cache can start at high precision and trade precision for length as it grows.

The documented sequence profiles sensitivity, allocates budgets, searches channel scales and passes those results to evaluation ([README.md L36–55](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/README.md#L36-L55), [README.md L60–84](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/README.md#L60-L84), [README.md L92–108](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/README.md#L92-L108)). The last step has an interface problem. The command supplies a file path for the budget, while the parser requests a float.

[scripts/evaluation.py L24–32](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/scripts/evaluation.py#L24-L32)

```python
elif args.method == "pm-kvq":
    parser.add_argument("--backend", help="Backend to implement PM-KVQ", type=str, default="fake", choices=["fake", "real"])
    parser.add_argument("--rep_scales", help="Path to reparameterization scales", type=str, default=None)
    parser.add_argument("--kv_budgets", help="Path to KV Cache budgets", type=float)
    parser.add_argument("--n_sink_token", help="Number of sink tokens", type=int, default=1)
    parser.add_argument("--n_sink_token_bits", help="Bit-width of sink tokens", type=int, default=16)
    parser.add_argument("--n_window_token", help="Number of tokens in sliding window", type=int, default=128)
    parser.add_argument("--n_window_token_bits", help="Bit-width of tokens in sliding window", type=int, default=16)
    parser.add_argument("--n_init_kv_bits", help="Initial bit-width of KV Cache", type=int, default=16)
```

The arguments are forwarded through [scripts/evaluation.py L58–67](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/scripts/evaluation.py#L58-L67) and [pm_kvq/quantization/methods/quant_wrapper.py L26–35](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/quant_wrapper.py#L26-L35). Both backend helpers can accept a path directly. The fake implementation's installer loads strings but duplicates a float across layers ([pm_kvq/quantization/methods/pm_kvq/progressive/apply_progressive.py L21–33](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/apply_progressive.py#L21-L33)). Thus a numeric command-line value bypasses the per-layer allocation. The documented path cannot reach that loader through this parser unchanged. The recipe selects `fake`. The packed implementation below belongs to `real`.

## Estimate the damage from each candidate width

[Section 3.2, Eqs. 4–5, p. 5](https://openreview.net/pdf?id=Vem6FQvRvq#page=5) weights the local KV error by the gradient of the language-model loss. The release prepares asymmetric 128-element quantizers with floating offsets ([pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L12–18](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L12-L18)). The README's 2,048-token sample and effective length 8,192 yield position indices $0,4,\ldots,8188$.

[pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L54–59](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L54-L59)

```python
    if effective_len is not None:
        seq_len = len(calib_dataset[0]["input_ids"])
        scale = effective_len // seq_len
        position_ids = torch.arange(0, effective_len, scale, device=model.device).reshape(1, -1)
    else:
        position_ids = None
```

This spreads a short sample over longer rotary positions without adding tokens. The profiler registers forward and backward hooks at the rotary operation for keys and the value projection for values ([pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L68–74](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L68-L74)). Parameters are frozen except for the first input normalization weight, and a labeled forward supplies the loss.

[pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L81–89](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L81-L89)

```python
    for example in tqdm(calib_dataset, desc="Profiling sensitivity", unit="sample"):
        loss = model(torch.tensor([example["input_ids"]], device=model.device), labels=torch.tensor([example["input_ids"]], device=model.device), position_ids=position_ids, use_cache=False).loss
        loss.backward()

        with torch.no_grad():
            for i, (key_states, value_states, key_grad, value_grad) in enumerate(zip(k_list, v_list, k_grad_list, v_grad_list)):
                for n_bits in [16, 8, 4, 2, 1]:
                    k_sensitivity[n_bits][i] += ((quantizers[n_bits](key_states) - key_states) * key_grad.to(key_states.device)).abs().mean().item()
                    v_sensitivity[n_bits][i] += ((quantizers[n_bits](value_states) - value_states) * value_grad.to(value_states.device)).abs().mean().item()
```

The code averages absolute elementwise products and then averages examples ([pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L96–101](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L96-L101)). For fixed shapes, the mean and the paper's sum differ by a common positive factor. Opposing signs cannot cancel in either rule.

There is a separate correspondence issue. The forward and backward hooks append to four lists without layer IDs.

[pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py L31–44](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/sensitivity.py#L31-L44)

```python
def catch_k_hook(rope, inputs, outputs, k_list):
    k_list.append(outputs[1])


def catch_v_hook(v_proj, inputs, outputs, v_list):
    v_list.append(outputs)


def catch_k_grad_hook(rope, grad_output, k_grad_list):
    k_grad_list.append(grad_output[1])


def catch_v_grad_hook(v_proj, grad_output, v_grad_list):
    v_grad_list.append(grad_output[0])
```

The subsequent `zip` uses list order. On an ordinary sequential transformer, backward visits deeper blocks first. No reversal or key-based matching is present in the shown loop. Consequently matching a block's error with its own gradient remains unverified and is a concrete concern even when the tensors have compatible shapes.

## Allocate one width per block

The README example supplies choices four and two, maximum length 32,768 and budget 1,024. The argument parser converts the comma-separated list to integers and reads both saved sensitivity dictionaries ([scripts/allocate_memory.py L8–18](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/scripts/allocate_memory.py#L8-L18)). [Equations 6–8, p. 5](https://openreview.net/pdf?id=Vem6FQvRvq#page=5) become a discrete optimization over block-width pairs.

[pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py L8–21](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py#L8-L21)

```python
    choices = len(fbit_choices)
    n_layers = len(k_sensitivity[fbit_choices[0]])
    num_variables = int(n_layers * choices)
    for i in range(n_layers):
        for n_bits in fbit_choices:
            sen.append(k_sensitivity[n_bits][i] + v_sensitivity[n_bits][i])
    sen = np.array(sen)

    choices_item = np.repeat(np.array([fbit_choices]), n_layers, axis=0).reshape(-1)
    kv_mem_per_layer = choices_item * hidden_size * 2 * max_len / 8 / 1024 / 1024

    # Objective. Construct a CVXPY problem
    x = cp.Variable(num_variables, integer=True)
    objective = cp.Minimize(cp.sum(sen @ x))
```

The charge for each choice is $2b\,d\,L/(8\cdot1024^2)$ in MiB, where $d$ is the supplied width and two counts keys and values. Matching a grouped-query model requires using its actual KV width. For example, $d=1024$ and $L=32768$ cost sixteen MiB at two bits and 32 MiB at four. The cost omits the extra width of protected entries and the grid arrays.

Bounds on integer variables give binary decisions. Paired inequalities force exactly one selection per layer ([pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py L23–44](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py#L23-L44)). The last row limits their combined cost ([pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py L46–53](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py#L46-L53)). The active solver is SciPy. The serialized object contains budgets, while the function also returns widths.

[pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py L55–66](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/allocation/allocation.py#L55-L66)

```python
    # Define and solve the CVXPY problem. (solver=cp.ECOS_BB)
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCIPY)

    optimal_idx = x.value.reshape(-1, len(fbit_choices)).argmax(axis=1)
    optimal_bitwidth = choices_item.reshape(-1, len(fbit_choices))[np.arange(len(optimal_idx)), optimal_idx]
    optimal_budget = [kv_mem_per_layer[n_bits] for n_bits in optimal_idx]

    if save_path is not None:
        torch.save(optimal_budget, save_path)

    return optimal_bitwidth, optimal_budget
```

## Transfer key outliers without changing the dot product

[Section 3.3, Eqs. 9–10, p. 5](https://openreview.net/pdf?id=Vem6FQvRvq#page=5) derives a positive channel factor from maximum key magnitude. Dividing a key coordinate and multiplying its matching query coordinate by the same factor preserves the dot product before quantization. Giving both halves of each rotary pair the same scale also makes scaling commute with the pair rotation.

The search initializes twenty grid points ([pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py L32–46](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py#L32-L46)). The exponent $1-n/20$ runs from 1 through 0.05. It repeats the key scales across paired coordinates and then across query heads sharing each key head.

[pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py L91–101](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py#L91-L101)

```python
        for n in range(grid):
            loss_all.append(0)
            rep_scales = (max_keys[n_layer].to(next(layer.parameters()).device, next(layer.parameters()).dtype) ** (1 - n / grid)).clamp(min=1e-4, max=1e4)
            key_scales = rep_scales.repeat(1, 1, 1, 2)
            quant_layer.self_attn.k_proj.weight.data = layer.self_attn.k_proj.weight.data / key_scales.reshape(-1, 1)
            if quant_layer.self_attn.k_proj.bias is not None:
                quant_layer.self_attn.k_proj.bias.data = layer.self_attn.k_proj.bias.data / key_scales.reshape(-1)
            query_scale = torch.repeat_interleave(key_scales, dim=1, repeats=layer.self_attn.num_key_value_groups)
            quant_layer.self_attn.q_proj.weight.data = layer.self_attn.q_proj.weight.data * query_scale.reshape(-1, 1)
            if quant_layer.self_attn.q_proj.bias is not None:
                quant_layer.self_attn.q_proj.bias.data = layer.self_attn.q_proj.bias.data * query_scale.reshape(-1)
```

The objective is attention-output MSE ([pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py L65–66](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py#L65-L66), [pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py L102–118](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py#L102-L118)). It saves the **selected factors** at [pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py L128–130](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/searching_scales.py#L128-L130). Both installers call `apply_smoothattention_rep(model, rep_scales)` positionally ([pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py L22–23](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py#L22-L23), [pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py L36–40](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py#L36-L40)). The parameter order has a consequence.

[pm_kvq/quantization/methods/pm_kvq/smoothattention/apply_smoothattention.py L33–42](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/apply_smoothattention.py#L33-L42)

```python
def apply_smoothattention_rep(model, max_keys=None, rep_scales=None, alpha=0.5):
    if rep_scales is not None:
        if isinstance(rep_scales, str):
            rep_scales = torch.load(rep_scales)
    elif max_keys is not None:
        if isinstance(max_keys, str):
            max_keys = torch.load(max_keys)
        rep_scales = [max_key**alpha for max_key in max_keys]
    else:
        raise TypeError
```

That second argument binds to `max_keys`. Passing already searched positive factors through this route raises them to the default power 0.5 again. A saved value of four becomes two before the reciprocal projection updates ([pm_kvq/quantization/methods/pm_kvq/smoothattention/apply_smoothattention.py L45–54](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/smoothattention/apply_smoothattention.py#L45-L54)). The paired transform still cancels before rounding, but the grid sees a different redistribution from the one scored.

## Track protected positions and the memory trigger

The documented fake route replaces attention behavior per layer ([pm_kvq/quantization/methods/pm_kvq/progressive/apply_progressive.py L21–36](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/apply_progressive.py#L21-L36)). Its Llama implementation counts the leading sink separately. The recent region advances in chunks.

[pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_llama.py L94–98](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_llama.py#L94-L98)

```python
        if self.n_window_token > 0:
            if update_key_value_len > 0:
                tmp_window_token_in_memory = self.n_window_token_in_memory + update_key_value_len
                n_out_of_window_token = tmp_window_token_in_memory // self.n_window_token * self.n_window_token
                self.n_window_token_in_memory = tmp_window_token_in_memory % self.n_window_token
```

The configured sink is **one** token and the window size is 128. After 128 nonsink arrivals the window remainder is zero, and the completed block moves into the middle. This is not a sliding suffix that always holds the latest 128 positions. The simulated budget uses the two projection output widths and the counted entries in each region ([pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_llama.py L128–147](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_llama.py#L128-L147)).

The packed route installs a cache through a model pre-hook ([pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py L42–56](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py#L42-L56)). The update dequantizes earlier entries, concatenates incoming states and prepares the return values before changing persistent storage.

[pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L75–85](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L75-L85)

```python
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if len(self.key_cache) == layer_idx:
            keys_to_return = key_states
            values_to_return = value_states
        else:
            past_keys, past_values = self.dequantize(layer_idx, device=key_states.device)
            keys_to_return = torch.cat([past_keys, key_states], dim=-2)
            values_to_return = torch.cat([past_values, value_states], dim=-2)
        self.quantize(key_states, value_states, layer_idx, cache_kwargs)

        return keys_to_return, values_to_return
```

The packed quantizers also use groups of 128 ([pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L40–46](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L40-L46)). After filling the sink, the window performs the same quotient and remainder calculation ([pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L118–142](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L118-L142)). A completed window can pass through multiple reductions to reach the existing middle width ([pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L154–169](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L154-L169)). In contrast, the subsequent budget check counts two bytes per packed element across the six code arrays.

[pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L207–218](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L207-L218)

```python
        kv_memory = (
            (
                self.key_cache[layer_idx].numel()
                + self.value_cache[layer_idx].numel()
                + self.sink_token_key_cache[layer_idx].numel()
                + self.sink_token_value_cache[layer_idx].numel()
                + self.window_token_key_cache[layer_idx].numel()
                + self.window_token_value_cache[layer_idx].numel()
            )
            * 2
            / (1024 * 1024)
        )
```

Scales and offsets, temporary reconstructions and live activations are outside this number. An overrun can trigger **one** further reduction of the whole middle region during this call, with failure conditions for an insufficient budget or an already two-bit middle ([pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L220–228](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L220-L228)). The current attention operands have already been assembled. It is subsequent reads that use the reduced state.

## Verify the integer reduction

[Equation 3, p. 4](https://openreview.net/pdf?id=Vem6FQvRvq#page=4) halves a width of $2b$ to $b$. For $a=2^b$, the endpoint ratio is $(a^2-1)/(a-1)=a+1$. The new code should therefore be the nearest integer to $x/(a+1)$. The floating offset stays fixed because dequantization uses $sx-z$ on this path ([pm_kvq/quantization/quantizer/quantizer.py L155–168](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/quantizer/quantizer.py#L155-L168)).

[pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py L255–267](https://github.com/thu-nics/PM-KVQ/blob/c8a2bff80628a3c476c057aa42e13d5e5c55196f/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_quantized_cache.py#L255-L267)

```python
    @staticmethod
    def bit_width_shrinking(tensor, scales, zeros, n_original_bits):
        tensor = unpack_funcs[n_original_bits](tensor)
        if n_original_bits == 16:
            tensor = tensor.to(torch.int32)
        tensor = tensor & (2**n_original_bits - 1)
        n_current_bits = n_original_bits // 2
        tensor = ((((tensor << (2 * n_current_bits)) - (tensor << (n_current_bits)) + tensor) + (2 ** (3 * n_current_bits - 1) - 2 ** (2 * n_current_bits - 1) + 2 ** (n_current_bits - 1))) >> (3 * n_current_bits)) & (2**n_current_bits - 1)
        scales *= 2**n_current_bits + 1
        if n_original_bits == 16:
            tensor = tensor.to(torch.int16)
        tensor = pack_funcs[n_current_bits](tensor)
        return tensor, scales, zeros
```

The shifted expression is $\lfloor (a^2-a+1)(x+a/2)/a^3\rfloor$. The identity $(a^2-a+1)(a+1)=a^3+1$ explains the multiplier. In independent integer arithmetic, all 65,808 codes across the 16-to-8, 8-to-4 and 4-to-2 transitions agree with nearest division by $a+1$. For example, at four to two bits the input code 3 maps to 1, while simply shifting two places gives 0. This check covers the discrete mapping. It leaves packed tensor layout, finite-precision scale updates, the calibration hook order on hardware and end-to-end generation unverified.
