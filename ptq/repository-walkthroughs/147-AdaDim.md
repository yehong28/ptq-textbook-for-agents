# AdaDim | Which output decides the grouping direction?

**Jung Hwan Heo, Jeonghoon Kim, Beomseok Kwon, Byeongwook Kim, Se Jung Kwon and Dongsoo Lee.** *Rethinking Channel Dimensions to Isolate Outliers for Low-bit Weight Quantization of Large Language Models*, ICLR 2024. [Paper](https://openreview.net/pdf?id=JzG7kSpjJk) · [Archived text](https://openreview.net/pdf?id=JzG7kSpjJk) · [Pinned source](https://github.com/johnheo/adadim-llm/tree/49ee38e23729ea64d030064ab78bbf164788c534)

AdaDim chooses between two ways of grouping the same weights. A group can span input features for one output or span outputs for one input feature. The release uses round-to-nearest reconstruction error to choose that direction even in its GPTQ run. Which tensor supplies the error depends on the projection and, for two projections, on the runner.

**Source boundary.** The local source is the snapshot `ptq/codebases/collection/johnheo/adadim-llm/49ee38e23729ea64d030064ab78bbf164788c534` at recorded revision `49ee38e23729ea64d030064ab78bbf164788c534`. The two Llama 2 examples linked at [README.md, L17–L33](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/README.md#L17-L33) expose the selection, compensation and evaluation paths. The local snapshot has no Git object database. Line ranges and quoted code were checked against its files.

## 1. Resolve the actual search switch

**Main body.** Sections 3.2–3.3 ([p. 4](https://openreview.net/pdf?id=JzG7kSpjJk#page=4), [p. 5](https://openreview.net/pdf?id=JzG7kSpjJk#page=5)) motivate isolating a large input activation within groups that share the same input feature. Equation (1) selects the direction with lower output reconstruction error for each linear map. Sections 4.1–4.2 ([p. 5](https://openreview.net/pdf?id=JzG7kSpjJk#page=5), [p. 6](https://openreview.net/pdf?id=JzG7kSpjJk#page=6)) specify asymmetric, weight-only three-bit quantization with group size 128 for the principal base-model comparison.

The launchers select Llama 2 7B and set CUDA visibility from their first shell argument ([scripts/rtn/lmeval.sh, L2–L25](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/rtn/lmeval.sh#L2-L25), [scripts/gptq/lmeval.sh, L2–L25](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/gptq/lmeval.sh#L2-L25)). Both use local cache paths. The bare README commands omit the GPU argument, which would leave `CUDA_VISIBLE_DEVICES` empty. Both runners call `.cuda()`.

[scripts/gptq/lmeval.sh, L31–L41](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/gptq/lmeval.sh#L31-L41) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```bash
wbit=3
gsize=128
tasks=mmlu,csr
id=$modelname-w$wbit-g$gsize-gptq_ada

echo "* $id"
python -m adadim.entry --model_path $MODEL \
    --w_bit $wbit --q_group_size $gsize \
    --gptq_ada \
    --tasks $tasks \
    --output_path ./results/$id.json
```

The parallel RTN command uses `--rtn_ada` and an identifier ending in `rtn_ada` ([scripts/rtn/lmeval.sh, L28–L38](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/rtn/lmeval.sh#L28-L38)). The parser defaults to Pile calibration and enables zero points. The loader requests FP16 weights and evaluation mode ([adadim/entry.py, L29–L41](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/entry.py#L29-L41), [adadim/entry.py, L52–L68](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/entry.py#L52-L68)).

[adadim/entry.py, L78–L85](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/entry.py#L78-L85) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
            q_model = run_gptq_ada(
                model, enc,
                w_bit=args.w_bit, q_config=q_config,
                n_samples=256,
                seqlen=512,
                calib_data=args.calib_data,
                adaptive='ada' in args.output_path,
            )
```

The RTN call repeats that last test ([adadim/entry.py, L86–L95](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/entry.py#L86-L95)). The flag chooses the runner, but the literal lowercase substring `ada` anywhere in the output path enables the two-way comparison. Both shipped identifiers contain it. Changing the name to `results/run.json` silently reduces the candidates to per-output-channel grouping. Omitting the path altogether leaves `None`, which cannot support this membership test.

## 2. Determine what counts as a calibration example

Section 4.1 ([p. 5](https://openreview.net/pdf?id=JzG7kSpjJk#page=5)) names the Pile. The loader selects `mit-han-lab/pile-val-backup` validation and shuffles it with seed 42 ([adadim/utils/calib_data.py, L4–L15](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/calib_data.py#L4-L15)). It strips and tokenizes each text, skips empty encodings and those longer than 512, then stops at 256 accepted examples for these entry calls ([adadim/utils/calib_data.py, L19–L38](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/calib_data.py#L19-L38)).

[adadim/utils/calib_data.py, L40–L44](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/calib_data.py#L40-L44) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // block_size
    print(f" * Split into {n_split} blocks with block_size {block_size}")
    
    return [cat_samples[:, i*block_size:(i+1)*block_size] for i in range(n_split)]
```

The actual batch dimension is `B = floor(total accepted tokens / 512)`. Text boundaries may fall inside a block, and any incomplete tail is dropped. Thus 256 is an upper bound on full blocks. The optional task-specific examples select GSM8K training answers or MBPP training code ([scripts/rtn/math.sh, L18–L28](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/rtn/math.sh#L18-L28), [scripts/gptq/code.sh, L20–L33](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/scripts/gptq/code.sh#L20-L33), [adadim/utils/calib_data.py, L8–L24](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/calib_data.py#L8-L24)).

Both runners concatenate the blocks and temporarily replace the first decoder layer with a catcher. It records the incoming hidden states and keyword arguments, raises an exception to stop the forward pass, and the caller restores the layer ([adadim/quantize/rtn_ada.py, L103–L140](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/rtn_ada.py#L103-L140), [adadim/update/gptq_ada.py, L182–L218](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L182-L218)). For each decoder layer, hooks capture the linear inputs on CPU.

[adadim/quantize/rtn_ada.py, L164–L178](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/rtn_ada.py#L164-L178) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        inps = inps.to(next(layer.parameters()).device)  # in case multi-gpu
        # get output as next layer's input
        inps = layer(inps, **layer_kwargs)[0]
        for h in handles:
            h.remove()
        # now solve for scaling and clipping
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}
        # Clear GPU memory
        torch.cuda.empty_cache()
        auto_dim_block(
            layer, layer_kwargs,
            w_bit=w_bit, q_config=q_config,
            input_feat=input_feat,
            adaptive=adaptive,
        )
```

The output stored for the next layer is computed **before** the current layer is quantized. GPTQ uses the same order ([adadim/update/gptq_ada.py, L241–L266](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L241-L266)). The calibration stream across decoder depth therefore follows the unchanged forward pass. Within a layer, candidate selection can already depend on earlier decisions.

## 3. Build two grids and choose a reference output

With weight layout `[O,I]`, the default path takes 128 adjacent input features per output. The IC path transposes first, so each group now spans 128 outputs at one fixed input coordinate. Both dimensions must support the chosen grouping if both directions are tested.

[adadim/quantize/quantizer.py, L17–L25](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/quantizer.py#L17-L25) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
    if per_ic:
        w = w.T #[OC, IC] -> [IC, OC]
    if vector_quant:
        w = w.unsqueeze(0)
    org_w_shape = w.shape

    if q_group_size > 0:
        assert org_w_shape[-1] % q_group_size == 0
        w = w.reshape(-1, q_group_size)
```

[adadim/quantize/quantizer.py, L29–L35](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/quantizer.py#L29-L35) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
    if zero_point:
        max_val = w.amax(dim=1, keepdim=True)
        min_val = w.amin(dim=1, keepdim=True)
        max_int = 2 ** n_bit - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
```

For three bits, each group's scale is `max(max−min, 10⁻⁵)/7`. Its rounded zero point is clamped into [0, 7]. The default path rounds and clips codes, decodes immediately, restores the shape and transposes back when appropriate ([adadim/quantize/quantizer.py, L48–L65](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/quantizer.py#L48-L65)). No activation outlier threshold is fitted.

**What the loss sees.** In RTN, the loop visits individual linear modules. For Q, K and V, it runs the entire attention block on the cached Q input. For gate and up projections, it runs the MLP on the cached gate input. The output projection and down projection use their own cached inputs and individual linear maps ([adadim/quantize/rtn_ada.py, L44–L71](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/rtn_ada.py#L44-L71)).

[adadim/quantize/rtn_ada.py, L78–L91](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/rtn_ada.py#L78-L91) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        candid = ['oc', 'ic'] if adaptive else ['oc']
        for dim in candid:
            m.weight.data = w_quantize_func(m.weight.data, dim)
            out = block(x, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            loss = (org_out - out).float().pow(2).mean().item()  # float prevents overflow
            is_best = loss < best_error
            if is_best:
                best_error = loss
                best_dim = dim
            sd[dim] = {k: v.cpu() for k, v in block.state_dict().items()}
            block.load_state_dict(org_sd)
        block.load_state_dict(sd[best_dim])
```

For a fixed reference and shape, mean squared error ranks candidates the same way as the L2 norm in Eq. (1). The attention and MLP tests change the function being scored. For example, the Q choice depends on the resulting attention distribution and value product. Each trial starts from the saved current state. The winning state is loaded before the next projection, so previously selected siblings can participate in the next reference. Strict improvement preserves the first candidate, OC, on equal finite losses.

## 4. Check the GPTQ search targets by shape

The GPTQ runner registers an input and an output hook on each `nn.Linear` ([adadim/update/gptq_ada.py, L18–L19](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L18-L19), [adadim/update/gptq_ada.py, L238–L248](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L238-L248)). Their indexing looks parallel.

[adadim/update/gptq_ada.py, L229–L236](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L229-L236) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        def cache_input_hook(m, x, y, name, feat_dict):
            x = x[0]
            x = x.detach().cpu()
            feat_dict[name].append(x)
        def cache_output_hook(m, x, y, name, feat_dict):
            y = y[0]
            y = y.detach().cpu()
            feat_dict[name].append(y)
```

The input hook receives a tuple of positional arguments. Its first element is the whole hidden-state tensor. A normal Llama linear layer already returns a tensor `[B,T,O]`, so `y[0]` selects only the first sequence, of shape `[T,O]`. Concatenating a single hook observation leaves it that size ([adadim/update/gptq_ada.py, L249–L255](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L249-L255)).

[adadim/update/gptq_ada.py, L81–L89](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L81-L89) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        x = input_feat[n]
        org_out = output_feat[n]
        if 'self_attn' in n:
            if 'o_' not in n: # qkv
                block=module.self_attn
                kwargs=module_kwargs
        else:
           if 'down_' not in n: # up, gate
                block=module.mlp
```

[adadim/update/gptq_ada.py, L92–L101](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L92-L101) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        if block is None:
            block = m
            x = x.to(next(block.parameters()).device)
            org_out = org_out.to(next(block.parameters()).device)
        else:
            x = x.to(next(block.parameters()).device)
            with torch.no_grad():
                org_out = block(x, **kwargs)
                if isinstance(org_out, tuple):
                    org_out = org_out[0]
```

For Q, K, V, gate and up projections, the second branch recomputes the enclosing module's output on the full input. For `o_proj` and `down_proj` the first branch keeps the cached target. With `B > 1`, subtracting it from a candidate output of shape `[B,T,O]` broadcasts the first sequence across the batch. Those two comparisons can therefore favor a different direction from Eq. (1). For `B=1`, broadcasting alone leaves the intended difference unchanged.

[adadim/update/gptq_ada.py, L123–L135](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L123-L135) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        candidates = ['oc', 'ic'] if adaptive else ['oc']
        for dim in candidates :
            m.weight.data = w_quantize_func(m.weight.data, dim)
            out = block(x, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            loss = (org_out - out).float().pow(2).mean().item()  # float prevents overflow
            is_best = loss < best_error
            if is_best:
                best_error = loss
                best_dim = dim
            block.load_state_dict(org_sd)
        candidates = [str(best_dim)]
```

Both candidates use the same RTN helper as before ([adadim/update/gptq_ada.py, L65–L70](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L65-L70)). This reference issue concerns selection. The separate Hessian accumulator receives an output argument at [adadim/update/gptq_ada.py, L110–L115](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L110-L115), but forms its statistic from the input alone.

## 5. Apply GPTQ only in the selected direction

**Main body.** Section 3.3 ([p. 5](https://openreview.net/pdf?id=JzG7kSpjJk#page=5)) chooses the direction with RTN, then optionally applies GPTQ. The discussion following Table 2 ([p. 6](https://openreview.net/pdf?id=JzG7kSpjJk#page=6)) specifies static reordering for OC and reordering for IC. The one-element candidate list above implements this separation.

[adadim/update/gptq_ada.py, L137–L151](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L137-L151) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
        for dim in candidates:
            if dim == 'oc':
                gptq[n].fasterquant(
                    percdamp=.01, w_bit=w_bit, groupsize=q_config['q_group_size'], 
                    actorder='sx',
                    static_groups=True,
                    cfg=dim,
                )
            else: # ic
                gptq[n].fasterquant(
                    percdamp=.01, w_bit=w_bit, groupsize=q_config['q_group_size'], 
                    actorder='sx',
                    static_groups=False,
                    cfg=dim,
                )
```

The accumulator flattens each sequence, transposes it and updates a running second moment ([adadim/update/gptq.py, L19–L28](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L19-L28)). After `B` calls it contains `(2/B) Σ_b X_bᵀ X_b` for sequence matrices with token rows. Dead diagonal entries are replaced and their weight columns zeroed ([adadim/update/gptq.py, L128–L135](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L128-L135)). Both branches sort descending by the diagonal, add one percent of its mean to the diagonal and construct an upper Cholesky factor of the damped inverse ([adadim/update/gptq.py, L50–L66](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L50-L66)).

**OC.** The algorithm builds quantizers for consecutive original column groups before sorting ([adadim/update/gptq.py, L41–L49](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L41-L49)). Their asymmetric extrema include zero ([adadim/update/quant.py, L92–L128](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/quant.py#L92-L128)). The rearranged column is mapped back through the permutation to select its original grid.

[adadim/update/gptq.py, L95–L103](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L95-L103) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
                            else: # statically fetch precomputed quantizers
                                idx = i1 + i
                                if actorder:
                                    idx = perm[idx]
                                self.quantizer = groups[idx // groupsize]

                        q = quantize(w.unsqueeze(1), 
                                     self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                                     ).flatten()
```

**IC.** GPTQ still walks input columns in the same order. It quantizes the current error-corrected column vector by grouping its output entries.

[adadim/update/gptq.py, L81–L89](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L81-L89) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
                for i in range(count):
                    w = W1[:, i] # [oc]
                    d = Hinv1[i, i]
                    if cfg=='ic':
                        # per-col quant; per-ic quant
                        q = pseudo_quantize_tensor(w, n_bit=w_bit, 
                                                    q_group_size=groupsize,
                                                    vector_quant=True,
                                                    )
```

The vector helper adds a leading dimension, groups the entries and uses fresh asymmetric extrema ([adadim/update/quant.py, L13–L30](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/quant.py#L13-L30), [adadim/update/quant.py, L43–L60](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/quant.py#L43-L60)). This is the per-IC step. There is no second Hessian over output channels.

[adadim/update/gptq.py, L107–L110](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L107-L110) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
                    err1 = (w - q) / d
                    # [oc, ic_fp] -= [oc, 1] @ [1, ic_fp]
                    W1[:, i:] -= err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                    Err1[:, i] = err1
```

Within a 128-column block, the normalized rounding error updates the remaining columns. A matrix product propagates the accumulated errors to later blocks. The inverse permutation restores the original order ([adadim/update/gptq.py, L31–L38](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L31-L38), [adadim/update/gptq.py, L114–L125](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L114-L125)). This is the update discussed alongside Figure 6 ([p. 8](https://openreview.net/pdf?id=JzG7kSpjJk#page=8), [p. 9](https://openreview.net/pdf?id=JzG7kSpjJk#page=9)). The grouping changes the error vector, while both directions use the same propagation rule.

[adadim/update/gptq_ada.py, L155–L164](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L155-L164) · commit `49ee38e23729ea64d030064ab78bbf164788c534`

```python
            loss = (org_out - out).float().pow(2).mean().item()  # float prevents overflow
            is_best = loss < best_error
            if is_best:
                best_error = loss
                best_dim = dim
            sd[dim] = {k: v.cpu() for k, v in block.state_dict().items()}
            block.load_state_dict(org_sd)
            torch.cuda.empty_cache()
            gc.collect()
        block.load_state_dict(sd[best_dim])
```

The second loss comparison does not provide an RTN fallback. The code stores the GPTQ state outside the improvement test and loads it under the single selected direction. The RTN search had restored the pretrial weights after each score.

## 6. Separate the evaluated model from the proposed kernel

The RTN runner returns the modified model ([adadim/quantize/rtn_ada.py, L179–L184](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/quantize/rtn_ada.py#L179-L184)). GPTQ casts the reconstructed matrix back to the layer's original dtype and returns the model ([adadim/update/gptq.py, L145–L147](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq.py#L145-L147), [adadim/update/gptq_ada.py, L259–L269](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/update/gptq_ada.py#L259-L269)). Section 4.5 ([p. 8](https://openreview.net/pdf?id=JzG7kSpjJk#page=8), [p. 9](https://openreview.net/pdf?id=JzG7kSpjJk#page=9)) discusses an IC lookup-table kernel that incorporates scales during table construction. The traced evaluation passes decoded dense weights to the original model. These entry points do not export packed codes, direction metadata or a reloadable lookup-table kernel.

The evaluator dispatches that model and expands CSR to PIQA, HellaSwag, WinoGrande and ARC-Easy ([adadim/utils/evals.py, L37–L56](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/evals.py#L37-L56)). The default harness call uses zero demonstrations and averages raw accuracies ([adadim/utils/evals.py, L58–L85](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/evals.py#L58-L85), [adadim/utils/lm_eval_adaptor.py, L99–L109](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/lm_eval_adaptor.py#L99-L109)). MMLU requests five demonstrations per subject, reads the last position's option scores and pools correct answers by question count ([adadim/utils/eval_mmlu.py, L190–L214](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/eval_mmlu.py#L190-L214), [adadim/utils/eval_mmlu.py, L105–L135](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/eval_mmlu.py#L105-L135), [adadim/utils/eval_mmlu.py, L165–L185](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/eval_mmlu.py#L165-L185)). For the shipped model string, the literal `"v2"` test assigns a 2,048-token cap. Longer prompts retain only their last 2,047 tokens ([adadim/utils/eval_mmlu.py, L76–L87](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/eval_mmlu.py#L76-L87)). The result path receives a JSON report ([adadim/utils/evals.py, L90–L98](https://github.com/johnheo/adadim-llm/blob/49ee38e23729ea64d030064ab78bbf164788c534/adadim/utils/evals.py#L90-L98)).

**Verification limits.** The grouping, hook shapes and update order were traced statically. No downloaded code, checkpoint, CUDA kernel or benchmark was executed. The realized batch size, selected directions, effect of broadcasting on scores and packed inference performance remain unverified.
