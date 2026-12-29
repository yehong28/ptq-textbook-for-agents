# DepthQuant | What the exact bit budget actually fixes

**Zikang Zhu, Weikang Meng and Zheng Zhang** (attribution from [README.md, L80–L86](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/README.md#L80-L86)). *DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation*, ICLR 2027 submission. [Manuscript](https://openreview.net/pdf?id=hYEPYy0e8d) · [Archived text](https://openreview.net/pdf?id=hYEPYy0e8d) · [Pinned source](https://github.com/ZikangZhu-02/DepthQuant/tree/11a381594e39a7a381bb60759d5839c84a191c6d)

A small error in one projection can have a large effect after the next Transformer block. DepthQuant estimates that effect to allocate bits within a block. It then measures the output distribution of the whole model with just one block quantized, trades bits across blocks, and finally reconstructs the weights. Each stage uses a different error measure.

**Source boundary.** The checkout is `ptq/codebases/git-clones/ZikangZhu-02/DepthQuant/11a381594e39a7a381bb60759d5839c84a191c6d` at commit `11a381594e39a7a381bb60759d5839c84a191c6d`. This trace follows the README's single-GPU Qwen2.5-7B example at an average of three bits ([README.md, L37–L48](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/README.md#L37-L48)). It also checks the two-bit branch because the admissible bit widths and range search both change there.

## 1. Identify the units being charged and the samples used to price them

**Main body.** Section 3.1, Eqs. (1)–(4) ([p. 4](https://openreview.net/pdf?id=hYEPYy0e8d#page=4)), assigns one width to a contiguous group of input columns across all output rows. Section 4.1 ([p. 7](https://openreview.net/pdf?id=hYEPYy0e8d#page=7)) sets the group size to 128, uses eight shared probes and excludes scale and zero-point overhead from the budget.

The shell command `quantize` invokes all three stages. The separate `reconstruct` command invokes the Python stage named `quantize` ([scripts/run.sh, L53–L61](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/scripts/run.sh#L53-L61)). The Python entry loads the model in BF16 with eager attention, disables caching, and checks the model and tokenizer against the saved data bundle ([depthquant/run.py, L27–L56](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/run.py#L27-L56), [depthquant/run.py, L78–L85](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/run.py#L78-L85)). The default depth is two, spanning the source block and the following block.

[depthquant/pipeline.py, L18–L22](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L18-L22) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
def arguments(model, config):
    bits = candidate_bits(config['average_bit'])
    return SimpleNamespace(model=model, groupsize=config['group_size'],
        vjp_window_size=config['depth'], vjp_samples=config['probes'], percdamp=.01,
        candidate_bits=bits, refined_bits=(1,2) if config['average_bit']==2 else tuple(bits))
```

The three-bit and 2.5-bit settings admit widths 2, 3 and 4. Two-bit average admits widths 1, 2 and 3 ([depthquant/io.py, L58–L66](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/io.py#L58-L66)). Only linear modules inside decoder blocks contribute. A short final group is charged for its actual number of columns ([depthquant/scoring.py, L60–L62](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L60-L62), [depthquant/scoring.py, L140–L150](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L140-L150)). For example, adding a bit to 128 columns in a 4,096-row projection costs 524,288 parameter bits. A 512-row projection costs one eighth as much for the same change.

**Appendix E detail.** The 128 WikiText-2 training windows of length 2,048 feed both scoring and GPTQ statistics. Pricing additionally uses 96 sequences of length 512 ([p. 21](https://openreview.net/pdf?id=hYEPYy0e8d#page=21)). The preparer samples separate pools with seeds 0 and 20260804 and constructs two sets of 48 accepted sequences ([depthquant/prepare_data.py, L48–L58](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/prepare_data.py#L48-L58), [depthquant/prepare_data.py, L70–L92](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/prepare_data.py#L70-L92)).

[depthquant/prepare_data.py, L26–L35](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/prepare_data.py#L26-L35) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
def select_kl(calibration, pool, samples=48, audit_length=64):
    source = set().union(*(window_hashes(value, audit_length) for value in calibration))
    seen, accepted, indices = set(), [], []
    for index, value in enumerate(pool):
        hashes = window_hashes(value, audit_length)
        if hashes & (source | seen):
            continue
        accepted.append(value)
        indices.append(index)
        seen.update(hashes)
```

The test rejects any KL candidate sharing a 64-token window with the calibration set or with a previously accepted KL sequence. This is a content-overlap check at a particular length. Shorter overlaps can pass. For a supplied bundle the reader separately rejects exact duplicate tensors ([depthquant/io.py, L36–L55](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/io.py#L36-L55)).

## 2. Share a backward pass across all candidate groups

**Main body.** Section 3.2, Eqs. (5)–(9) and Lemma 1 ([p. 5](https://openreview.net/pdf?id=hYEPYy0e8d#page=5)), estimates the squared norm of the **linearized** response $Ju$ at the measurement endpoint. Section 3.5 ([p. 7](https://openreview.net/pdf?id=hYEPYy0e8d#page=7)) specifies asymmetric round-to-nearest for the probe intervention.

The code fits a separate affine scale and rounded zero point per output row of the current group. It extends the observed interval to include zero and floors the scale at $10^{-8}$ ([depthquant/scoring.py, L65–L73](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L65-L73)). Those details matter for a one-sided row.

[depthquant/scoring.py, L82–L85](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L82-L85) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
    block = weight[:, start:end].float()
    qblock = _rtn(block, bit)
    delta = (qblock - block).to(device=inp.device, dtype=inp.dtype)
    return F.linear(inp[..., start:end], delta)
```

The linear call forms $u=X_g(\widehat W_g-W_g)^\top$. Its input is the activation captured at that particular module. The weights are probed independently, without GPTQ compensation. Forward hooks retain each source module's differentiable output and detach its input ([depthquant/scoring.py, L88–L102](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L88-L102)).

[depthquant/scoring.py, L104–L114](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L104-L114) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
            y = hidden.detach().requires_grad_(True)
            for i in range(start, stop):
                y = forward_transformer_layer(layers[i].to(device), y, kwargs, model=model)[0]
                if i == start:
                    next_hidden = y.detach()
            if tail:
                y = apply_tail_output_head(args.model, model, y, device)
            for probe in range(args.vjp_samples):
                z = torch.empty_like(y).bernoulli_(0.5).mul_(2).sub_(1)
                grads = torch.autograd.grad((y * z).sum(), [outputs[n] for n in modules],
                                            retain_graph=probe + 1 < args.vjp_samples)
```

For a complete two-block window the endpoint is the next block's output. The last block instead reaches the final normalization and language head ([depthquant/scoring.py, L12–L15](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L12-L15), [depthquant/modelutils.py, L8–L17](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/modelutils.py#L8-L17)). Saving `next_hidden` after the source block advances the next window by exactly one block. All candidate groups see the same endpoint sign vector for a given draw.

[depthquant/scoring.py, L118–L124](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L118-L124) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
                    energy = sums[start, name]
                    for group in range(len(energy)):
                        for col, bit in enumerate(bits):
                            delta = module_block_output_delta(
                                modules[name], inputs[name], bit, group, args.groupsize)
                            energy[group, col] += probe_inner_product(grad, delta).square()
        return next_hidden
```

The vector–Jacobian product gives $J^\top z$. Its inner product with $u$ is summed in FP32 over the full tensor, converted to FP64 and then squared ([depthquant/scoring.py, L8–L10](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L8-L10)). With default inputs each candidate's accumulated energy is divided by $128\times8=1,024$ ([depthquant/scoring.py, L152–L164](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/scoring.py#L152-L164)). The expectation statement in Lemma 1 concerns this first-order energy. The estimate does not directly measure a candidate's nonlinear output KL divergence.

## 3. Check whether every budget state belongs to one nested path

**Main body.** Section 3.2 ([p. 5](https://openreview.net/pdf?id=hYEPYy0e8d#page=5)) describes one target-independent sequence of upgrades per layer. It says later states retain every earlier change. Equation (10) ([p. 6](https://openreview.net/pdf?id=hYEPYy0e8d#page=6)) admits requests within 0.10 bit of the target and preserves the Stage-1 map.

[depthquant/pipeline.py, L35–L43](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L35-L43) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
    by_layer = {i:[row for row in items if row['layer_idx']==i] for i in range(len(model.model.layers))}
    budgets = [round(config['average_bit'] + delta, 8) for delta in (-.10,-.05,0,.05,.10)]
    paths = {layer:build_layer_budget_points(rows, args.candidate_bits,
                [[row['costs'][bit] for bit in args.candidate_bits] for row in rows], budgets)
             for layer,rows in by_layer.items()}
    anchor = {layer:points[2]['module_map'] for layer,points in paths.items()}
    write_json(Path(output)/'scores.json', items)
    write_json(Path(output)/'paths.json', paths)
    write_json(Path(output)/'anchor.json', anchor)
```

The release uses five requested averages. The middle map is the anchor. Each request receives the same estimated cost table, but `build_layer_budget_points` calls the allocator afresh for each target ([depthquant/layer_kl_frontier.py, L36–L70](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_frontier.py#L36-L70)). The allocator starts from the lowest width and considers one-step upgrades.

[depthquant/allocation_utils.py, L43–L51](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/allocation_utils.py#L43-L51) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
            upgrade = bits[bits.index(bit) + 1]
            delta = weights[idx] * (upgrade - bit)
            distance = abs(target - (current + delta))
            if distance >= target - current:
                continue
            gain = _item_cost(item, bit) - _item_cost(item, upgrade)
            choice = (gain / delta, gain, -distance, idx, upgrade, current + delta)
            if best is None or choice > best:
                best = choice
```

Gain per parameter bit is the primary ordering key. An upgrade must also **strictly reduce the distance to the current request**. This filter depends on the budget. A high-ranked large upgrade can be skipped for one target and taken for another. An overshoot is allowed if it gets closer, and the loop stops once the count reaches or exceeds the target ([depthquant/allocation_utils.py, L26–L38](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/allocation_utils.py#L26-L38), [depthquant/allocation_utils.py, L52–L56](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/allocation_utils.py#L52-L56)).

**Independent example.** Suppose groups contain 8, 1 and 1 weights, widths range from 2 to 4, and the large group's first upgrade has the highest gain per bit. The initial count is 20. At a request of 2.40, moving directly to 28 ties the current distance to 24 and is skipped. The two small groups can each reach four bits, giving widths $(2,4,4)$. At 2.50, moving to 28 improves the distance to 25 and ends the loop with $(3,2,2)$. This is a counterexample to guaranteed nesting for the released rule. It does not establish how often such reversals occur on the reported models.

## 4. Price each layer against the same teacher

**Main body.** Section 3.3, Eq. (11) ([p. 6](https://openreview.net/pdf?id=hYEPYy0e8d#page=6)), measures $\mathrm{KL}(p_{\rm FP}\Vert p_{\rm isolated})$ over valid next-token positions with one layer quantized at a time. Section 3.5 ([p. 7](https://openreview.net/pdf?id=hYEPYy0e8d#page=7)) assigns GPTQ to pricing and deployment.

The reference model processes both KL slices. The release saves its BF16 model outputs as FP16 logits on CPU ([depthquant/pipeline.py, L85–L101](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L85-L101)). It separately propagates the original calibration activations through each block, hooks each linear input, snapshots the GPTQ statistics and saves the original weights before trying any candidate ([depthquant/pipeline.py, L103–L125](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L103-L125)).

[depthquant/pipeline.py, L125–L128](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L125-L128) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
        originals = {name:module.weight.detach().cpu().clone() for name,module in modules.items()}
        points = paths[layer_index] if layer_index <= last_active else [paths[layer_index][2]]
        rows = [row for row in items if row['layer_idx']==layer_index]
        candidates = []
```

There is an additional restriction on redistribution. The last active index is the number of layers minus the window depth ([depthquant/pipeline.py, L102–L105](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L102-L105)). At depth two the final decoder block receives only its middle map, even if its other requested states yield distinct allocations. It still participates in scoring and final reconstruction.

For each candidate the quantizer receives a copy of the same statistics. It uses plain asymmetric GPTQ and verifies that the supplied width map survives reconstruction ([depthquant/backends.py, L6–L11](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/backends.py#L6-L11), [depthquant/pipeline.py, L144–L154](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L144-L154)). The model then runs on every KL sequence. The metric omits the final logit of each sequence ([depthquant/layer_kl_frontier.py, L82–L87](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_frontier.py#L82-L87)).

[depthquant/layer_kl_frontier.py, L89–L94](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_frontier.py#L89-L94) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
    for start in range(0, token_count, token_chunk_size):
        end = start + token_chunk_size
        p = F.log_softmax(teacher[start:end].float(), dim=-1)
        q = F.log_softmax(student[start:end].float(), dim=-1)
        kl_sum += (p.exp() * (p - q)).sum().item()
    return {"kl_sum": kl_sum, "token_count": token_count}
```

That is the teacher-to-student direction in Eq. (11). The stage accumulates 49,056 positions for the default $96\times511$ predictions. It records the achieved integer count alongside the requested precision. A `finally` block restores the original weights after each trial ([depthquant/pipeline.py, L155–L174](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L155-L174)). Consequently the next block is priced with an unquantized prefix.

## 5. Preserve the realized count in the dynamic program

**Main body.** Equation (12) ([p. 6](https://openreview.net/pdf?id=hYEPYy0e8d#page=6)) minimizes the sum of isolated layer costs at fixed Stage-1 count $B_1$. The distinction between $B_1$ and the nominal requested count in Eq. (4) matters whenever upgrades are indivisible.

The solver subtracts the minimum option cost in **bits** for each layer, then divides the remaining integer increments by their greatest common divisor ([depthquant/layer_kl_cross_layer.py, L15–L36](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_cross_layer.py#L15-L36)). A layer with one eligible state contributes a fixed count and a constant KL cost. Thus the implementation can keep it in the recurrence.

[depthquant/layer_kl_cross_layer.py, L46–L56](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_cross_layer.py#L46-L56) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
                units = previous_units + delta // budget_gcd
                cost = previous_cost + float(option["cost"])
                rank = previous_rank + (option_index,)
                current = new_states.get(units)
                if (
                    current is None
                    or cost < current[0] - _EPSILON
                    or (abs(cost - current[0]) <= _EPSILON and rank < current[1])
                ):
                    new_states[units] = (cost, rank)
                    parent_row[units] = (previous_units, option_index)
```

For each count the solver keeps the lowest sum of KL costs, breaking ties within $10^{-12}$ by option order. It raises an error above two million states. At completion it selects the nearest count and follows parent pointers ([depthquant/layer_kl_cross_layer.py, L5–L10](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_cross_layer.py#L5-L10), [depthquant/layer_kl_cross_layer.py, L57–L90](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/layer_kl_cross_layer.py#L57-L90)).

[depthquant/pipeline.py, L177–L183](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L177-L183) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
    target = parameter_bits(items,anchor)
    solution = solve_layer_multiple_choice(options,target)
    selected = {layer:options[layer][index]['map'] for layer,index in solution['selected_option_indices'].items()}
    if solution['budget_delta'] != 0 or parameter_bits(items,selected) != target:
        raise ValueError('Redistribution changed the total parameter-bit budget')
    write_json(output/'solution.json', solution)
    write_json(output/'map.json', selected)
```

Because every layer includes its anchor, an exact solution exists. Both allocation and checkpoint construction reject a changed total ([depthquant/run.py, L95–L106](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/run.py#L95-L106)). The guarantee is exact budget preservation and optimization of the additive cost over the supplied options, subject to numerical tie handling. It does not imply optimal joint divergence over all possible assignments.

## 6. Refit each grid after earlier groups have changed its weights

**Main body.** Section 3.4, Eq. (13) ([p. 6](https://openreview.net/pdf?id=hYEPYy0e8d#page=6)), varies a row's half-range by $\tau=0.50,0.525,\ldots,1.10$. Section 3.5 ([p. 7](https://openreview.net/pdf?id=hYEPYy0e8d#page=7)) fixes the map before the search. **Appendix E** ([p. 22](https://openreview.net/pdf?id=hYEPYy0e8d#page=22)) clarifies that each group receives the compensation from earlier groups.

Final reconstruction validates module names, group counts and allowed widths, then enables the range quantizer. It collects inputs for all projections of a block before replacing any of that block's weights ([depthquant/reconstruction.py, L9–L46](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/reconstruction.py#L9-L46)). The input Gram accumulator sums token cross-products with normalization by sequence count, zeros weights for unobserved features, and damps the diagonal by 1% of its mean ([depthquant/mixed_bit_gptq.py, L34–L40](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L34-L40), [depthquant/mixed_bit_gptq.py, L69–L77](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L69-L77)). The upper Cholesky factor comes from the inverse of this damped matrix ([depthquant/mixed_bit_gptq.py, L91–L98](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L91-L98)).

[depthquant/mixed_bit_gptq.py, L100–L107](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L100-L107) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
        for i, group in enumerate(working.split(blocksize, dim=1)):
            start = i * blocksize
            end = start + group.size(1)
            self.quantizer.fit(group, bit_width=widths[i])
            grids.append((self.quantizer.scale, self.quantizer.zero))
            errors = _round_group(group, upper[start:end, start:end], self.quantizer)
            if end < target.size(1):
                working[:, end:].sub_(errors @ upper[start:end, end:])
```

The scale and zero point are fitted at entry to the current group. Within that group the quantizer rounds one column, divides its residual by the corresponding diagonal factor and corrects later columns ([depthquant/mixed_bit_gptq.py, L44–L54](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L44-L54)). The matrix update above carries the remaining correction into all later groups.

The search uses 25 candidates ordered by proximity to 1.0, with the smaller multiplier first for an equal distance. It skips W3 in the two-bit setting. The initial interval includes zero, and an all-zero row receives endpoints $[-1,1]$ ([depthquant/refinement.py, L9–L29](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/refinement.py#L9-L29), [depthquant/refinement.py, L35–L46](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/refinement.py#L35-L46)).

[depthquant/refinement.py, L53–L58](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/refinement.py#L53-L58) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
        for tau_milli in self.search_order_milli:
            tau = tau_milli / 1000.0
            candidate_min = torch.minimum(center - half_width * tau, zero_anchor)
            candidate_max = torch.maximum(center + half_width * tau, zero_anchor)
            candidate_scale = (candidate_max - candidate_min) / maxq
            candidate_zero = torch.round(-candidate_min / candidate_scale)
```

The candidate interval is forced to include zero again after shrinking or expanding it. For each candidate the implementation re-encodes and reconstructs the received weights ([depthquant/refinement.py, L59–L67](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/refinement.py#L59-L67)).

[depthquant/refinement.py, L68–L74](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/refinement.py#L68-L74) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
            candidate_cost = (
                (weight - quantized).abs().pow(self.norm).sum(dim=1, dtype=torch.float32)
            )
            improved = candidate_cost < best_cost
            best_cost = torch.where(improved, candidate_cost, best_cost)
            best_scale = torch.where(improved, candidate_scale, best_scale)
            best_zero = torch.where(improved, candidate_zero, best_zero)
```

The chosen loss is the sum of absolute errors raised to **2.4**. It does not use the inverse Hessian as a weight in this search. Strict improvement keeps the earlier multiplier on ties. These choices give a precise meaning to the main text's local reconstruction error.

## 7. Inspect the model actually evaluated

Once a whole block has been reconstructed, the code runs that modified block again to obtain the next block's inputs ([depthquant/reconstruction.py, L48–L61](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/reconstruction.py#L48-L61)). The final pass therefore sees the accumulated prefix errors that the isolated KL measurements intentionally excluded.

[depthquant/mixed_bit_gptq.py, L109–L112](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/mixed_bit_gptq.py#L109-L112) · commit `11a381594e39a7a381bb60759d5839c84a191c6d`

```python
        target.copy_(working)
        group_ids = torch.arange(target.size(1), dtype=torch.int32) // blocksize
        scales, zeros = (torch.cat(values, dim=1) for values in zip(*grids))
        return widths, scales, zeros, group_ids
```

The returned indices are column-to-group identifiers. The saved state contains scales, zero points, those group identifiers, bit widths and group size ([depthquant/reconstruction.py, L54–L56](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/reconstruction.py#L54-L56)). The integer codes for individual weights are absent from this tuple. The program writes the reconstructed values into the existing weight tensors and saves a standard sharded Hugging Face checkpoint ([depthquant/pipeline.py, L200–L215](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/pipeline.py#L200-L215)).

Evaluation loads that checkpoint in BF16. The Qwen perplexity path uses complete 2,048-token windows with shifted labels. The zero-shot aggregator takes the unweighted mean of six tasks, preferring normalized accuracy when available ([scripts/run.sh, L64–L75](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/scripts/run.sh#L64-L75), [depthquant/evaluate_ppl.py, L20–L40](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/evaluate_ppl.py#L20-L40), [depthquant/evaluate_ppl.py, L62–L78](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/evaluate_ppl.py#L62-L78), [depthquant/evaluate_zs.py, L10–L18](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/depthquant/evaluate_zs.py#L10-L18)). The average-bit number thus characterizes the allocation. It cannot be read as the file size or memory consumption of this evaluation model.

**Verification limits.** The executable expressions, paper equations and repository assertions were inspected statically. The small allocation counterexample and token counts are independent calculations. The bundled tests check budget equality, restoration, reload and diagnostic coverage ([tests/test_pipeline.py, L45–L75](https://github.com/ZikangZhu-02/DepthQuant/blob/11a381594e39a7a381bb60759d5839c84a191c6d/tests/test_pipeline.py#L45-L75)). No project code, tests, model or benchmark was executed.
