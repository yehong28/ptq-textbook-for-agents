# MxMoE | How do sensitivity and token traffic become a grouped GEMM?

**Haojie Duanmu et al.** *MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design*, ICML 2025. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf) · [Pinned source tree](https://github.com/cat538/MxMoE/tree/a2b034d276acb1371c3b41954b7c538d4cafa09b). The local checkout is `ptq/codebases/git-clones/cat538/MxMoE/a2b034d276acb1371c3b41954b7c538d4cafa09b`.

[§§3.1–3.2, Fig. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=3) identify two reasons to treat expert projections differently. Rounding one expert's gate matrix can disturb a block less than rounding its down matrix. Independently, the number of tokens visiting each expert determines the shape of its matrix multiplication. [§4.1, Fig. 3 and Eq. (3), p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=4) combine a calibration loss table, a routing trace and a device profile to choose precision and tile configurations under a weight budget. A code generator then specializes a grouped multiplication for the chosen formats.

## 1. Determine which artifacts the examples exchange

The README gives a series of examples for `qwen2_moe`. That name maps to a machine-local Qwen1.5-MoE-A2.7B directory ([project_config.py, L3–L14](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/project_config.py#L3-L14)). The trace command uses HumanEval-X, the calibration example uses round-to-nearest (RTN) for W4A4, and the solver requests a different set of inputs ([README.md, L52–L70](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/README.md#L52-L70)).

[README.md, L70–L70](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/README.md#L70-L70)

```bash
        python -m mxmoe.quant.bits_solver --model qwen2_moe --qtype gptq-had --wbits 5.0 --solve_mode layer --batch 8192 --filter_list w4a4_g-1_sym w8a8_g-1_sym
```

The requested solve is per layer, with an average weight budget of five bits, a token count of 8,192 and two candidate schemes, symmetric W4A4 and W8A8. The loss file map for `gptq-had` expects a file for each scheme under `calib/<model>/`. The calibration writer places files directly under `calib/` and includes the chosen method in the filename ([project_config.py, L50–L55](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/project_config.py#L50-L55), [mxmoe/quant/quant.py, L925–L936](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L925-L936)). The RTN example alone cannot populate this pair.

The solver defaults to a WikiText-2 trace under `wiki2/4096`, while the tracer writes under the selected dataset name ([mxmoe/quant/moe_tracer.py, L494–L506](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/moe_tracer.py#L494-L506), [mxmoe/quant/bits_solver.py, L680–L696](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L680-L696)). The default profile location is `calib/perf/performance_table.json` ([mxmoe/quant/bits_solver.py, L660–L669](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L660-L669)). The [profile shipped in the tree](https://raw.githubusercontent.com/cat538/MxMoE/a2b034d276acb1371c3b41954b7c538d4cafa09b/perf/performance_table.json) lives directly under `perf/` and includes entries for both schemes. These are separate examples whose paths and calibration methods must agree before a solve can take place.

## 2. Build a loss table by changing one projection at a time

[§4.2.1, Eqs. (5)–(6), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=5) models total distortion as an additive sum of isolated differences. The calibration parser defaults to linear granularity and 128 samples. The command constructs WikiText-2 inputs of length 4,096 with seed 42 and a 16-bit attention configuration ([mxmoe/quant/quant.py, L722–L731](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L722-L731), [mxmoe/quant/quant.py, L895–L916](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L895-L916)). Ordinary projection configs also default to 16-bit weights and activations ([mxmoe/kernels/qconfig.py, L5–L17](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/qconfig.py#L5-L17)).

[mxmoe/quant/quant.py, L217–L221](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L217-L221)

```python
        res = [deepcopy(qlayer_cfg) for _ in range(3)]
        res[0].experts[str(expert_id)].gate = qcfg
        res[1].experts[str(expert_id)].up = qcfg
        res[2].experts[str(expert_id)].down = qcfg
        return res
```

Each copy therefore perturbs just one of three feed-forward matrices in the chosen expert. Here `gate` is the gated feed-forward projection, distinct from the routing classifier. The layer-output path captures the first inputs, saves the current expert weights and computes reference outputs for every sequence before the perturbation loop ([mxmoe/quant/quant.py, L543–L569](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L543-L569)).

In the README calibration case, group size −1 spans the final axis. Each weight row and each input token gets a separate absolute maximum. Signed four-bit bounds are −7 and 7. The symmetric branch forms a scale from that maximum and rounds after clipping ([mxmoe/quant/quant.py, L61–L69](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L61-L69), [mxmoe/quant/quant.py, L77–L84](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L77-L84)). The quantizer immediately decodes for the Python model, both for weights and for activations supplied by a projection pre-hook ([mxmoe/quant/quant.py, L94–L106](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L94-L106), [mxmoe/quant/quant.py, L126–L130](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L126-L130), [mxmoe/quant/quant.py, L460–L461](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L460-L461), [mxmoe/quant/quant.py, L481–L504](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L481-L504)).

[mxmoe/quant/quant.py, L575–L580](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L575-L580)

```python
                            if self.pre_quantized_weight is not None:
                                substitue_moe_weights(self.model_id, self.ori_model, self.pre_quantized_weight, layer_idx, exp_id, qlinear_block)
                            else:
                                self.quant_model_weight_layer(self.ori_model, layer_idx, qlayer_cfg, attn_bits_alloc)
                            self.plug_act_quant_hook_layer(self.ori_model, layer_idx, qlayer_cfg, attn_bits_alloc)
                            for i in range(num_samples):
```

[mxmoe/quant/quant.py, L589–L594](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L589-L594)

```python
                            quant_err = torch.norm(quantized_outs-full_precision_outs).item()
                            expert_err.append(quant_err)

                            # 4. recover the FULL precision layer
                            substitue_moe_weights(self.model_id, self.ori_model, cpu_weights_copy, layer_idx, exp_id, qlinear_block)
                            for handle in self.act_quant_hooks: handle.remove()
```

The difference is between **decoder layer outputs** promoted to double precision across all samples, with the same layer inputs and only the chosen projection perturbed. The reduction is a single norm, so a projection reached by many tokens can contribute more even without explicit frequency weighting. Restoring the selected matrix and removing the hooks keeps trials isolated. The script saves the three errors in gate, up, down order and propagates the full-precision output to the next layer ([mxmoe/quant/quant.py, L572–L586](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L572-L586), [mxmoe/quant/quant.py, L596–L612](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L596-L612)). Adding these isolated norms in Eq. (5) leaves interactions between simultaneous changes unmodeled.

## 3. Turn routing frequencies into a runtime estimate

The Qwen tracer applies the router softmax, selects the model's top-k and conditionally normalizes the selected weights ([mxmoe/quant/moe_tracer.py, L79–L86](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/moe_tracer.py#L79-L86), [mxmoe/quant/moe_tracer.py, L116–L126](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/moe_tracer.py#L116-L126)). The underlying statistics distinguish selection counts from sums of selected probabilities.

[mxmoe/quant/moe_tracer.py, L152–L160](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/moe_tracer.py#L152-L160)

```python
            for j in range(num_samples):
                access_freq[j].scatter_add_(
                    0, self.topk_idx[layer_idx][j].view(-1), torch.ones(self.topk_idx[layer_idx][j].numel())
                )
                weights_sum[j].scatter_add_(
                    0, self.topk_idx[layer_idx][j].view(-1), self.topk_weight[layer_idx][j].view(-1)
                )
            self.access_freq.append(access_freq.mean(dim=0).round().int())
            self.weights_sum.append(weights_sum.mean(dim=0))
```

The saved record includes matrix dimensions, input length, shared-expert count and per-layer arrays ([mxmoe/quant/moe_tracer.py, L188–L210](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/moe_tracer.py#L188-L210)). The allocator reads `access_freq`, already rounded after averaging over samples. It multiplies by the ratio of the requested token count to the traced sequence length and truncates to integers ([mxmoe/quant/bits_solver.py, L545–L569](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L545-L569)). Thus a very rare route can become a zero-row problem. The aggregated shared expert receives the full token count and an expanded output width.

[mxmoe/quant/bits_solver.py, L571–L576](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L571-L576)

```python
        workloads.append([
            [ProblemShape(m,n,k),ProblemShape(m,n,k),ProblemShape(m,k,n)] for (m,n,k) in zip(Ms, Ns, Ks)
        ])
        expert_sizes.append([
            (n*k)/(N*K) for (n,k) in zip(Ns, Ks)
        ])
```

Gate and up receive identical shapes, while down exchanges the input and output widths. The size multiplier compares each projection's parameter count with a routed projection. A shared matrix with four times the width consumes four units of the memory budget.

[§4.2.2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=5) approximates makespan by summed tile time divided by streaming multiprocessor count. The release counts `ceil(M/BM) × ceil(N/BN)` output tiles ([mxmoe/quant/bits_solver.py, L103–L110](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L103-L110)). For this specific 8,192-token pair it proposes 256×128 output tiles, K depths 128 and 64 for W4A4 and W8A8 respectively, and either three or four stages ([mxmoe/quant/bits_solver.py, L495–L515](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L495-L515)). A Cartesian product is filtered for equal warp counts ([mxmoe/quant/bits_solver.py, L518–L522](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L518-L522), [mxmoe/kernels/compose_kernel.py, L69–L71](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L69-L71)).

[mxmoe/quant/bits_solver.py, L534–L541](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L534-L541)

```python
                if "a16" in qcfg:
                    perf_qcfg: dict[str, dict[str, float]] = performance_table[qcfg]["1"]
                else:
                    perf_qcfg: dict[str, dict[str, float]] = performance_table[qcfg]["3"]

                for k, tile_cfg in enumerate(tile_cfgs):
                    t = tile_cfg[j]
                    runtime_cost[e][i][j].append(perf_qcfg[t.__repr__()]["inc"] * w.num_tiles(t))
```

The weight-activation schemes both use profile subtable `"3"`. Each candidate's `inc` field is multiplied by the output tile count. No explicit division by SM count appears in this sum. On one fixed device a common positive multiplier on every runtime leaves the minimizer of Eq. (4) unchanged. It matters if interpreting the raw objective as elapsed time.

## 4. Solve the layer allocation and inspect the extra equality

The solver constructs an expert × projection × scheme array of loss coefficients ([mxmoe/quant/bits_solver.py, L221–L232](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L221-L232)). With `--exp_alloc` absent, it keeps all three entries and selects a scheme `x` and a tile combination `y`. The estimated time includes a product of the two binary indicators ([mxmoe/quant/bits_solver.py, L320–L333](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L320-L333)). The default sweep tries five weights `r` from zero through one, substituting a dummy runtime for pure loss minimization ([mxmoe/quant/bits_solver.py, L252–L259](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L252-L259), [mxmoe/quant/bits_solver.py, L719–L738](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L719-L738)).

[mxmoe/quant/bits_solver.py, L347–L353](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L347-L353)

```python
                model.addGenConstrLog(L_var, logL, name="logL_constraint")
                model.addGenConstrLog(T_var, logT, name="logT_constraint")
                # set obj as r * logL + (1 - r) * logT
                model.setObjective(
                    r * logL + (1 - r) * logT,
                    sense=gp.GRB.MINIMIZE
                )
```

For interior `r`, positive loss and time are bound to auxiliary variables with lower bounds of 10⁻⁶. Taking logs preserves the ordering of `LʳT¹⁻ʳ` for positive values and excludes exact zero costs. The endpoint cases use the direct expression ([mxmoe/quant/bits_solver.py, L335–L358](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L335-L358)). Although [Eq. (7), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=5) is described as an ILP, the implemented formulation uses binary products and logarithmic general constraints.

[mxmoe/quant/bits_solver.py, L361–L366](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L361-L366)

```python
            model.addConstr(
                gp.quicksum(
                    strategy_wbits[s] * x[e, n, s] * layer_expert_sizes[e]
                    for e in range(E) for n in range(N) for s in range(S)
                ) <= layer_wbits_bugdet, name="memory_budget"
            )
```

The two candidates cost four and eight weight bits per base unit. The Qwen budget is `5 × 64 × 3 = 960` units, including the fourfold shared expert. All W4 costs 768, so at most 48 base projection units can move to W8 ([mxmoe/quant/bits_solver.py, L581–L596](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L581-L596), [mxmoe/quant/bits_solver.py, L636–L644](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L636-L644)). The constraint counts weights. Activation precision affects the loss and runtime terms.

[mxmoe/quant/bits_solver.py, L378–L379](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L378-L379)

```python
            for e, s in itertools.product(range(E), range(S)):
                model.addConstr(x[e, 0, s] == x[e, 1, s], name=f"x_equal_for_E{e}_S{s}")
```

Beyond the one-hot constraints ([mxmoe/quant/bits_solver.py, L368–L372](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L368-L372)), the implementation **ties gate and up** for every scheme. The two measured losses still enter independently, but allocating either matrix to W8 forces the other to W8. Down remains free. This narrows the feasible set relative to the independent linear choices in Eq. (7) and enables a single wider gate/up multiplication.

## 5. Distinguish the precision map from the tile export

The best solution supplies per-layer strategies, loss and time. The precision writer maps projection IDs back to gate, up and down and stores bit-widths, group size and symmetry for both operands ([mxmoe/quant/bits_solver.py, L32–L53](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L32-L53), [mxmoe/quant/bits_solver.py, L413–L422](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L413-L422)).

[mxmoe/quant/bits_solver.py, L406–L410](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L406-L410)

```python
                    if x[e, n, s].X > 0.5:
                        selected_strategies[e][n] = strategies[s]
                    for t in range(num_tile_cfgs):
                        if y[e,n,s,t].X > 0.5:
                            selected_tile_config = tile_cfgs[t]
```

The tile assignment has a different lifetime. Every active `y` writes to the same local variable, including those for schemes whose `x` is zero. Only the last matching tuple survives per layer. The exporter turns it into a string via `__repr__` and writes a second JSON file ([mxmoe/quant/bits_solver.py, L25–L30](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L25-L30), [mxmoe/quant/bits_solver.py, L63–L69](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/bits_solver.py#L63-L69)). The solver permits local tile choices, but this file cannot reconstruct all of them.

The kernel driver forwards the JSON mapping unchanged to the generator ([run_mxmoe_gg.py, L97–L103](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/run_mxmoe_gg.py#L97-L103)). The consumer indexes it by **quantization scheme** and expects iterable tile candidates for the warp-count test ([mxmoe/kernels/compose_kernel.py, L80–L103](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L80-L103)). A layer-keyed dictionary of strings has a different schema. Passing the solver's literal tile file to the documented `--tile_config` option would fail at that lookup. The generator also has a separate mode that enumerates candidate tiles when no external map is supplied.

## 6. Apply the allocation to the language model

After allocation, [p. 6, opening paragraph](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=6) specifies randomized Hadamard processing, GPTQ weights and dynamic activation quantization. The release has a JSON path for this map, which removes the `LT` metadata and rebuilds projection configurations ([mxmoe/kernels/qconfig.py, L66–L80](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/qconfig.py#L66-L80), [mxmoe/quant/quant.py, L815–L827](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L815-L827)). The README evaluation command instead passes a single `--qstr` with `--method rtn-had`. This constructs a uniform configuration and uses RTN after rotation ([README.md, L73–L78](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/README.md#L73-L78), [mxmoe/quant/quant.py, L828–L845](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L828-L845)).

For the mixed GPTQ-Hadamard path, initialization rotates the model before weight fitting. It fuses layer norms, rotates embeddings, the head and attention and feed-forward projections. Additional online rotation hooks require the separate flag ([mxmoe/quant/quant.py, L262–L277](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L262-L277), [mxmoe/quant/rotation.py, L436–L459](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/rotation.py#L436-L459)). With supplied weight artifacts the model can substitute a precomputed matrix selected by width, group size and symmetry ([mxmoe/quant/quant.py, L395–L420](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L395-L420)). Otherwise the GPTQ branch defaults to 256 calibration inputs and 1% damping ([mxmoe/quant/quant.py, L228–L238](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L228-L238)).

[mxmoe/quant/quant.py, L446–L455](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L446-L455)

```python
                        for j in range(self.gptq_nsamples):
                            self.gptq_layer_state[j] = cur_layer(
                                self.gptq_layer_state[j].unsqueeze(0),
                                attention_mask=self.gptq_attention_mask,
                                position_ids=self.gptq_position_ids,
                                position_embeddings=self.gptq_pos_emb,
                            )[0]
                        handle.remove()
                        gptq.fasterquant(
                            percdamp=self.gptq_percdamp, groupsize=cfg.w_gsize, actorder=True, static_groups=True
```

This loop is nested inside the projection traversal ([mxmoe/quant/quant.py, L422–L444](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L422-L444)). Its stored calibration states are overwritten with the current layer output on each projection pass. Consequently later projection fits can receive inputs that have already passed through this same layer. That behavior is distinct from the stable reference inputs used to measure Eq. (6).

The fitter orders by curvature diagonal, uses the damped inverse factor, and compensates later columns both inside and outside a 128-column block ([mxmoe/quant/gptq.py, L179–L209](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/gptq.py#L179-L209), [mxmoe/quant/gptq.py, L214–L220](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/gptq.py#L214-L220), [mxmoe/quant/gptq.py, L236–L259](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/gptq.py#L236-L259)). The evaluation wrapper installs activation pre-hooks after fitting the weights in each layer ([mxmoe/quant/quant.py, L347–L359](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/quant/quant.py#L347-L359)). This produces a Python model with reconstructed tensors. The fused CUDA benchmark is a different consumer of the precision map.

## 7. Generate and dispatch the grouped multiplication

The two examples on [README.md, L80–L90](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/README.md#L80-L90) differ materially. Without a configuration or scheme string the driver selects FP16. With the allocation file it extracts the set of required schemes, builds a workload for the chosen layer and generates fused source before invoking CMake and a benchmark executable ([run_mxmoe_gg.py, L10–L28](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/run_mxmoe_gg.py#L10-L28), [run_mxmoe_gg.py, L51–L86](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/run_mxmoe_gg.py#L51-L86), [run_mxmoe_gg.py, L90–L121](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/run_mxmoe_gg.py#L90-L121)).

[mxmoe/kernels/gen_workload.py, L86–L89](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/gen_workload.py#L86-L89)

```python
        shapes = {"gate_up":[], "down": []}
        for exp_idx, freq in enumerate(prob):
            shapes["gate_up"].append({"shape": [int(freq * num_total_tokens * topk), N*2, K], **get_linear_block_qcfg(str(exp_idx), "gate")})
            shapes["down"].append({"shape": [int(freq * num_total_tokens * topk), K, N], **get_linear_block_qcfg(str(exp_idx), "down")})
```

The generator normalizes routed counts, multiplies by total tokens and top-k and combines gate/up into one problem of width `2N`. The shared expert is a special case. Both of its emitted problems read the gate setting, including down ([mxmoe/kernels/gen_workload.py, L92–L94](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/gen_workload.py#L92-L94)). If its fitted down precision differs, the benchmark would use a different scheme for that matrix.

[§4.3 and Fig. 4, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=6) call for equal warp counts, resource sharing and precision-aware scheduling. The generator computes separate maxima for the data and scale regions, then sums these maxima when setting launch memory ([mxmoe/kernels/compose_kernel.py, L118–L132](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L118-L132), [mxmoe/kernels/compose_kernel.py, L427–L436](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L427-L436)). It emits a branch per scheme, using the runtime bit widths, group size and symmetry to choose the tile coordinates and specialized operation ([mxmoe/kernels/compose_kernel.py, L135–L147](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L135-L147), [mxmoe/kernels/compose_kernel.py, L179–L213](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L179-L213)). Source generation produces declarations, registrations and one CUDA file per compatible combination ([mxmoe/kernels/compose_kernel.py, L532–L570](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L532-L570)).

[mxmoe/kernels/compose_kernel.py, L169–L177](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L169-L177)

```python
        auto visitor  = TileScheduler(problem_sizes, problem_count, problem_tiles_prefix_sum);
        auto tile_idx = blockIdx.x;
        auto cta_size = gridDim.x;

        while (true) {
            // get corresponding [tileA, tileB, tileC] offset
            auto problem_idx = visitor.get_problem_idx(tile_idx);
            // early exit if all problems are done
            if (problem_idx == -1) break;
```

[mxmoe/kernels/src/include/tile_scheduler.cuh, L45–L49](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/src/include/tile_scheduler.cuh#L45-L49)

```cpp
    auto problem_grid_shape = dim3(cu_cdiv(M, BM), cu_cdiv(N, BN), 1);

    if (problem_idx != 0) tile_idx -= problem_tiles_prefix_sum[problem_idx - 1];

    return dim3(tile_idx / problem_grid_shape.y, tile_idx % problem_grid_shape.y, 0);
```

The visitor scans cumulative tile counts for the containing problem, subtracts earlier tiles and converts the local index to a two-dimensional coordinate ([mxmoe/kernels/src/include/tile_scheduler.cuh, L25–L37](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/src/include/tile_scheduler.cuh#L25-L37)). Each CTA advances by the launch grid size ([mxmoe/kernels/compose_kernel.py, L187–L196](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/compose_kernel.py#L187-L196)). The paper describes prioritizing expensive tiles. The inspected workload generation and visitor use expert order, prefix counts and grid-stride traversal. They establish no explicit descending tile-cost priority.

[mxmoe/kernels/src/test.cu, L914–L917](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/src/test.cu#L914-L917)

```cpp
      std::generate(begin(input.h_As), end(input.h_As), [&dis, &rng]() { return TA(dis(rng)); });
      std::generate(begin(input.h_Bs), end(input.h_Bs), [&dis, &rng]() { return TB(dis(rng)); });
      std::fill(begin(input.h_Cs), end(input.h_Cs), TC(0));
      input.h_Refs = input.h_Cs;
```

The executable reads problem shapes, draws synthetic operands and constructs quantized inputs from them ([mxmoe/kernels/src/test.cu, L871–L895](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/src/test.cu#L871-L895), [mxmoe/kernels/src/test.cu, L923–L930](https://github.com/cat538/MxMoE/blob/a2b034d276acb1371c3b41954b7c538d4cafa09b/mxmoe/kernels/src/test.cu#L923-L930)). It exercises grouped operations at trace-derived shapes without consuming the calibrated model weights. The source establishes how the loss estimator, optimizer, evaluator and kernel driver relate. Missing local model and calibration artifacts, the tile-file schema mismatch and the separate synthetic benchmark prevent this inspection from verifying an end-to-end deployment or measured speedup.
