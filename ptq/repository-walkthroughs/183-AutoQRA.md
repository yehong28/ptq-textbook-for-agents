# AutoQRA | What evidence selects the bit-width and rank of a layer?

**Changhai Zhou et al.** *AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf) · [Pinned source tree](https://github.com/harrysyz99/autoqra/tree/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca). The local checkout is `ptq/codebases/git-clones/harrysyz99/autoqra/HEAD`.

[§3.1, Eqs. (1)–(3), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=4) allocates two variables to each transformer layer, its backbone precision `qₗ` and LoRA rank `rₗ`. Both consume memory. The objective is the validation metric **after fine-tuning** under a global byte cap. The paper first searches for a frontier of measured performance versus memory, then refines a preference-weighted operating point. The release calls these stages `phase2` and `phase3` because it counts the initial importance calculation separately ([autoqra/autoqra_runner.py, L1–L11](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L1-L11)).

The distinction between a proxy and a measured score is central here. The README example exercises the search mechanics using a numerical proxy. A separate shell requests downstream training. The two differ in how far they can follow the paper's procedure.

## 1. Resolve the example and read the importance inputs

The proxy recipe uses 36 layers, four precision choices, three ranks, a budget of four billion bytes and preference 0.6 ([README.md, L55–L65](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/README.md#L55-L65), [scripts/run_search.sh, L9–L19](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/scripts/run_search.sh#L9-L19)). The CLI defaults to seed 42, proxy scoring, a limit of half the layers at minimum precision and no average-bit target ([autoqra/cli.py, L20–L42](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/cli.py#L20-L42)). It forwards the search settings to the runner, which constructs an importance profile, an encoding and a memory calculator ([autoqra/cli.py, L46–L73](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/cli.py#L46-L73), [autoqra/autoqra_runner.py, L33–L49](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L33-L49)).

[scripts/run_search.sh, L10–L17](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/scripts/run_search.sh#L10-L17)

```bash
    --importance_json sensitivity/Qwen3-4B_dataset_wikitext2_n_sample_128_seqlen_2048.json \
    --num_layers 36 \
    --bits 2 3 4 8 \
    --ranks 4 8 16 \
    --budget_bytes 4e9 \
    --phase2_pop 40 \
    --phase2_generations 12 \
    --phase2_promote 6 \
```

[§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5) distinguishes sensitivity to perturbing the quantized backbone from the energy of parameter updates during fine-tuning. These signals guide proposals. The loader expects two dictionaries indexed by layer.

[autoqra/core/importance.py, L81–L88](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/importance.py#L81-L88)

```python
        bb_dict = payload.get("backbone_metric_per_layer", {})
        lr_dict = payload.get("lora_metric_per_layer", {})

        for i in range(num_layers):
            bb[i] = float(bb_dict.get(str(i), bb_dict.get(i, 0.0)))
            lr[i] = float(lr_dict.get(str(i), lr_dict.get(i, 0.0)))

        return cls(bb, lr, w_bb=w_bb, w_lr=w_lr)
```

The bundled file has a different structure.

[sensitivity/Qwen3-4B_dataset_wikitext2_n_sample_128_seqlen_2048.json, L2–L7](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/sensitivity/Qwen3-4B_dataset_wikitext2_n_sample_128_seqlen_2048.json#L2-L7)

```json
  "model_name": "Qwen3-4B",
  "dataset": "wikitext2",
  "loss": {
    "0.self_attn.q_proj": 0.030855201184749603,
    "0.self_attn.k_proj": 0.030935971066355705,
    "0.self_attn.v_proj": 0.03240351378917694,
```

Inspection of the pinned JSON shows just four top-level fields, `model_name`, `dataset`, `loss` and `time_elapsed`. The inner keys identify individual projections through layer 35 ([sensitivity/Qwen3-4B_dataset_wikitext2_n_sample_128_seqlen_2048.json, L250–L259](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/sensitivity/Qwen3-4B_dataset_wikitext2_n_sample_128_seqlen_2048.json#L250-L259)). This loader never aggregates the `loss` entries. Missing dictionaries default to empty mappings and missing layers to zero.

[autoqra/utils/numeric.py, L24–L28](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/utils/numeric.py#L24-L28)

```python
    vmin = float(np.min(x))
    vmax = float(np.max(x))
    if vmax == vmin:
        return np.zeros_like(x)
    return (x - vmin) / (vmax - vmin)
```

Both min-max normalized vectors are thus all zeros, as is their equally weighted average ([autoqra/core/importance.py, L49–L58](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/importance.py#L49-L58)). A file containing nonzero losses can therefore supply no signal to this command. This follows from the JSON and loader branch without running the search.

## 2. Account for bytes and initialize the population

[Eqs. (2) and (5), pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=4) count the quantized backbone, scale and zero-point metadata, and 16-bit trainable factors. For each layer, the code charges `Nq/8` for its weights, `2dr` for its adapter given `d` trainable coefficients per unit rank, and four bytes per 128-weight block rounded up ([autoqra/core/memory.py, L36–L44](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/memory.py#L36-L44), [autoqra/core/memory.py, L59–L85](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/memory.py#L59-L85), [autoqra/core/config.py, L42–L51](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/config.py#L42-L51)). What determines `N` and `d` matters as much as the formula.

[autoqra/core/memory.py, L46–L55](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/memory.py#L46-L55)

```python
        nl = cfg.num_layers
        if cfg.layer_param_bytes is None:
            self.layer_params = np.ones((nl,), dtype=np.float64) * 1e6
        else:
            self.layer_params = np.array(cfg.layer_param_bytes, dtype=np.float64)

        if cfg.lora_params_per_rank is None:
            self.lora_params_per_rank = np.ones((nl,), dtype=np.float64) * 1e5
        else:
            self.lora_params_per_rank = np.array(
```

The CLI initializes neither parameter-count array ([autoqra/cli.py, L49–L55](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/cli.py#L49-L55)). The active model therefore assumes one million weights and 100,000 adapter coefficients per rank in **each** layer. Even its most expensive allowed configuration costs only `36 × (1,000,000 + 3,200,000 + 7,813 × 4) = 152,325,072` bytes under this formula. This is independent arithmetic on the defaults. The four-billion-byte cap cannot bind for any search candidate. It does not verify the footprint of a Qwen3-4B model.

[Eq. (6), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5) describes a budget-aware prototype and perturbations. The active routine interpolates across each ladder's **numeric endpoints** and takes the nearest allowed value ([autoqra/core/config.py, L63–L87](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/config.py#L63-L87), [autoqra/search/operators.py, L95–L115](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L95-L115)).

[autoqra/search/operators.py, L119–L124](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L119-L124)

```python
    for l in range(len(I_q)):
        q_cont = enc.q_min + (enc.q_max - enc.q_min) * _shape(float(I_q[l]), tau_q)
        r_cont = enc.r_min + (enc.r_max - enc.r_min) * _shape(float(I_r[l]), tau_r)
        q.append(enc.round_Q(q_cont))
        r.append(enc.round_R(r_cont))
    return q, r
```

With the supplied JSON, every layer starts at two bits and rank four. The extra cap promotes the first 18 tied two-bit layers to the next higher level, three bits ([autoqra/search/phase2_evolution.py, L92–L114](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L92-L114)). The initial population consists of that prototype and variants with four random reassignment attempts. An over-budget perturbation can trigger another random change to a minimum value ([autoqra/search/phase2_evolution.py, L154–L176](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L154-L176), [autoqra/search/operators.py, L127–L154](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L127-L154)). This initialization has no deterministic greedy fill or final repair enforcing a tight budget.

## 3. Generate and repair offspring

[§3.2, Eqs. (7)–(9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5) prescribes adjacent edits sampled in proportion to sensitivity raised to `γ`, plus a coupled mutation that spends memory and compensates elsewhere. The repository defines a helper for this behavior ([autoqra/search/operators.py, L157–L195](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L157-L195)). The active generation loop imports other operators and calls the same neighbor generator for each parent ([autoqra/search/phase2_evolution.py, L34–L43](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L34-L43), [autoqra/search/phase2_evolution.py, L223–L236](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L223-L236)).

[autoqra/search/phase2_evolution.py, L227–L235](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L227-L235)

```python
            for pq, pr in population:
                for mq, mr in generate_k_nearest_atomic_neighbors(
                    pq, pr, self.enc, k=5
                ):
                    mq, mr = repair_to_budget(
                        mq, mr, self.enc, I_q, I_r, self.mem,
                        self.cfg.budget_bytes or float("inf"),
                    )
                    mq = self._enforce_lowbit_cap(mq)
```

The neighbor generator enumerates each valid one-step change to a bit or rank, removes duplicates, then samples up to five uniformly ([autoqra/search/neighbors.py, L49–L73](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/neighbors.py#L49-L73)). The advertised `gamma` and mutation toggles in the evolution signature do not weight that draw ([autoqra/search/phase2_evolution.py, L135–L150](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L135-L150)). The repair routine does implement the paper's score per byte saved. It tries each nearest lower bit level and each nearest lower rank, discards edits with no saving, then applies the lowest-cost option and repeats ([autoqra/search/operators.py, L40–L64](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L40-L64), [autoqra/search/operators.py, L71–L92](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L71-L92)).

[autoqra/search/operators.py, L65–L69](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/operators.py#L65-L69)

```python
                if delta > 0:
                    cost = (I_q[l] + epsilon) / delta
                    if cost < best_cost:
                        best_cost, best_layer = cost, l
                        best_type, best_new_val = "q", q_lower
```

If the budget remains infeasible at the minimum settings the helper breaks. The subsequent low-bit cap can also raise precision after repair. The supplied example's loose budget makes these branches immaterial to its byte limit. With actual layer counts and tighter limits they would affect whether the returned choice is feasible.

## 4. Score, promote and retain configurations

The paper's low- and high-fidelity scores correspond to increasing fine-tuning durations, with promotions continuing from earlier checkpoints ([§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5)). In the proxy route the low score is the mean of combined layer importance times mean normalized bit and rank. An optional average-bit bonus and an over-budget penalty are inactive for this shell ([autoqra/evaluation/proxy.py, L48–L52](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/proxy.py#L48-L52), [autoqra/evaluation/proxy.py, L61–L82](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/proxy.py#L61-L82)). It follows that every low score is zero for the supplied inputs.

[autoqra/search/phase2_evolution.py, L200–L207](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L200-L207)

```python
            plow, M = self.proxy.evaluate(q_loc, r, self.cfg.budget_bytes)
            rec = {"q": q_loc, "r": r, "plow": plow, "mem": M}
            if high_fid:
                phigh = float(plow + np.random.normal(scale=0.02))
                rec["phigh"] = phigh
                if use_surrogate_promotion:
                    self.sur.update(plow, phigh, M, q_loc, r, self.enc, I)
            return rec
```

The variable `phigh` is a proxy score plus Gaussian noise of standard deviation 0.02. Here the noise is the only source of variation in `phigh`. The same branch also handles the parser's `ptq` choice, since only `real_task` branches away ([autoqra/search/phase2_evolution.py, L190–L201](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L190-L201)). The first six initial candidates receive high scores. Later generations evaluate offspring at low fidelity, rank predicted scores, and promote six ([autoqra/search/phase2_evolution.py, L210–L215](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L210-L215), [autoqra/search/phase2_evolution.py, L239–L246](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L239-L246), [autoqra/search/phase2_evolution.py, L258–L282](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L258-L282)).

[Eq. (10), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=6) uses a Huber regressor on the low score, log memory and the full standardized ordinal vector. The implemented features are different.

[autoqra/surrogate/mlp.py, L109–L114](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L109-L114)

```python
        q_list, r_list = list(q), list(r)
        q_hist = [q_list.count(v) / len(q_list) for v in enc.Q]
        r_hist = [r_list.count(v) / len(r_list) for v in enc.R]
        q_cov = float(np.dot(I, np.array([enc.s_q(x) for x in q])) / len(q))
        r_cov = float(np.dot(I, np.array([enc.s_r(x) for x in r])) / len(r))
        return [plow, mem, q_cov, r_cov] + q_hist + r_hist
```

Raw memory, two weighted averages and bit and rank histograms reduce the feature vector to eleven entries including `plow` for these ladders. Layer permutations with the same histograms have identical features here because the importance vectors vanish and costs are uniform across layers. Until ten observations, prediction returns the low score. Later updates standardize the buffer and fit a two-hidden-layer GELU network with a validation split and early stopping ([autoqra/surrogate/mlp.py, L27–L42](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L27-L42), [autoqra/surrogate/mlp.py, L72–L81](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L72-L81), [autoqra/surrogate/mlp.py, L127–L149](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L127-L149), [autoqra/surrogate/mlp.py, L184–L209](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L184-L209)). The penalty sums parameter norms instead of squaring them as written in Eq. (10) ([autoqra/surrogate/mlp.py, L160–L167](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/surrogate/mlp.py#L160-L167)). Promoted proxy pairs enter once inside scoring and again in the caller ([autoqra/search/phase2_evolution.py, L202–L206](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L202-L206), [autoqra/search/phase2_evolution.py, L277–L291](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L277-L291)), so buffer length is not a count of distinct measurements.

Selection uses all accumulated records. Intermediate fronts use `phigh` where available and otherwise `plow`. The final sort restricts the set to records carrying `phigh` ([autoqra/search/phase2_evolution.py, L294–L325](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L294-L325), [autoqra/search/phase2_evolution.py, L361–L372](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L361-L372)). Feasibility outranks infeasibility. When both candidates are infeasible the code still uses two-objective dominance, while the manuscript prefers smaller constraint violation ([autoqra/core/pareto.py, L42–L54](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/pareto.py#L42-L54)). Crowding distance breaks ties on a partially included front ([autoqra/core/pareto.py, L96–L113](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/core/pareto.py#L96-L113)). The stopping check compares hypervolume three generations apart and requires nonnegative relative growth below 0.001, with a reference point recomputed from observed extrema ([autoqra/search/phase2_evolution.py, L140–L143](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L140-L143), [autoqra/search/phase2_evolution.py, L328–L358](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L328-L358)). The runner writes the final front and history to `phase2_pareto.json` ([autoqra/autoqra_runner.py, L70–L84](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L70-L84)).

## 5. Refine locally using expected improvement

[§3.3, Eqs. (11)–(13), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=6) fits a Gaussian process to scalarized high-fidelity observations. The runner only enters this stage with a preference and at least three frontier records. It initializes from the frontier alone, although the evolution object also returns the full high-score archive ([autoqra/autoqra_runner.py, L87–L114](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L87-L114), [autoqra/search/phase2_evolution.py, L361–L373](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L361-L373)). The scalarization matches [Eq. (4), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=5), using min-max bounds fixed at the original front.

[autoqra/search/phase3_bo.py, L112–L114](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L112-L114)

```python
        p_norm = (perf - perf_norm[0]) / max(perf_norm[1] - perf_norm[0], 1e-8)
        m_norm = (mem - mem_norm[0]) / max(mem_norm[1] - mem_norm[0], 1e-8)
        return alpha * p_norm - (1 - alpha) * m_norm
```

The GP uses a scaled Matérn kernel with `ν = 2.5`, white noise and normalized targets ([autoqra/search/phase3_bo.py, L75–L82](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L75-L82), [autoqra/search/phase3_bo.py, L119–L138](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L119-L138)). Its inputs concatenate normalized numeric bit values, numeric ranks and two importance-weighted averages ([autoqra/search/phase3_bo.py, L95–L101](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L95-L101)). Thus the 4-to-8-bit step is four times as large as 2-to-3 in this embedding. Both are one edit in the paper's ordinal distance.

[Eqs. (14)–(17), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=6) define repaired neighborhoods and choose the candidate maximizing expected improvement. The code draws at most five one-edit neighbors per current point, repairs each, checks memory, and includes the centers themselves ([autoqra/search/phase3_bo.py, L163–L185](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L163-L185)). Its expected improvement agrees with Eq. (16) for positive uncertainty above the numerical cutoff.

[autoqra/search/phase3_bo.py, L146–L155](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L146-L155)

```python
        ei = np.zeros_like(mu)
        mask = sigma > 1e-8
        if not np.any(mask):
            return ei
        z = np.zeros_like(mu)
        z[mask] = (mu[mask] - self.best_y) / sigma[mask]
        ei[mask] = sigma[mask] * (
            z[mask] * norm.cdf(z[mask]) + norm.pdf(z[mask])
        )
        return ei
```

[Eqs. (18)–(20), p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhou26bm/zhou26bm.pdf#page=7) adapt region radii according to measured improvement. The runner instead retains the original centers and appends improved proposals. Each iteration samples fresh one-step neighborhoods. It allows three iterations and stops below `10⁻⁴` expected improvement ([autoqra/autoqra_runner.py, L89–L101](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L89-L101), [autoqra/autoqra_runner.py, L112–L131](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L112-L131), [autoqra/search/phase3_bo.py, L187–L203](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase3_bo.py#L187-L203)). The score sent back to the GP is especially consequential.

[autoqra/autoqra_runner.py, L119–L123](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L119-L123)

```python
                proxy = ProxyEvaluator(self.cfg, self.imp, self.mem, self.enc)
                plow, M = proxy.evaluate(q_new, r_new, self.cfg.budget_bytes)
                phigh = float(plow + np.random.normal(scale=0.02))

                improved = bo.update(q_new, r_new, phigh, M)
```

This is unconditional within refinement, including after an evolutionary stage configured for real tasks. The JSON outputs contain selected bit and rank arrays, scores, memory and proposal history ([autoqra/autoqra_runner.py, L132–L158](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L132-L158)). They do not themselves supply a fine-tuned checkpoint or a measured validation score for the winner.

## 6. Follow the separate downstream evaluation route

The second shell requests `real_task` and a Qwen3-4B preset, a population of 20, six generations and three promotions ([scripts/run_search_real_task.sh, L10–L22](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/scripts/run_search_real_task.sh#L10-L22)). The parser accepts the preset, but the CLI never constructs or passes the required `real_eval_params` dictionary ([autoqra/cli.py, L27–L34](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/cli.py#L27-L34), [autoqra/cli.py, L57–L73](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/cli.py#L57-L73)). The runner defaults that parameter to `None` and forwards it unchanged ([autoqra/autoqra_runner.py, L33–L49](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L33-L49), [autoqra/autoqra_runner.py, L62–L72](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/autoqra_runner.py#L62-L72)). At the first real evaluation the constructor path indexes this missing mapping.

[autoqra/search/phase2_evolution.py, L116–L122](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L116-L122)

```python
    def _init_real_eval(self, real_eval_params: Dict) -> None:
        if self.real_eval is not None:
            return
        self.real_eval = RealTaskEvaluator(
            preset=real_eval_params["preset"],
            dataset=real_eval_params["dataset"],
            lf_sample_ratio=real_eval_params.get("lf_sample_ratio", 0.05),
```

The remaining entries require the dataset, evaluation task, shot count and output root ([autoqra/search/phase2_evolution.py, L123–L130](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L123-L130), [autoqra/search/phase2_evolution.py, L190–L198](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L190-L198)). Thus the shell alone cannot reach downstream fine-tuning at this revision. A separate problem remains if a caller supplies the mapping through Python. Initial high-fidelity records on the real route contain only `phigh`, yet the later expression `rec.get("phigh", rec["plow"])` evaluates the missing default eagerly before calling `get` ([autoqra/search/phase2_evolution.py, L197–L198](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L197-L198), [autoqra/search/phase2_evolution.py, L210–L215](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L210-L215), [autoqra/search/phase2_evolution.py, L297–L301](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/search/phase2_evolution.py#L297-L301)). Such an initial record would raise a key error during sorting.

The following steps describe the **component implementations** reachable with the missing inputs supplied. They establish how an individual allocation would be interpreted, independently of whether the complete search finishes.

1. **Choose data and training duration.** The evaluator defaults to 5% of the data for 0.1 epochs or 20% for 0.5 epochs. It uses separate cache keys and work directories for the two fidelities and launches a new training command ([autoqra/evaluation/real_task.py, L46–L57](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/real_task.py#L46-L57), [autoqra/evaluation/real_task.py, L117–L160](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/real_task.py#L117-L160)). The trainer calls `train()` without an earlier checkpoint ([autoqra/training/sft.py, L74–L88](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/sft.py#L74-L88)). These are separate runs. The paper describes continuation. The loader accepts Alpaca, takes a prefix of rows and copies token IDs to labels after padding and truncation ([autoqra/training/data.py, L9–L42](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/data.py#L9-L42)).
2. **Instantiate the chosen backbone.** The trainer loads the chosen preset, applies HQQ and attaches PEFT adapters ([autoqra/training/sft.py, L37–L58](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/sft.py#L37-L58)). For the per-layer vector, the helper visits four attention and three MLP projections per layer and uses groups of 128 ([autoqra/training/quantize.py, L21–L30](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/quantize.py#L21-L30), [autoqra/training/quantize.py, L43–L69](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/quantize.py#L43-L69)).

[autoqra/training/quantize.py, L56–L61](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/quantize.py#L56-L61)

```python
    if len(q_array) == num_layers:
        for layer_idx, bits in enumerate(q_array):
            if bits >= 8:
                continue
            layer = layers[layer_idx]
            qcfg = BaseQuantizeConfig(nbits=bits, group_size=128)
```

An eight-bit choice bypasses conversion on the FP16 base. The byte formula in the search still charges eight bits per backbone weight for that choice. A real candidate's stored tensors can therefore differ from its predicted storage even after parameter counts are supplied.

3. **Apply ranks and save.** A 36-entry rank vector sets one rank across each layer's target modules. The modal rank is the base, deviations receive module-specific rank and alpha entries, and alpha is twice rank ([autoqra/training/lora.py, L13–L19](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/lora.py#L13-L19), [autoqra/training/lora.py, L34–L50](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/lora.py#L34-L50), [autoqra/training/lora.py, L59–L77](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/lora.py#L59-L77)). The trainer saves the resulting adapter model and tokenizer. The evaluator reads peak allocated CUDA memory during training from the profile ([autoqra/training/sft.py, L81–L102](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/sft.py#L81-L102), [autoqra/evaluation/real_task.py, L162–L163](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/real_task.py#L162-L163)). This is a different quantity from Eq. (2)'s parameter and metadata footprint.
4. **Reload and evaluate.** The post-quantization step writes a manifest with the adapter path, allocation file and preset ([autoqra/training/post_quant.py, L20–L35](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/training/post_quant.py#L20-L35)). The evaluation script follows it to reconstruct the HQQ backbone and attach the saved PEFT adapter.

[autoqra/experiments/eval_tasks.py, L94–L101](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/experiments/eval_tasks.py#L94-L101)

```python
    if info_path.exists():
        info = json.loads(info_path.read_text())
        with open(info["qra_config"]) as f:
            qra = json.load(f)
        model_id = PRESETS.get(info["preset"], info["preset"])
        model = _reload_hqq_model(model_id, qra["q"])
        model = PeftModel.from_pretrained(model, info["adapter_dir"])
        model.eval()
```

The reloader again leaves choices of eight or more bits unchanged ([autoqra/experiments/eval_tasks.py, L56–L75](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/experiments/eval_tasks.py#L56-L75)). It wraps the model for a single requested task, writes results and lets the evaluator extract an accuracy-like metric ([autoqra/experiments/eval_tasks.py, L119–L130](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/experiments/eval_tasks.py#L119-L130), [autoqra/evaluation/real_task.py, L96–L105](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/real_task.py#L96-L105), [autoqra/evaluation/real_task.py, L179–L196](https://github.com/harrysyz99/autoqra/blob/66a5de5f2372695b2a3a6bed4e4c4b647d47f1ca/autoqra/evaluation/real_task.py#L179-L196)). These helpers explain the intended measurement path. The checked command and source do not establish a complete measured-only frontier or downstream validation of the selected configuration. No downloaded code, checkpoint or training task was executed.
