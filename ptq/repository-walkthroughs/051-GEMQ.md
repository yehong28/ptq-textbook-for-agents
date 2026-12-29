# GEMQ | How do experts in different layers compete for the same bit budget?

**Jianing Deng, Song Wang, Dongwei Wang, Zijie Liu, Tianlong Chen, Huanrui Yang and Jingtong Hu.** *GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE LLMs*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf) · [Pinned source tree](https://github.com/jndeng/GEMQ/tree/5eb2240cb46d9811bc9f79026100b46f62a7b642)

A common task-loss proxy lets every routed expert compete in one allocation problem. Each candidate is scored by perturbing one expert, measuring what changes **after routing**, and weighting those changes by sensitivity to language-model loss. GPTQ subsequently quantizes the model under the chosen assignment. The paper also adapts the routers and uses the adapted model to score a smaller budget.

**Execution path.** The trace follows Mixtral-8×7B in `ptq/codebases/git-clones/jndeng/GEMQ/5eb2240cb46d9811bc9f79026100b46f62a7b642`. The release separates statistics, allocation, quantization and generation. A supplied allocation can enter directly at quantization ([README.md, L52–L78](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/README.md#L52-L78)). The scripts specify a single 2.0-bit average, use mixed precision, and leave router fine-tuning off for Mixtral ([scripts/quantize_mixtral.sh, L20–L32](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L20-L32)). Consequently the stock run implements only part of the progressive recipe.

## 1. Obtain comparable sensitivities on the same text

**Main body.** [§3, Eqs. 3–5, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=3) replaces the weight-space loss Hessian with a diagonal Fisher approximation in output space. [§4.1, Eq. 6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=4) scores expert $e$ at width $b$ using the calibration expectation of $\sum_j g_j^2(\hat z_{eb,j}-z_j)^2$. Here $z$ is the aggregated MoE output and $g$ is the task-loss gradient. The conventional factor of one half in Eq. 4 drops out of the ranking.

**Released code.** The statistics script calls the same program twice, with seed zero and 128 sequences of length 2,048 from C4 as in [§5, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=5). The first invocation saves gradients, the second reads them and evaluates widths 1, 2 and 3 ([scripts/compute_stats_mixtral.sh, L5–L13](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/compute_stats_mixtral.sh#L5-L13), [scripts/compute_stats_mixtral.sh, L20–L29](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/compute_stats_mixtral.sh#L20-L29), [scripts/compute_stats_mixtral.sh, L35–L48](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/compute_stats_mixtral.sh#L35-L48)). Sampling shuffles documents in a local shard, takes up to sixteen times the desired block count, concatenates tokens within map batches and keeps the first 128 blocks in order ([gemq/utils/data_utils.py, L86–L110](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/data_utils.py#L86-L110), [gemq/utils/data_utils.py, L127–L165](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/data_utils.py#L127-L165), [gemq/utils/data_utils.py, L185–L198](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/data_utils.py#L185-L198)). The second pass checks the sample count, so matching the texts and order depends on replaying the same loader ([gemq/compute_model_stats.py, L269–L285](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L269-L285)).

The first pass uses training mode and registers a full backward hook on each **decoder layer** ([gemq/compute_model_stats.py, L514–L549](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L514-L549), [gemq/compute_model_stats.py, L209–L231](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L209-L231)). Each hook captures its first output gradient. The loss comes from passing the text as both input and labels.

[gemq/compute_model_stats.py, L235–L239](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L235-L239)

```python
    for data in tqdm(dataloader, desc="Computing gradients"):
        x = data[0].cuda()
        outputs = model(input_ids=x, labels=x)
        loss = outputs.loss
        loss.backward()
```

The captured tensors are stacked and saved by layer ([gemq/compute_model_stats.py, L245–L253](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L245-L253)). At a residual addition $y=x+z$, the derivative with respect to the MoE contribution $z$ equals the derivative with respect to $y$ when $x$ is fixed. This explains why an output hook after that addition supplies the needed gradient. The second pass runs in evaluation mode and records the MoE block's own input and aggregated output ([gemq/utils/model_utils.py, L183–L196](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L183-L196), [gemq/compute_model_stats.py, L25–L35](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L25-L35), [gemq/compute_model_stats.py, L349–L359](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L349-L359)).

## 2. Price an expert by changing all three of its matrices

**Main body.** [§3, Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=3) combines a token's selected experts using normalized routing scores. [§4.1, Eq. 6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=4) measures the change in this mixture. A token that does not select the perturbed expert contributes zero if its routing stays fixed.

**Released code.** Mixtral names each expert's three matrices `w1`, `w2` and `w3` ([gemq/utils/model_utils.py, L211–L219](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L211-L219), [gemq/utils/model_utils.py, L300–L307](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L300-L307)). Candidate perturbations use a cheaper round-to-nearest quantizer, even though the final weight fit uses GPTQ.

[gemq/compute_model_stats.py, L369–L373](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L369-L373)

```python
            for b in bit_cfg:
                quantizers[e][b] = {}
                for l, lname in enumerate(sublinear_names):
                    m = named_linears[f"{expert_name}.{lname}"]
                    quantizers[e][b][l] = MCMoeRTNWeightQuantizer(m.weight.data, nbits=b)
```

The quantizer clones each source tensor and works on groups of 128 columns. A one-bit group reconstructs the sign times its mean absolute weight. For the other widths a per-row affine grid includes zero and rounds the zero point ([gemq/quantizers/rtn.py, L73–L97](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/rtn.py#L73-L97), [gemq/quantizers/rtn.py, L128–L150](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/rtn.py#L128-L150), [gemq/quantizers/rtn.py, L154–L175](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/rtn.py#L154-L175)). For each candidate, all three weights are replaced together ([gemq/compute_model_stats.py, L376–L390](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L376-L390)). The whole MoE block runs again on the captured inputs.

[gemq/compute_model_stats.py, L395–L401](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L395-L401)

```python
                    weights = layer_sq_grads[j * fwd_bsz:(j + 1) * fwd_bsz]
                    quant_block_outs = moe_block(block_inps[j * fwd_bsz:(j + 1) * fwd_bsz])  # (bsz, seqlen, hidden_size)
                    # NOTE: for model that outputs a tuple
                    if isinstance(quant_block_outs, (list, tuple)):
                        quant_block_outs = quant_block_outs[0]
                    loss += (weights * (block_outs[j * fwd_bsz:(j + 1) * fwd_bsz].double() - quant_block_outs.double()).pow(2)).sum().item()
                layer_quant_loss[e][b] = loss
```

Squaring the gradient and perturbation separately in double precision implements the diagonal weighting. The sum over tokens, channels and batches differs from an expectation by a common factor for this fixed calibration set. Rerunning the mixture incorporates the routing weights, so an extra multiplier based on expert frequency would change the objective. The code restores the expert state before the next trial and passes the unperturbed decoder outputs onward. It saves a layer-by-expert-by-width table ([gemq/compute_model_stats.py, L404–L425](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L404-L425)).

## 3. Solve one binary program across the model

**Main body.** [§4.1, Eq. 7, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=4) minimizes total selected cost subject to exactly one width per expert and an upper bound on their sum. The accompanying text requires at least one high-bit expert per layer. [§5, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=6) defines the budget in bits per expert.

**Released code.** [scripts/allocate_mixtral.sh, L5–L21](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/allocate_mixtral.sh#L5-L21) sets `extra_constr="c2c3"` and selects HiGHS. The model descriptor gives 32 MoE layers, eight routed experts per layer and no shared experts ([gemq/utils/model_utils.py, L93–L100](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L93-L100)). Thus 2.0 bits per expert gives a budget of $32\times8\times2=512$ summed width units. The allocator has 768 binary choices. These units exclude attention weights, scales, zero points and packing overhead ([gemq/allocate_bits.py, L37–L69](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocate_bits.py#L37-L69), [gemq/allocation/ilp_solvers.py, L40–L76](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L40-L76)).

[gemq/allocation/ilp_solvers.py, L98–L100](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L98-L100)

```python
        budget_row = np.tile(np.asarray(self.x_space, dtype=np.float64), L * E)
        A_ub = sp.csr_matrix(budget_row.reshape(1, n))
        b_ub = np.array([float(total_bits)])
```

[gemq/allocation/ilp_solvers.py, L104–L108](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L104-L108) adds one equality per expert. The extra constraints are stronger than the main text's single high-bit requirement.

[gemq/allocation/ilp_solvers.py, L111–L112](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L111-L112)

```python
        if self.extra_constr == "c2c3":
            top_bits = sorted(self.x_space, reverse=True)[:2]
```

[gemq/allocation/ilp_solvers.py, L120–L126](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L120-L126)

```python
            for k in top_bits:
                ki = self.x_space.index(k)
                for li in range(L):
                    for j in range(E):
                        rows.append(r)
                        cols.append((li * E + j) * K + ki)
                    r += 1
```

Each width-layer pair gets its own lower bound of one ([gemq/allocation/ilp_solvers.py, L127–L135](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L127-L135)). With these candidates, every layer must have **at least one three-bit and at least one two-bit expert**. The solver sets binary bounds and integrality ([gemq/allocation/ilp_solvers.py, L137–L157](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L137-L157)), rounds the result, checks one choice per expert and decodes the indices into widths ([gemq/allocation/ilp_solvers.py, L198–L217](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L198-L217), [gemq/allocation/ilp_solvers.py, L247–L264](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocation/ilp_solvers.py#L247-L264)). The output path is constructed from the dataset, seed, budget, candidates and constraints ([gemq/allocate_bits.py, L72–L83](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocate_bits.py#L72-L83)). The supplied allocations were generated with Gurobi according to [README.md, L43–L47](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/README.md#L43-L47) and [README.md, L59–L63](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/README.md#L59-L63). An equally good HiGHS solution need not assign the same widths.

## 4. Fit the assigned weights on a second calibration set

**Main body.** [§3, Eq. 2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=3) uses GPTQ to minimize linear-output reconstruction error. [§5, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=5) and [the continuation on p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=6) specify four-bit attention and asymmetric groups of 128, with 128 WikiText-2 sequences of length 2,048 for quantization.

**Released code.** The script loads a C4-derived allocation but switches text to WikiText-2 ([scripts/quantize_mixtral.sh, L13–L23](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L13-L23), [gemq/utils/data_utils.py, L21–L39](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/data_utils.py#L21-L39), [gemq/utils/data_utils.py, L175–L183](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/data_utils.py#L175-L183)). The command chooses the MC-MoE GPTQ implementation and enables range search.

[scripts/quantize_mixtral.sh, L56–L60](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L56-L60)

```bash
bpe_int=$(printf "%.0f" "$bpe")
quant_args=(--quantizer "$quantizer" --expert_wbits "$bpe_int" --groupsize 128 --mse --reproduce_mcmoe)
if [[ "${mixed_prec}" == "true" ]]; then
    qtype="$(basename "$(dirname "$bit_cfg")")"
    quant_args+=(--mixed --bit_cfg "$bit_cfg")
```

The rounded scalar bit argument is superseded in mixed mode. The module classifier separates attention, routers and experts. All three expert matrices receive the same saved width ([gemq/utils/model_utils.py, L242–L250](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L242-L250), [gemq/utils/quant_utils.py, L24–L49](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/quant_utils.py#L24-L49)).

[gemq/utils/quant_utils.py, L44–L47](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/quant_utils.py#L44-L47)

```python
            elif mtype == LinearModuleType.EXPERT:
                if args.mixed:
                    expert_id = get_expert_id(name, args.model_name)
                    layer_bit_cfg[name] = expert_bit_cfg[i][expert_id]
```

The defaults give four bits to attention and sixteen to the gates, which are skipped. The script leaves block size 128 and damping 0.01 intact ([gemq/quantize.py, L333–L377](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L333-L377), [gemq/quantize.py, L150–L177](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L150-L177)). The main program loads the original model and calls GPTQ ([scripts/quantize_mixtral.sh, L111–L116](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L111-L116), [gemq/quantize.py, L443–L470](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L443-L470)). Within a decoder block, all selected linears first collect their inputs in one unquantized pass through that block ([gemq/quantize.py, L127–L138](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L127-L138), [gemq/quantize.py, L183–L199](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L183-L199)).

[gemq/quantizers/gptq.py, L47–L51](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L47-L51)

```python
        self.H *= self.nsamples / (self.nsamples + bsz)
        self.nsamples += bsz
        
        inp = math.sqrt(2. / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())  # (num_dim, num_dim)
```

This is an accumulated input Gram matrix normalized by batch counts. An expert receiving a two-dimensional tensor of routed tokens counts that invocation as one batch ([gemq/quantizers/gptq.py, L34–L45](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L34-L45)). The quantizer zeros dead weight columns, inserts ones on their Hessian diagonal, adds damping proportional to the mean diagonal, and obtains the upper Cholesky factor of the inverse ([gemq/quantizers/gptq.py, L136–L160](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L136-L160)).

The binary fit keeps the mean-absolute rule. Above one bit, the implementation permits fractional zero points and tries 101 range multipliers from 0.9 through 1.1. The `--mse` switch actually selects the sum of absolute errors raised to 2.4 per row ([gemq/quantizers/gptq.py, L57–L92](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L57-L92), [gemq/quantizers/gptq.py, L100–L120](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L100-L120)).

[gemq/quantizers/gptq.py, L93–L98](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L93-L98)

```python
                q = tmp_scales * (q - tmp_zeros)

                q -= x
                q.abs_()
                q.pow_(norm)
                err = torch.sum(q, 1)
```

At each group boundary the grid is refit on the current weights ([gemq/quantizers/gptq.py, L177–L192](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L177-L192)). The error update differs by bit width.

[gemq/quantizers/gptq.py, L197–L204](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L197-L204)

```python
                Q1[:, i] = q
                Losses1[:, i] = (w - qr) ** 2 / d ** 2
                err1 = (w - qr) / d
                
                if self.nbits > 3:
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))

                Err1[:, i] = err1
```

[gemq/quantizers/gptq.py, L206–L209](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L206-L209)

```python
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

Thus attention uses within-block compensation. One-, two- and three-bit experts skip that step, but their accumulated errors still update subsequent blocks. The model installs reconstructed weights and registers the group parameters. A second forward pass through the quantized block supplies the next block's inputs ([gemq/quantizers/gptq.py, L214–L229](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantizers/gptq.py#L214-L229), [gemq/quantize.py, L207–L223](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L207-L223), [gemq/quantize.py, L230–L252](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L230-L252)). This propagation differs from the independent perturbations used to build the allocation table.

## 5. Separate the optional router update from the progressive schedule

**Main body.** [§4.2, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=4) and [§4.3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=5) call for jointly tuning routers on the reconstructed model, then recomputing the next, smaller budget's coefficients around the preceding tuned model. The intent is to estimate perturbations near the new routing decisions.

**Released code.** The Mixtral setting in [scripts/quantize_mixtral.sh, L28–L32](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L28-L32) omits the flag and the `_RFT` suffix ([scripts/quantize_mixtral.sh, L65–L69](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L65-L69)). Other scripts enable it, including [scripts/quantize_olmoe.sh, L29–L31](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_olmoe.sh#L29-L31) and [scripts/quantize_deepseekv2.sh, L42–L44](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_deepseekv2.sh#L42-L44). When requested, [gemq/quantize.py, L473–L480](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L473-L480) calls the update after GPTQ and before packing. The model is converted to bfloat16, and the original calibration inputs are concatenated ([gemq/quantize.py, L43–L54](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L43-L54)). The helper gathers gate parameters from every layer ([gemq/utils/model_utils.py, L318–L332](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/model_utils.py#L318-L332)).

[gemq/quantize.py, L57–L61](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L57-L61)

```python
    router_params = get_router_params(model, args.model_name)  # NOTE: return a list of parameters
    for p in model.parameters():
        p.requires_grad = False
    for p in router_params:
        p.requires_grad = True
```

AdamW steps on full language-model loss using each input sequence as its own labels, independent of the masked targets returned by the WikiText loader.

[gemq/quantize.py, L80–L86](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L80-L86)

```python
            data = input_ids[idx: idx + args.rft_batch_size].to("cuda")  # (bsz, seqlen)
            outputs = model(input_ids=data, labels=data)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

One epoch, batch size one, learning rate and weight decay both $10^{-4}$ match [§5, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=6) ([gemq/quantize.py, L74–L79](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L74-L79), [gemq/quantize.py, L381–L400](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L381-L400)). The model dtype and cache setting are restored afterward ([gemq/quantize.py, L95–L111](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L95-L111)).

**Progressive coverage.** The statistics program takes a model path separately from the model identifier. Its loader uses `from_pretrained`, and [gemq/allocate_bits.py, L28–L34](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/allocate_bits.py#L28-L34) recognizes names containing `QTFT`. The supplied Mixtral script instead selects the original model and an empty statistics suffix ([scripts/compute_stats_mixtral.sh, L4–L13](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/compute_stats_mixtral.sh#L4-L13), [gemq/compute_model_stats.py, L520–L526](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/compute_model_stats.py#L520-L526)). The allocator handles one budget and the quantizer independently loads the original checkpoint. These entry points do not automatically carry a tuned model into a second allocation. File naming alone cannot establish a progressive history for any supplied pickle.

## 6. Recover the codes and use them during generation

**Main body.** [Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=3) defines inference as the normalized top-$K$ mixture. The packing and execution details below are release choices.

**Released code.** Saving is enabled with `real_quant=true` ([scripts/quantize_mixtral.sh, L44–L45](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L44-L45), [scripts/quantize_mixtral.sh, L76–L89](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/quantize_mixtral.sh#L76-L89)). Packing follows evaluation of the reconstructed model ([gemq/quantize.py, L483–L523](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L483-L523)). The exporter recovers integer codes from its current floating weights.

[gemq/utils/quant_utils.py, L144–L148](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/quant_utils.py#L144-L148)

```python
        if quant_weight:
            num_groups = scales.shape[0]
            Q = torch.round(
                W.view(num_groups, -1) / scales + zeros
            ).clamp(0, 2**nbits - 1)
```

It uses HQQ's packing function with group metadata, then prints the largest per-layer mean absolute reconstruction error. That diagnostic imposes no pass threshold ([gemq/utils/quant_utils.py, L65–L96](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/quant_utils.py#L65-L96), [gemq/utils/quant_utils.py, L153–L173](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/quant_utils.py#L153-L173)). The save and reload paths use HQQ in this mode ([gemq/quantize.py, L24–L35](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/quantize.py#L24-L35), [scripts/bench_generate_mixtral.sh, L4–L18](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/scripts/bench_generate_mixtral.sh#L4-L18), [gemq/benchmark_generate.py, L68–L110](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/benchmark_generate.py#L68-L110), [gemq/utils/hf_loading.py, L67–L78](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/utils/hf_loading.py#L67-L78)). The benchmark selects the unsuffixed Mixtral checkpoint and requests compilation. The inference patch unpacks weights, removes three-bit padding, repacks via GemLite and replaces the MoE blocks ([gemq/inference/patch.py, L20–L41](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/patch.py#L20-L41), [gemq/inference/patch.py, L57–L72](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/patch.py#L57-L72), [gemq/inference/patch.py, L91–L98](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/patch.py#L91-L98), [gemq/inference/patch.py, L165–L181](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/patch.py#L165-L181)).

Each fused block concatenates the expert tensors and retains bit widths and cumulative offsets ([gemq/inference/moe_block.py, L167–L213](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/moe_block.py#L167-L213)). Multi-token input loops over hit experts using grouped matrix multiplication ([gemq/inference/moe_block.py, L215–L267](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/moe_block.py#L215-L267)). With one token total, routing starts as follows.

[gemq/inference/moe_block.py, L280–L283](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/moe_block.py#L280-L283)

```python
        scores = self.gate(x) # [1, E]
        expert_weights = F.softmax(scores, dim=-1)
        expert_weights, expert_indices = torch.topk(expert_weights, self.top_k, dim=-1) # [1, A], [1, A]
        expert_weights /= expert_weights.sum(dim=-1, keepdim=True) # [1, A]
```

The kernels read each selected width, extract packed fields, evaluate both input projections and form the SiLU product before the down projection ([gemq/triton_kernels/fused_dequant_bmm.py, L55–L93](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/triton_kernels/fused_dequant_bmm.py#L55-L93), [gemq/triton_kernels/fused_dequant_bmm.py, L97–L114](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/triton_kernels/fused_dequant_bmm.py#L97-L114), [gemq/triton_kernels/fused_dequant_bmm.py, L227–L258](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/triton_kernels/fused_dequant_bmm.py#L227-L258)). The final weighted sum implements Eq. 1 ([gemq/inference/moe_block.py, L286–L309](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/inference/moe_block.py#L286-L309)). The Triton helper uses a multiply-add with an **additive** offset ([gemq/triton_kernels/utils.py, L193–L212](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/gemq/triton_kernels/utils.py#L193-L212)). For equality with the GPTQ formula $(q-z)s$, that offset must represent $-zs$. Conversion during GemLite packing is an external dependency ([pyproject.toml, L12–L19](https://github.com/jndeng/GEMQ/blob/5eb2240cb46d9811bc9f79026100b46f62a7b642/pyproject.toml#L12-L19)).

**Verification boundary.** The source trace and budget arithmetic do not certify an allocation pickle, the external packing convention, the provenance of any progressive checkpoint or numerical equality on hardware. No solver, training, model loading or kernel execution was performed.
