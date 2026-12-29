# MC-MoE | Which experts get more bits, and which run for a token?

**Wei Huang et al.** *Mixture Compressor for Mixture-of-Experts LLMs Gains More*, ICLR 2025. [Conference manuscript](https://openreview.net/pdf?id=hheFYjOsWO#page=1) · [Local manuscript text](https://openreview.net/pdf?id=hheFYjOsWO) · [Pinned source tree](https://github.com/Aaronhuang-778/MC-MoE/tree/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4). The local checkout is `ptq/codebases/MC-MoE`.

[§3.1, Eqs. (1)–(2) and Fig. 2, p. 4](https://openreview.net/pdf?id=hheFYjOsWO#page=4) separates two costs of a Mixtral block. All eight expert weight sets occupy space, but a token ordinarily visits only the two with highest routing scores. Pre-loading Mixed-Precision Quantization (PMQ) assigns a fixed width to each expert and reconstructs its weights. Online Dynamic Pruning (ODP) can suppress one of the two selected computations for particular tokens. Only the first decision survives in the packed weights. The second requires its own decoder wrapper.

## 1. Start from the supplied schedule or regenerate it

The documented compression command starts **after** the assignment problem. Its 20-bit filename denotes the sum of eight expert widths per layer, giving an expert mean of 2.5 bits before metadata. The explicit base width is two. The gate and attention use a separate four-bit setting ([README.md, L37–L48](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L37-L48), [scripts/quant.sh, L2–L12](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/scripts/quant.sh#L2-L12)).

[README.md, L45–L48](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L45-L48)

```bash
Model_Path="/mnt/models/mistralai/Mixtral-8x7B-v0.1"
Saving_Path="/mnt/models/mistralai/Mixtral-8x7B-v0.1-2.5b"
Precision_Path="./experts_mixture_bit_selection/experts_mixture_bitwidth_combination_20bit.pkl"
python main.py ${Model_Path} --wbits 2bit --attn_bits 4bit --dataset wikitext2 --groupsize 128 --eval_ppl --mixed_type mixed --precisions ${Precision_Path} --pack --save --saving_path ${Saving_Path}
```

A static reading of the dictionary and integer opcodes in the [pinned 20-bit schedule](https://raw.githubusercontent.com/Aaronhuang-778/MC-MoE/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/experts_mixture_bit_selection/experts_mixture_bitwidth_combination_20bit.pkl) gives `[2, 3, 3, 3, 2, 2, 3, 2]` for layer zero in expert index order. All 32 rows sum to 20. This checks the supplied assignment independently of how it was generated. The command reads that object and builds a separate loader for GPTQ ([main.py, L365–L397](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L365-L397)).

For regeneration, [§3.2.1, p. 5](https://openreview.net/pdf?id=hheFYjOsWO#page=5) and [§4, p. 7](https://openreview.net/pdf?id=hheFYjOsWO#page=7) use calibration sequences to estimate expert significance. The release requests C4 from the first local shard ([README.md, L99–L124](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L99-L124), [data/build.py, L12–L32](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/data/build.py#L12-L32)). The model is FP16, length capped at 2,048, with 128 samples and seed zero by default. Tokenized texts are concatenated and chunked, then the first 128 blocks retained ([awareness.py, L21–L26](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/awareness.py#L21-L26), [awareness.py, L50–L61](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/awareness.py#L50-L61), [data/build.py, L60–L90](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/data/build.py#L60-L90)). Two fresh model loads separate the routing statistics from the perturbation pass. Both override the parsed batch size with eight ([awareness.py, L86–L110](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/awareness.py#L86-L110)).

[awareness.py, L91–L96](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/awareness.py#L91-L96)

```python
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    batch_size = 8
    num_workers = 4
    calib_loader = build_calib_loader(args.calibration, tokenizer, model.seqlen,
                                    args.nsamples, batch_size, num_workers, args.seed)  
    model = layerwise_experts_weights_frequencies(model, calib_loader, args)
```

## 2. Count selections and accumulate probability mass

The paper defines a selection frequency φ and a routing-weight statistic w per expert. The first wrapper flattens batch and token axes, applies the gate, takes softmax across all experts and gathers the top two. The probability accumulator receives the **original** softmax values ([models/wrapper.py, L47–L67](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L47-L67)).

[models/wrapper.py, L59–L64](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L59-L64)

```python
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(
            routing_weights, self.model.top_k, dim=-1)
        
        expert_weights_sum = torch.zeros(self.num_experts, device=hidden_states.device)
        expert_weights_sum = expert_weights_sum.scatter_add(0, selected_experts.view(-1), routing_weights.view(-1))
```

A second scatter adds a one for every selected index. Only after both accumulators have been updated are the selected probabilities divided by their sum for the forward pass ([models/wrapper.py, L66–L76](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L66-L76)). A token whose top two probabilities sum to 0.5 contributes half a unit to the mass tally but two selections to the count tally. Its two outputs still receive weights summing to one.

The wrapper traverses all layers, stores both raw vectors on CPU and writes separate factor files ([expert_weight.py, L43–L57](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L43-L57), [expert_weight.py, L63–L85](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L63-L85)). With expert normalization enabled, the solver divides each vector by its own layer sum ([precision_solver.py, L23–L35](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L23-L35), [precision_solver.py, L78–L87](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L78-L87)). The paper uses a common token denominator. Either convention multiplies each factor by a layer-wide constant, leaving the within-layer ranking and exact local minimizer unchanged for positive denominators. Moving the top-two renormalization ahead of the scatter could change the relative influence of different tokens.

## 3. Perturb one expert at a time

[§3.2.2, Eq. (3), p. 5](https://openreview.net/pdf?id=hheFYjOsWO#page=5) introduces the output deviation ε for each expert and candidate precision. The second wrapper caches flattened inputs and the mixed expert output after the weighted scatter-add ([expert_weight.py, L91–L105](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L91-L105), [models/wrapper.py, L214–L240](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L214-L240)). It disables caching before replay and clones the chosen expert's three original projections ([models/wrapper.py, L242–L257](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L242-L257)).

[models/wrapper.py, L259–L262](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L259-L262)

```python
                    self.model.experts[expert_id].w1.weight.data = normal_quantize(w=self.model.experts[expert_id].w1.weight.data, blocksize=128, wbit=wbit)
                    self.model.experts[expert_id].w2.weight.data = normal_quantize(w=self.model.experts[expert_id].w2.weight.data, blocksize=128, wbit=wbit)
                    self.model.experts[expert_id].w3.weight.data = normal_quantize(w=self.model.experts[expert_id].w3.weight.data, blocksize=128, wbit=wbit)
                    for (hidden_states, final_hidden_states) in zip(self.cache_space.Xs, self.cache_space.Zs):
```

The trial changes all three matrices together. It uses groups of 128 columns, a scaled sign at one bit and row-wise affine min/max rounding at two or three bits ([utils/normal_quantizer.py, L4–L19](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/normal_quantizer.py#L4-L19), [utils/normal_quantizer.py, L49–L57](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/normal_quantizer.py#L49-L57), [utils/normal_quantizer.py, L73–L89](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/normal_quantizer.py#L73-L89)). At one bit, multiplying twice the mean absolute weight by a centered code of ±0.5 gives ±mean absolute weight.

[models/wrapper.py, L267–L275](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L267-L275)

```python
                        final_hidden_states_e, _ = self.forward(
                            hidden_states.unsqueeze(0))
                        # back to fp16
                        loss += torch.norm(final_hidden_states -
                                final_hidden_states_e.squeeze(0).to(torch.float64)).item()
                    self.model.experts[expert_id].w1.weight.data = w1.clone()
                    self.model.experts[expert_id].w2.weight.data = w2.clone()
                    self.model.experts[expert_id].w3.weight.data = w3.clone()
                    quant_loss[wbit] = loss
```

The computation compares the **whole local MoE output** on the same cached inputs, including the routing multiplier and the unmodified expert branch. It sums norms over cache entries after promotion to double precision. This differs from taking a single Frobenius norm of all concatenated entries, and it omits propagation through later blocks. Restoring the three clones after each candidate isolates that trial. The resulting dictionary is indexed by layer, expert and width ([expert_weight.py, L111–L129](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L111-L129)). This is a fast proxy for the later GPTQ fit.

## 4. Inspect the objective and feasible set separately

[Eq. (4), p. 6](https://openreview.net/pdf?id=hheFYjOsWO#page=6) minimizes the sum of selected costs φᵅwᵝεᵞ subject to a per-block budget. The parser provides `alpha=1`, `beta=1.5` and `gama=2`, and passes all three into the constructor ([precision_solver.py, L99–L123](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L99-L123)). The effective exponent of the perturbation is visible here.

[precision_solver.py, L41–L43](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L41-L43)

```python
                expert_significance = actnum_matrix[i][j] ** alpha * weight_matrix[i][j] ** beta
                for x in self.x_space:
                    j_loss_matrix[x] = expert_significance  * quant_loss_matrix[i][j][x] ** alpha * scale_factor
```

The release reuses `alpha`. Consequently the default cost is proportional to φw¹·⁵ε, with a common scale of 1,000. Varying `gama` alone leaves this expression fixed. Changing `alpha` alters both the frequency and the error terms.

[precision_solver.py, L52–L54](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L52-L54)

```python
        lp_content += " + ".join(f"1 x{i}_{1} + 2 x{i}_{2} + 3 x{i}_{3}" for i in range(1, self.num_experts + 1)) + f" <= {constrait}\n"
        lp_content += " + ".join(f"x{i}_{3}" for i in range(1, self.num_experts + 1)) + f" >= 1\n"
        lp_content += " + ".join(f"x{i}_{2}" for i in range(1, self.num_experts + 1)) + f" >= 1\n"
```

The last two constraints require at least one three-bit and one two-bit assignment. The binary declarations and one-hot constraint enforce one width per expert ([precision_solver.py, L55–L60](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L55-L60)). The first line allows spending **at most** the budget, while Eq. (4) specifies equality. Consistently lower cost at higher widths can make the bound tight, as in the supplied 20-bit file. Equality does not follow from this feasible set alone.

The script writes and solves a fresh LP for every layer and for budgets 12 through 20. It reads the final digit of each selected variable name, then zips the list against sequential expert IDs ([precision_solver.py, L62–L72](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L62-L72), [precision_solver.py, L89–L97](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L89-L97), [precision_solver.py, L124–L132](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L124-L132)). This assumes the solver enumerates selected variables in expert order. Neither the factor values nor the optimality of the supplied schedules can be inferred from the budget check.

## 5. Fit the weights in decoder order

The command uses WikiText-2 windows for this reconstruction step ([datautils.py, L22–L39](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/datautils.py#L22-L39), [datautils.py, L91–L104](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/datautils.py#L91-L104)). The release captures the first block's inputs and discovers linear modules recursively ([main.py, L60–L116](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L60-L116), [modelutils.py, L8–L17](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/modelutils.py#L8-L17)). Each layer has one set of jointly observed modules. The schedule supplies the indices labeled one or three. Every other expert stays at the base width ([main.py, L125–L128](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L125-L128), [main.py, L148–L156](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L148-L156)).

[main.py, L174–L180](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L174-L180)

```python
                    if name not in expert_modules:
                        gptq[name].quantizer.configure(args.attn_bits, perchannel=True, sym=args.sym, mse=False, pack=args.pack)
                        gptq[name].wbits = args.attn_bits
                    else:
                        if name[:-3] in high_bit_experts:
                            gptq[name].quantizer.configure(args.wbits+1, perchannel=True, sym=args.sym, mse=False, pack=args.pack)
                            gptq[name].wbits = args.wbits+1
```

The explicit list contains the 24 expert projections. Stripping the final three characters removes `.w1`, `.w2` or `.w3`, so the three share an assignment. Low experts receive base minus one. A discovered gate linear falls outside that list, receiving the attention setting as specified after Eq. (4) ([main.py, L21–L46](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L21-L46), [main.py, L181–L186](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L181-L186)). Interpreting the labels as offsets only reproduces their numerical widths when the base is two.

Forward hooks gather each projection's own inputs before any projection in that block is replaced ([main.py, L188–L201](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L188-L201)). The curvature proxy is twice the running input Gram matrix scaled by the running sample count ([gptq.py, L36–L58](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L36-L58)). The active `fasterquant` delegates to `static_fasterquant`. With activation ordering off, it zeros dead columns and factors the inverse after adding 1% of the mean diagonal to the diagonal ([main.py, L269–L285](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L269-L285), [main.py, L304–L312](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L304-L312), [gptq.py, L104–L126](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L104-L126), [gptq.py, L208–L209](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L208-L209)).

Group boundaries trigger another parameter fit ([gptq.py, L143–L154](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L143-L154)). The multibit branch tests common multipliers from 0.9 to 1.1 around the row extrema, recomputes a floating offset and selects by row-wise sum of absolute errors to power 2.4. This search runs even with `mse=False` ([utils/quantizer_moe.py, L88–L114](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/quantizer_moe.py#L88-L114), [utils/quantizer_moe.py, L158–L204](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/quantizer_moe.py#L158-L204)). In packed mode the internal quantizer returns codes, allowing the fitting loop to reconstruct the weights once for scoring.

[utils/quantizer_moe.py, L187–L196](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/quantizer_moe.py#L187-L196)

```python
                scale1 = (xmax1 - xmin1) / maxq
                # zero1 = torch.round(-xmin1 / scale1) if not self.sym else zero
                zero1 = -xmin1 / scale1

                w_q = self._quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), maxq)
                w_q = scale1.unsqueeze(1) * (w_q - zero1.unsqueeze(1))

                w_q -= w
                w_q.abs_()
                w_q.pow_(self.norm)
```

For a column, `q_r` is the decoded weight and `d` the diagonal element of the upper Cholesky factor of the inverse. The packed path saves codes while computing the error in weight units ([gptq.py, L155–L164](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L155-L164)).

[gptq.py, L166–L172](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L166-L172)

```python
                Losses1[:, i] = (w - q_r)**2 / d**2
                err1 = (w - q_r) / d

                if self.wbits > 3:
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                
                Err1[:, i] = err1
```

[gptq.py, L174–L177](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L174-L177)

```python
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

This qualification matters for the GPTQ description in [§3.1, p. 4](https://openreview.net/pdf?id=hheFYjOsWO#page=4). A four-bit gate or attention projection compensates later columns within a block and later blocks. A one-, two- or three-bit expert accumulates errors and compensates only the later blocks. With 128-column blocks and 128-column groups, rounding one expert column cannot change the next column in the same group through this update. The following group can still see a corrected weight matrix.

## 6. Store the codes, replay the block, then reload

The quantizer writes the chosen representation into the original weight and returns concatenated scales and zeros ([gptq.py, L68–L71](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L68-L71), [gptq.py, L190–L206](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/gptq.py#L190-L206)). With `--pack` the driver then installs a `QLinear` for each projection. It replays the entire modified decoder block and swaps input/output buffers for the next block ([main.py, L204–L227](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L204-L227)). Thus an earlier layer's quantization can change which tokens a later expert sees.

[quant/QLinear.py, L550–L558](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L550-L558)

```python
        meta = {
            "nbits":weight_quant_params["nbits"],
            "group_size": weight_quant_params["group_size"],
            "shape": shape,
            "scale": scales,
            "zero": zeros,
            "axis": 1, # only support 1 now
            "packing": BIT_TO_PACKING[weight_quant_params["nbits"]],
        }
```

The packer reshapes by group, dispatches on the bit-specific format and associates metadata with the packed tensor ([quant/QLinear.py, L539–L548](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L539-L548), [quant/QLinear.py, L564–L576](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L564-L576)). The save path is formed by concatenating a model-specific suffix to the argument. The loader must point at the resulting directory, which differs from the literal demo string ([main.py, L410–L416](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L410-L416), [utils/pack.py, L35–L52](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/pack.py#L35-L52), [README.md, L64–L72](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L64-L72)). It reconstructs a `QLinear` when the module state contains `W_q` and otherwise transfers ordinary parameters in FP16 ([inference.py, L167–L206](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/inference.py#L167-L206)).

[quant/QLinear.py, L649–L651](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L649-L651)

```python
    def matmul(self, x: Tensor, transpose: bool = True) -> Tensor:
        weight = self.dequantize()
        return torch.matmul(x, weight.t() if (transpose) else weight)
```

The default PyTorch backend selects the backprop-capable wrapper around that multiplication ([quant/QLinear.py, L260–L269](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L260-L269), [quant/QLinear.py, L286–L311](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L286-L311), [quant/QLinear.py, L325–L337](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L325-L337), [quant/QLinear.py, L657–L658](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L657-L658)). The codes compress storage. This call reconstructs a matrix for multiplication, so the path alone does not establish native mixed-bit arithmetic.

## 7. Suppress the secondary route and protect selected tokens

The inference example installs ODP separately with `block_range=10` ([README.md, L67–L72](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L67-L72)). The replacement routine ranks a fixed vector of 32 pruning losses and installs a fixed threshold per layer, setting the low and high protection fractions to zero and 0.02 ([expert_weight.py, L15–L39](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L15-L39)). The ten eligible blocks are the ten lowest ranked by loss, independent of depth. [§3.3.1, Eq. (5), p. 6](https://openreview.net/pdf?id=hheFYjOsWO#page=6) describes a calibrated median ratio. The wrapper consumes constants and does not estimate medians on the new prompt. The arrays are specific to the 32-layer case.

[models/wrapper.py, L344–L349](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L344-L349)

```python
        if self.loss_index < self.block_range:
            # 2. use the input attention weights to lower the rank
            new_routing = torch.ones_like(routing_weights)

            mask_top1 = (routing_weights[:, 1] <  self.beta * routing_weights[:, 0])
            new_routing[mask_top1, 1] = 0
```

The comparison is equivalent to `w₁/w₀ < β` for a positive leading weight. The code zeros slot one and eventually renormalizes the surviving mass, retaining the larger score as described in the prose on [p. 7](https://openreview.net/pdf?id=hheFYjOsWO#page=7). The printed assignments in Eq. (5) reverse those slots.

[§3.3.2, Eq. (6), p. 7](https://openreview.net/pdf?id=hheFYjOsWO#page=7) multiplies a token's L1 magnitude by attention it receives from eligible positions. The decoder requests attention weights and passes them with the post-attention normalized states ([models/wrapper.py, L460–L475](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L460-L475)). The release applies protection only when sequence length exceeds one.

[models/wrapper.py, L351–L356](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L351-L356)

```python
            if sequence_length > 1:
                mean_tensor = torch.mean(self_attn_weights.squeeze(), dim=0)
                if len(mean_tensor.shape) == 2:
                    row, column = mean_tensor.shape
                    real_number = torch.arange(column, 0, -1).to(device=mean_tensor.device)
                    attention_scores = torch.sum(mean_tensor, dim=1) / real_number
```

For a single sequence with conventional attention shaped `[1, heads, queries, keys]`, squeezing and averaging heads leaves `[queries, keys]`. Summing dimension one then reduces **over keys**. A normalized row has sum close to one, so the descending denominator and token magnitude can dominate the ranking. Recovering attention received by a key under this layout would require summing over queries. The distinction depends on the actual attention layout, and the squeeze also makes this path sensitive to batch shape.

The implementation multiplies by the L1 norm, restores both routes on the top `floor(0.02 × length)` entries and renormalizes ([models/wrapper.py, L359–L372](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L359-L372)). Fewer than 50 prompt tokens therefore protect none. Single-token decoding still tests the ratio but bypasses the protection calculation. Finally, the same decisions modify the dispatch mask.

[models/wrapper.py, L382–L388](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L382-L388)

```python
        if self.loss_index < self.block_range:
            experts_tmp = expert_mask.clone()
            expert_mask[mask_top1, 1, :] = 0
            if sequence_length > 1:
                expert_mask[mask_all, :, :] = 0
                expert_mask[keep_all, :, :] = experts_tmp[keep_all, :, :]
        expert_mask = expert_mask.permute(2, 1, 0)
```

Only surviving token indices enter each expert, and the outputs accumulate by token ([models/wrapper.py, L390–L416](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L390-L416)). This is the step that can avoid expert work. It leaves the stored widths unchanged. The comparison establishes source behavior and the supplied schedule's integer totals. It does not establish a successful solver run, end-to-end reload, attention backend behavior or measured hardware savings.
