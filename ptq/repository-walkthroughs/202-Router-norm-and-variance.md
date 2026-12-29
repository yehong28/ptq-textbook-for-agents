# Router norm and variance | Which expert ranks first at a fixed bit budget?

**Mohammed Nowaz Rabbani Chowdhury et al.** *Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=yiMlVBAoQi#page=1) · [Local manuscript text](https://openreview.net/pdf?id=yiMlVBAoQi) · [Pinned source tree](https://github.com/nowazrabbani/moe_quantization/tree/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519). The local checkout is `ptq/codebases/git-clones/nowazrabbani/moe_quantization/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519`.

[§3.1, Eq. (1), p. 3](https://openreview.net/pdf?id=yiMlVBAoQi#page=3) assigns an input-dependent gate to each expert. [§3.3, p. 4](https://openreview.net/pdf?id=yiMlVBAoQi#page=4) proposes a separate, static decision about how much precision each expert needs. Experts with smaller increases in router norm receive priority, subject to promotions for unusually high variance in the first projection. The desired mean bit-width determines how many positions in that ordering receive each precision.

The intuition in [§4.1, p. 5](https://openreview.net/pdf?id=yiMlVBAoQi#page=5) is that a less prevalent feature can be important despite producing weaker activations. Quantization noise can be large relative to that signal. [Theorem 4.4, p. 7](https://openreview.net/pdf?id=yiMlVBAoQi#page=7) and [Remark 4.5, p. 8](https://openreview.net/pdf?id=yiMlVBAoQi#page=8) concern a restricted model and a two-level rule under conditions on the variances, bit-widths and protected fraction. They do not supply a general guarantee for the three-level Mixtral command. The code applies the ranking directly without estimating the prevalence parameter of that analysis.

## 1. Resolve the Mixtral recipe

The release uses the combined order with threshold three and three widths. The rest of the command sets four bits for attention, groups of 128, WikiText-2, packing and saving ([README.md, L35–L50](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/README.md#L35-L50)).

[README.md, L35–L43](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/README.md#L35-L43)

```bash
python quantize_mixtral.py \
  --model Mixtral8x7B \
  --mixed_type mixed \
  --order_type combined \
  --zeta 3.0 \
  --avg_bits 2.0 \
  --high_bit_level 3 \
  --mid_bit_level 2 \
  --low_bit_level 1 \
```

Providing `--mid_bit_level 2` is consequential. The parser default is `None`, which selects a different allocator ([quantize_mixtral.py, L262–L296](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L262-L296), [bitallocutils.py, L272–L296](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L272-L296)). The model loader chooses FP16 on CPU with a sequence length of 2,048 and eight experts per layer, across 32 layers for 8×7B or 56 for 8×22B ([modelutils.py, L10–L39](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/modelutils.py#L10-L39)). The driver computes the complete ordering and bit distribution before asking for a calibration loader ([quantize_mixtral.py, L356–L387](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L356-L387)). This is the precise sense in which the **assignment** is data-free. The later GPTQ fit observes activations.

## 2. Order the gate rows, then decide which experts deserve promotion

[Definition 3.1, Eq. (3), p. 4](https://openreview.net/pdf?id=yiMlVBAoQi#page=4) uses the signed difference `‖w_trained‖₂ − ‖w_initial‖₂`. A norm of the vector difference would discard the sign and also count rotations at fixed length. For a pretrained model without the initial rows the paper explicitly permits the current norm as a surrogate.

[bitallocutils.py, L11–L17](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L11-L17)

```python
        weight = state_dict[
            f"model.layers.{i}.block_sparse_moe.gate.weight"
        ]

        values, indices = torch.sort(
            torch.linalg.vector_norm(weight, ord=2, dim=1)
        )
```

The layer gate has one row per expert. Sorting its row norms in ascending order puts the smallest first. The combined branch retains these IDs and computes a separate score for each expert's `w1.weight` ([quantize_mixtral.py, L42–L66](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L42-L66), [bitallocutils.py, L23–L35](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L23-L35)). Neither `w2` nor `w3` contributes to this score.

[bitallocutils.py, L35–L42](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L35-L42)

```python
            var = torch.var(weight, dim=1)

            norms, idx = torch.sort(
                torch.linalg.vector_norm(weight, ord=2, dim=1)
            )

            # Variance of highest-norm neuron
            layer_scores.append(var[idx[-1]].item())
```

[Definition 3.2, Eq. (4), p. 4](https://openreview.net/pdf?id=yiMlVBAoQi#page=4) takes the maximum of the within-row variances. The Mixtral implementation selects the variance **at the row with largest L2 norm**. These operations coincide for zero-mean rows of the same length because `‖w‖²/d = Var(w) + mean(w)²` with population variance. A large row mean can reverse the selection. For rows `[4,4]` and `[−1,1]`, the first row has the larger norm and zero variance. The paper's maximum population variance is one. The usual sample correction in `torch.var` is a separate common factor for equal-length rows and cannot explain that difference.

The code copies the router order, visits experts in reverse original order and compares each candidate with the **current** list ([bitallocutils.py, L55–L70](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L55-L70)). It looks for an earlier entry whose variance times ζ is strictly smaller.

[bitallocutils.py, L68–L75](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L68-L75)

```python
                if (zeta * val)
                < variance_scores[layer][expert_id]
            ]

            if temp:
                if c_l.index(expert_id) > temp[0]:
                    y = c_l.pop(c_l.index(expert_id))
                    c_l.insert(temp[0], y)
```

A qualifying expert moves just ahead of the first such entry. Smaller router norms retain priority unless the variance gap justifies a move. The prose specifies “at least” the threshold and repeats until stable. This implementation has one reverse traversal with mutable insertions. At an exact threefold ratio it leaves that pair alone. The optional `variance` branch instead sorts scores ascending and bypasses this adjustment entirely ([bitallocutils.py, L81–L91](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L81-L91)). The combined recipe never calls that branch.

## 3. Derive the number of high, middle and low ranks

[Step 2, p. 5](https://openreview.net/pdf?id=yiMlVBAoQi#page=5) gives the high fraction for two levels as `κ = (b_avg − b_l)/(b_h − b_l)`. The code clamps it to the unit interval, rounds the implied count and assigns the prefix to the higher width ([bitallocutils.py, L103–L135](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L103-L135)). The rounding means an arbitrary target need not be exactly representable by eight experts.

[bitallocutils.py, L115–L118](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L115-L118)

```python
    kappa = (b_avg - bl) / (bh - bl)
    kappa = max(0.0, min(1.0, kappa))

    n_high = int(round(kappa * num_experts))
```

For three levels the paper divides the interval from low to high into thirds. In the upper third it maximizes the number of high experts. In the middle third it also requires at most as many low as middle experts. In the lower third it minimizes the number of low experts. The release requires equal spacing, then rounds a baseline using the two adjacent widths on either side of the target ([bitallocutils.py, L163–L200](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L163-L200)). It can therefore trade two middle experts for one high and one low without changing the rounded total.

[bitallocutils.py, L207–L209](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L207-L209)

```python
        cand_n_l = n_l + 1
        cand_n_m = n_m - 2
        cand_n_h = n_h + 1
```

[bitallocutils.py, L214–L222](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L214-L222)

```python
        elif region == "bm":
            promoted = cand_n_h - base_n_h

            if cand_n_m < promoted:
                break

        else:
            if cand_n_l > n_l:
                break
```

For the README setting, the starting counts in `(low, middle, high)` order are `(0,8,0)`. The first two exchanges give `(1,6,1)` and `(2,4,2)`. A third would leave only two middle experts against three promotions, so it stops. The first two ranked experts get three bits, the next four get two and the last two get one ([bitallocutils.py, L238–L270](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/bitallocutils.py#L238-L270)). The sum is 16 bits across eight equal-sized experts.

The middle test compares the remaining middle count with **promotions above the baseline high count**. At targets at or above the middle width, the baseline has no low experts and each promotion creates one. Below the middle width, some experts already start low. For example, average 1.75 with the same widths starts at `(2,6,0)`. The code accepts `(4,2,2)` after two exchanges because two middle experts cover two promotions. The paper's condition `low ≤ middle` would stop at `(3,4,1)`. Both use 14 bits. This is an arithmetic consequence of the policy, independent of any router values.

## 4. Apply a shared width to each expert's three projections

The Mixtral experiment in [§5.2, p. 8](https://openreview.net/pdf?id=yiMlVBAoQi#page=8) specifies GPTQ and three-bit non-MoE parameters. In the shipped example the explicit `--attn_bit_level 4` reaches every discovered decoder linear outside a list of 24 expert names ([quantize_mixtral.py, L13–L38](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L13-L38), [modelutils.py, L41–L50](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/modelutils.py#L41-L50), [quantize_mixtral.py, L127–L150](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L127-L150)).

[quantize_mixtral.py, L169–L176](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L169-L176)

```python
                else:
                    if name not in expert_modules:
                        gptq[name].quantizer.configure(args.attn_bit_level, perchannel=True, sym=args.sym, mse=False, pack=args.pack)
                        gptq[name].wbits = args.attn_bit_level
                    else:
                        if name[:-3] in high_bit_experts:
                            gptq[name].quantizer.configure(args.high_bit_level, perchannel=True, sym=args.sym, mse=False, pack=args.pack)
                            gptq[name].wbits = args.high_bit_level
```

Removing the last three characters from an expert projection name discards `.w1`, `.w2` or `.w3`. Membership tests at this level share the chosen width across all three matrices ([quantize_mixtral.py, L177–L182](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L177-L182)). Attention and a discoverable gate linear take four bits. Embeddings and the output head lie outside this decoder-layer loop. The command consequently has a different scope and precision for non-expert weights from the blanket setting on p. 8.

The default seed is zero with 128 windows sampled from the concatenated WikiText-2 training text ([quantize_mixtral.py, L317–L337](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L317-L337), [datautils.py, L22–L39](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/datautils.py#L22-L39)). The driver catches the inputs to the first block and saves the attention mask and position IDs. For each block, it registers all projection hooks together and removes them after the calibration forwards ([quantize_mixtral.py, L73–L117](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L73-L117), [quantize_mixtral.py, L184–L197](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L184-L197)). Each hook forms its own running, rescaled Gram matrix from the inputs it actually receives ([gptq.py, L39–L61](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L39-L61)). Routing affects which token rows enter the fit, although it no longer changes the assigned widths.

## 5. Fit and pack the Mixtral grids

[§3.2, Eq. (2), p. 4](https://openreview.net/pdf?id=yiMlVBAoQi#page=4) describes uniform affine reconstruction. The actual one-bit branch uses sign codes, twice the mean absolute magnitude as its scale and offset 0.5. At multiple bits the active packed branch clamps rounded codes into `[0, 2ᵇ−1]` and searches row-specific ranges ([utils/quantizer_moe.py, L5–L20](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L5-L20), [utils/quantizer_moe.py, L88–L114](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L88-L114), [utils/quantizer_moe.py, L125–L132](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L125-L132), [utils/quantizer_moe.py, L158–L184](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L158-L184)). A floating offset and a range multiplier are selected by summed absolute weight error raised to power 2.4 ([utils/quantizer_moe.py, L194–L204](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L194-L204)).

[utils/quantizer_moe.py, L184–L192](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/quantizer_moe.py#L184-L192)

```python
            for p in torch.cat([torch.ones(1),torch.linspace(1.0,p_right,tau_n+1)[1:],torch.linspace(1.0,p_left,tau_n+1)[1:]]):
                xmin1 = p * xmin
                xmax1 = p * xmax
                scale1 = (xmax1 - xmin1) / maxq
                # zero1 = torch.round(-xmin1 / scale1) if not self.sym else zero
                zero1 = -xmin1 / scale1

                w_q = self._quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), maxq)
                w_q = scale1.unsqueeze(1) * (w_q - zero1.unsqueeze(1))
```

The call to `fasterquant` delegates to the static routine. It zeroes columns with zero observed curvature, adds a diagonal dampener initially equal to 1% of the mean diagonal and retries the inverse factorization with a slightly larger coefficient on a linear algebra exception ([quantize_mixtral.py, L305–L330](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L305-L330), [gptq.py, L108–L138](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L108-L138), [gptq.py, L231–L232](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L231-L232)). It refits the parameters at each group boundary and reconstructs `q_r` from the codes for computing error ([gptq.py, L167–L188](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L167-L188)).

[gptq.py, L190–L196](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L190-L196)

```python
                Losses1[:, i] = (w - q_r)**2 / d**2
                err1 = (w - q_r) / d

                if self.wbits > 3:
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    
                Err1[:, i] = err1
```

The later-block correction runs outside the conditional ([gptq.py, L198–L200](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L198-L200)). Thus the three expert widths skip compensation within each 128-column block but still transfer errors to later blocks. The example's four-bit attention and gate receive both updates. Changing the non-expert width to the paper's three would change this branch as well as the number of codes.

After the fitter writes the codes and returns the row/group parameters, each ordinary linear is replaced by a packed module ([gptq.py, L68–L75](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L68-L75), [gptq.py, L213–L229](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/gptq.py#L213-L229), [quantize_mixtral.py, L196–L214](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L196-L214)). Shape, scale, zero and the packing convention accompany the payload ([quant/QLinear.py, L539–L569](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quant/QLinear.py#L539-L569)). The next layer's inputs come from a fresh forward through the modified layer ([quantize_mixtral.py, L216–L226](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L216-L226)).

[quantize_mixtral.py, L402–L407](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quantize_mixtral.py#L402-L407)

```python
    if args.save:
        saving_path = args.saving_path
        tokenizer = AutoTokenizer.from_pretrained(model_map[args.model])
        tokenizer.save_pretrained(saving_path)
        from utils.pack import save_quantized
        save_quantized(model, saving_path)
```

The output includes tokenizer, model config and a `qmodel.pt` of serialized module states ([utils/pack.py, L35–L52](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/utils/pack.py#L35-L52)). The README directs the evaluation harness to use the supplied loader with `quantized=True` ([README.md, L16–L25](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/README.md#L16-L25), [README.md, L82–L86](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/README.md#L82-L86), [huggingface.py, L638–L641](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/huggingface.py#L638-L641)). It rebuilds packed modules for entries with `W_q` and loads ordinary tensors separately in FP16 ([inference.py, L167–L206](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/inference.py#L167-L206)). The default PyTorch path decodes the weight before multiplication ([quant/QLinear.py, L260–L266](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quant/QLinear.py#L260-L266), [quant/QLinear.py, L286–L311](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quant/QLinear.py#L286-L311), [quant/QLinear.py, L649–L658](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/quant/QLinear.py#L649-L658)). The static expert ranking has already been incorporated into storage and requires no per-token ranking operation.

## 6. Trace the separate Switch route from checkpoint to generation

[§5.1, p. 8](https://openreview.net/pdf?id=yiMlVBAoQi#page=8) describes a fine-tuned Switch Transformer with HQQ, two- and three-bit experts and eight-bit non-MoE weights. The release begins with `google/switch-base-64`, prepares CNN/Daily Mail input and target pairs and saves `switch_finetuned_ckpt` ([switch_finetune.py, L22–L31](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_finetune.py#L22-L31), [switch_finetune.py, L47–L63](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_finetune.py#L47-L63), [switch_finetune.py, L79–L88](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_finetune.py#L79-L88), [switch_finetune.py, L159–L166](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_finetune.py#L159-L166)). The evaluation script uses that directory ([evaluate_quantized_switch_model.py, L23–L25](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/evaluate_quantized_switch_model.py#L23-L25)). Its example requests 32 of each width, so κ is 1/2 and the implied mean is 2.5 ([README.md, L140–L145](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/README.md#L140-L145)).

The evaluator constructs a count vector over widths `[1,2,3,4,8]` and copies it to six sparse encoder and six sparse decoder blocks. It passes the checkpoint, order type, threshold and vectors to `create_quant_configs` ([evaluate_quantized_switch_model.py, L201–L245](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/evaluate_quantized_switch_model.py#L201-L245), [evaluate_quantized_switch_model.py, L272–L276](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/evaluate_quantized_switch_model.py#L272-L276)). That function invokes `compute_expert_order` on **one** checkpoint, using odd block indices from 1 through 11 ([switch_quant_config_preparer.py, L7–L28](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L7-L28), [switch_quant_config_preparer.py, L123–L126](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L123-L126)).

[switch_quant_config_preparer.py, L30–L35](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L30-L35)

```python
        _, en_indices = torch.sort(
            torch.linalg.vector_norm(en_weight, ord=2, dim=1)
        )
        _, de_indices = torch.sort(
            torch.linalg.vector_norm(de_weight, ord=2, dim=1)
        )
```

The active path therefore uses final norms even though this model was fine-tuned from an identified base. A different script does subtract pretrained norms, as in Eq. (3), but names `google/switch-base-128` and `switch_cnndm` and writes order files that this evaluator never reads ([switch_expert_order_preparer.py, L1–L15](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_expert_order_preparer.py#L1-L15), [switch_expert_order_preparer.py, L17–L24](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_expert_order_preparer.py#L17-L24), [switch_expert_order_preparer.py, L66–L71](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_expert_order_preparer.py#L66-L71)). The two rankings need not agree if initial row lengths differ.

The variance calculation, conversely, directly takes the maximum across the first projection's rows for each of 64 experts.

[switch_quant_config_preparer.py, L59–L60](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L59-L60)

```python
            en_layer_var.append(torch.max(torch.var(en_w, dim=1)))
            de_layer_var.append(torch.max(torch.var(de_w, dim=1)))
```

Both encoder and decoder perform strict-threshold insertions into their own lists ([switch_quant_config_preparer.py, L47–L63](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L47-L63), [switch_quant_config_preparer.py, L75–L110](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L75-L110)). The configuration writer traverses the final order from the tail via `63-j`, assigning low widths first. The first 32 from that end receive two bits and the remaining 32 three bits in both `wi` and `wo` ([switch_quant_config_preparer.py, L126–L143](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L126-L143), [switch_quant_config_preparer.py, L156–L173](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L156-L173)). The three-bit groups span 768 inputs for `wi` and 3,072 for `wo`. The two-bit entries supply `group_size=None` ([switch_quant_config_preparer.py, L116–L119](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L116-L119)).

Static inspection of the [base configuration's serialized fields](https://raw.githubusercontent.com/nowazrabbani/moe_quantization/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_pre_module_configs.pkl) identifies 18 eight-bit entries covering attention, dense feed-forward and router module patterns. Expert-specific entries augment this mapping. The reported average counts only the designated expert slots ([switch_quant_config_preparer.py, L185–L192](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L185-L192)), excluding metadata and the base entries.

[evaluate_quantized_switch_model.py, L167–L171](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/evaluate_quantized_switch_model.py#L167-L171)

```python
def evaluation_function(module_configs):
    quant_config = HqqConfig(dynamic_config=module_configs)
    model = SwitchTransformersForConditionalGeneration.from_pretrained(model_checkpoint,device_map="cuda",quantization_config=quant_config,
                                                                   torch_dtype=torch.float32)
    model.eval()
```

This route asks Transformers to quantize on load and calls generation with the resulting model ([evaluate_quantized_switch_model.py, L174–L180](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/evaluate_quantized_switch_model.py#L174-L180)). It does not reuse the Mixtral packed checkpoint loader. The Switch configuration imports HQQ directly, while the requirements list omits an explicit HQQ dependency ([switch_quant_config_preparer.py, L1–L5](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/switch_quant_config_preparer.py#L1-L5), [requirements.txt, L1–L30](https://github.com/nowazrabbani/moe_quantization/blob/f10a5c3eb43f0be623fb488b8e3cc15df5f2a519/requirements.txt#L1-L30)). Exact matching of dynamic module patterns and the external HQQ kernels remain runtime questions. The comparison verifies source and serialized field names, with no downloaded code execution, fine-tuning, quantization or generation.
