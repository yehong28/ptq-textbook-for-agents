# PuzzleMoE | How four packed expert modules preserve eight routing choices

**Yushu Zhao, Zheng Wang and Minjia Zhang.** *PuzzleMoE: Efficient Compression of Large Mixture-of-Experts Models via Fine-Grained Expert Merging and Bit-packed Inference*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf) · [Pinned source](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/tree/490c9fdd84d06a7b5f07d737cf250ef32556e1b2)

Given two expert projections and a sample of their routed inputs, PuzzleMoE stores one magnitude per matrix coordinate. Comparable magnitudes share a value and keep their own signs. Otherwise one expert keeps its weight and the other receives zero. Two membership bits and two signs let the router continue to select the original logical experts. They fit into a single 16-bit word by restricting the exponent range.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Supercomputing-System-AI-Lab/PuzzleMoE/490c9fdd84d06a7b5f07d737cf250ef32556e1b2` at commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`. This trace follows the Mixtral-8x7B real merge through the packed checkpoint and Triton inference path. The optional low-bit magnitude simulation is a different branch.

## 1. Select the physical merge and form random pairs

**Main body.** Section 3.2 ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=4), [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=5)) defines pairwise merging and adopts random grouping. Section 4.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=6)) specifies 25% and 50% expert compression and a similarity threshold of 0.4.

**Released code.** [README.md, L136–L142](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/README.md#L136-L142) · [puzzlemoe/scripts/experts_merging.py, L27–L39](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L27-L39) · [puzzlemoe/scripts/experts_merging.py, L102–L112](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L102-L112) · [puzzlemoe/scripts/experts_merging.py, L151–L179](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L151-L179)

[puzzlemoe/merge.sh, L17–L22](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/merge.sh#L17-L22) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m puzzlemoe.scripts.experts_merging \
    --model_path mistralai/Mixtral-8x7B-v0.1 \
    --save_path  ${SAVE_ROOT}/Mixtral-puzzle-50 \
    --num_experts_to_merge 8 \
    --delta_threshold 0.4 --seed 1 \
    --real_merge
```

The script passes the exact Mixtral Hub identifier, loads a BF16 model with automatic device placement and enables `--real_merge`. The driver seeds Python, NumPy and Torch with one. It independently samples an eight-element permutation for each of 32 decoder blocks. Consecutive entries form a pair. Each pair shares corresponding `w1`, `w2` and `w3` projections. There is no search over pair compatibility.

[puzzlemoe/utils/merge_experts_function.py, L289–L296](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L289-L296) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        for w_name in ['w1', 'w2', 'w3']:
            for j in range(num_experts_to_merge//2):
                name_1 = f'block_sparse_moe.experts.{prune_list_i[2*j]}.{w_name}'
                name_2 = f'block_sparse_moe.experts.{prune_list_i[2*j+1]}.{w_name}'

                _merge_pair_real(
                    subset[name_1], subset[name_2],
                    wrapped_layers[name_1], wrapped_layers[name_2], delta_threshold)
```

The argument counts **participating logical experts**. For eight participants, there are four pairs and no singletons. For four participants, there are two pairs and four singletons, leaving six stored modules. The implementation requires an even count no greater than the available experts ([puzzlemoe/utils/merge_experts_function.py, L251–L258](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L251-L258)). The default in the general Python parser would be inappropriate for Mixtral without the wrapper’s explicit count.

## 2. Calibrate on the original routed activations

**Main body.** Section 3.2, Eq. (2) ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=4)), scores weight magnitude times the norm of the corresponding input channel. Section 4.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=6)) specifies 128 C4 examples of length 2048.

**Released code.** [puzzlemoe/scripts/experts_merging.py, L146–L149](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L146-L149) · [puzzlemoe/scripts/experts_merging.py, L185–L207](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L185-L207) · [puzzlemoe/utils/data.py, L22–L45](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/data.py#L22-L45) · [puzzlemoe/utils/merge_experts_function.py, L27–L60](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L27-L60) · [puzzlemoe/utils/merge_experts_function.py, L258–L287](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L258-L287)

The data loader samples English C4 training documents from the first shard, rejects documents no longer than 2048 tokens, and takes a random contiguous span. It uses Python’s global RNG. Its `seed` argument does not reset that stream inside `get_c4`, so earlier permutation draws can affect calibration. The first layer is temporarily replaced with a catcher that records hidden states, mask and position IDs. The code disables the KV cache during the fit.

[puzzlemoe/utils/merge_experts_function.py, L278–L287](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L278-L287) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(nsamples):
            with torch.no_grad():
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        for h in handles:
            h.remove()
```

Before modifying a block, the routine attaches hooks to its linears and writes the block’s outputs for all samples. The calls to `_merge_pair_real` follow that pass. The driver then swaps `inps, outs` at [puzzlemoe/utils/merge_experts_function.py, L294–L298](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L294-L298) without replaying the merged block. The next layer sees pre-merge outputs. This is especially important because packed carriers would be invalid as ordinary BF16 weights in the original module.

[puzzlemoe/utils/layerwrapper.py, L24–L32](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/layerwrapper.py#L24-L32) · [puzzlemoe/utils/layerwrapper.py, L41–L50](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/layerwrapper.py#L41-L50)

[puzzlemoe/utils/layerwrapper.py, L41–L47](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/layerwrapper.py#L41-L47) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.scaler_column *= self.nsamples / (self.nsamples+tmp)

        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples
```

For a two-dimensional routed input the wrapper first adds a singleton batch axis. It takes `tmp` from the resulting leading dimension before flattening tokens. The running statistic is accumulated squared channel norm divided by the accumulated batch count. Thus a call with many routed tokens contributes more energy but increments the count by one. Taking the square root yields the Eq. (2) norm times a normalization factor. If two experts have different numbers of observed calls, their factors differ. The extra output statistic has no role in the subsequent comparison.

## 3. Compare the two masks at the boundaries

**Main body.** Section 3.2, Eqs. (1)–(5) and Figure 3 ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=4)), uses sign indicators, a relative magnitude difference, two saliency scores and their union masks.

**Released code.** [puzzlemoe/utils/merge_experts_function.py, L110–L124](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L110-L124)

[puzzlemoe/utils/merge_experts_function.py, L115–L120](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L115-L120) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        W_metric_1 = torch.abs(w1) * torch.sqrt(wrap1.scaler_row.to(dev).reshape((1, -1)))
        W_metric_2 = torch.abs(w2) * torch.sqrt(wrap2.scaler_row.to(dev).reshape((1, -1)))

        mask1 = (W_metric_1 > W_metric_2)
        mask2 = ~mask1
        delta = torch.abs((torch.abs(w1) - torch.abs(w2))) / ((torch.abs(w1) + torch.abs(w2)) + 1e-6)
```

The two tensors and activation statistics are moved to the first expert’s device for comparison. Each score multiplies magnitude by the square root of the channel statistic. The paper uses $A_i\ge A_j$ for the first saliency mask. The strict `>` here gives a tied score to the second expert. This affects a coordinate only when it is outside the shared mask. The code also adds $10^{-6}$ to the denominator of the symmetric magnitude difference, so two zeros yield zero difference.

[puzzlemoe/utils/merge_experts_function.py, L126–L134](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L126-L134) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        same_mask = (delta < delta_threshold)
        mask1 = mask1 | same_mask
        mask2 = mask2 | same_mask
        shared = (torch.abs(w1) + torch.abs(w2)) / 2
        shared *= w1_sign
        shared_weight = w1.clone()
        shared_weight[mask2] = w2[mask2]
        shared_weight[same_mask] = shared[same_mask]
        shared_weight = pack_mask_sign(shared_weight, mask1, mask2, w2_sign)
```

The paper accepts $\Delta\le\tau_{\rm sim}$. The executable test is strict. The denominator guard and BF16 arithmetic also matter near the threshold. Once `same_mask` is true, both membership bits become one and the average magnitude replaces either original value. Otherwise the saliency winner is copied directly. The first sign is carried in the sign of that intermediate scalar. Where only expert two survives, the scalar may carry expert two’s sign because the first membership bit will mask it out. The separate second sign comes from the original second weight. Zero signs are converted to the positive convention.

**Separate option.** [puzzlemoe/scripts/experts_merging.py, L187–L207](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L187-L207) · [puzzlemoe/utils/merge_experts_function.py, L205–L226](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L205-L226). The driver forwards `--quant` only to the pseudo path. That option simulates three-bit magnitudes in groups of 128 and restores two dense matrices. It does not alter the real merge traced here.

## 4. Pack the magnitude, two signs and two masks

**Main body.** Section 3.3 and Figure 4 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=5)) shift the BF16 exponent by 112 to make space for three extra bits. Algorithm 1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=6)) gives the corresponding decode.

**Released code.** [puzzlemoe/utils/merge_experts_function.py, L63–L87](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L63-L87)

[puzzlemoe/utils/merge_experts_function.py, L66–L72](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L66-L72) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
    int16_tensor = tensor.view(torch.int16)
    sign_bit = (int16_tensor >> 15) & 0x1
    exponent_bits = (int16_tensor >> 7) & 0xFF
    mantissa_bits = int16_tensor & 0x7F

    transformed_exponent = torch.maximum(exponent_bits - 112, torch.zeros_like(exponent_bits))
    assert transformed_exponent.max().item() <31
```

[puzzlemoe/utils/merge_experts_function.py, L77–L82](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L77-L82) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
    transformed_exponent.add_(w2_sign.int() * 128)   # in-place addition
    transformed_exponent.add_(mask1 * 64)  # in-place addition
    transformed_exponent.add_(mask2 * 32)   # in-place addition

    new_int16 = (sign_bit << 15) | (transformed_exponent << 7) | mantissa_bits
    transformed_tensor = new_int16.view(torch.bfloat16)
```

The sign position remains at bit 15. The additions to the shifted exponent become bits 14, 13 and 12 after shifting left seven places. The exponent payload occupies bits 11–7, and bits 6–0 retain the mantissa.

| Bits | Meaning at decode |
|---|---|
| 15, 14 | First and second sign |
| 13, 12 | First and second membership |
| 11–7 | Biased exponent minus 112, floored at zero |
| 6–0 | Original fraction bits |

The prose describes a five-bit range of 0 through 31. This packer asserts a **strict** upper bound of 31, so the largest accepted shifted exponent is 30. The low-end floor changes small magnitudes even if the fraction survives. For example, an active exact zero has exponent and fraction zero. After flooring and restoring the bias, its payload decodes to $2^{112-127}=2^{-15}$. An inactive coordinate instead decodes to an exact zero through its mask. This is an independent consequence of the bit arithmetic, without an assumption about how often active zeros occur.

## 5. Compact the model and reload the matching implementation

**Main body.** Equation (6) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=5)) requires the stored magnitude, masks and signs to recover the selected expert’s effective weights. The runtime also needs the association between the original expert ID and its position in a pair.

**Released code.** [puzzlemoe/utils/merge_experts_function.py, L134–L137](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L134-L137) · [puzzlemoe/utils/merge_experts_function.py, L300–L318](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L300-L318) · [puzzlemoe/scripts/experts_merging.py, L209–L219](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/experts_merging.py#L209-L219)

[puzzlemoe/utils/merge_experts_function.py, L308–L316](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/utils/merge_experts_function.py#L308-L316) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        new_experts = [layer.block_sparse_moe.experts[prune_list_i[2*ss]] for ss in range(num_pairs)]
        new_experts += [layer.block_sparse_moe.experts[prune_list_i[num_experts_to_merge + s]]
                        for s in range(num_singletons)]
        layer.block_sparse_moe.experts = torch.nn.ModuleList(new_experts)

    model.config.prune_list = prune_list
    model.config.num_merged_experts = num_experts_to_merge
    model.config.num_local_experts = num_pairs + num_singletons
    model.config.num_full_experts = num_full
```

The helper initially writes packed data to both expert objects, preserving their device locations during the fit. The compaction loop retains only the first expert in each pair and then any untouched singletons. Configuration fields preserve the permutation, participation count, physical count and original count. The driver saves the model and tokenizer. It evaluates post-merge perplexity in that script only for the pseudo branch.

[README.md, L211–L222](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/README.md#L211-L222) · [puzzlemoe/scripts/eval_wiki_ppl.py, L94–L125](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/eval_wiki_ppl.py#L94-L125) · [puzzlemoe/patch.py, L24–L45](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/patch.py#L24-L45) · [puzzlemoe/scripts/eval_wiki_ppl.py, L64–L91](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/eval_wiki_ppl.py#L64-L91)

[puzzlemoe/scripts/eval_wiki_ppl.py, L106–L112](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/scripts/eval_wiki_ppl.py#L106-L112) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
    patch_transformers()

    load_kwargs = dict(
        torch_dtype=getattr(torch, args.dtype),
        use_cache=False,
        trust_remote_code=args.trust_remote_code,
    )
```

The separate evaluator replaces the Transformers Mixtral class before calling `from_pretrained`. The replacement reads the saved pairing metadata. Its default dtype is BF16 and it disables caching for perplexity. The verification routine checks the physical expert count and the presence of `forward_dual`. These structural checks cannot establish numeric equality with the original model or actual kernel execution on every input.

## 6. Route to logical experts and dispatch paired projections

**Main body.** Section 3.3.2 and Figure 5 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=6)) describe using one packed matrix for two streams of routed tokens.

**Released code.** [puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L114–L141](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L114-L141) · [puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L149–L179](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L149-L179) · [puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L184–L192](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L184-L192)

[puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L119–L124](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L119-L124) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        self.num_merged = getattr(config, "num_merged_experts", config.num_full_experts)
        self.top_k = config.num_experts_per_tok
        # gating
        self.gate = nn.Linear(self.hidden_dim, self.num_full_experts, bias=False)

        self.experts = nn.ModuleList([MixtralBlockSparseTop2MLP(config) for _ in range(self.num_experts)])
```

The gate still has eight outputs. Softmax, top-k and renormalization are computed over logical experts. The implementation collects token indices and corresponding top-k slots by logical ID. Each physical expert retrieves the two token batches named by its saved permutation entries. If a token chooses both members, the two contributions keep their separate router weights.

[puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L84–L89](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L84-L89) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        gate1, gate2 = fused_dual_expert_matmul(x1, x2, self.w1.weight)
        up1, up2 = fused_dual_expert_matmul(x1, x2, self.w3.weight)
        inter1 = self.act_fn(gate1) * up1
        inter2 = self.act_fn(gate2) * up2
        out1, out2 = fused_dual_expert_matmul(inter1, inter2, self.w2.weight)
        return out1, out2
```

A paired SwiGLU module calls the dual kernel three times, once for each projection. Activation and multiplication are performed separately for the two streams. The parent scales each result by its own gate probability and adds it into the output at the original token indices. An unmerged singleton uses an ordinary dense path ([puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py, L91–L95](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/models/modeling_mixtral/modeling_mixtral_puzzlemoe.py#L91-L95)). The physical expert count therefore describes stored projection matrices. It does not define a new reduced routing vocabulary.

## 7. Decode a tile inside the matrix multiplication

**Main body.** Algorithm 1, lines 1–8 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26ay/zhao26ay.pdf#page=6)), selects sign and membership by position, restores the exponent and returns zero if the element is masked.

**Released code.** [puzzlemoe/triton_kernel.py, L114–L142](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L114-L142) · [puzzlemoe/triton_kernel.py, L144–L180](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L144-L180) · [puzzlemoe/triton_kernel.py, L28–L53](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L28-L53) · [puzzlemoe/triton_kernel.py, L75–L104](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L75-L104)

[puzzlemoe/triton_kernel.py, L37–L41](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L37-L41) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
    is_x1_block = pid_m < num_pid_m1
    expert_id = tl.where(is_x1_block, 0, 1)

    cur_x_ptr = tl.where(is_x1_block, x1_ptr, x2_ptr)
    cur_out_ptr = tl.where(is_x1_block, out1_ptr, out2_ptr)
```

[puzzlemoe/triton_kernel.py, L84–L91](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L84-L91) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        w_int = w_packed.to(tl.int16, bitcast=True).to(tl.int32)
        w_temp = (w_int & 0x0FFF) + 0x3800
        sign_bit = (w_int >> shift_sign) & 1
        w_decoded_raw = (sign_bit << 15) | w_temp
        mask_bit = (w_int >> shift_mask) & 1
        integer_mask = (0 - mask_bit)
        w_decoded_raw = w_decoded_raw & integer_mask
        w_decoded = w_decoded_raw.to(tl.int16).to(tl.bfloat16, bitcast=True)
```

The program chooses one stream per output tile. It reinterprets the weight bits, keeps the bottom 12 bits and adds `0x3800`, equal to $112\ll7$. Because the bottom seven bits of the addend are zero, this implements the algorithm’s separate exponent recovery and mantissa copy. The position selects shifts $15-i$ and $13-i$. Subtracting the membership bit from zero creates either an all-zero or all-one bitmask, implementing the paper’s conditional without a branch.

**Independent check.** With paired values $+1,-1$, both masks are active, the signs are 0 and 1, and the shifted exponent is $127-112=15$. The packed word is `0x7780`. Masking to `0x0780` and adding `0x3800` yields `0x3F80`, the BF16 encoding of +1. The second position adds its sign to give `0xBF80`, or −1.

[puzzlemoe/triton_kernel.py, L91–L98](https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE/blob/490c9fdd84d06a7b5f07d737cf250ef32556e1b2/puzzlemoe/triton_kernel.py#L91-L98) · commit `490c9fdd84d06a7b5f07d737cf250ef32556e1b2`

```python
        w_decoded = w_decoded_raw.to(tl.int16).to(tl.bfloat16, bitcast=True)

        accumulator = tl.dot(x, tl.trans(w_decoded), accumulator)

        x_ptrs += BLOCK_K * cur_stride_xk
        w_ptrs += BLOCK_K * stride_wk

    c = accumulator.to(tl.bfloat16)
```

The decoded tile feeds the dot product directly. The accumulator starts in FP32, and the result is converted to BF16 before the final store or split-K atomic addition. The launch grid combines row tiles from the two batches. Each program chooses one batch and issues its own weight load. The implementation supports one packed tensor and one launch per paired projection. A single physical memory transaction for both batches or a twofold speedup cannot be inferred from that layout alone.

**Verification limits.** This comparison uses the pinned source, archived main text and independent bit arithmetic. It covers the Mixtral branch at the specified seed. No repository tests, multi-GPU merge, checkpoint load, language benchmark or GPU measurements were executed.
