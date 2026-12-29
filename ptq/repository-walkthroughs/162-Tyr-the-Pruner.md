# Týr-the-Pruner | Which sparse model reaches the next layer?

**Guanchen Li, Yixing Xu, Zeping Li, Ji Liu, Xuanwu Yin, Dong Li and Emad Barsoum.** *Týr-the-Pruner: Structural Pruning LLMs via Global Sparsity Distribution Optimization*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf) · [Pinned source](https://github.com/AMD-AGI/Tyr-the-Pruner/tree/cc73bc219457bf5f373a06fd33fd1592c7a2c98c)

The method separates two decisions. Local pruning determines which channels survive at a given sparsity and adjusts their weights. Evolutionary search determines how much sparsity each layer receives. Between those stages the paper proposes propagating an average over sparse alternatives. The example code enables error accumulation but resets the target to zero sparsity. That changes the input on which deeper layers are fitted.

**Source boundary.** The local source is the snapshot `ptq/codebases/collection/AMD-AGI/Tyr-the-Pruner/cc73bc219457bf5f373a06fd33fd1592c7a2c98c` at recorded revision `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`. The trace follows the Llama-2-7B example at [README.md, L33–L48](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/README.md#L33-L48) through both entry points. It covers the pruning and search underlying the paper's later compression study. The AWQ, SmoothQuant and other follow-on experiments in Table 7 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=9)) are outside this script.

## 1. Build the candidate grid from the previous winner

**Main body.** Sections 2.1 and 2.4 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=3), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=5)) allocate sparsity nonuniformly over attention heads and feed-forward neurons. The procedure constructs candidate weights around a center, searches their combinations, then reduces the spacing and recenters on the selected levels.

[script/example.sh, L20–L31](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/script/example.sh#L20-L31) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```bash
for MODEL in Llama-2-7b-hf; do 
    for SPARSITY in 0.5 0.375 0.25 0.125; do
        WEIGHTS_DIFF_MLP=5636096
        WEIGHTS_DIFF_MHA=2097152
        for R in 1 2 3 4; do

            if [ "$R" -eq 1 ]; then
                SUPERNET_DIR=None
                SUPERNET_CONFIG=None
            else
                SUPERNET_DIR="./Cached-Supernets/${MODEL}-${SPARSITY}-iteration$((R-1))"
                SUPERNET_CONFIG="./Cached-Supernets/${MODEL}-${SPARSITY}-iteration$((R-1))/${MODEL}-${SPARSITY}.txt"
```

Each target starts from a uniform center. Later iterations reload the **original model** at [prune_to_supernet.py, L67–L75](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/prune_to_supernet.py#L67-L75), then read the previous configuration file and its metadata ([prune_to_supernet.py, L115–L135](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/prune_to_supernet.py#L115-L135)). The previous level is a signed integer offset, not itself a sparsity ratio.

[prune_to_supernet.py, L136–L140](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/prune_to_supernet.py#L136-L140) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        args.mha_sparsity = [(init_sparsity_mha[layer_i] * o_proj_params + level_i * weights_diff_mha) / o_proj_params for layer_i, level_i in enumerate(o_proj_sparsity_level)]
        args.ffn_sparsity = [(init_sparsity_mlp[layer_i] * down_proj_params + level_i * weights_diff_mlp) / down_proj_params for layer_i, level_i in enumerate(down_proj_sparsity_level)]
    else:
        args.mha_sparsity = [args.sparsity] * len(get_layers(model))
        args.ffn_sparsity = [args.sparsity] * len(get_layers(model))
```

The denominator is the number of elements in the corresponding output projection ([src/model_utils.py, L138–L150](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/model_utils.py#L138-L150)). The prior iteration's spacing recovers the absolute center. The new spacing controls only the next grid. The code writes centers and spacings into `metadata.pth` ([prune_to_supernet.py, L146–L160](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/prune_to_supernet.py#L146-L160)). Each layer gets up to four levels on each side plus level zero. Levels falling outside [0, 1] are omitted ([src/pruner.py, L157–L168](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L157-L168)). For a 12.5% center and 12.5-point spacing, the first grid has six choices from 0 through 62.5%. A 50% center permits all nine.

**Granularity check.** The shell halves both spacing counts each iteration ([script/example.sh, L79–L80](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/script/example.sh#L79-L80)). The entry point places independent lower bounds on them.

[prune_to_supernet.py, L110–L113](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/prune_to_supernet.py#L110-L113) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
    hidden_size = get_hidden_size(model)
    head_size = get_head_size(model)
    args.weights_diff_mlp = max(args.weights_diff_mlp, 32 * hidden_size)
    args.weights_diff_mha = max(args.weights_diff_mha, int(head_size * hidden_size))
```

For the example's 4,096-wide model with 32 heads and 11,008 intermediate neurons, the first attention spacing is `2,097,152/4,096 = 512` channels, or four heads. The first FFN spacing is `5,636,096/4,096 = 1,376` neurons. The resulting steps follow from the arithmetic above.

| Iteration | Attention step | FFN step |
|---|---|---|
| 1 | 4 heads, 12.5% | 1,376 neurons, 12.5% |
| 2 | 2 heads, 6.25% | 688 neurons, 6.25% |
| 3 | 1 head, 3.125% | 344 neurons, 3.125% |
| 4 | 1 head, 3.125% | 172 neurons, 1.5625% |

The final spacing in Section 2.4 is attainable on the FFN side. Half a head is inadmissible on this model. These numbers describe distances between local candidates, separate from the number removed in one internal pruning update.

## 2. Build local statistics from the projection inputs

Section 3.1 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=6)) specifies roughly four million FineWeb-Edu tokens. The example uses one process, BF16, SDPA, CPU offloading, 4,194,304 calibration tokens and a 4,096-token sequence limit ([script/example.sh, L34–L56](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/script/example.sh#L34-L56)). The loader uses the first half of one sample-10BT shard, shuffles it with seed zero and tokenizes without added special tokens ([src/data_utils.py, L63–L76](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/data_utils.py#L63-L76)). It retains document tails, so dividing the token budget by 4,096 does not determine the number of sequences.

[src/data_utils.py, L77–L85](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/data_utils.py#L77-L85) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        tokenized_sample = tokenized_sample[:, :min(tokenized_sample.shape[1], tokens_to_load)]
        while tokenized_sample.shape[1] > sequence_length:
            data.append(tokenized_sample[:, :sequence_length])
            tokenized_sample = tokenized_sample[:, sequence_length:]
            tokens_to_load -= sequence_length
        data.append(tokenized_sample)
        tokens_to_load -= tokenized_sample.shape[1]
    print_on_main(f"Total tokens loaded: {sum([sample.shape[1] for sample in data])}")
    return data
```

The model wrapper interrupts the first decoder block and stores arguments on CPU ([src/pruner.py, L56–L82](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L56-L82), [src/model_utils.py, L272–L291](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/model_utils.py#L272-L291)). Despite the broad regular expression, hooks are installed only on attention output and MLP down projections ([src/pruner.py, L132–L148](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L132-L148)). The Gram accumulator flattens token rows, converts to float and adds their outer products ([src/local_pruner.py, L51–L61](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L51-L61)).

[src/local_pruner.py, L123–L131](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L123-L131) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
    def prune(self, sparsities: List[float], expected_sparsity, error_accumulation) -> List[Tensor]:
        W = self.layer.weight.data.clone()
        W = W.float()
        dead = torch.diag(self.H) == 0
        B = W.t()
        B[dead,:] = 0  
        self.H += torch.eye(B.shape[0]).to(self.W_device) * torch.mean(torch.diag(self.H)) * 1e-2
        self.G = (self.H @ B)
        sparse_weights = self.step(B, sparsities, expected_sparsity, error_accumulation)
```

The transpose gives the paper's `[input,output]` orientation. The code clears weight rows with zero observed input energy, adds 1% of the mean Gram diagonal to every diagonal entry and forms `G = H B` from this damped matrix. Sections 2.2, Eqs. (2)–(4) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=3), [p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=4)) give the reconstruction objective and analytical estimates. The computed `G` is the right-hand side of the normal equations. For squared reconstruction against `XB`, the gradient at the unchanged matrix itself would be zero.

## 3. Score groups, remove them and refit the survivors

Each candidate begins from a fresh copy of `B`. Endpoints return that copy or an all-zero matrix. Interior points keep `int(group_count × (1 − sparsity))` groups ([src/local_pruner.py, L80–L98](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L80-L98)). Attention groups are contiguous slices of the **input** axis of `o_proj`, corresponding to concatenated heads. A down-projection group is one intermediate neuron ([src/local_pruner.py, L135–L144](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L135-L144)).

[src/local_pruner.py, L183–L192](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L183-L192) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
                    sl = slice(g * group_size, (g + 1) * group_size)
                    H_block = torch.linalg.inv(H_inv[sl, sl])  # ≈ H[sl, sl]
                    obj_mat[sl, :] = (H_block @ W[sl, :] / 2.0) + G[sl, :]
            else:
                diag_Hinv = torch.diag(H_inv)
                safe_den = (pruned_group_mask.to(W.dtype) + diag_Hinv).clamp_min(1e-12)
                obj_mat = (1.0 / safe_den)[:, None] * (W / 2.0) + G

            obj_val = (W * obj_mat).reshape(num_total_groups, group_size, cout).sum(dim=(1, 2))
            obj_val_masked = obj_val + 1e20 * pruned_group_mask.to(obj_val.dtype)
```

For a single live FFN row `w` and inverse Gram `K`, the score is `w·Gᵢ + ‖w‖²/(2Kᵢᵢ)`. Equation (4) puts an absolute value around the first term. The implementation preserves its sign. For a head it also uses the inverse of the corresponding diagonal **block** of `K`. This includes cross-channel terms. Summing instead of averaging equally sized heads alone would preserve ranking, but the block correction can change it.

Section 3.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=7)) describes removing one head or 16 neurons at a time. Here 1 and 16 are limits on the **number of update rounds** ([src/local_pruner.py, L18–L36](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L18-L36)).

[src/local_pruner.py, L171–L175](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L171-L175) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        update_rounds = max(int(min(update_iter, remaining_to_prune)), 1)
        base, extra = divmod(remaining_to_prune, update_rounds)
        groups_to_prune_each_round = torch.full((update_rounds,), base, dtype=torch.int, device=device)
        if extra > 0:
            groups_to_prune_each_round[:extra] += 1
```

For a 50% target with no groups already zero, all 16 selected heads are removed in one round. The 5,504 selected neurons are removed in 16 rounds of 344. Within a round the code sorts ascending and collects the selected group indices ([src/local_pruner.py, L194–L200](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L194-L200)).

[src/local_pruner.py, L202–L208](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L202-L208) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
            Hinv_block_inv = torch.linalg.inv(H_inv[pick_idx][:, pick_idx])  # ≈ H[pick_idx, pick_idx]
            W -= H_inv[:, pick_idx] @ Hinv_block_inv @ W[pick_idx, :]
            W[pick_idx, :] = 0
            H_inv -= H_inv[:, pick_idx] @ Hinv_block_inv @ H_inv[pick_idx, :]
            H_inv[pick_idx, :] = 0
            H_inv[:, pick_idx] = 0
            pruned_group_mask[pick_groups] = True
```

The same selected submatrix drives the weight correction and inverse downdate. After the final round the surviving indices `S` receive a fresh solve `W_S = H_SS⁻¹G_S` with a CPU fallback. Other rows stay zero ([src/local_pruner.py, L210–L220](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L210-L220)). This refits the chosen support for the damped quadratic. It goes beyond the incremental adjustment in Appendix A.2, Algorithm 1 ([p. 24](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=24)).

## 4. Check which state is propagated

**Main body.** Section 2.3, Eq. (5) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=4)), and Appendix Algorithm 2 ([p. 24](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=24)) combine the candidate outputs with normalized weights proportional to `1 − sparsity`. For alternatives at 0% and 50% sparsity, that would give their outputs weights 2/3 and 1/3 respectively. The active branch is materially different.

[src/local_pruner.py, L74–L80](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L74-L80) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        if dist_utils.is_main():
            torch.cuda.empty_cache()
            sparse_weights = []
            expected_activation = torch.zeros_like(B.t(), device=device, dtype=dtype)
            expected_sparsity = 0

            for i, sparsity in enumerate(sparsities):
```

The caller supplied each projection's current center at [src/pruner.py, L157–L168](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L157-L168). The assignment above overwrites that argument with zero.

[src/local_pruner.py, L100–L108](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/local_pruner.py#L100-L108) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
                if error_accumulation and sparsity == expected_sparsity:
                    # Update: Median version (line 99-100) of weighted expectation error accumulation (line 101-105), faster
                    expected_activation = B_sol.t().contiguous().to(device=device, dtype=dtype)
                    self.layer.weight.data = expected_activation
            #     if error_accumulation:
            #         expected_activation += B_sol.t().contiguous().to(device=device, dtype=dtype) * (1 - sparsity)
            #         expected_sparsity += 1 - sparsity
            # if error_accumulation:
            #     self.layer.weight.data = expected_activation / expected_sparsity
```

The condition compares **absolute sparsity** to zero. It does not compare the signed level to zero. If the grid includes the dense endpoint, that candidate is copied into the live layer, subject to the earlier dead-input handling. If the grid excludes it, this branch leaves the existing projection untouched. The commented weighted sum does not run. Even the comment describing a median is inconsistent with the active test.

All candidate matrices are saved regardless of that choice, one same-shaped tensor per projection and signed level ([src/pruner.py, L168–L176](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L168-L176)). The runner then executes the block once more and forwards its actual output to the next decoder block ([src/pruner.py, L92–L117](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/pruner.py#L92-L117)). A second pass therefore exists, but it cannot supply the weighted mixture in Eq. (5) on this path.

## 5. Score a subnet against the dense model

Section 2.4, Eq. (6) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=5)) permits intermediate activation errors and a logit KL term. Section 3.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=7)) specifies vocabulary-logit validation. The second command selects `sparse_kl`, 8,192 teacher entries per position, 128 offspring and a three-stage token budget ([script/example.sh, L58–L77](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/script/example.sh#L58-L77)). It loads a fresh dense model and draws FineWeb-Edu samples through the same loader ([search_sparsity_dist.py, L136–L176](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L136-L176), [src/data_utils.py, L122–L140](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/data_utils.py#L122-L140)).

[search_sparsity_dist.py, L205–L210](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L205-L210) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        for i in pbar:
            with torch.no_grad():
                logits = model(calibration_data[i].to(device)).logits.cpu()
                topk_values, topk_indices = logits.topk(k=args.kl_topk, dim=-1)
                target_logits.append((topk_values, topk_indices.to(torch.int32)))
                total_memory_usage += calculate_tensor_memory(topk_values) + calculate_tensor_memory(topk_indices)
```

Before any sparse weights are loaded, the code caches teacher values and indices on CPU. If all 4,194,304 positions have 8,192 cached values, BF16 values plus int32 indices alone would occupy `4,194,304 × 8,192 × 6 = 192 GiB`. This is a conditional storage calculation. The actual logits dtype matters. Section 3.5's GPU and disk estimates ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=9)) do not account for this host allocation.

[src/metric_utils.py, L105–L115](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/metric_utils.py#L105-L115) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
        lm_logits = model(inputs).logits.gather(dim=-1, index=target_ids.to(torch.int64))
        # Shift logits and labels for next token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_targets = targets[:, :-1, :]
        # Compute loss
        loss = F.kl_div(
            shift_logits.reshape(-1, shift_logits.size(-1)).log_softmax(dim=-1),
            shift_targets.reshape(-1, shift_targets.size(-1)).log_softmax(dim=-1),
            log_target=True,
            reduction="batchmean",
        )
```

The student is gathered at **teacher-selected** indices. Both sets of logits drop the last position of each fragment and are normalized over the retained vocabulary before computing teacher-to-student KL. Probability mass outside the selected set is invisible to this score. This is a conditional distribution comparison. The selected branch does not compute a hidden-state MSE or full-vocabulary KL ([search_sparsity_dist.py, L40–L46](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L40-L46)). A running average accounts for fragment size ([src/metric_utils.py, L117–L122](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/metric_utils.py#L117-L122)).

## 6. Preserve the per-family budget while searching

The search sorts projection directory names and starts with a list of zero offsets ([search_sparsity_dist.py, L214–L220](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L214-L220)). Level zero now denotes each projection's **center**, which can already be sparse. The loader replaces only matrices whose requested level differs from the cached state ([search_sparsity_dist.py, L29–L37](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L29-L37)). This implements the just-in-time switching described in Section 3.5.

The number of pair shifts is the smaller of two independent draws from 1 through 4. Each decrement requires an existing lower-level file ([search_sparsity_dist.py, L253–L268](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L253-L268)). The corresponding increment must pass a parity test.

[search_sparsity_dist.py, L270–L279](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L270-L279) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
                while True:
                    incr_id = random.randint(0, len(offspring) - 1)
                    layer_name = layer_names[incr_id]
                    level = offspring[incr_id]
                    if abs(level + 1) > args.max_level or target_id == -1 or (target_id + incr_id) % 2 != 0:
                        continue
                    if os.path.exists(os.path.join(args.sparse_weights_path, layer_name, f"{level + 1}.pth")):
                        break
                offspring[decr_id] -= 1
                offspring[incr_id] += 1
```

With exactly the two saved directories per decoder block, lexical sorting pairs `mlp.down_proj` and `self_attn.o_proj`. Equal index parity therefore confines a transfer to one family. One level down plus one up preserves that family's nominal count because each family uses its own fixed spacing. This invariant depends on the directory layout. The code does not recount physical parameters after each mutation. It rejects duplicate offspring and excessive total offset magnitude ([search_sparsity_dist.py, L281–L286](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L281-L286)).

[script/example.sh, L72–L77](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/script/example.sh#L72-L77) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```bash
                --offspring 128 \
                --generations ${GENERATIONS[R-1]} \
                --tokens_per_selection 2048 16384 131072 \
                --survivors_per_selection 16 4 2 \
                --sparse_weights_path ./Cached-Supernets/${MODEL}-${SPARSITY}-iteration${R} \
                --configuration_name ${MODEL}-${SPARSITY}.txt
```

Every selection call draws a common random minibatch for all candidates in that stage, truncating the last fragment to its budget. It loads and scores each candidate in sequence, then returns the lowest-scoring indices ([search_sparsity_dist.py, L60–L93](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L60-L93)). The successive stages keep 16, four and **two** candidates. The current parent can rejoin the last stage. Only the first survivor becomes the new parent ([search_sparsity_dist.py, L288–L310](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L288-L310)). Thus the single-winner description on [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/db2cbf43a349bc866111e791b58c7bf4-Paper-Conference.pdf#page=7) holds for the transition to the next generation.

## 7. Distinguish the saved winner from the final measurement

At the beginning of each generation the parent is explicitly loaded and its WikiText-2 perplexity is checked every fifth generation ([search_sparsity_dist.py, L230–L248](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L230-L248)). The test loader uses every complete 4,096-token window of the joined test text. Its test branch ignores the requested sample count ([src/data_utils.py, L39–L60](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/data_utils.py#L39-L60)). Perplexity exponentiates the token-weighted mean shifted cross-entropy ([src/metric_utils.py, L22–L40](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/metric_utils.py#L22-L40)).

[search_sparsity_dist.py, L86–L93](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L86-L93) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
    fitnesses = []
    for candidate in candidates:
        load_layers(model, layer_names, candidate, sparse_weights_path)
        fitness = compute_fitness(model, calibration_minibatch, fitness_fn, target_logits_minibatch)
        fitnesses.append(fitness)
    # Keep only best
    best_ids = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]
```

The selection loop leaves the **last evaluated** candidate loaded. Sorting returns a winning list without installing the winning weights.

[search_sparsity_dist.py, L312–L324](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L312-L324) · commit `cc73bc219457bf5f373a06fd33fd1592c7a2c98c`

```python
    # Save final configuration
    with open(os.path.join(args.sparse_weights_path, args.configuration_name), "w") as f:
        f.write("\n".join([f"{layer_name}: {level}" for layer_name, level in zip(layer_names, parent)]))
    # Log final configuration
    print("Final configuration:")
    print(parent)
    # Final evaluation
    for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
        if args.lowmem_eval:
            ppl_eval = compute_perplexity_layer_per_layer(model, eval_dataset, offload=True)
        else:
            ppl_eval = compute_perplexity(model, eval_dataset)
        print(f"{eval_dataset_name}: {ppl_eval:.2f}")
```

After the last generation there is no next iteration to reload the new parent. The configuration file names the selected winner, but final perplexity can belong to a different subnet. The separate `best_wikitext2_ppl` variable records the minimum of periodic evaluations ([search_sparsity_dist.py, L238–L248](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L238-L248), [search_sparsity_dist.py, L325–L336](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/search_sparsity_dist.py#L325-L336)). The helper at [src/model_utils.py, L359–L384](https://github.com/AMD-AGI/Tyr-the-Pruner/blob/cc73bc219457bf5f373a06fd33fd1592c7a2c98c/src/model_utils.py#L359-L384) can install a saved mapping into a matching model from its level files. The mapping alone contains no weights.

**Verification limits.** This is a static trace of the recorded snapshot. The example evaluates full-shaped projection tensors containing zeros. It does not physically slice the associated Q/K/V or gate/up weights into smaller dense modules or export a compact inference checkpoint. No downloaded code, pruning, search or benchmark was run. The selected subnet, measured memory, final metrics and follow-on quantization experiments remain unverified.
