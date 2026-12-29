# GuidedQuant | Which output errors matter to the language-model loss?

**Jinuk Kim, Marwa El Halabi, Wonpyo Park, Clemens JS Schaefer, Deokjae Lee, Yeonhong Park, Jae W. Lee and Hyun Oh Song.** *GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf)

For calibration token rows $X$, weight columns $W$ and layer outputs $Z=XW$, [§3.1, Eqs. (4)–(6), p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=4) weights each output discrepancy by the derivative of the final loss with respect to that particular output. The squared objective is $\|(\partial\ell/\partial Z)\odot X(W-\widehat W)\|_F^2$. Within each output channel this preserves interactions among input coordinates. Interactions across outputs and layers are omitted. GuidedQuant supplies the resulting quadratic form to a quantizer. LNQ is the paper's solver for a scalar codebook per output.

**Execution path.** The [two-stage scalar example](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/README.md#L143-L163) in [snu-mllab/GuidedQuant at `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`](https://github.com/snu-mllab/GuidedQuant/tree/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953) uses Llama-2-7b-hf, two bits and four guidance groups. The local checkout is `ptq/codebases/GuidedQuant`. The trace follows a fresh run, then identifies where cached files can change the path. The other integrations are distinguished at the end.

## 1. Prepare a common token stream and an initial quantizer

**Main body.** [§5.1, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=8) uses 1,024 samples of 4,096 tokens from RedPajama for weight-only quantization. [§4.2, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) starts LNQ from SqueezeLLM assignments. [Appendix C.1, p. 14](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=14) specifies $g=4$ for the 7B example.

**Released code.** The first script passes the same precision as seed and parent. The second consumes the initial labels and lookup tables alongside a new set of guidance matrices.

[scripts/run_sqllm.sh, L13–L16](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/scripts/run_sqllm.sh#L13-L16) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```bash
python quantize.py "$MODEL_NAME" \
  --seed_precision "$BITS" --parent_precision "$BITS" \
  --dataset redpajama --seq_len 4096 --num_examples 1024 \
  --num_groups "$NUM_GROUPS" $MODE_OPT
```

[scripts/run_lnq.sh, L13–L16](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/scripts/run_lnq.sh#L13-L16) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```bash
python layerwise_nuq.py "$MODEL_NAME" \
  --seed_precision "$BITS" \
  --dataset redpajama --seq_len 4096 --num_examples 1024 \
  --num_groups "$NUM_GROUPS" $MODE_OPT
```

[The first parser](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/quantize.py#L4-L40) and [the second](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/layerwise_nuq.py#L12-L48) both default to packing. [The Llama specification](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/analyzer/architectures/llama.yaml#L1-L12) lists Q, K, V, attention output, gate, up and down projections. [The token loader](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/datautils.py#L175-L198) reuses a saved token file when available and otherwise selects its RedPajama sampler.

**Comparison.** The first stage fits the initialization and gathers information for the second stage. [The LNQ driver](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_main.py#L126-L155) returns when the initialization directory is absent, even if all Hessians exist. The output gradient for one token must later be paired with the input for that same token. Matching shapes alone cannot certify that pairing.

## 2. Gather two different squared gradients during one pass over calibration data

**Main body.** [§2, Eq. (3), p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=3) uses diagonal Fisher weights for scalar clustering. [§3.2, Algorithm 1, lines 1–2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=5) separately requires $s_{tk}=|J_k|^{-1}\sum_{j\in J_k}(\partial\ell/\partial Z_{tj})^2$ for contiguous output groups $J_k$.

**Released code.** [The driver](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/main.py#L141-L177) requests both statistics. [The backward pass](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L131-L146) uses the input as labels, obtains the model loss per sequence and calls backward once per sequence. A hook on each weight squares its gradient before accumulation.

[any_precision/quantization/gradients.py, L142–L146](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L142-L146) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
    for tokens in tqdm(input_tokens, desc="Calculating gradients"):
        tokens = tokens.to(model.device).unsqueeze(0)
        outputs = model(input_ids=tokens, labels=tokens)
        loss = outputs.loss
        loss.backward()
```

[The separate hook on module outputs](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L93-L126) squares each entry before averaging across the last dimension.

[any_precision/quantization/gradients.py, L103–L110](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L103-L110) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
                    bsz, seq_len, hidden_dim = grad.shape
                    group_size = hidden_dim // num_groups

                    grad_squared = (grad.float() * 1e3).pow(2).view(bsz, seq_len, num_groups, group_size)
                    mean_squared_grad = grad_squared.mean(dim=-1)  # -> [bsz, seq_len, num_groups]

                    # Move to CPU and store
                    saliency_data[layer_idx][module_name].append(mean_squared_grad.bfloat16().cpu())
```

**Comparison.** This implements the $10^3$ gradient multiplier specified below Algorithm 1. Squaring makes the multiplier $10^6$ in the guidance matrix. The positive global scale preserves an unregularized minimizer, though it changes the relative strength of a fixed additive regularizer. [The saved saliency files](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L175-L206) retain example, token and group axes in bfloat16. The accumulated squared **weight** gradients serve the initializer.

**Cache condition.** [The filename for weight gradients](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/main.py#L94-L109) omits the number of groups. [An early return](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L48-L51) on that file alone bypasses output hooks. Changing $g$ can therefore leave the required saliency directory missing even when the first script reports a cache hit.

## 3. Initialize scalar labels by weighted one-dimensional clustering

**Main body.** [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=6) represents one output vector by $Pc$ for a one-hot assignment matrix $P$ and $2^b$ entries $c$. [§4.2, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) specifies a feasible initial assignment.

**Released code.** [Row preparation](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/quantize.py#L86-L139) masks zero weights out of the sample importance, sorts by scalar value, and forms weighted prefix sums. A vanishing total importance triggers uniform weighting. At two bits there are four centroids.

[any_precision/quantization/quantize.py, L145–L154](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/quantize.py#L145-L154) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
                if n_cluster > 2:
                    centroids, cluster_borders = flash1dkmeans.numba_kmeans_1d_k_cluster(
                        sorted_X=sorted_X,
                        n_clusters=n_cluster,
                        max_iter=50,
                        weights_prefix_sum=sorted_weights_prefix_sum,
                        weighted_X_prefix_sum=sorted_weighted_X_prefix_sum,
                        weighted_X_squared_prefix_sum=sorted_weighted_X_squared_prefix_sum,
                        start_idx=0,
                        stop_idx=len(sorted_X),
```

[The refinement loop](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/quantize.py#L12-L29) has zero iterations because both bit widths are two. [The label inverse permutation](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/quantize.py#L178-L190) restores input order. [The writer](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/quantize.py#L209-L227) saves half-precision centroids and unsigned byte labels.

**Comparison.** Each PyTorch output row is one column of the paper's $W$. The weighted scalar clusters give a feasible start. They have yet to account for off-diagonal terms in the GuidedQuant matrix.

## 4. Accumulate each group's input covariance with token-specific weights

**Main body.** [§3.2, Eq. (7) and Algorithm 1, lines 3–5, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=5) replace the separate matrix for every output with $H_k=X^\top\operatorname{Diag}(s_{:k})X$. A solver then uses that matrix for the entire group.

**Released code.** [The activation pass](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L495-L525) loads layer saliencies, merges adjacent groups by averaging if necessary, splits by example and [creates float32 accumulators](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L302-L326). [Each batch](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L218-L229) advances the saliency cursor and flattens examples and tokens together.

[any_precision/quantization/activations.py, L231–L236](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L231-L236) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
        sal_weighted_X = torch.einsum("nj,ng->njg", X, S)
        block = torch.einsum("ni,njg->ijg", X, sal_weighted_X)
        if torch.isnan(block).any():
            raise ValueError(f"batch {self.index} XTX is nan")
        else:
            self.XTX.add_(block)
```

[Parallel workers](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L376-L386) sum partial matrices. [The collector](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L543-L578) writes each layer's matrices, runs the floating layer and advances its outputs as the next inputs. [The solver loader](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L358-L393) moves the group axis from last to first when necessary.

**Comparison.** The first contraction multiplies one copy of $X$ by $s$ and the second supplies the other copy of $X$. There is no extra square of $s$. The result is reusable across bit widths. [A complete existing Hessian directory](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/activations.py#L415-L419) bypasses this accumulation.

**A control that needs inspection.** The parser describes `--is_nosal` as disabling guidance. [Path construction](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_main.py#L48-L69) adds a suffix to Hessian and result directories, but preserves the saliency path. [The actual call](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_main.py#L140-L145) still invokes the same saliency-weighted routine. With freshly generated matrices the flag alone does not establish an ordinary $X^\top X$ baseline.


## 5. Fit independent codebooks in a shared metric

**Main body.** [§4.2, Eq. (9) and Algorithm 2, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=6) solve $P^\top HPc=P^\top Hw$ for fixed labels. Writing $H=LL^\top$ gives a least-squares system with design $L^\top P$ and target $L^\top w$.

**Released code.** [LNQ loads one label and centroid set per row](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L315-L345). The assertion `group_count == 1` means one codebook per output row. It is compatible with four groups of output rows sharing four Hessians. [The solver](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L220-L241) first tries Cholesky unchanged. On failure it raises diagonal damping geometrically, starting at $10^{-5}$ times the mean diagonal. [Centroid fitting](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L137-L158) recomputes the Cholesky factors, transposes them and processes 64 output channels at once. The channel count must be divisible by $64g$.

[any_precision/quantization/layerwise_quantize.py, L166–L169](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L166-L169) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
            X_batch = reduced_X_blk[st_idx_inp:end_idx_inp].to(device)
            P_batch = torch.nn.functional.one_hot(labels_batch.long(), num_classes=C.shape[-1]).float()  # (i, j, c)
            A_batch_tmp = torch.einsum('bj,ijc->ibc', X_batch, P_batch) # Shape: (output_dim, num_samples, n_cluster)
            b_batch_tmp = torch.einsum('bj,ij->ib', X_batch, W[st_idx:end_idx]).unsqueeze(-1) # Shape: (output_dim, num_samples, 1)
```

[Regularization](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L177-L194) appends $\sqrt{10^{-7}}I$ to the design and zeros to the target before `torch.linalg.lstsq`.

[any_precision/quantization/layerwise_quantize.py, L187–L194](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L187-L194) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
        A_batch = torch.cat([A_batch.transpose(1, 2), I], dim=2).transpose(1, 2)
        zeros = torch.zeros((batch_size, n_cluster, 1), dtype=dtype, device=device)
        b_batch = torch.cat([b_batch, zeros], dim=1)

        ##################################

        # Compute the least squares solution for this batch
        C_hat_batch = torch.linalg.lstsq(A_batch, b_batch).solution  # Shape: (output_dim, num_samples, n_cluster)
```

**Comparison.** Both right-hand operands are multiplied by the same $L^\top$. This agrees with Eq. (9) even though the explanatory sentence on p. 6 prints $Lw$ for the target. The $10^{-7}$ ridge handles unused labels separately from the adaptive damping applied to $H$.

## 6. Update each assignment by cyclic coordinate descent

**Main body.** [§4.2, Eq. (11), p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) rounds $w_i-\sum_{j\ne i} H_{ij}(\widehat w_j-w_j)/H_{ii}$ to the nearest current centroid. An updated coordinate affects later coordinates during the same sweep.

**Released code.** [The current labels](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L61-L84) reconstruct a feasible $\widehat W$. Code stores weights as rows. It therefore divides *columns* of the symmetric $H$ by their respective diagonals.

[any_precision/quantization/layerwise_quantize.py, L86–L95](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L86-L95) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
    for i in range(num_groups):
        H_grp_diag = H_grp[i, torch.arange(d), torch.arange(d)]
        H_grp_diag = H_grp_diag.reshape(1, 1, -1)
        H_grp[i, :, :] = H_grp[i, :, :] / H_grp_diag

    cd_block_size = 128

    for k in range(cd_cycles):

        B_grp = torch.bmm(W_hat_grp - W_grp, torch.tril(H_grp, diagonal=-1))
```

For coordinate $i$, the strictly lower triangle supplies contributions from $j>i$, the coordinates that have yet to change in this cycle.

[any_precision/quantization/layerwise_quantize.py, L103–L112](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L103-L112) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
                index = torch.arange(update_idx, update_idx + 1, device=device)
                sol = W_grp[:, :, index] - B_grp[:, :, index]

                assert sol.shape == (num_groups, group_size, 1)

                sol_dist = torch.abs(sol - C_grp) # Shape: (num_groups, group_size, n_cluster)
                min_dist, argmin_dist = sol_dist.min(dim=-1) # Shape: (num_groups, group_size)

                assignments[:, index] = argmin_dist.reshape(-1, 1)
                W_hat_grp[:, :, index] = torch.gather(C_grp, dim=-1, index=argmin_dist.unsqueeze(-1))
```

[any_precision/quantization/layerwise_quantize.py, L114–L118](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L114-L118) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
                if update_idx < end_idx - 1:
                    B_grp[:, :, update_idx + 1:end_idx] += torch.bmm(W_hat_grp[:, :, index] - W_grp[:, :, index], H_grp[:, index, update_idx + 1:end_idx])
                pb.update(1)
            
            B_grp[:, :, end_idx:] += torch.bmm(W_hat_grp[:, :, start_idx:end_idx] - W_grp[:, :, start_idx:end_idx], H_grp[:, start_idx:end_idx, end_idx:])
```

**Comparison.** The subtraction implements the sign in Eq. (11) for the residual $\widehat W-W$. The code immediately propagates a change through the rest of its 128-coordinate block and applies one matrix product to later blocks. [Appendix C.3, Algorithms 3–4, pp. 15–16](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=15) explains this schedule. The block width controls batching. It has no effect on which coordinates share the lookup table.

## 7. Count alternations and keep the best completed fit

**Main body.** [Algorithm 2, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=6) alternates a codebook solve and $K$ label sweeps $T$ times, then solves once more. [Proposition 4.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) concerns descent of the ideal objective. [Appendix C.2, p. 14](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=14) uses $T=2,K=4$ for 7B.

**Released code.** [The defaults](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/layerwise_nuq.py#L32-L37) are three iterations and four cycles. [The outer loop](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L243-L269) starts by evaluating the seed and skips the label update at iteration zero.

[any_precision/quantization/layerwise_quantize.py, L251–L256](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L251-L256) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
    for iteration in range(num_iterations):
        start_time = time.time()

        ######### Update P #########
        if iteration > 0:
            labels = update_P(W, H, labels, C, cd_cycles=cd_cycles)
```

[The objective](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L34-L50) gathers centroids, forms residuals, sums their quadratic errors over groups and averages over row positions inside a group. With equally sized groups this differs from the sum in Eq. (7) by a constant factor.

[any_precision/quantization/layerwise_quantize.py, L272–L279](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L272-L279) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
        if current_obj_value < best_obj_value:
            best_obj_value = current_obj_value
            best_labels, best_C = labels.detach().cpu().clone(), C.detach().cpu().clone()
            logging.info(f"Iteration {iteration + 1} (C update): Objective: {current_obj_value:.4f} | Improved and using this one.")
        else:
            logging.info(f"Iteration {iteration + 1} (C update): Objective: {current_obj_value:.4f} | Not improved. Using previous best values.")
            labels, C = best_labels, best_C
            break  # Early stopping
```

**Comparison.** The longest 7B schedule is codebook, four sweeps, codebook, four sweeps, final codebook. The three iterations thus realize two full alternations. A tie or increase after a codebook fit stops the process and restores the best complete pair, including the seed if needed. The selection score excludes the explicit ridge penalty. A logged intermediate label-only fit is not a separate candidate. The same script has no 70B-specific reduction to the appendix's $T=1$.

## 8. Save indices and lookup tables, then execute either inference branch

**Main body.** [§4.1 and Eq. (8), p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=6) require one scalar index per weight and one table per output. [§5.1, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=8) identifies Any-Precision-LLM as the non-uniform scalar implementation.

**Released code.** [The layer writer](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_quantize.py#L398-L428) reduces the fitted tables to float16 and the labels to bytes. [The final call](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/layerwise_main.py#L204-L211) fixes both precisions to the chosen width.

[any_precision/quantization/pack.py, L101–L110](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/pack.py#L101-L110) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
        qweight_flattened = layer_weights[name].flatten()
        bitarray = np.empty((parent_precision, len(qweight_flattened) // 8), dtype=np.uint8)
        mask = 1 << (parent_precision - 1)  # MSB first
        for bit in range(parent_precision):
            curbitpack = np.packbits((qweight_flattened & mask).astype(bool))
            bitarray[bit] = curbitpack
            mask >>= 1

        bitarray = bitarray.reshape((parent_precision, N, K // 8))
        weighttensor = _permute_bitmaps_int32(bitarray)
```

[The packer](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/pack.py#L112-L123) pairs those bit planes with `lut2` in this example. [The checkpoint](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/pack.py#L190-L203) contains model state, configuration with architecture and precision metadata, and tokenizer files. [Loading](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/modules/AnyPrecisionForCausalLM.py#L124-L165) replaces target modules with [packed buffers](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/modules/AnyPrecisionLinear.py#L36-L55) before [checkpoint dispatch](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/modules/AnyPrecisionForCausalLM.py#L55-L86).

[any_precision/modules/AnyPrecisionLinear.py, L69–L74](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/modules/AnyPrecisionLinear.py#L69-L74) · commit `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953`

```python
        if x.numel() // x.shape[-1] > 1:
            weight = ap_gemv.anyprec_dequant(self.qweight, self._buffers[f'lut{w_bits}'].to(torch.float16), w_bits).to(x.dtype)
            x = torch.matmul(x, weight.T)
        else:
            anyprec_gemv(x.to(torch.float16), self.qweight, self._buffers[f'lut{w_bits}'].to(torch.float16), self.output, w_bits)
            x = self.output.to(x.dtype)
```

**Comparison.** A single flattened input row invokes the packed matrix-vector operator. Multiple rows trigger explicit dequantization and matrix multiplication. [Bias addition and output clamping](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/modules/AnyPrecisionLinear.py#L76-L79) follow. Neither the saliency tensor nor the Hessians are inference inputs. Rounding the fitted tables to half precision also means that the floating optimization score precedes the final storage conversion.

## 9. Locate the two other uses of the GuidedQuant metric

**Main body.** [§5, pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25d/kim25d.pdf#page=7) also inserts the group metric into vector and weight-and-activation methods. Each supplies its own solver in Algorithm 1.

**Released code.** The [QTIP example named in the README](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/README.md#L215-L222) points to [a launcher](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/exps/lufree_noft_qtip.sh#L61-L79) that omits [the opt-in saliency flag](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/quantize_llama/quantize_finetune_llama.py#L58-L64). [The separate guided launcher](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/exps/lufree_noft_ours.sh#L71-L90) supplies that flag and [selects four matrices for 7B](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/exps/lufree_noft_ours.sh#L20-L32). [Loading](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/lib/algo/finetune.py#L180-L200) distinguishes ordinary Hessians from the grouped cache. [The guided path](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/qtip/lib/algo/finetune.py#L252-L280) factors and quantizes each group separately with LDLQ.

For SpinQuant [the 7B launcher](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/spin_quant/scripts/2_eval_ptq_guided_save_wikitext2_7b_g1.sh#L30-L38) uses WikiText2, 128 sequences of 2,048 tokens and one guidance group. [The dispatch](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/spin_quant/eval_utils/main.py#L88-L92) routes to [the weighted input contraction](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/spin_quant/eval_utils/gptq_guided_utils.py#L63-L78) in guided GPTQ. Even $g=1$ preserves the variation of saliency across tokens.

**Scope.** The scalar recipe is traced from token acquisition to inference. The QTIP and SpinQuant checks establish where guidance enters those pipelines. Separate end-to-end execution, imported clustering and CUDA kernel internals, and checkpoint quality remain unverified.
