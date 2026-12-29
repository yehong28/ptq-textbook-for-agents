# ZS-SVD | Which singular direction can the model afford to lose next?

**Ali Abbasi, Chayne Thrash, Haoran Qin, Shansita Sharma, Sepehr Seifi and Soheil Kolouri.** *Zero Sum SVD: Balancing Loss Sensitivity for Low Rank LLM Compression*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf) · [Pinned source tree](https://github.com/mint-vu/Zero-Sum-SVD/tree/37e73f60875dbd5f0bf06327ae51d182c19fea33)

ZS-SVD makes two decisions. Inside each linear layer, the next candidate is the smallest remaining singular value of an activation-weighted matrix. Across layers, a signed estimate of the loss change determines which candidate to remove. The running sum measures predicted changes on the gradient sample. It gives no guarantee about held-out loss.

**Execution path.** Follow `bash scripts/run_remap_quant.sh 0.4` in `ptq/codebases/git-clones/mint-vu/Zero-Sum-SVD/37e73f60875dbd5f0bf06327ae51d182c19fea33`. Contrast the same script at `0.6` and the separate multistage script where the choices differ. All excerpts refer to that commit.

**Notation.** A projection has weight $W\in\mathbb R^{m\times n}$, with inputs $X\in\mathbb R^{n\times T}$ arranged as token columns. Write $L$ for the input covariance factor called $S$ in the paper. The code uses `S` for the singular values of $A=WL$. Let $G$ be the loss gradient with respect to $W$.

## 1. Separate the profiling data from the gradient sample

**Main body.** [§5, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=6) specifies attention and feed-forward projections and a WikiText-2 calibration set of 256 sequences of length 2,048. [§4.4, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=5) introduces a mixed-precision representation.

**Released code.** [README.md, L107–L134](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/README.md#L107-L134) lists the launchers. The remap script defaults to `jeffwan/llama-7b-hf` and branches on the literal string `0.6`. Only that branch sets `--quantize_8_bit`. [scripts/run_remap_quant.sh, L23–L33](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/scripts/run_remap_quant.sh#L23-L33)

[scripts/run_remap_quant.sh, L38–L42](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/scripts/run_remap_quant.sh#L38-L42)

```bash
    --global_prune_ratio "$PRUNE_RATIO" --keep_rank_ratio "$KEEP_RANK_RATIO" \
    --num_stages 1 --nsamples_gradient_subset 1 \
    --selection_mode zero_sum --importance_seq_len 2048 \
    --sub_with_teacher_module \
    --eval_ppl --save_after_truncation "$QUANT_FLAG"
```

[compression/args.py, L23–L54](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/args.py#L23-L54) and [main_zero_sum.py, L185–L208](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L185-L208) supply the dataset, seed 3 and sequence length. The standard sampler joins training text, chooses random character offsets, tokenizes windows, skips short windows and appends the previous batch when the next is available. Thus 256 is a requested count. The cache key omits model identity. Reusing a cache with a different tokenizer can change what the model sees. [utils/data_utils.py, L50–L78](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/data_utils.py#L50-L78) [utils/data_utils.py, L110–L112](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/data_utils.py#L110-L112) [utils/data_utils.py, L133–L160](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/data_utils.py#L133-L160) [utils/data_utils.py, L190–L191](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/data_utils.py#L190-L191)

The distinction matters for the signed scores. Profiling sees the calibration loader. The gradient routine takes the first available example under this launcher's limit of one, shifts logits and labels for next-token cross-entropy, differentiates the valid-token mean and averages accumulated FP32 gradients over processed batches. [compression/gradient.py, L270–L304](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L270-L304) [compression/gradient.py, L87–L110](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L87-L110) [compression/gradient.py, L124–L160](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L124-L160) [compression/gradient.py, L170–L231](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L170-L231)

[compression/gradient.py, L107–L110](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L107-L110)

```python
    for batch in tqdm(cali_data, desc="Computing gradients", total=total_samples):
        # Stop if we already used the requested number of samples
        if max_grad_samples is not None and global_sample_ptr >= max_grad_samples:
            break
```

## 2. Form the matrix whose spectrum will be truncated

**Main body.** [§§3.1–3.3, Eqs. 1–6, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=3) relate output error on $X$ to a Frobenius norm in transformed coordinates. If $LL^\top=XX^\top$, then $\|(W-W')X\|_F^2=\|(W-W')L\|_F^2$. Truncating the SVD of $WL$ minimizes the latter at a given rank.

**Released code.** The seven target names are in [utils/correction_utils.py, L83–L94](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L83-L94). Profiles share a factor across Q, K and V from the input normalization output, and another across gate and up from the post-attention normalization output. Output and down projections use their own inputs. Hooks accumulate FP32 Gram matrices. [compression/profiling.py, L52–L96](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L52-L96) [compression/profiling.py, L124–L134](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L124-L134) [compression/profiling.py, L161–L208](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L161-L208) [compression/profiling.py, L266–L300](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L266-L300)

[compression/profiling.py, L213–L218](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L213-L218)

```python
            n = max(1, N_dict[layer_idx])
            cov = (gram.float() / n)
            cov = 0.5 * (cov + cov.transpose(0, 1))  # symmetrize

            # Small diagonal jitter for numerical stability
            cov = cov + eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
```

The factor comes from Cholesky, with an eigenvalue-clamped fallback. [compression/profiling.py, L221–L249](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/profiling.py#L221-L249) Consequently the squared residual measured by the singular tail here corresponds to $\|(W-W')X\|_F^2/T+\epsilon\|W-W'\|_F^2$ for the regularized covariance, before any further numerical repairs. The ridge changes the relative penalty in poorly observed directions.

## 3. Compute a signed first-order loss change

**Main body.** [§4.1, Eqs. 7–8, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=3) and [Eqs. 9–10 and Fig. 1, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=4) give $H=GL^{-\top}$ for the gradient in transformed coordinates. Removing component $i$ changes $A$ by $-\sigma_i u_i v_i^\top$, so its predicted loss change is $-\sigma_i (U^\top H V)_{ii}$.

**Released code.** The ordinary path retrieves $G$ and $L$, falling back to zero and identity respectively if missing. It uses an explicit inverse by default, takes a reduced SVD, sorts the singular values in descending order and saves both the factors and the signed diagonal. [compression/gradient.py, L379–L419](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L379-L419) [compression/gradient.py, L458–L469](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L458-L469) [compression/args.py, L67–L68](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/args.py#L67-L68) [compression/importance.py, L54–L76](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/importance.py#L54-L76)

[compression/importance.py, L79–L83](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/importance.py#L79-L83)

```python
    M = U.transpose(0, 1) @ H @ V
    grad_sigma = torch.diagonal(M, dim1=-2, dim2=-1).contiguous()
    saliency = grad_sigma.abs()

    return S, grad_sigma, saliency, U, Vh
```

The absolute `saliency` returned alongside the diagonal would lose the sign. The `zero_sum` planner keeps the original spectral ordering and reads the signed gradient at the tail. [compression/planning.py, L110–L137](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L110-L137) [utils/correction_utils.py, L165–L182](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L165-L182)

[utils/correction_utils.py, L183–L187](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L183-L187)

```python
        if self.beta_mixing is None:
            if self.delta_order == "second_order":
                return -sigma * grad_sigma + 0.5 * (sigma ** 2) * (grad_sigma ** 2)
            else:
                return -sigma * grad_sigma
```

## 4. Spend the rank budget across layers

**Main body.** [§4.2, Fig. 2 and Eq. 11, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=4) orders candidates locally by increasing singular value. Across layers the algorithm prefers a small change of the sign that pushes the accumulated estimate toward zero. [§§4.2 and 4.4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=5) distinguish the usual two-factor cost and remapping.

**Released code.** The driver computes importance before the loop, sets the remap retention target from the initial parameter count, and builds module states for the stage. [main_zero_sum.py, L354–L368](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L354-L368) [main_zero_sum.py, L553–L582](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L553-L582) [compression/planning.py, L140–L189](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L140-L189) Two heaps order candidates by absolute change, breaking ties with an insertion counter. Zero enters the positive heap. An empty preferred heap permits the other sign. [compression/planning.py, L302–L304](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L302-L304) [utils/correction_utils.py, L289–L303](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L289-L303) [utils/correction_utils.py, L330–L339](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L330-L339)

[compression/planning.py, L394–L397](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L394-L397)

```python
        prefer_positive = running_sum <= 0.0
        st, delta, idx = pop_one(prefer_positive)
        if st is None:
            break
```

Acceptance advances one module's tail, updates the running sum, charges the budget and pushes that module's next candidate if available. The loop stops at the budget or on candidate exhaustion. [compression/planning.py, L383–L443](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L383-L443)

[compression/planning.py, L406–L411](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L406-L411)

```python
        running_sum += delta

        if remap:
            drop = int(st.cost)  # st.cost is max(m,n) in remap mode
            retained_total -= drop
            dense_removed_stage = int(initial_retained - retained_total)
```

- **Remap at 0.4.** Each retained direction costs $\max(m,n)$ in FP16-equivalent entries. Rank has a floor of one. The target is 60% of the baseline, and a last discrete drop can cross that target. [compression/planning.py, L247–L255](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L247-L255) [compression/planning.py, L383–L391](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L383-L391)
- **Ordinary factors.** A dense matrix only saves space once the rank reaches $r_*=\max(1,\lfloor(mn-1)/(m+n)\rfloor)$. Removing directions above that threshold earns zero savings. The first conversion earns $mn-r_*(m+n)$, then each further drop earns $m+n$. [utils/correction_utils.py, L97–L98](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L97-L98) [utils/correction_utils.py, L149–L160](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L149-L160)
- **Whole-target 8-bit at 0.6.** The script sets a floor ratio of 0.3. The parser changes the rank-planning prune fraction to $1-2(1-0.6)=0.2$, retaining twice the original fraction before 8-bit storage. [scripts/run_remap_quant.sh, L27–L33](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/scripts/run_remap_quant.sh#L27-L33) [compression/args.py, L326–L336](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/args.py#L326-L336)

The ordinary planner can spend signed changes on a module that stays dense. After planning, a rank above $r_*$ resets its mask and consumed count. The truncation loop skips that key before its teacher-substitution branch. The earlier choices influenced the heap sequence even though that module's proposed drops disappear. [main_zero_sum.py, L601–L612](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L601-L612) [compression/planning.py, L492–L511](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L492-L511) [compression/truncation.py, L67–L115](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/truncation.py#L67-L115)

## 5. Apply the selected mask and undo the input transform

**Main body.** [§3.3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=3) splits each retained singular value's square root across the two factors. [§4.4, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=5) budgets two 8-bit entries per FP16 slot where the two factors overlap.

**Released code.** The selected mask indexes the cached SVD. Without remapping, the two stored matrices are $U_k\Sigma_k^{1/2}$ and $\Sigma_k^{1/2}V_k^\top L^{-1}$. Bias belongs on the output projection. [compression/planning.py, L190–L205](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/planning.py#L190-L205) [compression/truncation.py, L82–L99](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/truncation.py#L82-L99) [utils/correction_utils.py, L613–L655](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L613-L655) [utils/correction_utils.py, L738–L765](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L738-L765)

[utils/correction_utils.py, L746–L748](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L746-L748)

```python
            Vh = (S_trunc @ (V_trunc @ L_inv))
        u_factor = (U_trunc @ S_trunc).to(dtype=dtype).cpu()
        v_factor = Vh.to(dtype=dtype).cpu()
```

With remapping, the quantizer first works on $U_k\Sigma_k$ by column and $V_k^\top$ by row. Each vector goes through a bitsandbytes dynamic codebook, an 8-bit index and immediate dequantization. The code requires CUDA and the codebook for this path. [utils/correction_utils.py, L35–L76](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L35-L76) [utils/correction_utils.py, L659–L679](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L659-L679)

[utils/correction_utils.py, L702–L706](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L702-L706)

```python
                U_sigma_orig = U_sigma.clone()
                U_sigma[:, :] = _bnb_colwise_roundtrip_deq(
                    U_sigma, code=code, out_dtype=torch.float16
                ).to(torch.float32)
                U_sigma[min_dim:, :] = U_sigma_orig[min_dim:, :]
```

For $m\ge n$, it restores the extra rows of the left factor after rounding the entire column. An outlier in a restored row can still set that column's scale. For $m<n$ it restores the extra columns on the right. Only then does it recompute the unwhitened right factor and redistribute $\sqrt{\sigma}$. Both tensors return to floating point. Thus the remap cost used by the planner describes a proposed layout. The checkpoint here simulates the rounding without implementing that mixed-width packing. [utils/correction_utils.py, L696–L736](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L696-L736)

## 6. Locate the optional correction in the stage sequence

**Main body.** [§4.3, Eqs. 12–13, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=5) projects the teacher-minus-truncated difference $d$ onto the loss gradient $g$ at the truncated model. The minimum-norm update is $g(g^\top d)/(g^\top g)$. Adding it can temporarily raise rank.

**Released code.** The one-stage remap command omits this step. A separate script requests six stages and one randomly sampled calibration batch per correction. It enables neither remap nor whole-target 8-bit storage. [scripts/run_multistage.sh, L24–L43](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/scripts/run_multistage.sh#L24-L43)

[scripts/run_multistage.sh, L38–L42](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/scripts/run_multistage.sh#L38-L42)

```bash
    --num_stages 6 --nsamples_gradient_subset 1 \
    --selection_mode zero_sum --importance_seq_len 2048 \
    --sub_with_teacher_module \
    --pull_subspace --nsamples_subspace_proj 1 --subspace_proj_seq_len 1024 \
    --random_samples_for_pullsubspace \
```

The driver saves the requested stage checkpoint before calling the between-stage routine. That routine returns immediately on the final stage. Otherwise it densifies factors and, with `--pull_subspace`, computes teacher minus current weight. [main_zero_sum.py, L689–L702](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L689-L702) [compression/corrections.py, L463–L475](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L463-L475) [compression/corrections.py, L528–L532](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L528-L532) [compression/corrections.py, L87–L145](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L87-L145)

For each eligible module the code uses the last 1,024 tokens when the sample is longer, backpropagates shifted cross-entropy and stacks flattened gradients as rows of $J$. [compression/corrections.py, L153–L175](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L153-L175) [compression/corrections.py, L195–L244](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L195-L244)

[compression/corrections.py, L252–L259](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L252-L259)

```python
        G = torch.stack(grad_rows, dim=0)  # [N_used, P]
        # Compute G^T G and G^T delta in sample space
        c_vec = torch.mv(G, delta_flat)            # [N_used]
        S_mat = G @ G.t()                          # [N_used, N_used]
        S_mat = S_mat + eps * torch.eye(S_mat.size(0), device=S_mat.device, dtype=S_mat.dtype)

        try:
            alpha = torch.linalg.solve(S_mat, c_vec)  # [N_used]
```

The resulting correction is $J^\top(JJ^\top+10^{-6}I)^{-1}Jd$. A single row gives a damped version of Eq. 13. The code collects the corrections before adding them to weights, then recomputes profiles and importance for the next stage. [compression/corrections.py, L266–L296](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/corrections.py#L266-L296) [compression/gradient.py, L534–L542](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/compression/gradient.py#L534-L542)

## 7. Inspect the saved model and the inference operators

**Main body.** [§5, pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/abbasi26a/abbasi26a.pdf#page=7) distinguishes remapping from quantizing all target weights after adjusting the retention budget.

**Released code.** Final consolidation visits eligible ranks again. A low-rank module already at the requested rank returns unchanged. The final perplexity path applies a quantization round trip for whole-target 8-bit mode and casts to the evaluation dtype. [main_zero_sum.py, L758–L802](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L758-L802) [utils/correction_utils.py, L602–L611](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L602-L611) [utils/correction_utils.py, L422–L426](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/correction_utils.py#L422-L426) [main_zero_sum.py, L817–L838](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L817-L838)

[main_zero_sum.py, L932–L940](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L932-L940)

```python
        if getattr(args, "quantize_8_bit", False):
            model = model.to(dev)
            mapping_info = quantize_target_modules_inplace(args, model, dev)
            save_blob["mapping_info"] = mapping_info
            save_blob["quantize_8_bit"] = True
            suffix = f"{remap_tag}_int8_compressed.pt"
        else:
            save_blob["quantize_8_bit"] = False
            suffix = f"{remap_tag}_fp16_compressed.pt"
```

The whole-target branch stores rowwise unsigned byte codes and FP16 absolute maxima for dense targets and both matrices of factored targets. These scales, remaining weights and serialization overhead are outside the rank budget. Remap alone takes the floating branch. [utils/quant_utils.py, L37–L62](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/quant_utils.py#L37-L62) [utils/quant_utils.py, L111–L168](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/quant_utils.py#L111-L168) [main_zero_sum.py, L924–L947](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/main_zero_sum.py#L924-L947)

Checkpoint evaluation dequantizes when flagged, then casts the model. A compressed projection executes the input-to-rank linear layer followed by the rank-to-output linear layer. [evaluate_from_ckpt.py, L115–L122](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/evaluate_from_ckpt.py#L115-L122) [utils/quant_utils.py, L249–L264](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/quant_utils.py#L249-L264) [utils/quant_utils.py, L195–L225](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/quant_utils.py#L195-L225) [evaluate_from_ckpt.py, L142–L147](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/evaluate_from_ckpt.py#L142-L147) [utils/model_utils.py, L96–L113](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/model_utils.py#L96-L113)

[utils/model_utils.py, L109–L113](https://github.com/mint-vu/Zero-Sum-SVD/blob/37e73f60875dbd5f0bf06327ae51d182c19fea33/utils/model_utils.py#L109-L113)

```python
        self.v_proj = nn.Linear(in_features, rank, bias=False)
        self.u_proj = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u_proj(self.v_proj(x))
```

**Verification boundary.** This is a static trace of the pinned launchers, planner, corrections, storage and reload code. No model or repository code was run. Realized ranks, file sizes, perplexities and device speed remain unmeasured.
