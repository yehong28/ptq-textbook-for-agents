# STLA | Learn the current cluster before compensating later columns

**Zuqi Zhang, Chenghe Sun, Xiangyi Chu, Wei-Han Yu, Ka-Fai Un, Rui P. Martins, Pui-In Mak and Jiawei Xu.** *STLA: Spatiotemporal Lookahead Alignment for Post-Training Quantization*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf)

[§4.1, Eq. (4), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=3) identifies a problem with compensating for nearest rounding before learning the actual rounding decisions. If the learned code changes, later weights have already absorbed the wrong residual. [§4.2, Figure 2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) instead fits the grid and the rounding decisions together for one cluster of input columns. Its loss anticipates how the remaining floating columns could respond. Only after the codes become discrete does the method propagate their joint error.

**Execution path.** The [official usage example](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/README.md#L29-L37) in [AI2C-Lab/STLA at `9413c67e504dd04905e8a86bc89c1c09b63e992f`](https://github.com/AI2C-Lab/STLA/tree/9413c67e504dd04905e8a86bc89c1c09b63e992f) selects OPT-125M, three-bit weights, SpinCluster, global loss, learned rounding, GPTAQ compensation and attention-weighted value calibration. The local checkout is `ptq/codebases/git-clones/AI2C-Lab/STLA/9413c67e504dd04905e8a86bc89c1c09b63e992f`.

[README.md, L36–L36](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/README.md#L36-L36) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```bash
python main.py --model_path facebook/opt-125m --calib_data c4 --nsamples 128 --seqlen 2048 --seed 0 --w_bits 3 --blocksize 256 --groupsize 256 --clustersize 256 --loss_option global --order_option spin --comp_method GPTAQ --learn_rounding --num_iters 200 --lr 1.1 --round_weight 1.0 --block_v
```

[The accompanying shell script](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/run_opt.sh#L6-L19) selects GPTQ and comments out learned rounding. Following that script alone would miss the principal coupled optimization. The walkthrough follows the README command throughout.

## 1. Separate the two activation histories

**Main body.** [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=7) uses 128 C4 segments of 2,048 tokens and sets the group, cluster and block sizes to 256. [§3, Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=3) introduces GPTAQ's term for a mismatch between floating and quantized-prefix inputs.

**Released code.** [The entry point](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/main.py#L11-L31) loads [the OPT checkpoint](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/model_utils.py#L9-L13), prepares calibration data and passes [resolved solver options](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/utils.py#L60-L81) to `aespa_fwrd`. [The cache key](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/data_utils.py#L129-L142) includes model type, corpus, sample count, length and seed. On a miss, [the seeded loader](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/data_utils.py#L114-L124) draws random windows from [the first English C4 training shard](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/data_utils.py#L50-L66).

[The first-block catcher](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L87-L146) collects float32 inputs. [A clone](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L23-L36) starts the floating reference. [Per-block setup](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L37-L60) moves one decoder block to float32, wraps its linear modules and initializes per-channel min–max quantizers. The call to separate whole-layer grid refinement is commented out.

[quantize.py, L190–L196](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L190-L196) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        handles = []
        for name, wrapper in wrappers.items():
            handles.append(transformer_block.get_submodule(name).register_forward_hook(wrapper.cache_fp_block_input))
        for j in range(len(inps)):
            fp_inps[j] = transformer_block(fp_inps[j].unsqueeze(0), **block_kwargs)[0]
        for h in handles:
            h.remove()
```

[The current-prefix pass](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L198-L217) then collects input statistics before the linear weights in that block are changed. Let $X_f$ be token columns from the floating prefix and $X$ the corresponding current input.

[aespa.py, L49–L57](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L49-L57) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        self.n_data_in += n_current
        inp = math.sqrt(2 / self.n_data_in) * inp.float()
        self.H += inp.matmul(inp.t())

        if len(self.fp_inps) > 0: 
            fp_inp = self.fp_inps.pop(0).to(inp.device).float() 
            fp_inp = math.sqrt(2 / self.n_data_in) * fp_inp
            dX = fp_inp - inp
            self.dXXT += dX.matmul(inp.t())
```

**Comparison.** With [the preceding running-sum rescaling](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L31-L49), the stored quantities are $H=2XX^\top/N$ and $D_X=2(X_f-X)X^\top/N$. The factor two is common to both. The first block starts with identical histories. Later blocks can carry a nonzero input discrepancy even before their own weights are quantized.

## 2. Identify the special attention metrics

**Main body.** [§4.3, Eqs. (5)–(6), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) describes a generic Hessian for the input coordinates. The README enables additional attention-specific processing inherited from the implementation's [aespa basis](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/README.md#L29-L33).

**Released code.** [The V hook](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L203-L222) records the shared Q/K/V input. The current attention probabilities $A_h$ transform both histories in [the per-head pass](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L236-L255).

[quantize.py, L243–L247](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L243-L247) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
            if comp_method == 'GPTAQ':
                fp_inps_value = hook_fp_inps.pop(0).to(inps_value.device).float() # shape = [d, L]
                fp_inps_value = fp_inps_value.t().unsqueeze(0).unsqueeze(1) # [d, L] -> [L, d] -> [1, L, d] -> [1, 1, L, d]
                fp_inps_value = attn_probs @ fp_inps_value # shape = [B, H, L, d]
                fp_inps_value = fp_inps_value.transpose(0, 1).view((n_heads, -1, fp_inps_value.shape[-1])).transpose(-1, -2).contiguous()  # shape = [H, d, BL]
```

[Q and K](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L286-L304) receive the ordinary input Gram and discrepancy tensors before V receives the per-head replacements. [Output hooks](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L59-L72) form per-head output covariances. Since OPT takes the non-rotary branch, [Q uses K's output covariance and K uses Q's](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L313-L320).

**Comparison.** For V the metric sees attention-weighted token combinations. Both copies use the same current probabilities, so the discrepancy excludes a separate change in attention probabilities between histories. For Q and K the additional output covariance changes the learned loss in §5 below. The main body's single-row derivation alone does not specify these choices.

## 3. Form sensitivity-weighted clusters and reorder the tensors together

**Main body.** [§4.6, Algorithm 1 and Eqs. (15)–(18), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=6) use the off-diagonal terms of reconstruction error to group columns whose errors could cancel. Set $d_i=\sqrt{H_{ii}}$ and $S_{ij}=H_{ij}/(d_i d_j)$ with zero diagonal. Each cluster starts with the most sensitive unvisited column. Further choices maximize $|\phi_j|d_j$, updating the correlation field with an opposing sign.

**Released code.** [Dead coordinates](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L125-L149) are cleared from the discrepancy matrix. [The filter](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L22-L52) zeros their weights, replaces their diagonals by [the default $1/2048$](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/utils.py#L49-L55) and adds 1% of the resulting mean diagonal. [SpinCluster](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L792-L815) uses this damped matrix with small stabilizers in normalization and sensitivity.

[aespa.py, L817–L828](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L817-L828) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
            for _ in range(clustersize - 1):
                gain = torch.abs(current_potential) * energy
                scores.copy_(gain)
                scores[visited] = -float('inf')
                best_idx = torch.argmax(scores)
                if visited[best_idx]:
                    break
                best_potential = current_potential[best_idx]
                best_spin = -1.0 if best_potential > 0 else 1.0
                current_group.append(best_idx)
                visited[best_idx] = True
                current_potential += H_norm[best_idx] * best_spin
```

[aespa.py, L463–L466](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L463-L466) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
                invperm_multi_head[idx_head] = torch.argsort(perm)
                W[idx_head] = W[idx_head][:, perm]
                H[idx_head] = H[idx_head][perm][:, perm]
                dXXT[idx_head] = dXXT[idx_head][perm][:, perm]
```

**Comparison.** Ranking the diagonal and its square root gives the same seed. At exactly zero potential the implementation uses $+1$ for the next update, while a literal $-\operatorname{sgn}(0)$ would give zero. [The solver](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L447-L477) shares an ordering across heads with a common Hessian and permits separate V-head permutations. The spin signs guide the order. They are not themselves the rounding bits.

## 4. Build the lookahead metric and asymmetric correction

**Main body.** [§4.3, Eq. (6), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) replaces the frozen-neighbor metric $H_{CC}$ with $M_C=((H^{-1})_{CC})^{-1}$ on the remaining system. This is the Schur complement after optimizing the remaining continuous coordinates. [Eqs. (7)–(8), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=5) express the same score as the squared norm of a triangular solve.

**Released code.** [The selected method](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L184-L194) is `GPTAQ`. The object called `Hinv` is an upper Cholesky factor $U$, so $H^{-1}=U^\top U$.

[aespa.py, L485–L489](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L485-L489) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        Hinv = torch.zeros_like(H)
        for idx_head in range(H.shape[0]):
            Hinv[idx_head] = torch.linalg.cholesky(
                torch.cholesky_inverse(torch.linalg.cholesky(H[idx_head])), upper=True
            )
```

For OPT, which uses the ordinary head layout, [the correction branch](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L491-L511) reduces to the following expression with [a fixed coefficient of 0.25](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L427-L435).

[aespa.py, L506–L510](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L506-L510) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        else:
            tmp = torch.matmul(dXXT, Hinv.transpose(-1, -2))
            tmp = torch.triu(tmp, diagonal=1)
            P = torch.matmul(tmp, Hinv)
            P.mul_(alpha)
```

**Comparison.** The correction matrix is $P=0.25\,\operatorname{triu}(D_X U^\top,1)U$. The strict upper triangle restricts the direction of information flow. This term extends the basic STLA compensation equations with the GPTAQ option from Eq. (2). For a current diagonal block $U_C$ of the triangular factor, the effective metric after previous eliminations is $(U_C^\top U_C)^{-1}$. The code [solves against an identity matrix](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L71-L75) and thus materializes that small dense metric during search. The compensation step below instead solves directly against the chosen residual.


## 5. Search the current grid, then learn the rounding decisions

**Main body.** [§§4.4–4.5, Eq. (9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=5) align parameter search and learned rounding with the lookahead metric. When the grid-sharing group and optimization cluster coincide, their parameters can be fitted after earlier compensation.

**Released code.** [Dimension checks](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L158-L176) distinguish the three sizes. The example has one cluster per 256-column buffer and one scale and zero point per group per output row. [The solver](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L515-L563) creates new scale and zero-point buffers and takes each group from the current working weights $W_C$. [The global search call](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L576-L593) supplies $U_C$ and $W_C P_{CC}$, explicitly passing `cov_G=None`. [The auxiliary scale `zeta` starts at one](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantizer.py#L81-L95).

[The range includes zero](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L125-L153). [Clipping](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L82-L88) shrinks both endpoints together from 1.00 toward zero in 0.01 steps. At three bits the step size is the clipped range divided by seven. Symmetric grid search is disabled in this helper and [the command leaves symmetry off](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/utils.py#L27-L36).

[quant_utils.py, L97–L105](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L97-L105) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        else:
            for round in ("floor", "ceil"):
                new_zeropoint = torch.floor(-new_min / new_scale) if round == "floor" else torch.ceil(-new_min / new_scale)
                # new_zeropoint = torch.round(-new_min / new_scale)
                w_hat = new_scale * (torch.clamp((w_flat / new_scale + new_zeropoint).round(), 0, 2**n_bits - 1) - new_zeropoint)
                delta_w = (w_hat - w_flat) * zeta

                if correction is not None:
                    delta_w = delta_w - correction
```

[The row-wise comparison](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quant_utils.py#L107-L122) retains the best scale and integer zero point for each output. The trial error is $\widehat W_C-W_C-W_CP_{CC}$. [The global rounding call](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L648-L679) then fixes that grid and optimizes a continuous offset for each scalar.

[aespa.py, L731–L742](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L731-L742) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        H_from_Hinv = None
        if Hinv is not None:
            eye = torch.eye(Hinv.shape[-1], device=Hinv.device, dtype=Hinv.dtype)
            H_from_Hinv = torch.cholesky_solve(eye, Hinv, upper=True)

        with torch.enable_grad():
            sigm = RectifiedSigmoid(-0.1, 1.1)
            sb = nn.Parameter(sigm.inverse(W_update / scale - torch.floor(W_update / scale)))
            optimizer = torch.optim.Adam([sb], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_iters, eta_min=lr*0.3)

            round_loss_func = RoundLoss(max_count=num_iters, b_range=(20, 2), decay_start=0.0, warmup=0.2, p_norm=2.0)
```

[aespa.py, L744–L757](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L744-L757) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
            for i in range(num_iters):
                q = torch.clamp(torch.floor(W_update / scale) + sigm(sb) + zero, 0, 2**n_bits-1)
                q = scale * (q - zero)
                e = q - W_org
                ue = q - W_update

                if correction is not None:
                    ue = ue - correction

                if Hinv is not None:
                    if cov_G is None:
                        recon_loss = ((ue @ H_from_Hinv) * ue).sum()
                    else:
                        recon_loss = (cov_G * (ue @ H_from_Hinv @ ue.transpose(-1, -2))).sum()
```

**Comparison.** Both steps evaluate the corrected error against $M_C$. The shared loss has an important qualification. Q/K rounding additionally weights the full output-error matrix by the opposite projection's covariance, while the grid search scored rows separately. The global branch uses the updated weights as its reference. The residual from the original pre-compensation weights belongs to the local branch.

[The rectified sigmoid](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L880-L896) starts at the fractional part of each scaled weight. [The regularizer](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L844-L878) vanishes for 40 of the 200 steps, then penalizes intermediate values with an exponent annealed from 20 toward 2. [The projection-dependent multiplier](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L723-L727) is 1.5 for Q/K/V and 1.0 elsewhere. [Adam and the cosine scheduler](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L764-L777) step together. The example's initial rate of 1.1 and endpoint of 0.33 match the OPT-125M schedule in [§5.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=7).

## 6. Commit the discrete result before the future-weight update

**Main body.** [§4.5, Eqs. (10)–(14), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=5) send the aggregate error of a whole cluster to the still-floating remainder $R$. For $L=U^\top$, the paper solves $L_C e_C^\top=(W_C-\widehat W_C)^\top$.

**Released code.** The last rounding parameter determines a binary increment. A zero logit rounds upward.

[aespa.py, L786–L789](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L786-L789) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        Q = torch.clamp(torch.floor(W_update / scale) + (sb >= 0).float() + zero, 0, 2**n_bits-1)
        Q = scale * (Q - zero)

        return Q
```

[aespa.py, L689–L699](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L689-L699) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
                    delta_cluster = W_cluster - q_cluster
                    err_cluster_T = torch.linalg.solve_triangular(
                        Hinv_cluster.transpose(-1, -2),
                        delta_cluster.transpose(-1, -2),
                        upper=False,
                    )
                    err_cluster = err_cluster_T.transpose(-1,-2)
                
                W_update[..., col_start:col_end] = W_cluster
                Q[..., col_start:col_end] = q_cluster
                Err1[..., start:end] = err_cluster
```

The code includes a within-buffer update for buffers containing additional clusters, followed by the update to all columns beyond the buffer.

[aespa.py, L702–L709](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L702-L709) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
                delta_W1 = torch.matmul(err_cluster, Hinv1[..., start:end, end:])
                delta_W1 -= torch.matmul(W_cluster, P1[..., start:end, end:])
                W1[..., end:] -= delta_W1
            
            # Inter-block compensation
            delta_W = torch.matmul(Err1, Hinv[..., i1:i2, i2:].to(device=device))
            delta_W -= torch.matmul(W1, P[..., i1:i2, i2:].to(device=device))            
            W[..., i2:] -= delta_W
```

**Comparison.** For this example the within-buffer remainder has width zero. The update beyond it is

$$
W_R\leftarrow W_R-e_C U_{C,R}+W_C P_{C,R}.
$$

The negative term is exactly Eq. (14) in upper-factor notation. The positive term is the selected GPTAQ extension. The residual supplied to the solve is the difference between the current weights and the final discrete weights, without subtracting the search correction again. The next group receives these updated weights before its grid is fitted.

## 7. Undo the column order and advance the quantized history

**Main body.** [§4.2, Figure 2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=4) describes a post-training transformation of the weights. [Appendix B, p. 15](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26fg/zhang26fg.pdf#page=15) distinguishes a group sharing parameters, a cluster sharing an optimization step and a block buffering compensation.

**Released code.** [The inverse permutation](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L711-L721) restores the original column order. [The module write](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/aespa.py#L184-L194) assigns the reconstructed tensor to the original linear weight. [The outer loop](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L67-L81) finishes the current block, reruns it to populate the next quantized-prefix input, moves the block back to CPU in its original dtype and eventually restores the model cache setting.

[quantize.py, L72–L76](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L72-L76) · commit `9413c67e504dd04905e8a86bc89c1c09b63e992f`

```python
        print(f">>> Update inputs for the next Transformer block")
        for j in range(len(inps)):
            inps[j] = transformer_block(inps[j].unsqueeze(0), **block_kwargs)[0]
        
        transformer_blocks[idx_block] = transformer_block.to(device="cpu", dtype=org_dtype)
```

[Evaluation](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/eval_utils.py#L7-L17) takes this modified model. [Saving](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/main.py#L36-L50) is optional and absent from the example. The save branch calls `save_pretrained` on the model. The new per-group scale and zero arrays are solver-local, while [the returned quantizer dictionary](https://github.com/AI2C-Lab/STLA/blob/9413c67e504dd04905e8a86bc89c1c09b63e992f/quantize.py#L67-L83) contains the attached initialization objects.

**Scope.** The three-bit label describes the fitted levels. The released path stores their reconstructed floating values in ordinary linear modules. It provides no packed three-bit reload or runtime SpinCluster operation in this recipe. External data access, numerical equivalence and inference quality remain untested.
