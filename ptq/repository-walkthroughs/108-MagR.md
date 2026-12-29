# MagR | Reduce peak weights before fitting the quantization grid

**Aozhong Zhang, Naigang Wang, Yanxia Deng, Xin Li, Zi Yang and Penghang Yin.** *MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf)

[§4.1, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=4) motivates a continuous preprocessing step. When the calibration features $X$ have weakly observed directions, many different weight vectors give similar outputs. Reducing a channel's largest absolute weight can shrink its quantization step. [§4.2, Eq. (2), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=5) balances that gain against the cost of moving away from the pretrained outputs by minimizing $\tfrac12\|X(w-\widehat w)\|_2^2+\alpha\|w\|_\infty$. The final low-bit decisions come later.

**Execution path.** The [per-channel command](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/README.md#L24-L29) in [AozhongZhang/MagR at `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`](https://github.com/AozhongZhang/MagR/tree/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e) applies MagR and GPTQ to Llama 2 7B. The local checkout is `ptq/codebases/MagR`. The paper calls the underlying rounding method OPTQ.

[README.md, L28–L28](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/README.md#L28-L28) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```bash
python llama.py meta-llama/llama-2-7b-hf wikitext2 --wbits 4 --magr
```

[Parser defaults](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L278-L329) choose seed zero, 128 samples, 1% damping, full input rows, asymmetric quantization and no activation reordering, static grouping or within-block sequential recalibration. [The main guard](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L333-L357) calls `llama_sequential` for this four-bit run before evaluating WikiText-2 and C4.

## 1. Follow each calibration tensor to its consumer

**Main body.** [Eq. (1), p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=3) stacks the calibration samples into one feature matrix. [Implementation details, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7) process one decoder block at a time using activations from previously quantized layers.

**Released code.** [Model setup](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L13-L23) uses the checkpoint dtype and a context length of 2,048. [The WikiText-2 loader](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/datautils.py#L10-L30) samples random windows from concatenated training text. [A first-block catcher](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L29-L68) stores hidden states, the attention mask and position IDs with caching disabled.

[llama.py, L92–L100](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L92-L100) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
        if args.true_sequential:
            sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
            ]
        else:
            sequential = [list(full.keys())]
```

[Module discovery](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/modelutils.py#L5-L16) locates the linear layers. In the default branch [all hooks run during the same replay](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L102-L125) for a block. Only after collecting the statistics does [the loop preprocess and quantize each projection](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L127-L135). [A second replay and buffer swap](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L137-L147) propagate the new block's outputs to the next block.

[The hook](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L34-L45) reshapes the current example into token rows and transposes it before the following updates.

[optq.py, L57–L64](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L57-L64) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
        self.X = inp.t().float()
        self.XtX += inp.float().matmul(inp.float().t()) 
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        
        self.H += inp.matmul(inp.t())
```

**Comparison.** Three different quantities survive the calibration loop. `self.X` is overwritten on every call. `self.XtX` sums all input Grams. `self.H` accumulates twice that sum divided by the number of examples. The driver [feeds one example per call](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L119-L125), so **MagR receives only the last calibration window** in this release. OPTQ and the final coordinate sweep use statistics from all 128. The default also collects a block's internal statistics before changing any projection in that block. The optional `--true-sequential` branch changes that ordering.

## 2. Normalize the feature matrix and take the gradient step

**Main body.** [Eq. (3), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=5) takes a gradient step on output fidelity followed by the proximal operator of the infinity norm. [Algorithm 1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=6) starts at the pretrained weight and chooses $\eta=1/\lambda_{\max}(X^\top X)$.

**Released code.** [The GPTQ routine](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L66-L90) converts a cloned weight to float32 and retains a reference as `W_orig`. It selects the proximal routine before fitting the quantizer.

[optq.py, L84–L90](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L84-L90) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
                W = W_proximal_preprocess_groupwise(W, self.X, self.dev, group_size=groupsize)
            else:

                print('per layer!')
                W = W_proximal_preprocess(W, self.X, self.dev)

            self.quantizer.find_params(W, weight=True)
```

[The per-channel function](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L72-L88) transposes the PyTorch matrix from output-by-input to the paper's input-by-output convention. It computes an SVD of the retained feature window, divides the singular values by the largest one and reconstructs the matrix with compatible dimensions.

[MagR.py, L87–L95](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L87-L95) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    X = torch.mm(torch.mm(U, S), Vt)
    XtX = torch.matmul(X.T, X).to(device)

    for _ in range(n_iter):
        W_hat = linfty_proximal(
            (W_hat - torch.matmul(XtX, W_hat-W.T)).T, alpha).T

    del XtX
    return W_hat.T
```

**Comparison.** Calling the normalized feature matrix $X'=X/\sigma_{\max}(X)$ gives $X'^\top X'=H/\lambda_{\max}(H)$ for the retained window. A unit gradient step on that normalized Gram implements the paper's step length for fidelity. The proximal argument is the literal `alpha`. On the unnormalized objective the corresponding penalty would be $\alpha_{\rm code}\lambda_{\max}(H)$, since Algorithm 1 scales its penalty by $\eta$. The normalization therefore matters when comparing numerical penalty values.

## 3. Project onto the unit one-norm ball

**Main body.** [Eq. (4), p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=6) uses Moreau decomposition, $\operatorname{prox}_{t\|\cdot\|_\infty}(v)=v-t\,\Pi_{\|\cdot\|_1\le1}(v/t)$. [Algorithm 2, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7) computes the projection by sorting magnitudes, finding an active prefix and soft-thresholding.

**Released code.** The transposes in the update make each row of the proximal input one output channel.

[MagR.py, L68–L69](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L68-L69) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    assert scale != 0
    return x - scale * project_onto_l1_ball(x / scale)
```

[The projection](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L36-L41) builds a mask for vectors already inside the ball, sorts the absolute values in descending order and computes the prefix sums.

[MagR.py, L42–L46](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L42-L46) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    rho, _ = torch.max((mu * arange > (cumsum - eps)) * arange, dim=1)
    theta = (cumsum[torch.arange(x.shape[0]), rho.cpu() - 1] - eps) / rho
    proj = (torch.abs(x) - theta.unsqueeze(1)).clamp(min=0)
    x = mask * x + (1 - mask) * proj * torch.sign(x)
    return x.view(original_shape)
```

**Comparison.** The largest qualifying prefix length $\rho$ determines the threshold $\theta$. After the outer subtraction, coordinates below $t\theta$ in magnitude retain their current values and larger ones are capped at that magnitude. An input already inside the scaled ball maps to zero. This threshold is recomputed after every fidelity step, so the preprocessing can redistribute error through correlated features.

**Grouped extension.** [The end of §4.2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=6) keeps the gradient over the full input space but separates the penalty by group. [The group routine](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L171-L194) uses a reduced SVD and the same full Gram. [Its proximal operator](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L152-L168) requires exact divisibility and reshapes into contiguous groups for [independent projections](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L118-L131).

[MagR.py, L189–L194](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L189-L194) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    for _ in range(n_iter):
        W_hat = linfty_proximal_groupwise(
            (W_hat - torch.matmul(XtX, W_hat-W.T)).T, scale=alpha, group_size=group_size).T

    del XtX
    return W_hat.T
```

[The per-channel and grouped defaults](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/README.md#L3-L6) use $\alpha=10^{-3}$ and $10^{-4}$ respectively, matching [§5, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7). Both functions take **200 iterations**, whereas [the experimental settings on p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=8) specify 150. Neither function tests for convergence.


## 4. Fit an asymmetric grid to the processed weights

**Main body.** [The uniform quantizer on p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=4) starts from the channel range divided by $2^b-1$. [The parameter choices on p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=8) introduce a multiplier $\beta$ to narrow the grid at lower bit widths.

**Released code.** [Bit-width selection](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L73-L85) uses $\beta=1$ at four bits, $0.9$ at three and $0.8$ at two. Group size 128 overrides this with $0.95$ at every bit width. Group size 64 resets it to one. [The driver](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L105-L113) enables per-channel grids and disables MSE search. [Range estimation](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L37-L67) flattens each output row, includes zero in the range and substitutes $[-1,1]$ for all-zero rows.

[quant.py, L73–L77](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L73-L77) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
          self.scale = self.beta*(xmax - xmin) / self.maxq
          if self.sym:
              self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
          else:
              self.zero = torch.round(-xmin / self.scale)
```

[quant.py, L9–L10](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L9-L10) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)
```

**Comparison.** For the four-bit example, the step is the processed range divided by 15. The implementation adds an integer offset to the rounded index and subtracts it during reconstruction, reversing the paper's offset notation. The result is already a floating grid value. [Static groups](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L109-L121) precompute scales before an optional permutation, while [dynamic groups](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L151-L159) refit the scale at group boundaries.

## 5. Propagate quantization error with the full calibration Hessian

**Main body.** [§5, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7) combines MagR with a downstream quantizer. The continuous preprocessing is complete when the OPTQ step begins.

**Released code.** [Dead input directions](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L97-L106) get unit diagonal and zero weights. [Damping](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L126-L134) adds one percent of the mean Hessian diagonal before forming the upper Cholesky factor of the inverse. [The column loop](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L136-L149) works in blocks of 128, independent of the quantizer's group size.

[optq.py, L161–L169](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L161-L169) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
                q = quantize(
                    w.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                ).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[optq.py, L171–L174](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L171-L174) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

**Comparison.** The local residual divided by the diagonal of the inverse factor updates the rest of the current block. A matrix multiplication then updates all later columns. These operations still run in the per-channel case. The reported [OPTQ error and timer](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L182-L189) refer to this stage. The timer [starts after MagR](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L88-L98), and the error is printed before the subsequent sweep.

## 6. Account for the final coordinate updates

**Main body.** [§5, Overview, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7) singles out 30 additional coordinate-descent iterations for per-channel INT2, denoted MagR+OPTQ†.

**Released code.** The driver sets the sweep count before inspecting the grouping option.

[llama.py, L73–L80](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L73-L80) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    beta = 1
    CD_iter = 1
        
    if args.wbits == 2:
        beta = 0.8
        CD_iter = 30
    elif args.wbits == 3:
        beta = 0.9
```

[The coordinate routine](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L192-L205) clones the OPTQ result into `Q_CD` and uses the separately accumulated `XtX`. Its diagonal is a view, so adding 75% of the mean diagonal changes the matrix itself. The divisor adds a further 0.1.

[optq.py, L195–L203](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L195-L203) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
        self.XtX = self.XtX.to(self.dev)
        diag_Sigma = torch.diagonal(self.XtX, 0)
        diag_Sigma += 0.75*torch.mean(torch.diagonal(self.XtX))
        norm_Sigma = torch.div(self.XtX, diag_Sigma+0.1) 
            
        P = torch.matmul(W_orig, norm_Sigma)
            
        norm_Sigma.fill_diagonal_(0)
        norm_Sigma = norm_Sigma.t()
```

For the MagR branch, `W_orig` still points to the pre-MagR weight because the proximal function returned a new tensor. [Each sweep](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L205-L217) starts from the current quantized matrix and forms a candidate from the original target minus contributions from the other coordinates. Earlier changes within the sweep are added back through `delta_Q`. [Grouped execution](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L219-L234) can refit the quantizer from the first OPTQ result `Q`.

[optq.py, L236–L240](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L236-L240) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
                u = quantize(u.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq).flatten()
                
                Q_CD[:, j] = u
                    
                delta_Q[j, :] -= u
```

**Comparison.** The README's four-bit run performs **one** such sweep. Every two-bit run requests 30, including grouped runs. [The final write](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L242-L244) uses `Q_CD` in the original layer dtype. Reporting the immediately preceding OPTQ matrix as the evaluated model would miss a consequential operation.

## 7. Separate evaluation, nearest rounding and packing

**Main body.** [§5, pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=7) covers MagR+RTN as well as MagR+OPTQ. [§5.2, p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9a987c98a7f36cc83f9065df3ca4f9e0-Paper-Conference.pdf#page=9) also discusses zero-shot tasks.

**Released code.** [The evaluation loop](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L349-L357) uses [WikiText-2 test](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/datautils.py#L10-L18) and [C4 validation windows](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/datautils.py#L82-L110) selected by [the loader dispatch](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/datautils.py#L221-L233). It [replays the decoder blocks](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L218-L228) and [computes shifted-token perplexity](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L229-L245). The model still contains dense weights at reconstructed grid values. Neither projection nor MagR optimization runs during inference.

[The `--nearest` switch](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L344-L346) skips `llama_sequential` entirely. Its [evaluation-time RTN branch](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L205-L216) fits fresh parameters directly to the current weights. Combining that switch with `--magr` does not invoke the proximal preprocessing in this entry point.

[llama.py, L359–L361](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L359-L361) · commit `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e`

```python
    if args.save:
        llama_pack3(model, quantizers)
        torch.save(model.state_dict(), args.save)
```

**Comparison and limits.** Saving is off in the example. When requested, [the packing routine](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L249-L261) always constructs [three-bit storage](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L138-L185). Its [single-token forward](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L187-L201) calls an [optional CUDA extension](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L132-L135). This save path cannot be taken as a verified four-bit export. The inspected driver does not implement the paper's zero-shot harness.

**Scope.** This static trace follows the released MagR+GPTQ command and inspects its alternative flags. No checkpoint was loaded or saved, and no accuracy, runtime or packed inference test was run.
