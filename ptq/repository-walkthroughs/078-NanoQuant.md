# NanoQuant | Fit two binary factors and keep the scales at the edges

**Hyochan Chong, Dongkyu Kim, Changdong Kim and Minseop Choi.** *NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf)

[§3.1, Eq. (1) and Figure 2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=3) replace a matrix $W\in\mathbb R^{m\times n}$ with $\operatorname{diag}(s_1)\operatorname{sign}(U)\operatorname{sign}(V)^\top\operatorname{diag}(s_2)$. Each binary factor has $r$ columns. A smaller rank buys a smaller representation even though each individual sign still needs a bit. The optimization has three targets at different scales of the model. It first fits the matrix in a weighted coordinate system, then fits block outputs through the signs and finally adjusts channel scales against teacher logits.

**Execution path.** The [basic usage example](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/README.md#L65-L80) in [SamsungLabs/NanoQuant at `bd1802a31a5eea936a7925eff0004eff696f2b91`](https://github.com/SamsungLabs/NanoQuant/tree/bd1802a31a5eea936a7925eff0004eff696f2b91) selects Llama-2-7B. The local checkout is `ptq/codebases/git-clones/SamsungLabs/NanoQuant/bd1802a31a5eea936a7925eff0004eff696f2b91`.

[README.md, L72–L79](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/README.md#L72-L79) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```bash
python -m nanoquant.main \
    --model_id meta-llama/Llama-2-7b-hf/ \
    --qmodel_path "Llama-2-7b-hf-1bit.pt" \
    --num_calib_samples 128 \
    --nonfact_epochs 8 \
    --fact_epochs 8 \
    --admm_outer_iters 400 \
    --ppl_task "wikitext2"
```

[Command defaults](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/main.py#L32-L61) select one bit per original weight, seed zero, CPU loading, 2,048 tokens and online calibration. The [tuning defaults](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/main.py#L65-L97) enable both local stages and model distillation. The [entry point](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/main.py#L134-L188) passes the settings to `NanoQuantModel.from_pretrained_quantize`. An [existing checkpoint](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L395-L412) skips reconstruction. The walkthrough follows a fresh run.

## 1. Assign a rank to each target matrix

**Main body.** [Eq. (1), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=3) puts one real scale on each input and output channel. [Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=5) takes rank as an input.

**Released code.** [The block routine](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L44-L53) looks up ranks before the first conversion. The [budget calculation](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/utils.py#L144-L152) reserves 16 bits per scale. The [NanoQuant branch](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/utils.py#L169-L182) selects two scale vectors and computes an individual rank for every selected weight.

[src/nanoquant/utils/utils.py, L154–L159](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/utils.py#L154-L159) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    def _finalize_rank(rank, min_rank):
        curr_rank = int(rank) if rank is not None else 0
        curr_rank = (curr_rank // 32) * 32
        if curr_rank == 0:
            curr_rank = min_rank
        return max(curr_rank, min_rank)
```

**Comparison.** With a target of $b$ bits, the continuous solution is $r=bmn/(m+n)-16$ from the budget $(m+n)(r+16)$. The code rounds down to a multiple of 32, enforces a minimum of 32 and [caps the result at the smaller dimension](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/utils.py#L161-L167). A $4096\times4096$ matrix at one bit therefore gets rank 2,016 from an unrounded 2,032. This budget excludes the rest of the model and file metadata. Sub-one-bit settings require a smaller target or sufficient rounding.

## 2. Measure input and output sensitivity before changing any matrix

**Main body.** [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=6) specifies 128 WikiText-2 sequences of 2,048 tokens. [§3.2, Step 2-1, Eqs. (2)–(3), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=4) uses diagonal input and output weights to penalize errors in sensitive channels. Shrinkage pulls each diagonal toward its mean.

**Released code.** [The model constructor](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L333-L341) loads two copies. [Dataset preparation](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/data_utils.py#L211-L248) draws [random windows from concatenated training text](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/data_utils.py#L126-L145). The [calibration loader](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/data_utils.py#L29-L51) samples from that list again with replacement, so the 128 rows can repeat.

[src/nanoquant/modules/hub.py, L344–L349](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L344-L349) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
        raw_stats = collect_stats(model, dataloader, "cuda", strategy=quant_dict['calib_strategy'])
        shrunk_stats = get_shrunk_stats(raw_stats, shrinkage=quant_dict['calib_shrinkage'])
        model = register_stats(model, shrunk_stats)

        # Compress the model
        model = compress_block_recon(model, fp_model, dataloader, quant_dict)
```

[Collection](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L269-L285) excludes the language-model head. [Forward and full backward hooks](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L352-L367) see the module input and output gradient from [shifted next-token cross-entropy](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L163-L179). For each side, the [batch threshold](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L20-L35) is the $k$th largest token norm, $k=\max(1,\lfloor0.001N\rfloor)$. When the running threshold increases, [the hook](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L81-L104) rescales the prior sum by the squared threshold ratio.

[src/nanoquant/core/importance.py, L106–L112](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L106-L112) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    clip_scales = torch.clamp(gmax / (norms + 1e-8), max=1.0)
    update = (x * clip_scales).square().mean(dim=0)

    if not is_forward:
        update /= GRAD_SCALE_FACTOR

    stats_dict[key][layer_name].add_(update.to(stats_dev))
```

[Sample averaging](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L405-L428) precedes [shrinkage](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L195-L224) and [registration as nonpersistent buffers](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/importance.py#L239-L263). The factorization takes square roots only after shrinkage.

**Comparison.** The code shrinks the clipped second moments. Its default $\gamma=0.4$ differs from the paper's example of $0.2$ for Llama and Qwen. At exactly $\gamma=1$ the routine returns the copied moments unchanged, whereas Eq. (3) would replace each entry with the mean.


## 3. Keep two histories and repeat correction for each projection

**Main body.** [Algorithm 1, lines 8–21, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=5) forms the teacher target by applying the floating block to the compressed prefix's output. The pseudocode places one floating refinement before the inner loop over matrices. [§3.2, Step 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=3) also describes compensation for previously factorized matrices inside the same block.

**Released code.** The [initial input clone](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L48-L53) starts two equal histories. The floating teacher always receives its own prefix's activations.

[src/nanoquant/core/compress_model.py, L63–L70](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L63-L70) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
        with torch.no_grad():
            target_outputs = torch.zeros_like(original_inputs)
            for j in range(quant_config['num_calib_samples']):
                batch_input = original_inputs[j:j + 1].to(dev)
                batch_output = unwrap_layer_output(fp_block(batch_input, **block_kwargs))
                target_outputs[j:j + 1] = batch_output.cpu().detach()
        # get qblock inputs
        tuning_inputs = compressed_inputs.clone().detach()
```

The student uses the compressed history. [Block completion](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L109-L119) advances each history through its own block. For Llama, [the order](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/utils.py#L77-L88) is query, value, attention output, key, gate, up and down. [Each iteration](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L88-L105) tunes the remaining dense weights, initializes one replacement and refines that replacement before continuing.

[src/nanoquant/core/compress_block.py, L65–L73](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L65-L73) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    params = []
    for module in block.modules():
        if isinstance(module, nn.Linear):
            module.weight.requires_grad = True
            params.append(module.weight)
    assert len(params) > 0, "No linear layers found in the block"
    # get optimizer and lr_scheduler
    optimizer = AdamW(params, lr=lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4 * lr)
```

The optimizer [accumulates gradients over four shuffled examples](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L75-L100) at a time with an initial learning rate of $10^{-4}$, a cosine schedule and eight epochs. It then freezes the selected weights. A converted [`NanoQuantLinear`](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L15-L27) no longer passes the `nn.Linear` test. The last dense projection can therefore participate in seven correction rounds, the first in just one.

**Comparison.** The implementation follows the within-block correction described in the prose. It repeats the three steps per projection. After block one the teacher and student can also disagree before the current block starts. This makes the student responsible for cumulative prefix error as well as the new local error.

## 4. Initialize both factors in weighted coordinates

**Main body.** [§3.2, Steps 2-1 and 2-2, Eqs. (2), (4) and (5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=4) formulate an alternating direction method of multipliers (ADMM) solve for the preconditioned target. Each continuous update trades fit to that target against agreement with its projected auxiliary variable.

**Released code.** [The replacement routine](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L108-L130) clones the corrected weight, resets the seed and uses the NanoQuant solver. For a wide weight, [the recursive call](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L128-L139) transposes it, swaps the norm vectors and swaps the results back. In the orientation being solved, $A$ is the output factor and $B$ the transposed input factor.

[src/nanoquant/core/admm_nq.py, L144–L150](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L144-L150) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    norm_i = i_norm.sqrt().clamp(eps)
    norm_o = o_norm.sqrt().clamp(eps).unsqueeze(1)
    W_norm = W * norm_i.unsqueeze(0) * norm_o

    # we remove SVD-based init, since random init is (1) faster (2) shows on-par or better performance
    A_ls = torch.randn((out_features, mid_rank), device=device, dtype=W.dtype)
    B_ls = torch.randn((mid_rank, in_features), device=device, dtype=W.dtype)
```

[Initialization](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L152-L167) projects the Gaussian samples to obtain `A_z` and `B_z` and sets each scaled dual to its initial projection residual. The CLI selects [a linear schedule](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L260-L262), so $\rho=t/400$ for $t=0,\ldots,399$. The [solver signature](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L95-L107) defaults to a cubic schedule when called directly. The caller forwards the scheduler but omits `admm_reg`, leaving the solver's 0.03 ridge in force even though [the configuration exposes it](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/main.py#L155-L160).

[src/nanoquant/core/admm_nq.py, L170–L177](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L170-L177) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
        mid_norm_b = B_z.norm(dim=1).clamp(eps)
        X_A = B_z.mT / mid_norm_b  # (in, mid)
        # W_norm.T uses view; keep it
        A_ls = _admm_solve_step(X_A, W_norm.mT, A_z.mT, A_u.mT, rho, reg, eps).mT

        mid_norm_a = A_z.norm(dim=0).clamp(eps)
        X_B = A_z / mid_norm_a  # (out, mid)
        B_ls = _admm_solve_step(X_B, W_norm, B_z, B_u, rho, reg, eps)
```

[src/nanoquant/core/admm_nq.py, L76–L80](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L76-L80) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    diag_mean = system_matrix.diagonal().mean().abs()
    stabilizer = torch.clamp(rho * diag_mean + reg, min=eps)
    system_matrix.diagonal().add_(stabilizer)

    rhs = (Xt @ Y) + rho * (Z - U)
```

**Comparison.** Both design matrices use the previous projected factors with normalized rank directions. The second solve uses `A_z` even though a fresh `A_ls` is available. [The float32 solve](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L68-L91) symmetrizes the Gram matrix, uses Cholesky when possible and falls back to a general solve. The diagonal stabilization is $\max(\rho\,|\mathrm{mean\,diag}(X^\top X)|+\lambda,\epsilon)$. With unit design columns the mean diagonal is one, recovering the simpler penalty in Eq. (5).

## 5. Project the magnitudes, update the duals and recover scales

**Main body.** [§3.2, Eqs. (6)–(9), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=4) preserve signs while approximating the magnitude matrix by a rank-one outer product. After the last iteration, balancing redistributes magnitude between the two continuous proxies without changing their product.

**Released code.** [Five power iterations](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L17-L36) estimate the leading singular triplet of the absolute matrix. [The projection](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L40-L59) restores the elementwise signs and assigns positive sign to zeros. Only the magnitudes are constrained to rank one.

[src/nanoquant/core/admm_nq.py, L180–L187](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L180-L187) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
        target_A = A_ls + A_u
        target_B = B_ls + B_u
        A_z = rank1_approx(target_A, inner_iters, eps)
        B_z = rank1_approx(target_B, inner_iters, eps)

        # 3) U-update
        A_u.add_(A_ls - A_z)
        B_u.add_(B_ls - B_z)
```

[Recovery](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L218-L231) undoes the input and output preconditioners on two different pairs of matrices. The projected pair $A_z,B_z$ determines the balance factor $\eta=\sqrt{\|B_{\rm unbalanced}\|_F/\|A_{\rm unbalanced}\|_F}$. The latent pair uses the continuous solution plus the **updated** dual. Both pairs receive the same reciprocal balancing.

[src/nanoquant/core/admm_nq.py, L233–L239](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L233-L239) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    scale_factor = 1.0
    if outer_iters > 0:
        scale_factor = 1.0 / A_z.norm(dim=0).clamp(eps)
    A_final = A_final * scale_factor

    scale_pre = B_final.abs().mean(dim=0).view(1, -1)
    scale_post = A_final.abs().mean(dim=1).view(1, -1)
```

**Comparison.** Eq. (7) defines the balance using the unscaled consensus proxies. Here the projected pair supplies the norms, and the scale calculation also divides each output-factor column by its corresponding projected column norm. That last rescaling affects `scale_post` without changing the returned [latent proxies](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L244-L252). Initializing both scales directly from the latents would yield a different start.


## 6. Optimize through the signs with a weighted block loss

**Main body.** [§3.2, Step 3, Eq. (10), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=5) tunes the latent factors and both scale vectors using a straight-through estimator and a squared Frobenius loss on block outputs.

**Released code.** [Conversion in place](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L134-L145) replaces the layer class. [Parameter setup](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L36-L58) drops the dense weight and [tags bfloat16 parameters](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L74-L84) for the optimizer. The forward value of the following expression is the sign, with a derivative of one through `x`.

[src/nanoquant/modules/linear.py, L101–L104](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L101-L104) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    def binary_ste(self, x):
        y = x.sign()
        y[y == 0] = 1
        return (y - x).detach() + x
```

[src/nanoquant/modules/linear.py, L252–L261](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L252-L261) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    def _compute_forward(self, x, V, U, scale_pre, scale_mid, scale_post):
        Vq = self.quantize(V)
        Uq = self.quantize(U)

        y = F.linear(x * scale_pre, Vq)
        if scale_mid is not None:
            y = y * scale_mid
        y = F.linear(y, Uq)
        y = y * scale_post
        return y
```

[The solver return](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/admm_nq.py#L244-L252) contains no `scale_mid`, so the forward path applies only input and output scales. [Block weighting](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L75-L83) takes the output-gradient statistic of the down projection, falling back to ones if absent.

[src/nanoquant/core/compress_block.py, L18–L20](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L18-L20) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
@torch.jit.script
def fused_weighted_mse(pred, tgt, importance):
    return ((pred.float() - tgt.float()).square() * importance).sum()
```

[Parameter selection](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L23-L49) scans the block for trainable binary, scale and bias groups. [Local tuning](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_block.py#L161-L202) uses AdamW without decay, a cosine schedule and one sample per step for eight epochs at initial rate $10^{-5}$. At the end, [finalization](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L268-L287) freezes the signed values and deletes the latent parameters.

**Comparison.** The two consecutive binary maps implement Eq. (1). The criterion in this release differs from Eq. (10) in both its channel weights and its two input histories. The optimizer sees the entire block's response, even when only the current projection's latent factors and scales are trainable.

## 7. Distill the entire model with fixed signs

**Main body.** [§3.3, Eq. (11) and Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=5) optimize only the remaining scales using forward KL divergence, with the binary factors described as packed throughout this phase.

**Released code.** [After the block pass](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L349-L356), the [teacher cache](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L134-L163) stores detached logits per calibration sequence on CPU. The student enables activation checkpointing and [builds an explicit optimizer list](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L203-L232).

[src/nanoquant/core/compress_model.py, L214–L221](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L214-L221) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    params_to_tune = []
    for module in model.modules():
        if isinstance(module, NanoQuantLinear):
            module.do_train = True
            for name, param in module.named_parameters():
                if 'scale' in name:
                    param.requires_grad = True
                    params_to_tune.append(param)
```

[src/nanoquant/core/compress_model.py, L177–L182](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L177-L182) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        student_logprobs = F.log_softmax(student_logits / temperature, dim=-1)

        inf_mask = torch.isinf(student_logits)
        prod = torch.masked_fill(teacher_probs * student_logprobs, inf_mask, 0)
        x = torch.sum(prod, dim=-1).view(-1)
```

The [masked negative mean](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L180-L186) gives teacher-to-student cross-entropy at the default temperature one. For fixed teacher probabilities it has the same student gradient as Eq. (11) up to the constant teacher entropy on finite logits. The [training loop](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/core/compress_model.py#L242-L288) shuffles individual sequences, masks configured padding tokens and steps AdamW and the cosine scheduler per sequence for [eight epochs](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L78-L81).

**Comparison.** The optimizer updates only scales. The signs are frozen, yet their [in-memory representation](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L271-L287) remains a full tensor of floating values. The [ordinary forward](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L146-L153) uses these values when the latent parameters are gone. This path does not establish the paper's claimed packed storage during global tuning.

## 8. Distinguish checkpoint packing from the execution format

**Main body.** [Figure 2(c), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chong26a/chong26a.pdf#page=3) illustrates $-1\mapsto0$ and $+1\mapsto1$ in integer storage.

**Released code.** [Checkpoint saving](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L441-L453) uses a [custom state collector](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/load_utils.py#L290-L315) that preserves unrelated parameters. [The layer state dictionary](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L309-L325) replaces the dense signs with packed data and shapes once training is disabled.

[src/nanoquant/modules/linear.py, L301–L307](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L301-L307) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
            param_bin = self.binary_ste(param.data) if self.do_train else param.data
            packed_data[f"{param_name}_packed"] = binary_packer(param_bin.to(torch.int8))
            packed_data[f"{param_name}_shape"] = torch.tensor(param.shape, dtype=torch.long)

        pack_param("V")
        pack_param("U")
        return packed_data
```

[The packer alias](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/kernel/utils.py#L503-L504) selects [row-major packing](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/kernel/utils.py#L79-L112) with positive padding up to whole 32-bit words.

[src/nanoquant/kernel/utils.py, L96–L96](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/kernel/utils.py#L96-L96) · commit `bd1802a31a5eea936a7925eff0004eff696f2b91`

```python
    bits = ((1 - tensor_padded) // 2).int().view(n_rows, words_per_row, 32)
```

**Comparison.** The checkpoint reverses the figure's convention. Its positive sign is zero and its negative sign is one. [The inverse](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/kernel/utils.py#L159-L183) crops the padding and returns $1-2\,\mathrm{bit}$, so this convention is internally consistent. [Checkpoint reload](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/hub.py#L434-L438) [unpacks the matrices](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/load_utils.py#L343-L366) and [recovers rank from the first dimension of `V`](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/utils/load_utils.py#L392-L418). [Kernel preparation](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L155-L181) is a separate operation that enables [a different dispatch branch](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/modules/linear.py#L106-L144). The [CLI evaluation](https://github.com/SamsungLabs/NanoQuant/blob/bd1802a31a5eea936a7925eff0004eff696f2b91/src/nanoquant/main.py#L195-L214) alone does not establish which optimized kernels or speedups are achievable.

**Scope.** This is a static trace of the fresh local CLI path and its save and reload routines. No checkpoint was built, kernel launched or evaluation run.
