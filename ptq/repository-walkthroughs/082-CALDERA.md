# CALDERA | Which residual gets compressed first?

**Rajarshi Saha, Naomi Sagan, Varun Srivastava, Andrea J. Goldsmith and Mert Pilanci.** *Compressing Large Language Models using Low Rank and Low Precision Decomposition*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf) · [Pinned source](https://github.com/pilancilab/caldera/tree/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51)

CALDERA approximates one projection $W\in\mathbb R^{n\times d}$ by a full-size low-precision matrix $Q$ and a low-rank correction $LR$. Its objective in Eq. (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=3)) is $\|(Q+LR-W)X^\top\|_F^2$, where each row of $X$ is an input to that projection. The two terms compete to explain the same signal. In particular, fitting $LR$ first allocates rank to the original matrix. Fitting $Q$ first allocates rank to the error of the first quantization.

**Source boundary.** The checkout is `ptq/codebases/git-clones/pilancilab/caldera/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51` at commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`. The README's LLaMA-2-7B route computes or loads Hessians, replaces seven projections per block, then reloads a whole model ([README.md, L87–L98](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/README.md#L87-L98)). The repository delegates several operations to [QuIP# at the recorded submodule revision](https://github.com/Cornell-RelaxML/quip-sharp/tree/b22288cbb71abf997ea15c9858da13f4de3cc005). The dependency ranges below refer to that revision, `b22288cbb71abf997ea15c9858da13f4de3cc005` ([.gitmodules, L1–L3](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/.gitmodules#L1-L3), [setup_quip_sharp.sh, L2–L6](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/setup_quip_sharp.sh#L2-L6)).

## 1. Follow the calibration inputs into the matrix used for fitting

**Main body.** Section 3 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=4)) defines $H=X^\top X/m$ and explains why its statistics can be reused. Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)) applies randomized Hadamard transforms to both axes of the weight and to the corresponding axes of $H$.

The shell files are templates with a guard and placeholder paths. The Hessian template requests 256 RedPajama samples of 4,096 tokens, processed in chunks of 64 and batches of 32 ([shell_scripts/run_save_hessians.sh, L3–L24](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_save_hessians.sh#L3-L24)). The Python driver selects `RP1T` and embeds the tokens ([scripts/save_llama_hessians.py, L62–L88](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/save_llama_hessians.py#L62-L88), [src/caldera/decomposition/weight_compression.py, L132–L161](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/weight_compression.py#L132-L161)). The compression template separately points to a snapshot named `Hessians-Llama-2-7b-6144`. Its path must identify the intended statistics before the two stages can be treated as one experiment ([shell_scripts/run_quantize_save_caldera.sh, L12–L23](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_quantize_save_caldera.sh#L12-L23)).

The compressor launches per-device forward workers and an accumulator ([src/caldera/decomposition/weight_compression.py, L1–L2](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/weight_compression.py#L1-L2), [src/caldera/decomposition/weight_compression.py, L201–L253](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/weight_compression.py#L201-L253)). QuIP#'s `lib/utils/data_utils.py` L27–45 and L58–78 select full-length windows and form token-level sums and cross-products. Its `quantize_llama/hessian_offline_llama.py` L53–86 and L88–120 overwrite the input chunks with original block outputs for the next layer, then save centered covariances and means. The seven projections share four files per layer, keyed by `qkv`, `o`, `up` and `down` ([src/caldera/decomposition/layer_quantization.py, L264–L303](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/layer_quantization.py#L264-L303)).

[src/caldera/decomposition/layer_quantization.py, L304–L311](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/layer_quantization.py#L304-L311) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
        H = flat_to_sym(H_data['flatH'], H_data['n'])

        # Add back in the mean
        mu = H_data['mu']
        H.add_(mu[None, :] * mu[:, None])
        H = regularize_H(H, H_data['n'], self.quant_params.quip_args.sigma_reg)

        return H
```

Adding $\mu\mu^\top$ restores the uncentered second moment. QuIP#'s `lib/utils/math_utils.py` L43–47 divides it by the mean diagonal and adds `sigma_reg`, here 0.01, on the diagonal ([src/caldera/decomposition/dataclasses.py, L82–L99](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/dataclasses.py#L82-L99)). The first operation alone preserves the minimizers. The diagonal addition also penalizes weight error in directions weakly represented in the samples.

Each quantization worker loads the existing statistics and takes the original projection's weights in float ([scripts/quantize_save_llama.py, L113–L134](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/quantize_save_llama.py#L113-L134), [src/caldera/decomposition/layer_quantization.py, L119–L127](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/layer_quantization.py#L119-L127)). The algorithm divides $W$ by its RMS, initializes the three matrices to zero, then calls the submodule's randomized sign and Hadamard preprocessing. It recomputes the symmetric square root of the transformed $H$ ([src/caldera/decomposition/alg.py, L36–L43](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L36-L43), [src/caldera/decomposition/alg.py, L68–L84](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L68-L84), QuIP# `lib/algo/quip.py` L11–16 and L47–51).

## 2. Resolve the two update orders and the selection rule

**Main body.** Algorithm 1, lines 1–9 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=5)), starts with $L=R=0$, updates $Q$ on $W-LR$, fits factors to $W-Q$ and scores the finished triple. The release makes the order configurable.

[shell_scripts/run_quantize_save_caldera.sh, L6–L9](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_quantize_save_caldera.sh#L6-L9) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```bash
RANK=256
LR_BITS=4
CALDERA_ITERS=20
LPLR_ITERS=50
```

[shell_scripts/run_quantize_save_caldera.sh, L30–L41](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_quantize_save_caldera.sh#L30-L41) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```bash
    --lattice_quant_LR true \
    --rank $RANK \
    --activation_aware_LR true \
    --activation_aware_Q true \
    --hadamard_transform true \
    --iters $CALDERA_ITERS \
    --lplr_iters $LPLR_ITERS \
    --rand_svd false \
    --update_order LR Q \
    --Q_hessian_downdate true \
    --ft_rank 0 \
    --random_seed 42"
```

The template specifies two bits for $Q$, four bits for each factor, rank 256, 20 outer passes and 50 inner iterations ([shell_scripts/run_quantize_save_caldera.sh, L25–L29](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_quantize_save_caldera.sh#L25-L29)). The parser passes those settings into the workers ([scripts/quantize_save_llama.py, L300–L320](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/quantize_save_llama.py#L300-L320)). The order `LR Q` is also the fallback when both components are active ([src/caldera/decomposition/layer_quantization.py, L95–L103](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/layer_quantization.py#L95-L103)). The first residual for the factorization is therefore the entire transformed, normalized weight.

[src/caldera/decomposition/alg.py, L103–L109](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L103-L109) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
    for _ in to_iter:
        for mtx in quant_params.update_order:
            if mtx == "LR":
                maybe_update_LR(curr_decomp, quant_params, W, H_sqrt, eigH, device)
            elif mtx == "Q":
                maybe_update_Q(curr_decomp, quant_params, W, H, device)
            updated[mtx] = True
```

[src/caldera/decomposition/alg.py, L111–L116](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L111-L116) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
            errors[mtx].append(
                activation_aware_error(W, H, curr_decomp, device)
            )
            if errors[mtx][-1] < min_error and all(updated.values()):
                min_error = errors[mtx][-1]
                best_decomp = deepcopy(curr_decomp)
```

The `updated` dictionary is initialized once before both loops ([src/caldera/decomposition/alg.py, L95–L102](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L95-L102)). The first $LR$ candidate is ineligible. After the first $Q$ update, either half of a pass can set a record. Thus the 20-pass template makes 39 candidates eligible, including pairs of newly fitted factors with the previous $Q$. Merely swapping the command's order would still allow these intermediate candidates.

[src/caldera/decomposition/alg.py, L136–L142](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L136-L142) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
    W = W.to(device).float()
    W_hat = caldera_info.Q + caldera_info.L @ caldera_info.R
    W_hat *= caldera_info.global_scale

    error = (torch.trace((W_hat - W) @ H @ (W_hat - W).T) / 
                torch.trace(W @ H @ W.T)).sqrt().item()
    return error
```

The selection metric is relative root error under the regularized, transformed $H$. For fixed nonzero reference energy it ranks candidates exactly as the squared weighted loss. During the loop `global_scale` is one. The original RMS is attached after selection ([src/caldera/decomposition/dataclasses.py, L191–L205](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/dataclasses.py#L191-L205), [src/caldera/decomposition/alg.py, L117–L121](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L117-L121)).

## 3. Fit and quantize the factors for a fixed backbone

**Main body.** Equation (3) and Section 3 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=4)) pose a weighted rank-constrained regression for $A=W-Q$. Algorithm 2, lines 2–9 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=6)), starts by quantizing a right factor and obtaining a left factor, then updates right and left in that order. Lemma 4.2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=6), [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)) explains the SVD construction before rounding.

The code recomputes the initialization on every factor update ([src/caldera/decomposition/alg.py, L383–L385](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L383-L385), [src/caldera/decomposition/alg.py, L399–L415](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L399-L415)). Writing $H=V\Lambda V^\top$, the matrix for the SVD is $Y=AH^{1/2}V=AV\Lambda^{1/2}$ ([src/caldera/decomposition/alg.py, L348–L355](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L348-L355)). The recipe chooses an economy SVD with no randomized approximation.

[src/caldera/decomposition/alg.py, L357–L360](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L357-L360) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
        L = U[:, :quant_params.rank]
        R = torch.diag(Sigma[:quant_params.rank]) @ \
            Vh[:quant_params.rank, :] @ \
            torch.diag(1 / eigH.eigenvalues.sqrt()) @ eigH.eigenvectors.T
```

This gives the top left singular vectors and a right factor mapped back to the original input coordinates of the regression. It assumes positive eigenvalues. The initial $R$ is still continuous when it first enters the left solve.

[src/caldera/decomposition/alg.py, L424–L427](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L424-L427) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
            if data_aware:
                L = torch.linalg.lstsq((R @ H_sqrt).T, (residual @ H_sqrt).T)[0].T
                if torch.isnan(L).any():
                    L = (residual @ H_sqrt) @ torch.linalg.pinv(R @ H_sqrt)
```

[src/caldera/decomposition/alg.py, L433–L442](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L433-L442) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
            quant_out_L = quantize_matrix(L.T, quant_params, quant_info_L)
            L = quant_out_L.A_hat.T
            
            # R
            R = torch.linalg.lstsq(L, residual)[0]
            if torch.isnan(R).any():
                R = torch.linalg.pinv(L) @ residual

            quant_out_R = quantize_matrix(R, quant_params, quant_info_R)
            R = quant_out_R.A_hat
```

The left solve minimizes $\|(LR-A)H^{1/2}\|_F$. The returned left factor is quantized **transposed**, so a lattice vector spans output coordinates. The new decoded $L$ immediately enters the right solve. Solving $LR\approx A$ directly gives the same unconstrained least-squares solution $L^\dagger A$ as $L^\dagger AHH^\dagger$ when $H$ is invertible. The right factor is quantized along its input coordinates.

Each matrix uses one RMS scale. The loop over 32,000 lattice vectors limits work per call and does not refit scales within those chunks ([src/caldera/decomposition/alg.py, L178–L198](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L178-L198), [src/caldera/decomposition/dataclasses.py, L184–L188](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/dataclasses.py#L184-L188)). Four bits selects `E8P12RVQ4B` ([src/caldera/decomposition/alg.py, L16–L20](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L16-L20)). The dependency's `lib/codebook/latticee8_padded12_rvq4bit.py` L113–121 and L208–248 apply two eight-dimensional quantizations, the second to the scaled residual. After each complete left/right pair the code keeps the best weighted Frobenius norm and stores the matching indices and scales ([src/caldera/decomposition/alg.py, L444–L460](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L444-L460)). The continuous SVD seed is never scored as a deployable candidate.

## 4. Change the Hessian for the backbone update only

**Main body.** Equation (2) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=4)) feeds error from previously quantized columns into the next decision using triangular coefficients. The template adds a Hessian correction before constructing that feedback.

The code forms $W-LR$, divides by its RMS and obtains the two-bit `E8P12` codebook ([src/caldera/decomposition/alg.py, L209–L216](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L209-L216), [src/caldera/decomposition/alg.py, L250–L259](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L250-L259)). With $H=MM^\top$ from Cholesky, the selected branch computes right singular vectors of $LRM$.

[src/caldera/decomposition/alg.py, L266–L274](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L266-L274) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
            _, _, Vh = torch.linalg.svd(
                caldera_info.L @ caldera_info.R @ M, full_matrices=False)
            V = Vh.T[:, :quant_params.rank]

        H = H - (M @ V @ V.T @ M.T).to(H.dtype)
        min_eigval = torch.linalg.eigh(H).eigenvalues.min()
        H = H + (quant_params.quip_args.sigma_reg2 + max(-min_eigval, 0)) * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
        alpha = torch.diag(H).mean().abs() * quant_params.quip_args.sigma_reg2
        H = H + alpha * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
```

Before the diagonal corrections the new matrix is $M(I-VV^\top)M^\top$. This removes directions represented by the current factors in the Cholesky coordinates. The two additions compensate for small negative eigenvalues and add a further shift relative to the mean diagonal. These assignments rebind the local variable. The outer selection score and the next factor solve retain the original transformed Hessian.

The full QuIP# branch is off. The active path computes a block LDL factorization, scales the normalized residual by the codebook's preferred scale and compensates in the stored reconstruction scale ([src/caldera/decomposition/dataclasses.py, L153–L157](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/dataclasses.py#L153-L157), [src/caldera/decomposition/alg.py, L307–L324](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L307-L324)).

[src/caldera/decomposition/alg.py, L325–L333](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/alg.py#L325-L333) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
            Q, Qidxs = quip.LDLQ_buffered(
                residual, H, L, D, cb, quant_params.quip_args,
                buf_cols=128)
        caldera_info.Q_idxs = Qidxs
        caldera_info.Q = Q
        caldera_info.Q_idxs = cb.maybe_pack_idxs(caldera_info.Q_idxs)

    caldera_info.Q_scale = scale
    caldera_info.Q *= scale
```

QuIP#'s `lib/utils/math_utils.py` L14–33 normalizes diagonal Cholesky blocks. Its `lib/algo/quip.py` L172–218 traverses 128-column buffers and the groups within them in reverse order. It adds feedback from already processed groups plus cached contributions from later buffers. L225–268 then refine assignments for the configured ten passes. Equation (2) describes forward traversal with upper triangular coefficients. The released traversal implements the same feedback principle with reversed order, which can change individual rounding choices.

## 5. Reassemble the layer and follow the two inference branches

**Main body.** Equation (1) and Algorithm 1 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=3), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=5)) give the returned decomposition. Section 5.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)) discusses aggregate bit budgets. For a single $4,096\times4,096$ matrix the nominal payload at these settings is $2+4k(1/n+1/d)=2.5$ bits per original weight. Rectangular projections change the average. This arithmetic excludes codebooks, transforms, scales and serialization overhead.

The layer constructor passes the three sets of indices, scales, global RMS and transform vectors into the replacement module ([src/caldera/decomposition/layer_quantization.py, L152–L184](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/layer_quantization.py#L152-L184)). Workers save separate decoder blocks. The parent process reloads them on CPU, removes the staging directory and writes the full model object at the same path ([scripts/quantize_save_llama.py, L135–L145](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/quantize_save_llama.py#L135-L145), [scripts/quantize_save_llama.py, L207–L249](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/quantize_save_llama.py#L207-L249)). The ordinary loader reads that object directly ([scripts/quantize_save_llama.py, L251–L260](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/quantize_save_llama.py#L251-L260)).

[src/caldera/decomposition/quantized_layer.py, L301–L309](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L301-L309) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
        x = x.view(-1, n)
        # Preprocessing
        if self.scaleWH is not None:
            x /= self.scaleWH
        x = x * self.SU 
        x = matmul_hadUt_cuda(x, self.had_left, self.K_left)

        # Apply Q
        output_no_ft = self.Q.forward(x)
```

The input is flattened, multiplied by `SU` and transformed. $Q$ has a direct decode-and-multiply kernel for one row. Multiple rows use decompression and a dense multiply ([src/caldera/decomposition/quantized_layer.py, L94–L109](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L94-L109)).

[src/caldera/decomposition/quantized_layer.py, L312–L319](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L312-L319) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
        if self.L is not None:
            if self.quant_R:
                xR = self.R.forward(x, float_precision=True)
            else:
                xR = (x.float() @ self.R.T.float())

            if self.quant_L:
                output_no_ft += self.L.forward(xR, float_precision=True)
```

Both factor calls request float precision. That bypasses the four-bit single-row kernel. The module decompresses base and residual streams, converts the result to float and accounts for the stored transpose of $L$ ([src/caldera/decomposition/quantized_layer.py, L156–L183](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L156-L183), [src/caldera/decomposition/quantized_layer.py, L262–L287](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L262-L287)). The sum then passes through the output transform, `SV` and the saved RMS before returning in the original dtype ([src/caldera/decomposition/quantized_layer.py, L324–L334](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L324-L334)).

**A conditional reload hazard.** The constructor registers individual index buffers and also keeps references in a Python list ([src/caldera/decomposition/quantized_layer.py, L34–L48](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L34-L48)). When the list is already on the input device, the following branch does nothing.

[src/caldera/decomposition/quantized_layer.py, L84–L87](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L84-L87) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
        if self.idxs_list[0].device != x.device:
            for i in range(len(self.idxs_list)):
                self.idxs_list[i] = self.idxs_list[0].to(x.device)
            self.codebook = self.codebook.to(x.device)
```

On a device mismatch, every list entry is assigned from entry zero. For the four-bit factors the second entry should carry the residual stream. This branch could replace it with the first stream. Direct loading onto the target device can avoid the branch. Its presence alone does not establish that the published runs encountered it.

## 6. Separate perplexity, transform fitting and LoRA

**Main body.** Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=7)) evaluates LLaMA-2 at context length 4,096. Sections 5.2 and 5.3 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=8), [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/a20e8451ffb07ad25282c21945ad4f19-Paper-Conference.pdf#page=9)) describe two optional kinds of adaptation.

The evaluation template selects WikiText-2 and C4. It drops incomplete windows, disables caching, computes shifted-token cross-entropy and exponentiates the mean window loss ([shell_scripts/run_eval_ppl.sh, L17–L24](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_eval_ppl.sh#L17-L24), [scripts/eval_ppl.py, L58–L90](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/eval_ppl.py#L58-L90)). The RHT script instead samples 256 sequences of length 512. It obtains soft targets from the original model and updates `SU/SV` using AdamW and cross-entropy against those probabilities ([shell_scripts/run_finetune_RHT.sh, L16–L26](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_finetune_RHT.sh#L16-L26), [scripts/finetune_RHT.py, L61–L80](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_RHT.py#L61-L80), [scripts/finetune_RHT.py, L90–L113](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_RHT.py#L90-L113), [scripts/finetune_RHT.py, L131–L142](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_RHT.py#L131-L142)). It retains the better validation checkpoint and reloads it into the quantized model ([scripts/finetune_RHT.py, L146–L168](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_RHT.py#L146-L168)).

[src/caldera/decomposition/quantized_layer.py, L254–L259](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/src/caldera/decomposition/quantized_layer.py#L254-L259) · commit `d3bb3a468e7a4ee7f6bb59342bdecb6397808d51`

```python
    def split_L_and_R_for_LoRA(self, ft_rank, L, R):
        if ft_rank > 0:
            self.L_ft = nn.Parameter(
                L[:, :ft_rank], requires_grad=True)
            self.R_ft = nn.Parameter(
                R[:ft_rank, :], requires_grad=True)
```

For a positive fine-tuning rank $r$, the module exposes the first $r$ columns of $L$ and rows of $R$. This resolves the naming ambiguity in Section 5.3, which assigns the first pair width $r$ but later names the second pair for adaptation. No fresh SVD reorders the factors at the split. The WikiText fine-tuning driver freezes `SU/SV` and passes the model to a Trainer ([scripts/finetune_wikitext.py, L119–L124](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_wikitext.py#L119-L124), [scripts/finetune_wikitext.py, L259–L271](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/scripts/finetune_wikitext.py#L259-L271), [shell_scripts/run_finetune_wikitext.sh, L17–L38](https://github.com/pilancilab/caldera/blob/d3bb3a468e7a4ee7f6bb59342bdecb6397808d51/shell_scripts/run_finetune_wikitext.sh#L17-L38)). The traced quantization template sets `ft_rank=0`, so it creates no trainable factor slice. Reproducing the paper's rank-64 adaptation requires reserving those components when constructing the model.

**Verification limits.** The CALDERA excerpts were checked against the pinned local source. The QuIP# submodule directory was empty locally, so the cited dependency files were read from GitHub at the exact gitlink revision. Candidate counts and payload sizes are independent arithmetic. No downloaded source, GPU kernels, calibration, fine-tuning or model evaluation was executed.
