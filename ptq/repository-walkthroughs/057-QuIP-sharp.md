# QuIP# | Rotating the error metric and coding eight weights at a time

**Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov and Christopher De Sa.** *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*, ICML 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf)

For a linear weight $W\in\mathbb R^{m\times n}$ and calibration input columns $x$, [§2, Eqs. (1)–(2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=3) minimize output distortion $\operatorname{tr}((\widehat W-W)H(\widehat W-W)^\top)$ with $H=\mathbb E[xx^\top]$. QuIP# transforms the weights and this metric together. Each row then receives one code for every eight adjacent columns. The paper separates [the quantizer and its inference rule, Algorithms 1–2, p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=2), from two subsequent forms of continuous optimization.

**Execution path.** The [Llama-2-7B example](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/example.sh#L1-L30) in [Cornell-RelaxML/quip-sharp at `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`](https://github.com/Cornell-RelaxML/quip-sharp/tree/1d8f873e9a2a8b86b12bb1064c312c5689b77d98) chooses the two-bit E8P12 codebook and tunes during quantization. It converts the checkpoint, fine-tunes the whole model, and converts again. The local checkout is `ptq/codebases/git-clones/Cornell-RelaxML/quip-sharp/1d8f873e9a2a8b86b12bb1064c312c5689b77d98`.

[quantize_llama/example.sh, L18–L19](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/example.sh#L18-L19) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```bash
# quantize with finetuning
python -m quantize_llama.quantize_finetune_llama --save_path $CKPT/2_7b_2bit --codebook E8P12  --scale_override 0.9 --base_model meta-llama/Llama-2-7b-hf  --hessian_path $HESS/llama2_7b_6144/ --devset_size 384 --ft_valid_size 128 >> $LOG/2_7b_2bit 2>&1
```

## 1. Recover the uncentered calibration matrix

**Main body.** [Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=3) needs the second moment of the layer input. [Appendix F.2, p. 24](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=24) specifies 6,144 RedPajama 1T sequences of 4,096 tokens for Llama 2.

**Released code.** The active example expects a populated Hessian directory. [Its commented creation command](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/example.sh#L12-L16) names `hessian_offline.py` and gives context length 2,048. [The README](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/README.md#L30-L45) identifies the actual `hessian_offline_llama.py`. [The generator](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/hessian_offline_llama.py#L59-L62) hooks the Q, attention-output, MLP-up and MLP-down inputs. Projections with a common input share that input statistic. [The hook](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/data_utils.py#L27-L45) flattens tokens and accumulates sums and cross-products in float64.

[quantize_llama/hessian_offline_llama.py, L109–L112](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/hessian_offline_llama.py#L109-L112) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    for key in Hs:
        mus[key].div_(cts[key])
        Hs[key].div_(cts[key])
        Hs[key].addmm_(-mus[key].unsqueeze(-1), mus[key].unsqueeze(0))
```

[The saved record](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/hessian_offline_llama.py#L113-L120) contains the lower triangle of the centered matrix and its mean in float32, plus the width and count. [The quantizer](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L481-L499) restores symmetry and adds the mean outer product back.

[lib/algo/quip.py, L490–L498](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L490-L498) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    H_data = torch.load(hessian_path, map_location=torch.device('cpu'))
    H = utils.flat_to_sym(H_data['flatH'], H_data['n'])
    mu = H_data['mu']
    H.add_(mu[None, :] * mu[:, None])
    n = H_data['n']
    W = torch.vstack([
        weights[i].to(dtype_) / scales[i] for i in range(len(weights))
    ]).to(dtype_)
    H = utils.regularize_H(H, n, args.sigma_reg)
```

**Comparison.** Centering cancels before quantization. [Regularization](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/math_utils.py#L43-L47) divides by the mean diagonal and adds [the default 0.01](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L28-L34) to each diagonal entry. Only the first operation is a harmless constant scaling of Eq. (2). The directory name alone leaves the context length and provenance of a supplied Hessian unverified.

## 2. Build four projection groups and the floating reference for each block

**Main body.** [§5, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=6) lets the remaining floating layers compensate for projections that have already been quantized. [Appendix D, Algorithm 5, p. 21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=21) pairs a floating block's input and output for this purpose.

**Released code.** [The driver](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L130-L168) draws a separate 384-sequence development set using [the 4,096-token default](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L20-L29). [It caches the original block outputs](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L188-L203). [The mixed block](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L70-L109) vertically stacks Q/K/V and separately stacks up/gate.

[quantize_llama/quantize_finetune_llama.py, L112–L118](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L112-L118) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    finetune.quantize_finetune_decoder_layer(mixed_layer,
                                             [('self_attn.qkv_proj', 'qkv'),
                                              ('self_attn.o_proj', 'o'),
                                              ('mlp.upgate_proj', 'up'),
                                              ('mlp.down_proj', 'down')], idx,
                                             cb, args, device, pre_orig_emb,
                                             orig_emb)
```

[The inner loop](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L92-L108) reads the current weights immediately before each group is quantized. [Separate RMS factors](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L481-L498) normalize the original constituent matrices before concatenation. The active sequence is QKV, output, up/gate, down.

**Comparison.** The development targets come from the original model. The weights supplied to later quantizers may already have moved in response to earlier errors. Their Hessians still come from the offline files. [Existing group checkpoints](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L487-L490) short-circuit recomputation.

## 3. Apply a randomized Hadamard change of coordinates

**Main body.** [§3, Algorithm 3 and Lemma 3.1, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=4) define orthogonal input and output transforms $B=V S_V$ and $A=U S_U$. With $\widetilde W=AWB^\top$ and $\widetilde H=BHB^\top$, conjugation preserves the quadratic loss when the comparison weight is transformed consistently.

**Released code.** [The defaults](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L31-L48) choose Hadamard processing, zero low-rank correction and no extra diagonal rescaling.

[lib/algo/quip.py, L47–L51](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L47-L51) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    if args.incoh_mode == "had":
        SU = (torch.randn(n, device=device).sign() + 1e-5).sign().to(dtype_)
        SV = (torch.randn(m, device=device).sign() + 1e-5).sign().to(dtype_)
        Hr = RHT_H(Hr, SU)
        Wr = RHT_W(Wr, SU, SV)
```

[lib/algo/quip.py, L11–L16](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L11-L16) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
def RHT_H(H, SU):
    return utils.matmul_hadUt(utils.matmul_hadUt(H * SU).T * SU)


def RHT_W(W, SU, SV):
    return utils.matmul_hadUt(utils.matmul_hadUt(W.T * SV).T * SU)
```

[The transform](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/matmul_had.py#L64-L87) normalizes by the square root of the full width. [Dimension selection](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/matmul_had.py#L7-L61) supports certain composite widths by combining a fixed small Hadamard with a power-of-two transform.

**Comparison.** The code swaps the paper's sign-vector names. `SU` has input length $n$ and acts twice on $H$. `SV` has output length $m$ and appears only on the weight side. [The available preprocessing branches](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L47-L59) are Hadamard and Kronecker. The paper's Fourier alternative is outside this driver.

## 4. Factor the transformed Hessian and choose the codebook scale

**Main body.** [§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=5) uses a unit block-triangular factor and block-diagonal $D$ to feed already incurred errors into the next vector. [Appendix F.5, p. 25](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=25) gives a scale of 0.9 for two-bit E8P.

**Released code.** [The factorization](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/math_utils.py#L14-L33) starts from an ordinary lower Cholesky factor. It extracts each $8\times8$ diagonal block, forms its product with its transpose, then normalizes that block column on the right.

[lib/utils/math_utils.py, L22–L27](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/math_utils.py#L22-L27) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    D = (DL @ DL.permute(0, 2, 1)).cpu()
    DL = torch.linalg.inv(DL)
    L = L.view(n, m, b)
    for i in range(m):
        L[:, i, :] = L[:, i, :] @ DL[i, :, :]
```

[The codebook has width eight](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L19-L24). [Its default scale](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L117-L126) is 1.03. The script supplies an explicit positive override.

[lib/algo/quip.py, L418–L424](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L418-L424) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    Wscale = Wr.square().mean().sqrt()
    if args.scale_override > 0:
        Wscale /= args.scale_override
    else:
        Wscale /= codebook.opt_scale
    Wr = Wr / Wscale
    codebook = codebook.to(device)
```

**Comparison.** The fitted working tensor has RMS 0.9. This scale follows normalization of the constituent projections. The implementation uses $\widetilde H=LDL^\top$ with $L$ unit block-lower and visits columns in reverse. The paper writes $L^\top DL$ and visits them forward. These are consistent triangular feedback conventions, but a different column order can give different discrete assignments.

## 5. Round one eight-dimensional candidate with E8P

**Main body.** [§4.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=6) constructs a 16-bit codeword using 256 magnitude patterns, seven independent sign choices and one choice of quarter-unit shift. The shift distinguishes two translated half-integer sets.

**Released code.** [The base table](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L59-L74) selects unique absolute patterns of even-sum half-integer vectors of squared norm at most 10, appends [29 padding patterns](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L24-L57), reorders coordinates and packs eight nibbles per entry. [The fitting object](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L128-L147) also prepares a reduced search grid and a map back to absolute indices.

[lib/codebook/latticee8_padded12.py, L156–L159](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L156-L159) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    def round(self, X, grid, grid_norm):
        assert X.shape[-1] == self.codesz
        Xqidx = (2 * X @ grid.T - grid_norm).argmax(-1)
        return grid[Xqidx], Xqidx
```

[The partial search](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L161-L178) accounts for odd sign counts in the final coordinate, restores signs after the lookup, and puts the magnitude index in the high byte. The low byte encodes signs with parity carrying the shift.

[lib/codebook/latticee8_padded12.py, L181–L191](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L181-L191) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
        X_plus = X + 1 / 4  # quantize X to D8^ - 1/4
        X_minus = X - 1 / 4  # quantize X to D8^ + 1/4

        plus_vals, plus_idx, plus_err = self.fast_quantize_part(X_plus, True)
        minus_vals, minus_idx, minus_err = self.fast_quantize_part(
            X_minus, False)

        which = plus_err < minus_err
        final_vals = torch.where(which.unsqueeze(-1), plus_vals - 1 / 4,
                                 minus_vals + 1 / 4)
        final_idx = torch.where(which, plus_idx, minus_idx)
```

**Comparison.** Maximizing $2x^\top c-\|c\|^2$ minimizes squared Euclidean distance since $\|x\|^2$ is fixed. Strict comparison picks the positive quarter-shift on ties. [The reference decoder](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L88-L114) reconstructs the shift from parity. The small lookup table suffices for deployed decoding even though Python also constructs the full grid for preparatory work.


## 6. Feed back errors from completed blocks, then refine the codes

**Main body.** [§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=5) adds a linear combination of original-minus-quantized residuals to the next block before calling the vector quantizer. [Algorithm 1, p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=2) summarizes the discrete step as BlockLDLQ.

**Released code.** [The default dispatcher](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L425-L442) selects `LDLQ_buffered` in float32. Its [128-column buffer](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L172-L205) contains sixteen eight-column decisions. The working matrices are transposed.

[lib/algo/quip.py, L207–L217](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L207-L217) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
        for i in reversed(range(buf_size)):
            WXWX = b_Wr_T[cb.codesz * i : cb.codesz * (i + 1)] + \
                b_L[cb.codesz * (i + 1):, L_offset + cb.codesz * i : L_offset + cb.codesz * (i + 1)].T @ \
                (b_Wr_T[cb.codesz * (i + 1):] - b_hatWr_T[cb.codesz * (i + 1):]) + \
                b_prod[cb.codesz * i : cb.codesz * (i + 1)]
            q_out = cb.quantize(WXWX.T,
                                resid_scale_override=args.resid_scale_override)
            b_hatWr_T[cb.codesz * i:cb.codesz * (i + 1)] = q_out[0].T
            b_Qidxs_T[i] = q_out[1]

        prod_cache += b_L.T @ (b_Wr_T - b_hatWr_T)
```

The within-buffer term uses already rounded positions to the right. The cached product brings in the previous buffers. [The default of ten refinement sweeps](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L39-L48) then invokes [a different update](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L225-L263) using the full metric.

[lib/algo/quip.py, L236–L239](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L236-L239) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
            for i in reversed(range(buf_size)):
                if cb.codesz > 1:
                    WXWX = b_hatWr_T[cb.codesz * i : cb.codesz * (i + 1)] + \
                        torch.linalg.inv(b_Hr_T[cb.codesz * i : cb.codesz * (i + 1), Hr_offset + cb.codesz * i : Hr_offset + cb.codesz * (i + 1)].T).T @ b_Hr_T[cb.codesz * i : cb.codesz * (i + 1)] @ delta_T
```

**Comparison.** For block $B$ this second update forms $\widehat W_B^\top+H_{BB}^{-1}H_{B,:}(W-\widehat W)^\top$ in working coordinates, rounds that candidate again, and refreshes the residual. Intermediate sweeps omit the index return. The last sweep replaces the stored indices. These are extra discrete refinement passes beyond the main body's single feedback description. They are separate from the gradient-based tuning in §5.

**Other rates.** [§4.3, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=6) adds residual vector quantization. The [three-bit implementation](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12_rvq3bit.py#L245-L256) applies a one-bit grid after E8P, with [default residual multiplier 2.04](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12_rvq3bit.py#L156-L162). [Four bits](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12_rvq4bit.py#L208-L218) use E8P twice with [multiplier 3.45](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12_rvq4bit.py#L115-L121). Both divide the quantized residual by that multiplier before addition. This corresponds to the reciprocal of the paper's residual step size. [Codebook ID 7](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/__init__.py#L43-L57) selects the single-stage path here.

## 7. Pack indices, restore scales and tune within the decoder block

**Main body.** [§5, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=7) permits the signs to become real trainable vectors while keeping the discrete assignments fixed. The still-floating matrices can adjust before their own turn.

**Released code.** [Packing](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L198-L219) groups four codes in an int64 word, with four magnitude bytes and interleaved sign bits. [The checkpoint](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L451-L478) incorporates the rotation-space scale into the output vector.

[lib/algo/quip.py, L466–L473](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L466-L473) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    attr = {
        'Qidxs': Qidxs.to(orig_device),
        'A': A,
        'B': B,
        'SU': SU.to(torch.float16).to(orig_device),
        'SV': (SV * Wscale.to(SV.device)).to(
            torch.float16).to(orig_device),  # fuse Wscale into SV
        'scaleWH': scaleWH,
```

[Single projections](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py#L499-L509) also fold their individual RMS into `SV`. Fused projections retain separate factors that [apply after splitting the output](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/linear/fused_quantized_linear.py#L19-L27). [The mixed model](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L109-L127) reloads each new quantized module and promotes its input and output vectors to trainable float32 parameters.

[lib/algo/finetune.py, L128–L134](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L128-L134) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
        split_attr = linear_attr.split('.')
        setattr(
            attrgetter('.'.join(split_attr[:-1]))(mixed_layer), split_attr[-1],
            quant_linear)
        if quant_i < len(quant_order) - 1:
            finetune_decoder_layer(mixed_layer, f'{idx}_{name}', device,
                                   train_dl, valid_dl, args)
```

[The split](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/data_utils.py#L203-L216) leaves 256 sequences for training and 128 for validation. [Block tuning](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L17-L67) minimizes MSE against the original block output and reloads the best validation state. The [Adam groups](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/finetune.py#L5-L27) use [learning rates $5\times10^{-4}$ for the vectors and $5\times10^{-5}$ otherwise](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L49-L58). Two batches of four contribute per normal update over at most five epochs.

**Comparison.** [Appendix D, Algorithm 5, p. 21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=21) shows an optimization inside every linear-layer iteration. The actual condition skips the last group. QKV, output and up/gate each trigger a fit. Down does not. [The vector writer](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/finetune.py#L30-L34) stores the results in float16, and [the block driver](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/quantize_finetune_llama.py#L120-L126) saves normalization weights separately.

## 8. Fine-tune the converted model against the floating teacher

**Main body.** [§5, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=7) describes model-wide compensation. [Appendix D, Algorithm 5, p. 21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=21) identifies the remaining trainable vectors, normalization parameters and language-model head, and gives a cross-entropy objective.

**Released code.** [The first conversion](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/hfize_llama.py#L29-L81) reconstructs the model with the saved normalization weights, fused scales and packed projections. [The end-to-end script](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py#L92-L111) computes a probability target for every position except the final token.

[quantize_llama/finetune_e2e_llama.py, L101–L102](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py#L101-L102) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
    orig_logits = utils.calculate_logits(orig_model, devset, args.batch_size)
    orig_logits = orig_logits[:, :-1].contiguous().softmax(dim=-1).float()
```

[lib/algo/finetune.py, L175–L182](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L175-L182) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
                output = model(
                    source,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                )[:, :-1].contiguous()
                loss = nn.CrossEntropyLoss()(output.view(-1, output.shape[-1]),
                                             targets.to(0).view(
                                                 -1, targets.shape[-1]))
```

[The sharded model](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py#L111-L141) takes cached embeddings as inputs. [Validation](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py#L190-L210) selects the best state, and [the callback](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py#L50-L80) writes back learned vectors, normalizations and the output head before the script's second conversion.

**Comparison.** The teacher supplies soft targets from the same positions. [The launcher](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/example.sh#L21-L29) requests up to eight epochs with one sequence per microbatch, accumulation over two and training-mode matrix caching. [The end-to-end parser](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py#L27-L44) sets $10^{-4}$ for the vectors and $10^{-5}$ for other parameters. [Appendix F.6, p. 25](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=25) describes the same five-epoch setup as the first phase and rates five times larger for the two-bit model. The example is a distinct schedule.

## 9. Decode one vector or materialize the matrix for multiple rows

**Main body.** [Algorithm 2, p. 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=2) wraps decompression and multiplication in two transforms. [§2.3, p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=3) describes the required inverse output transform as $A^\top$.

**Released code.** [Module reconstruction](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/data_utils.py#L160-L177) loads packed indices, both vectors and the codebook ID. [Initialization](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/linear/quantized_linear.py#L102-L146) checks the version and prepares the codebook. [The E8P forward path](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L268-L297) multiplies input features by `SU`, applies the input Hadamard and divides by [a fixed numerical scale of 32](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L229-L235).

[lib/codebook/latticee8_padded12.py, L279–L290](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L279-L290) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
            if x.size(0) == 1:
                x = torch.ops.quip_lib.decode_matvec_e8p(
                    x[0].to(torch.float16),
                    Qidxs_list[0].view(m // 16, n // 64, 8, 4),
                    self.codebook.grid_packed_abs,
                    m, n).to(torch.float32)
            else:
                W_decompressed = torch.ops.quip_lib.decompress_packed_e8p(
                    Qidxs_list[0].view(m // 16, n // 64, 8, 4),
                    self.codebook.grid_packed_abs,
                    m, n)
                x = (x.to(torch.float16) @ W_decompressed.T).to(torch.float32)
```

[CUDA dispatch](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/__init__.py#L14-L37) reaches [the matrix-vector kernel](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu#L273-L325), which [looks up magnitude bytes and combines signs and offsets](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu#L112-L146). The other branch [materializes the codes as weights](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu#L536-L579) before multiplication.

[lib/codebook/latticee8_padded12.py, L292–L297](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L292-L297) · commit `1d8f873e9a2a8b86b12bb1064c312c5689b77d98`

```python
            x = matmul_hadU_cuda(x, had_right, K_right)

        x = x * SV * self.scale

        output = x.view(*input.shape[:-1], m)
        return output
```

**Comparison.** The implementation applies the output Hadamard **before** the output vector. This matches the inverse of the preprocessing order for initial signs, while Algorithm 2 literally places the output signs inside the final Hadamard. Diagonal signs need not commute with that transform. After fine-tuning those vectors also encode learned scales. [The training-only cache](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py#L240-L250) materializes the transformed weight for repeated optimization and is separate from the single-row decode kernel.

**Scope.** The source comparison covers the two-bit example and the residual-codebook alternatives. It does not establish external Hessian contents, successful compilation of the custom operators, numerical round-trip accuracy or model quality.
