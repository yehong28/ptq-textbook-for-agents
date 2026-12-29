# NestQuant | Choose a scale for each eight-dimensional lattice code

**Semyon Savkin, Eitan Porat, Or Ordentlich and Yury Polyanskiy.** *NestQuant: Nested Lattice Quantization for Matrix Products and LLMs*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf)

[§§4.1–4.2, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=6) give each eight-coordinate piece of a normalized row two decisions. A lattice code chooses a vector from a finite set. A scale index chooses how large that set is in the original units. A small scale gives fine spacing but risks mapping a large input to the wrong representative. A second, larger scale gives that input another chance. Weights use the same code as activations with an additional feedback correction for earlier rounding errors.

**Execution path.** [The simulation guide](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/README.md#L24-L48) in [cookiedoth/nestquant at `6b269f84264afad990a09248d8eeb45d5f6248ff`](https://github.com/cookiedoth/nestquant/tree/6b269f84264afad990a09248d8eeb45d5f6248ff) starts from an original-format Llama checkpoint, tokenizer and model parameters. The local snapshot is `ptq/codebases/collection/cookiedoth/nestquant/6b269f84264afad990a09248d8eeb45d5f6248ff`. The walkthrough traces `parallel.hessian`, the optional `parallel.err`, `parallel.w_quant` and `parallel.ppl` with both activation and KV quantization enabled. [Process setup](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/start.py#L17-L54) expects one checkpoint shard per model-parallel worker and constructs a bfloat16 model.

## 1. Collect the Hessian and an activation magnitude statistic

**Main body.** [§4.6, steps 1 and 5, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) require a calibration matrix per input space. [§4.5, Lemma 4.2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) additionally models the noise incurred when a quantized weight consumes a quantized activation.

**Released code.** [The Hessian driver](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/hessian.py#L65-L88) starts with [all quantization switches disabled](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/config.py#L18-L26). [The loader](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl_utils.py#L7-L28) joins WikiText-2 training text, tokenizes with BOS and EOS and discards any incomplete final block. The [default sequence length](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/hessian.py#L52-L62) is 2,048. The optional half-open range selects indices in the sorted list of linear modules.

[Forward pre-hooks](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/hessian.py#L17-L41) gather row-parallel features across ranks on a designated worker. That worker flattens the token dimensions before accumulation.

[parallel/hessian.py, L43–L45](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/hessian.py#L43-L45) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
        assert self.is_main
        F = F.view(-1, F.shape[-1]).to(torch.float32)
        self.H.addmm_(F.T, F)
```

[parallel/hessian.py, L96–L99](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/hessian.py#L96-L99) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    N = wikitext.shape[0]
    for layer_name, hessian in hessians.items():
        if hessian.is_main:
            torch.save(hessian.get() / N, os.path.join(store_path, layer_name))
```

[The activation statistic script](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/err.py#L44-L69) processes the first 20 training sequences by default. [Its hooks](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/err.py#L14-L36) gather full inputs again and [write per-module YAML](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/err.py#L71-L89).

[parallel/err.py, L38–L41](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/err.py#L38-L41) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    def get(self):
        return {
            "x_var": self.sum2 / self.items,
        }
```

**Comparison.** The Hessian averages the token Gram sums over sequences. The scalar `x_var` is a second moment over individual elements without mean subtraction. It estimates input energy, not a measured covariance of activation quantization errors. For equal-length windows, the stored Hessian is larger by the sequence length than a per-token average. That convention matters once absolute diagonal terms are added.

## 2. Adjust the target weight before block feedback

**Main body.** [Eq. (6), p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) replaces $W$ by $\widetilde W=WH(H+J)^{-1}$ and the curvature by $H+J$ under the stated independent, zero-mean noise model. [Appendix B, p. 12](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=12) specializes to $J=\epsilon^2I$.

**Released code.** [The weight script](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L15-L37) selects non-normalization tensors inside transformer layers. It leaves the embedding and final language-model head outside the filter. [The QA branch](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L45-L54) activates only when an `eps_path` is supplied.

[parallel/w_quant.py, L77–L84](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L77-L84) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
        name_nw = name.rsplit(".", 1)[0]
        H = torch.load(os.path.join(hess_path, name_nw), map_location="cuda", weights_only=True).float()
        eps = np.sqrt(eps_file[name_nw]["x_var"] / eps_cons) if use_qa else None
        X = state_dict[name].float()
        if is_col(name):
            X = quantsim_col(X, q, betas, rot=kron_h_ip, H=H, eps=eps)
        else:
            X = quantsim(X, q, betas, rot=kron_h_ip, H=H, eps=eps)
```

[The default divisor](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L31-L36) gives $\epsilon^2=\mathrm{x\_var}/155$. Inside `quantsim`, `X` now denotes the weight. [For output and down projections](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L19-L20), [the distributed helper](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L57-L75) gathers feature shards, processes full rows and restores the original sharding.

[parallel/quant_utils.py, L29–L34](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L29-L34) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    if eps is not None:
        eps2 = eps * eps
        n = X.shape[-1]
        I = torch.eye(n, device=X.device)
        X = X @ (I - eps2 * torch.linalg.inv(H + eps2 * I))
        H = H + I * eps2
```

**Comparison.** $I-\epsilon^2(H+\epsilon^2I)^{-1}=H(H+\epsilon^2I)^{-1}$, so the code applies the isotropic form of Eq. (6) directly. Omitting the YAML leaves ordinary LDLQ active, even if activation quantization is enabled later in the independent perplexity command.

## 3. Normalize rows and rotate both the weights and curvature

**Main body.** [§4.2, Algorithm 3 and §4.3, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=7) normalize each row to Euclidean norm $\sqrt n$ and use norm-preserving Hadamard transforms to distribute large coordinates. For a non-power-of-two width the paper uses a small dense factor and a power-of-two transform.

**Released code.** The [weight path](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L78-L85) supplies `kron_h_ip` as the rotation. It uses [normalized Hadamard transforms](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/hadamard.py#L38-L51) for powers of two and [Kronecker products](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/hadamard.py#L19-L26) for specific other widths. For example, 14,336 uses $28\times512$. Unrecognized widths raise an error.

[parallel/quant_utils.py, L36–L41](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L36-L41) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    row_norms = torch.sqrt((X ** 2).sum(dim=1))
    N = X.shape[1]
    X = X / row_norms[:, None] * np.sqrt(N)
    X = rot(X)
    if H is not None:
        H = rot_hess(H, rot)
```

[parallel/quant_utils.py, L16–L22](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L16-L22) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
def rot_hess(H, rot, eye_coeff=100.0):
    H = H.T
    H = rot(H)
    H = H.T
    H = rot(H)
    H = H + torch.eye(H.shape[0], device=H.device) * eye_coeff
    return H
```

**Comparison.** The two transposes and transforms put the curvature in the same basis as the normalized rows. The extra $100I$ is a fixed stabilization term, independent of the activation-noise term in Eq. (6). The [CUDA branch](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/utils.py#L154-L158) uses the imported [fast Hadamard extension](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/utils.py#L13-L14), also listed in [the environment](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/quant.yaml#L139-L139). The [README build path](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/README.md#L2-L13) points to an `applied-ai` directory absent from this pinned tree, so the local files do not establish a working extension build.


## 4. Encode and decode a single eight-coordinate piece

**Main body.** [Definition 4.1 and Algorithms 1–2, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=7) use $E_8$ for quantization and $qE_8$ for shaping. The encoder keeps eight generator coordinates modulo $q$. The decoder selects a minimum-energy representative of their coset. There are $q^8$ possible index vectors for one scale.

**Released code.** [The active dispatcher](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/e8.py#L52-L60) immediately calls `encode_e8_fast`. The older implementation following the return does not run. [The fast path](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/e8.py#L68-L76) forms an integer candidate and a half-integer candidate, then checks their parity. [The repair step](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/e8.py#L78-L87) changes one coordinate when necessary. The final comparison breaks an exact distance tie in favor of the half-integer candidate.

[e8.py, L89–L91](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/e8.py#L89-L91) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    mse = ((opt - x) ** 2).sum(dim=1)
    mse2 = ((opt2 - x) ** 2).sum(dim=1)
    return torch.where((mse < mse2)[:, None], opt, opt2)
```

The [fixed generator matrix and its inverse](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/e8.py#L9-L22) map between the lattice and its integer coordinates. [The encoder](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L12-L26) first divides the piece by its trial scale. The caller [disables dithering and requests every scale](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L43-L46), so `z` is absent.

[coder.py, L18–L20](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L18-L20) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    t = encode_e8(x)
    y = torch.round(t @ G_inv.T.to(t.device)).to(torch.int64)
    res = torch.remainder(y, q)
```

The overload flag detects a nonzero coarse-lattice displacement. Decoding reconstructs the representative and restores the trial scale.

[coder.py, L32–L37](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L32-L37) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    encf = enc.float()
    y_tilde = encf @ G.T.to(encf.device)
    if z is not None:
        y_tilde = y_tilde - z
    x = beta * (y_tilde - q * encode_e8(y_tilde / q))
    return x
```

**Comparison.** This implements the two algorithms in row-vector convention. Modulo reduction keeps the representation finite. If the nearest fine-lattice point was outside the shaping region, the decoded point can be different, which explains why scale selection evaluates a full encode–decode round trip.

## 5. Distinguish choosing a scale from constructing the scale list

**Main body.** [Algorithm 3, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=7) selects the scale giving the smallest squared error for each piece. [§§4.4 and 4.6, steps 2–4, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) separately fit the list of available scales for each weight and for activation, key and value distributions using dynamic programming.

**Released code.** [The encoder dispatch](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L332-L342) sends tensors without a Hessian to the independent-piece path. [The reshape](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/utils.py#L42-L49) groups consecutive runs of eight within each row.

[coder.py, L85–L95](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L85-L95) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    for i, beta_0 in enumerate(betas):
        beta = beta_0 / q
        z = generate_dither(pieces.shape[0], generator, device) if use_dither else None
        cur_enc, err = encode(pieces, q, z, beta)
        recon = decode(cur_enc, q, z, beta)
        no_overflow[~err] = True
        cur_error = ((recon - pieces) ** 2).sum(dim=1)
        replace_mask = cur_error < error
        enc[replace_mask] = cur_enc[replace_mask]
        beta_id[replace_mask] = i
        error[replace_mask] = cur_error[replace_mask]
```

[Reassembly](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L137-L144) uses the stored scale index. Each command-line `beta_0` is divided by $q$ for both encoding and decoding. With [the weight defaults](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L31-L34) the scale list is $[4,5.5,7,18]/14$. [The evaluation parser](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl.py#L17-L24) supplies three further lists for activations, keys and values.

**Comparison.** The code implements the inner minimization over a supplied list. Overload status is tracked separately and does not veto a reconstruction that improves squared error. [The README](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/README.md#L38-L42) explicitly leaves the outer dynamic-programming script for future work. The defaults are shared by tensor type. They cannot establish the per-layer fitted lists from [Appendices F–G, pp. 19–20](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=19).

## 6. Process weights from the final eight columns backward

**Main body.** [§4.3 and §4.5, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) couple weight pieces by correcting inputs to the quantizer based on the reconstruction errors of already processed pieces.

**Released code.** [The weight branch](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L249-L270) requires a width divisible by eight. [The block decomposition](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L148-L167) factors the damped Hessian by Cholesky and normalizes the diagonal blocks to identity. If that routine returns `None`, the caller substitutes an identity Hessian and retries, removing cross-block feedback.

[coder.py, L272–L278](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L272-L278) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    decoded = A.clone()

    for c in range(n - 8, -8, -8):
        block_idx = c // 8
        # Quantize column block c:c+8
        WXWX = A[:, c:c+8] + (A[:, c+8:n] - decoded[:, c+8:n]) @ L[c+8:n, c:c+8]
        decoded[:, c:c+8] = WXWX
```

For the rightmost block the suffix is empty. Each subsequent target adds the suffix residual multiplied by the appropriate lower-triangular block. [The trial loop](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L280-L291) compares every reconstruction to this **corrected** target.

[coder.py, L292–L297](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L292-L297) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
            enc[replace_mask, c:c+8] = cur_enc[replace_mask]
            beta_id[replace_mask, block_idx] = i
            error[replace_mask] = cur_error[replace_mask]
            decoded[replace_mask, c:c+8] = recon[replace_mask]
        if not no_overflow.all():
            print("Warning, overflow")
```

The winning reconstruction is immediately available for the next correction. [Block decoding](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L308-L329) later reconstructs from codes and scale indices alone, without needing the Hessian.

**Comparison.** The block factor controls error propagation, while each local choice still minimizes ordinary Euclidean error over eight coordinates. The [temporary tensors](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/coder.py#L264-L267) use int64 residues and int8 scale IDs. [§5.3 and Table 3, p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=9) discuss a representation rate of about $\log_2 14+\log_2(4)/8=4.06$ bits per entry before compressing scale IDs. This accounting describes a coded representation. The temporary tensors and saved checkpoint have different sizes.


## 7. Follow the reconstructed weights, activations and cache through inference

**Main body.** [Figure 4 and Algorithm 4, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=7) show paired rotations and a dot product operating one code piece at a time. [§4.6, step 6, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=8) quantizes activations before linear layers and keys and values before caching.

**Released code.** The simulation decodes the full matrix immediately, reverses the change of basis and restores the original row scale.

[parallel/quant_utils.py, L43–L51](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L43-L51) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
    with torch.inference_mode():
        use_ldlq = H is not None
        X_enc = encode_matrix(X, q, betas, 0, use_dither=False, try_all=True, H=H)
        X = decode_matrix(X_enc, q, betas, 0, use_dither=False, try_all=True, use_ldlq=use_ldlq)

    X = rot(X, inverse=True)
    X = X * row_norms[:, None] / np.sqrt(N)
    X = X.reshape(orig_shape)
    return X
```

[The checkpoint writer](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/w_quant.py#L85-L91) casts the result to bfloat16 and saves an ordinary state dictionary along with the tokenizer and configuration. The [perplexity script](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl.py#L8-L24) reads that model and accepts independent `--quant_act` and `--quant_kv` flags. [Configuration construction](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/config.py#L18-L23) disables both by default.

With activation quantization enabled, [attention projections](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L245-L249) and [all three feed-forward projections](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L364-L379) receive pre-hooks. [Each hook](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L86-L98) simulates a full encode and decode without a Hessian, then returns a bfloat16 tensor. The linear layer therefore receives a reconstructed input in its original basis. Under an orthogonal transform, undoing the shared rotation on both reconstructed operands preserves their dot product in exact arithmetic.

[The attention forward](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L289-L303) applies rotary position embeddings before the additional per-head Hadamard rotation on query and key when key quantization is active.

[parallel/model.py, L305–L311](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L305-L311) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
        if self.qconfig.keys is not None:
            xk = quantsim(xk.float(), self.qconfig.keys.q, self.qconfig.keys.betas, rot_id).to(torch.float16)
        if self.qconfig.values is not None:
            xv = quantsim(xv.float(), self.qconfig.values.q, self.qconfig.values.betas, rot_id).to(torch.float16)

        self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
        self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv
```

Both calls use [an identity rotation](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/quant_utils.py#L12-L13) inside the simulator. Keys have already been rotated with queries, while values enter this cache operation directly. The tensors pass through float16 and are assigned to [floating cache buffers](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L302-L314). [Ordinary matrix multiplication](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/model.py#L317-L329) computes the attention scores and weighted values.

**Comparison.** The insertion points match Figure 4. The release simulates quantization numerically, saves decoded weights and caches reconstructed values. It does not demonstrate Algorithm 4's compressed execution, a packed KV footprint or the paper's zstd-compressed bit rate.

## 8. Check the evaluation split

**Main body.** [§5.2, p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=9) specifies WikiText-2 validation with 2,048-token context and separate zero-shot tasks.

**Released code.** [Evaluation](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl.py#L43-L48) calls the loader with `is_testset=True`.

[parallel/ppl_utils.py, L7–L10](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl_utils.py#L7-L10) · commit `6b269f84264afad990a09248d8eeb45d5f6248ff`

```python
def get_wikitext2(tokenizer, is_testset):
    split = "test" if is_testset else "train"
    dataset = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")[split]
    text = "\n\n".join(dataset["text"])
```

[Perplexity computation](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/parallel/ppl_utils.py#L31-L52) resets the start position for each full window, shifts logits and labels by one token and exponentiates the mean negative log-likelihood. The selected split is **test**, whereas the paper specifies validation. [The README](https://github.com/cookiedoth/nestquant/blob/6b269f84264afad990a09248d8eeb45d5f6248ff/README.md#L46-L48) also marks zero-shot evaluation code as pending.

**Scope.** This static trace covers the supplied simulation and its optional QA-LDLQ, activation and KV paths. The dynamic-programming fit, zero-shot harness and compressed deployment behavior could not be verified from this snapshot. No model, extension or benchmark was run.
