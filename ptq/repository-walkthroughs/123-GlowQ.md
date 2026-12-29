# GlowQ | Share a low-rank input projection across quantized linears

**Ilhong Suh, Selim An and Yeseong Kim.** *GlowQ: Group-Shared LOw-Rank Approximation for Quantized LLMs*, ICLR 2026. [Paper](https://openreview.net/pdf?id=kVojSLUcvS) · [Local manuscript text](https://openreview.net/pdf?id=kVojSLUcvS)

[§3, pp. 3–4](https://openreview.net/pdf?id=kVojSLUcvS#page=3) starts from the residual of each quantized matrix, $E_i=W_i-W_i^{(q)}$. If several linears consume the same input $X$, they can fit $E_i\approx A_iB$ with one right factor. With tokens as rows, the correction is $(XB^\top)A_i^\top$. Computing $XB^\top$ once saves work only if the forward pass actually reuses that result. The low-rank fit and the cache are therefore separate parts of the implementation.

**Execution path.** [ahnselim/GlowQ at `4e78f3d58077c8b58af32928d4eaabfd884d4c15`](https://github.com/ahnselim/GlowQ/tree/4e78f3d58077c8b58af32928d4eaabfd884d4c15) is checked out at `ptq/codebases/git-clones/ahnselim/GlowQ/4e78f3d58077c8b58af32928d4eaabfd884d4c15`. [The README](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/README.md#L153-L186) gives both a full and a selective run for Qwen2.5-7B. The full command is the primary path.

[README.md, L164–L164](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/README.md#L164-L164) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```bash
python run_glowq.py configs/qwen_2_5_7b.toml
```

[configs/qwen_2_5_7b.toml, L1–L6](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/configs/qwen_2_5_7b.toml#L1-L6) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```toml
model_name = "Qwen/Qwen2.5-7B"
svd_rank = 64

# Step2 covariance calibration dataset (HF datasets name)
calibration_dataset = "DKYoon/SlimPajama-6B"
calibration_n_samples = 32
```

[The rest of the configuration](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/configs/qwen_2_5_7b.toml#L8-L33) selects 128-weight groups, 2,048-token calibration and evaluation windows, WikiText evaluation, generation, no harness and no custom CUDA extension. [The driver](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L372-L395) extracts errors, fits factors and evaluates them in that order. [§4.1, p. 7](https://openreview.net/pdf?id=kVojSLUcvS#page=7) specifies W4A16, rank 64 and groups of 128, all matched here. The command requests **32 calibration sequences**, half the paper's 64. [The runner](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L222-L245) explicitly forwards this count, overriding the helper's 64-sample default.

## 1. Measure the error of the actual packed quantizer

**Main body.** [§3.1.1, Eqs. (1)–(2), p. 4](https://openreview.net/pdf?id=kVojSLUcvS#page=4) takes the projection errors as input to a stacked low-rank problem. [§4.1, p. 7](https://openreview.net/pdf?id=kVojSLUcvS#page=7) fixes the weight and activation precision but leaves the exact grid construction to the implementation.

**Released code.** [Step 1](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L195-L218) supplies seed 42. [The extractor](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L348-L378) requires Triton and a CUDA device, loads the checkpoint in FP16 and copies its state to CPU. [The filter](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L388-L412) limits the error dictionary to two-dimensional decoder projection weights. Embeddings, vocabulary head and biases stay outside the fit.

[The quantizer](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L214-L228) groups contiguous input features independently for each output row, padding the input axis if required. Each group takes its own extrema.

[src/step1_quantize.py, L230–L242](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L230-L242) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
            min_vals = W_grouped.min(dim=-1).values
            max_vals = W_grouped.max(dim=-1).values

            scales = ((max_vals - min_vals) / 15.0).clamp(min=1e-8)
            zeros_float = (-min_vals / scales).round()

            quant_values = (
                torch.round(
                    W_grouped / scales.unsqueeze(-1) + zeros_float.unsqueeze(-1)
                )
                .clamp(0, 15)
                .to(torch.uint8)
            )
```

[The packing code](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L243-L255) combines two weight nibbles per byte and two adjacent groups' zero points per byte. It stores scales in FP16. The weight codes are clamped, whereas the rounded zero points are converted to unsigned bytes without an explicit four-bit clamp. [The allocated tensors](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L185-L202) assume paired groups and an input width compatible with packing. The presence of a padding operation alone does not guarantee arbitrary-width support.

[The temporary linear](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L293-L308) is packed and [immediately unpacked](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L263-L289) to reconstruct $(q-z)s$ before computing the difference.

[src/step1_quantize.py, L423–L427](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L423-L427) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
        W_original = W_original_cpu.to(device)
        Wq = get_triton_dequantized_weight(W_original, device, args.group_size)

        Eq = W_original.cpu() - Wq.cpu()
        quant_err_dict[name] = Eq.to(torch.float32)  
```

**Comparison.** The sign is original minus reconstructed, so inference must add the correction. The CPU subtraction precedes the cast to FP32. [Step 1 writes](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step1_quantize.py#L443-L446) the errors and the original state dictionary. It does not persist the packed linear as the model later evaluated.

## 2. Group shared inputs and estimate their second moments

**Main body.** [§3.1.2, Eqs. (3)–(4), p. 5](https://openreview.net/pdf?id=kVojSLUcvS#page=5) weights the residual $M=E_{\rm cat}-AB$ by input usage. For a column input $x$, $\mathbb E\|Mx\|^2=\mathrm{tr}(M\,\mathbb E[xx^\top]\,M^\top)$. Proposition 2 identifies the second moment with covariance for centered inputs.

**Released code.** The [group builder](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L64-L96) keys each family by decoder index and sorts members before stacking. Q, K and V share one input. Gate and up share another. Attention output and MLP down remain independent even if some dimensions happen to agree.

[src/step2_rsvd.py, L79–L84](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L79-L84) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
        if module_name in ("q_proj", "k_proj", "v_proj"):
            key = f"layer{layer_idx}_qkv"
            layer_groups[key].append(name)
        elif module_name in ("gate_proj", "up_proj"):
            key = f"layer{layer_idx}_mlp"
            layer_groups[key].append(name)
```

[Step 2 loads an unquantized FP16 model](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L403-L445). [The token builder](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L111-L165) reads up to five times the requested sample count in training documents, appends EOS where available, concatenates tokens and emits nonoverlapping windows. The Qwen example thus considers at most 160 documents and can yield fewer than 32 windows. It warns on a shortfall and [raises on an empty result](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L246-L268).

[Hooks map inputs to the shared or individual key](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L199-L237), flattening batch and token axes. Each member contributes the input Gram and the corresponding token count. For identical inputs, repeating the same contribution for Q, K and V cancels in the normalized mean.

[src/step2_rsvd.py, L239–L242](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L239-L242) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
            x_mm = x.to(matmul_dtype)
            stats[key]["xtx"].add_((x_mm.T @ x_mm).to(device=cov_device))
            stats[key]["sumx"].add_(x.sum(dim=0).to(dtype=torch.float64, device=cov_device))
            stats[key]["n"] += x.shape[0]
```

[src/step2_rsvd.py, L273–L282](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L273-L282) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    for key, slot in stats.items():
        n = max(1, slot["n"])
        cov = slot["xtx"] / n
        dim = cov.shape[0]
        trace_val = torch.trace(cov)
        if trace_val > 0:
            identity = (trace_val / dim) * torch.eye(
                dim, device=cov.device, dtype=cov.dtype
            )
            cov = (1 - alpha) * cov + alpha * identity
```

**Comparison.** The code accumulates `sumx` but never subtracts a mean outer product. The starting statistic is the uncentered second moment $C=X^\top X/n$. With positive trace the actual metric is $0.95C+0.05\,\mathrm{tr}(C)I/d$, which assigns some weight even to directions unobserved in calibration. [The zero-trace fallback](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L283-L288) adds $10^{-6}I$. The fitting metric is consequently regularized relative to Eq. (4).

## 3. Reduce the stacked fit by QR, then sketch the weighted core

**Main body.** [§3.2, Eq. (5), p. 5](https://openreview.net/pdf?id=kVojSLUcvS#page=5) and [Algorithm 1, lines 1–6, p. 6](https://openreview.net/pdf?id=kVojSLUcvS#page=6) replace a tall weighted SVD with a thin QR of the unweighted stack followed by randomized SVD of $R_e\Sigma_x^{1/2}$.

**Released code.** [The eigensolver](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L291-L301) diagonalizes the statistic in FP64, converts the eigensystem to FP32 and floors eigenvalues at $10^{-8}$ for both matrix functions.

[src/step2_rsvd.py, L295–L300](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L295-L300) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    L, Q = torch.linalg.eigh(S_gpu)
    L, Q = L.to(torch.float32), Q.to(torch.float32)
    L_sqrt = torch.sqrt(torch.clamp(L, min=1e-8)).diag()
    L_inv_sqrt = (1.0 / torch.sqrt(torch.clamp(L, min=1e-8))).diag()
    S_sqrt = Q @ L_sqrt @ Q.T
    S_inv_sqrt = Q @ L_inv_sqrt @ Q.T
```

This floor bounds inverse amplification. It differs from a pseudoinverse that would map a truly null eigendirection to zero. [The group function](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L326-L348) concatenates rows in FP32 and applies reduced QR. It still materializes the unweighted stack. A QR failure takes [a full SVD of the explicitly weighted stack](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L382-L400).

[src/step2_rsvd.py, L349–L355](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L349-L355) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    M = R_e @ W_sqrt
    U_m, S_vals, Vh = randomized_svd_pytorch(
        M, rank=rank, n_oversamples=n_oversamples, n_power_iters=n_power_iters
    )

    U = Q_e @ U_m
    S_sqrt_diag = torch.sqrt(S_vals).diag()
```

The core has $\min(\sum_i O_i,d)$ rows and $d$ columns. It is square in the tall case described in the paper and can remain rectangular for an individual wide down projection. [The runner's settings](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L237-L244) add ten oversampling columns and two power iterations. At rank 64 the sketch thus has up to 74 columns.

[src/step2_rsvd.py, L310–L322](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L310-L322) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    m, n = M.shape
    max_rank = min(m, n)
    rank = min(rank, max_rank)
    q = min(max_rank, max(rank, rank + n_oversamples))
    Omega = torch.randn(n, q, device=M.device, dtype=M.dtype)
    Y = M @ Omega
    for _ in range(max(0, n_power_iters)):
        Y = M @ (M.T @ Y)
    Q, _ = torch.linalg.qr(Y)
    B = Q.T @ M
    U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
    U = Q @ U_b
    return U[:, :rank], S[:rank], Vh[:rank, :]
```

**Comparison.** The search performs both power steps before orthonormalizing. The resulting rank-64 factors approximate the exact truncated solution of Proposition 3. The optimality applies to the common rank-limited fit. Independent rank-$r$ corrections can span more than $r$ distinct input directions collectively. For example, two nonparallel one-row errors each admit an exact independent rank-one fit, while stacking them produces rank two. Sharing an input tensor alone does not ensure equal expressivity.


## 4. Split singular values between the factors and undo the input weighting

**Main body.** [Algorithm 1, lines 7–8 and Eq. (6), p. 6](https://openreview.net/pdf?id=kVojSLUcvS#page=6) balance the product using square roots of the retained singular values. For $R_e\Sigma_x^{1/2}\approx U_r S_r V_r^\top$, the final factors are $A=Q_eU_r S_r^{1/2}$ and $B=S_r^{1/2}V_r^\top\Sigma_x^{-1/2}$.

**Released code.** After lifting the left vectors through $Q_e$, the implementation splits them according to each member's actual output width. This accommodates different Q and KV output widths. All members reference one right factor.

[src/step2_rsvd.py, L359–L368](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L359-L368) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    for E_tensor in E_list:
        rows = E_tensor.shape[0]
        U_slice = U[cumulative_rows : cumulative_rows + rows, :]
        A_i = (U_slice @ S_sqrt_diag).cpu()
        A_final_list.append(A_i)
        cumulative_rows += rows

    B_temp = S_sqrt_diag @ Vh
    W_inv_sqrt = Sigma_inv_sqrt.to(device, dtype=torch.float32)
    B_shared_final = (B_temp @ W_inv_sqrt).cpu()
```

Multiplying by the inverse root brings $B$ back to the original input coordinates. Inference feeds the original activations to $B$, without an additional covariance transform. [The shared loop](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L466-L494) stores the group right factor and the member left factors in FP16. [The solo loop](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L496-L522) uses the same solver on singleton lists. Missing statistics cause skips in both loops.

[src/step2_rsvd.py, L524–L527](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step2_rsvd.py#L524-L527) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    os.makedirs(args.output_path, exist_ok=True)
    torch.save(shared, os.path.join(args.output_path, "low_rank_shared.pt"))
    with open(os.path.join(args.output_path, "b_ref_map.json"), "w") as f:
        json.dump(b_ref_map, f, indent=2)
```

`low_rank_shared.pt` contains tensors. `b_ref_map.json` maps the original weight names to group or solo right-factor keys. This mapping preserves reuse independently of the order in which model modules are traversed at inference.

## 5. Rebuild the quantized model and cache its shared correction

**Main body.** [§3.3, Eqs. (7)–(8), p. 6](https://openreview.net/pdf?id=kVojSLUcvS#page=6) identifies Q and gate as anchors. K and V may consume Q's projected input, and up may consume gate's. The projection for an individual layer has no other consumer.

**Released code.** [The driver](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L255-L284) always passes `--skip_baseline_eval`. With the harness disabled [it calls `step3_eval_dataset.py`](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq.py#L323-L358). [That evaluator](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L1024-L1064) reloads the original weights on CPU and [rebuilds packed Triton linears](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L281-L352) with the same group quantization formula. A custom CUDA backend is optional. [The Triton multiplication](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L134-L182) extracts nibbles, subtracts the decoded offset, multiplies by the scale and accumulates in FP32 before casting the output.

[src/step3_eval_dataset.py, L1077–L1080](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L1077-L1080) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    shared = torch.load(args.shared_path, map_location=device)
    with open(args.bmap_path, "r") as f:
        bmap = json.load(f)
    model = patch_svd_correction_wrappers(model, shared, bmap, alpha_svd=1.0)
```

[The wrapper installer](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L535-L565) resolves each left factor from its module suffix, associates one `MiniGroupCache` with each shared key and [wraps compatible quantized linears](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L566-L605). Missing factors, wrong module types and missing attributes can reduce the patched count. [The wrapper](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L461-L477) registers FP16 correction factors as nonpersistent buffers and evaluates the quantized base linear first.

[src/step3_eval_dataset.py, L481–L488](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L481-L488) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
            if self.is_group:
                if self.role in ("q", "gate"):
                    
                    r = F.linear(x, B_q_dev)
                    uses = 2 if self.role == "q" else 1  
                    if self.group_cache is not None:
                        self.group_cache.set(r, uses)
                    intermediate_r = r
```

[Consumers](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L489-L504) use the cached result if available and otherwise evaluate their own $XB^\top$. Solo layers always compute it. [The cache](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L417-L444) decrements a counter and drops the tensor at the final consumption. There is no input identity check. Reuse therefore relies on the stated execution order and on the members receiving the same activation. [The global clearing function](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L409-L412) is a no-op.

[src/step3_eval_dataset.py, L506–L516](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L506-L516) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
            svd_raw = F.linear(intermediate_r, A_q_dev)

            if z.shape != svd_raw.shape:
                svd_raw = svd_raw.reshape(z.shape)

            return z.add_(svd_raw, alpha=self.alpha_svd)
        except RuntimeError as e:
            if "size of tensor" in str(e) or "invalid for input of size" in str(e):
                return z
            else:
                raise e
```

**Comparison.** The two `F.linear` calls implement the row-token form of Eqs. (7)–(8), with the correction added at coefficient one. Some shape-related runtime errors return the uncorrected output. [The evaluator](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L1135-L1167) requests corrected perplexity and generation. [The WikiText loader](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L635-L641) defaults to the test split, and [the loss loop](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/step3_eval_dataset.py#L838-L862) weights each nonoverlapping window by its number of shifted labels.

## 6. Separate GlowQ-S ranking from the choice of a deployment budget

**Main body.** [§3.3, Eqs. (9)–(10), p. 7](https://openreview.net/pdf?id=kVojSLUcvS#page=7) ranks groups and solo projections by covariance-aware capture or relative error. [§4.6, p. 10](https://openreview.net/pdf?id=kVojSLUcvS#page=10) selects a metric on validation data, takes a knee in the restoration curve for LLaMA and fixes the restored share at 50% for Qwen.

**Released code.** [The second README command](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/README.md#L175-L186) invokes a [distinct runner](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq_s.py#L313-L343). It uses [the same error extraction and factor fitting](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq_s.py#L174-L242), then [passes the requested metrics to the ranking stage](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq_s.py#L246-L267). [The Qwen configuration](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/configs/qwen_2_5_7b.toml#L24-L33) selects `gsvd,norm_error`. [Grouping by right-factor key](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_1_calculate_importance.py#L67-L85) makes each shared group one candidate, as is each solo linear.

[src/restoration/step3_1_calculate_importance.py, L157–L160](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_1_calculate_importance.py#L157-L160) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
        if a_matrices:
            scores["gsvd_singular_value_sum"][gkey] = sum(
                (A.norm() ** 2).item() for A in a_matrices
            )
```

With the balanced factors above, $\sum_i\|A_i\|_F^2$ equals the sum of retained singular values before storage rounding. The implementation uses this absolute sum directly. It never divides by the full weighted core's energy. For the second ranking, [the concatenated errors and original weights](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_1_calculate_importance.py#L162-L168) give a ratio of Frobenius norms.

[src/restoration/step3_1_calculate_importance.py, L170–L175](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_1_calculate_importance.py#L170-L175) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
        err_norm = torch.norm(err_flat).item()
        orig_norm = torch.norm(orig_flat).item()
        scores["frobenius_norm_error"][gkey] = err_norm

        if orig_norm > 1e-8:
            scores["normalized_error_ratio"][gkey] = err_norm / orig_norm
```

Squaring this nonnegative ratio would preserve the ordering. [Both rankings](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_1_calculate_importance.py#L207-L228) are sorted from largest to smallest. The cumulative evaluator constructs every prefix, including the empty set and the complete ranking.

[src/restoration/step4_evaluate_cumulative.py, L251–L256](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L251-L256) · commit `4e78f3d58077c8b58af32928d4eaabfd884d4c15`

```python
    for metric, ranked_groups in rankings.items():
        print(f"\n{'='*20} Starting Evaluation for Metric: {metric} {'='*20}")

        pbar = tqdm(range(0, len(ranked_groups) + 1), desc=f"Metric: {metric}")
        for i in pbar:
            groups_to_patch = set(ranked_groups[:i])
```

[Only selected units receive wrappers](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L104-L149). [The evaluator](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L201-L217) calls [a separate WikiText-2 test-split routine](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step3_eval.py#L661-L677) and measures generation on two prompts. [The CSV](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L272-L286) records each metric and restored count. The runner builds comparison curves. Its loop does not automatically choose a validation winner or export one fixed 50% Qwen policy.

**Backend difference.** [The cumulative evaluation](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L173-L190) takes the CUDA conversion when [its import succeeds](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/restoration/step4_evaluate_cumulative.py#L43-L48), otherwise Triton. [Its runner arguments](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/run_glowq_s.py#L278-L289) omit the main path's backend flag. [The CUDA quantizer](https://github.com/ahnselim/GlowQ/blob/4e78f3d58077c8b58af32928d4eaabfd884d4c15/src/cuda_w4a16/linear.py#L57-L88) clamps the zero point to $[0,15]$ before packing eight values per word. This can differ from the Step 1 Triton error target for groups with an out-of-range offset.

**Evidence boundary.** This is a static comparison of the published method with the Qwen full and selective commands. It does not verify a downloaded model, actual calibration count, cache hit rate, benchmark result or family-specific choice of deployment policy.
