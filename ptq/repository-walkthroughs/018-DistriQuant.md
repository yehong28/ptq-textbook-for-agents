# DistriQuant | How the released mask search chooses a second sign

*DistriQuant: Beyond Reconstruction for Robust Binary LLMs*, ICLR 2027. [Submitted manuscript](https://openreview.net/pdf?id=sEwLB21Bgz) · [Archived text](https://openreview.net/pdf?id=sEwLB21Bgz) · [Pinned source](https://github.com/Yurushia1531998/DistriQuant/tree/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3)

DistriQuant allocates one or two binary components to weights in a block. Its inputs are a pretrained model and calibration tokens. The intended allocation preserves agreement even along directions that contribute little to ordinary calibration error. The current Llama example ranks columns with a curvature score, chooses partitions by comparing projected outputs, fits row and column scales on the selected groups and transfers residual error to later blocks of columns.

**Execution path.** The source is `ptq/codebases/git-clones/Yurushia1531998/DistriQuant/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3` at commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`. The README command is `./run_experiment.sh meta-llama/Llama-2-7b-hf ours`. Three details affect the interpretation of a reproduction. The actual mask search has rank **32**, uses a clipped signed fourth power after whitening and refines its first column split by entrywise quantiles. The paper describes rank 128, a cosine of whitened columns and hierarchical column prefixes.

## 1. Identify the search objective and the weight solver

**Main body.** Sections 3.1–3.3, Eqs. (1)–(4) ([p. 3](https://openreview.net/pdf?id=sEwLB21Bgz#page=3), [p. 4](https://openreview.net/pdf?id=sEwLB21Bgz#page=4)) motivate protecting directions whose fraction of variance can increase on shifted inputs. These diagnostic ratios are distinct from the calibration loss. Section 4, Eq. (5) ([p. 5](https://openreview.net/pdf?id=sEwLB21Bgz#page=5)) parameterizes a binary component as $\operatorname{diag}(\alpha_r)B\operatorname{diag}(\alpha_c)$ with sign matrix $B$. Section 5 ([p. 7](https://openreview.net/pdf?id=sEwLB21Bgz#page=7), [p. 8](https://openreview.net/pdf?id=sEwLB21Bgz#page=8)) uses 128 C4 windows of 2,048 tokens, 128-column weight blocks, 15 updates, search limit $K=20$ and projection width $r=128$.

**Released code.** [README.md, L24–L40](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/README.md#L24-L40) · [run_experiment.sh, L4–L10](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_experiment.sh#L4-L10) · [run_experiment.sh, L21–L23](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_experiment.sh#L21-L23) · [cli.py, L27–L53](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/cli.py#L27-L53) · [cli.py, L83–L89](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/cli.py#L83-L89)

[run_experiment.sh, L11–L14](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_experiment.sh#L11-L14) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```bash
  ours)
    quant_method=our-x-whiten-mask-all
    options=(--up_lim 20)
    ;;
```

[run_arb.py, L272–L277](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L272-L277) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    # Index 99 selects no decoder projection. Each uses the fine-grained ARB-RC scheme.
    method = (
        args.fine_grained_scheme
        if args.low_quant_method == "our-x-whiten-mask-all"
        else args.low_quant_method
    )
```

[cli.py, L66–L75](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/cli.py#L66-L75) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        default="signed_surprisal_self_cosine_all",
    )
    parser.add_argument("--mask_search_weight_mse", type=float, default=0.0)
    parser.add_argument("--mask_search_output_mse", type=float, default=0.0)
    parser.add_argument("--mask_search_objective_weight", type=float, default=1.0)
    parser.add_argument("--mask_search_projections", type=int, default=32)
    parser.add_argument("--mask_search_max_tokens", type=int, default=4096)
    parser.add_argument("--mask_search_enforce_max_tokens", action="store_true")
    parser.add_argument("--mask_search_whiten_rcond", type=float, default=1e-06)
    parser.add_argument("--mask_search_signed_power", type=float, default=4.0)
```

**Comparison.** The launcher defaults to seed 0 and C4. It requests a checkpoint and passes `--up_lim 20`. For the outer method `our-x-whiten-mask-all`, the inner binary solver defaults to `arb-rc`. The reserved layer index 99 selects no ordinary Llama projection. The distinct mask-search layer list defaults to `None`, so the custom objective is enabled on all projections. The active objective’s weight is one. Both MSE coefficients are zero. The search rank of 32 is a separate argument from `our_x_projected_projections=128`. The latter feeds diagnostics and an optional update path. `using_AMP=0` leaves that update path inactive. [run_arb.py, L21–L42](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L21-L42) · [run_arb.py, L278–L320](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L278-L320) · [bigptq_arb.py, L283–L325](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L283-L325) · [binary_arb.py, L1114–L1158](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L1114-L1158)

## 2. Pair teacher and student activations in execution order

**Main body.** Section 4.1 ([p. 5](https://openreview.net/pdf?id=sEwLB21Bgz#page=5)) uses $X_{\rm FP}$ and $X_Q$ from matching token positions. Earlier quantization can make them different, motivating separate covariance estimates in §4.1 ([p. 6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6)).

**Released code.** [run_arb.py, L97–L112](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L97-L112) · [run_arb.py, L524–L534](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L524-L534) · [prepare_c4.py, L9–L25](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/prepare_c4.py#L9-L25) · [datautils.py, L31–L51](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/datautils.py#L31-L51) · [datautils.py, L106–L132](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/datautils.py#L106-L132) · [datautils.py, L135–L154](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/datautils.py#L135-L154)

The loader requests safetensors with automatic model dtype, a slow Llama tokenizer and a 2,048-token context. The preparation script saves the first English C4 training and validation shards. On a loader-cache miss the training sampler seeds Python’s generator and draws a document longer than the requested window, then a random span. Only input IDs enter the catcher. The loader cache keys include dataset, count, seed, length and model name, without tokenizer or dataset revisions.

[run_arb.py, L185–L190](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L185-L190) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            fp_inp[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError
```

[run_arb.py, L374–L379](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L374-L379) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        for key in forward_mode.keys():
            forward_mode[key] = "QUANT"
        for layer_index, name in enumerate(gptq):
            mask_search_layer_index = layer_index_by_name[name]
            _configure_mask_search_for_layer(args, mask_search_layer_index)
            handles = subset[name].register_forward_hook(add_batch(name))
```

**Comparison.** The model disables KV caching. The first decoder block is temporarily replaced so each window initializes both streams identically. The Llama route retains the last captured attention mask. In every decoder block, hooks first collect FP inputs to all linears and save the block’s original outputs. The algorithm then walks the linears in recursive module order. It replays the block on student inputs with one hook, quantizes that projection and moves to the next one. Later projections in the same block can already see changed upstream weights. Matching window order is essential. [run_arb.py, L126–L133](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L126-L133) · [run_arb.py, L167–L175](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L167-L175) · [run_arb.py, L210–L221](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L210-L221) · [modelutils.py, L8–L18](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/modelutils.py#L8-L18) · [run_arb.py, L322–L373](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L322-L373) · [run_arb.py, L394–L416](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L394-L416)

## 3. Form the inverse factor that ranks candidate columns

**Main body.** Section 4.1, Eq. (10) ([p. 6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6)) defines $U^\top U=(H+\lambda I)^{-1}$ for input Gram matrix $H$. The column score is $s_j=\sum_i W_{ij}^2/U_{jj}^2$.

**Released code.** [bigptq_arb.py, L142–L163](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L142-L163) · [bigptq_arb.py, L208–L227](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L208-L227) · [bigptq_arb.py, L230–L253](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L230-L253) · [bigptq_arb.py, L341–L356](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L341-L356)

[bigptq_arb.py, L363–L371](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L363-L371) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = _cholesky_with_jitter(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
        self.all_inp = torch.concat(self.all_inp).float()
        self.all_fp_inps = torch.concat(self.all_fp_inps).float()
```

[utils/structure_arb.py, L23–L24](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/structure_arb.py#L23-L24) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    if metric == "hessian":
        target_weights = tmp**2 / torch.diag(H).reshape((1, -1)) ** 2
```

**Comparison.** For $B$ windows, the accumulator is $H=(2/B)X_Q^\top X_Q$ with all token rows stacked. It uses student inputs before mean subtraction. FP activations are stored separately. The code changes zero-diagonal entries to one, zeroes the corresponding weight columns and adds 1% of the updated mean diagonal. A failed initial factorization invokes a symmetric repair with diagonal jitter derived from a row-sum lower bound. The second Cholesky yields $U$. Thus the variable `H` passed into `build_structural_masks` already contains the upper factor. The helper forms nonnegative per-entry scores. Summing them over rows recovers Eq. (10), up to the normalization and regularization choices. [bigptq_arb.py, L13–L31](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L13-L31) · [bigptq_arb.py, L387–L428](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L387-L428) · [utils/structure_arb.py, L38–L49](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/structure_arb.py#L38-L49) · [utils/autosearch_arb.py, L545–L547](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L545-L547)

## 4. Form one reference for the candidates in the current column block

**Main body.** Section 4.1 ([p. 5](https://openreview.net/pdf?id=sEwLB21Bgz#page=5)) projects both systems with the same Gaussian matrix orthonormalized by reduced QR. The paper’s reference is $X_{\rm FP}W_{\rm FP}^\top P$. The comparison is between matched token outputs.

**Released code.** [utils/autosearch_arb.py, L158–L184](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L158-L184) · [utils/autosearch_arb.py, L189–L223](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L189-L223) · [bigptq_arb.py, L415–L428](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L415-L428)

[utils/autosearch_arb.py, L146–L154](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L146-L154) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
def _fixed_mask_search_projection(rows, rank, seed, device):
    key = (rows, rank, seed, str(device))
    if key not in _MASK_SEARCH_PROJECTIONS:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        projection = torch.randn(rows, rank, generator=generator)
        _MASK_SEARCH_PROJECTIONS[key] = torch.linalg.qr(projection, mode="reduced")[
            0
        ].to(device)
    return _MASK_SEARCH_PROJECTIONS[key]
```

[utils/autosearch_arb.py, L228–L231](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L228-L231) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        projection = _fixed_mask_search_projection(
            origin_matrix.shape[0], rank, int(cfg["seed"]), device
        )
        yfp = xfp @ (origin_matrix.float().T @ projection)
```

**Comparison.** The objective name’s `_all` suffix is stripped for scoring. The signed-objective branch processes every available row when `enforce_max_tokens` is false. Thus the nominal 4,096-token argument leaves all $128\times2048=262{,}144$ positions in scope for this command. $P$ has $\min(32,d_{\rm out})$ columns and is reused for the same output size, rank, seed and device. The reference and candidate are multiplied by $P$ before the token product, which is equivalent in exact arithmetic by associativity. [utils/autosearch_arb.py, L50–L70](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L50-L70) · [utils/autosearch_arb.py, L294–L297](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L294-L297)

The caller slices both activation tables to the current input columns. It passes the **working** weight block as `original_weight`. This block can already contain compensation from earlier column blocks. The search computes its reference from these weights on FP inputs. It does not retrieve the pristine slice from `W_original` or include the remaining input columns in the local output. The distinction first matters once an earlier block has sent a nonzero update. [bigptq_arb.py, L346–L356](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L346-L356) · [utils/autosearch_arb.py, L533–L544](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L533-L544) · [bigptq_arb.py, L488–L494](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L488-L494)

## 5. Compare the paper’s covariance-balanced alignment with the executed score

**Main body.** Proposition 1 and Eq. (7) ([p. 6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6)) use a common FP inverse square root and a global trace rescaling. The operational surrogate in Eqs. (8)–(9) centers each projected output $S_a$ and applies its own $(C_a+\epsilon I)^{-1/2}$ to obtain $Z_a$. The stated cosine form is $1-r^{-1}\sum_j\cos(Z_{Q,:,j},Z_{{\rm FP},:,j})$. The paper itself distinguishes the separately normalized surrogate from the bound. Exact equality of the cosine and squared-distance formulas also requires matching column norms after normalization.

**Released code.**

[utils/autosearch_arb.py, L79–L89](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L79-L89) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
def _covariance_whitener(values, rcond, eps=1e-08):
    """Return the mean and a regularized symmetric covariance whitener."""
    mean = values.mean(0, keepdim=True)
    centered = values - mean
    covariance = centered.T @ centered / max(values.shape[0], 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    floor = eigenvalues.max().clamp_min(eps) * max(float(rcond), eps)
    inverse_sqrt = (
        eigenvectors @ torch.diag(eigenvalues.clamp_min(floor).rsqrt()) @ eigenvectors.T
    )
    return (mean, inverse_sqrt)
```

[utils/autosearch_arb.py, L99–L103](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L99-L103) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
def _signed_power_transform(values, power, clip=5.0):
    if power <= 0:
        raise ValueError("mask-search signed power must be positive")
    values = values.clamp(-clip, clip)
    return values.sign() * values.abs().pow(power)
```

[utils/autosearch_arb.py, L336–L346](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L336-L346) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        mean, whitener = _covariance_whitener(yq, context["whiten_rcond"])
        q_signed = _signed_power_transform(
            (yq - mean) @ whitener, context["signed_power"]
        )
        if objective.endswith("_cosine") or objective.endswith("_no_project"):
            value = (
                1
                - F.cosine_similarity(
                    q_signed, context["fp_signed"], dim=0, eps=1e-08
                ).mean()
            )
```

**Comparison.** Both sides use the population covariance, dividing by the token count. The code floors eigenvalues at $\max(\lambda_{\max},10^{-8})\times10^{-6}$ before taking the inverse square root. Adding a fixed ridge to all eigenvalues would also change the largest ones. The FP transform is cached. A fresh candidate transform is fitted for every score. [utils/autosearch_arb.py, L262–L276](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L262-L276) · [utils/autosearch_arb.py, L281–L306](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L281-L306) · [utils/autosearch_arb.py, L347–L351](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L347-L351)

For the default objective the code applies $f(z)=\operatorname{sign}(z)\min(|z|,5)^4$ to both whitened matrices before computing the mean of column cosines over tokens. A magnitude of two contributes sixteen to the transformed vector while one contributes one. This can alter a mask ranking even with identical projection and whitening. The nearby diagonal-whitening MSE option and the frozen-whitener gradient helper are separate paths. The physical location of the active comparison is `error_computing_mask_search` in `utils/autosearch_arb.py`. [utils/autosearch_arb.py, L315–L321](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L315-L321) · [binary_arb.py, L1114–L1126](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L1114-L1126)

## 6. Select the first prefix using a fast approximation

**Main body.** Equations (10)–(11) ([p. 6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6)) order columns by saliency, split each prefix from its complement and minimize the output mismatch after separately approximating both subsets. The experimental description ([p. 8](https://openreview.net/pdf?id=sEwLB21Bgz#page=8)) gives $K=20$ as the bound on the candidate range.

**Released code.** [utils/autosearch_arb.py, L545–L566](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L545-L566) · [binary_arb.py, L18–L48](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L18-L48)

[utils/autosearch_arb.py, L567–L578](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L567-L578) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
            if new_search_enabled:
                candidate = high_order_residual(
                    search_weight, mask3, order=2
                ) + high_order_residual(search_weight, ~mask3, order=2)
                quantize_error_0 = error_computing_mask_search(
                    search_weight, candidate, mask_search_context
                )
            else:
                quantize_error_0 = error_computing(origin_matrix, quantized_matrix)
            if quantize_error_0 < minimal_value_0:
                minimal_value_0 = quantize_error_0
                optimal_split_0 = i
```

**Comparison.** For a standard 128-column block, `topk` supplies 20 ranked indices. The disabled independent-swap option leaves `range(1, candidate_count)`, which tries **19** prefixes, sizes 1 through 19. The prefix and its complement each receive two provisional components. For each residual pass, the fast function subtracts the masked row mean, scales the centered sign by the row’s mean absolute deviation, restores the row mean and accumulates the result on the mask. This approximation differs from the final row-and-column fit. The extra approximation on the saliency matrix is computed, but with output scoring active the decisive candidate uses the actual working weights. A strict improvement keeps the first minimum encountered.

## 7. Refine the two groups into four disjoint masks

**Main body.** The end of §4.1 ([p. 6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6), [p. 7](https://openreview.net/pdf?id=sEwLB21Bgz#page=7)) describes applying prefix selection to each subset again. The salient subset receives two binary components per weight and the other subset one.

**Released code.** [utils/autosearch_arb.py, L579–L607](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L579-L607) · [utils/autosearch_arb.py, L608–L623](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L608-L623) · [utils/mask.py, L4–L11](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/mask.py#L4-L11)

[utils/autosearch_arb.py, L624–L632](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L624-L632) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
                if all_search:
                    candidate = (
                        high_order_residual(search_weight, mask4, order=2)
                        + high_order_residual(search_weight, mask5, order=2)
                        + group0_weight
                    )
                    quantize_error = error_computing_mask_search(
                        search_weight, candidate, mask_search_context
                    )
```

[utils/autosearch_arb.py, L665–L676](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L665-L676) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    for i in range(num_p):
        search_matrix = origin_matrix * ~mask3
        flat_abs_tensor = torch.abs(search_matrix).view(-1)
        percentiles = torch.linspace(0.1, 0.9, 81).to(origin_matrix.device)
        percentile_values = torch.tensor(
            np.quantile(
                flat_abs_tensor.detach().cpu().numpy(),
                q=percentiles.cpu().numpy(),
                axis=None,
                keepdims=False,
            )
        ).to(origin_matrix.device)
```

[utils/autosearch_arb.py, L683–L691](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L683-L691) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
            if all_search:
                candidate = (
                    high_order_residual(search_weight, mask1, order=1)
                    + high_order_residual(search_weight, mask2, order=1)
                    + group3_weight
                )
                quantize_error = error_computing_mask_search(
                    search_weight, candidate, mask_search_context
                )
```

**Comparison.** Two separate 81-point searches use percentiles from 10% through 90%. They split **individual entries** of the matrix of $W_{ij}^2/U_{jj}^2$. Equal threshold values join the high group. These splits can separate entries of the same column. They are independent of the initial limit of 20 ranked columns.

1. Within the salient region, the program takes quantiles of nonzero scores, falling back to all scores if necessary. It approximates both children with two components. Since `num_p=1`, `group0_weight` is still zero for this comparison. The candidate omits the nonsalient contribution although the reference spans the entire current block. The high then low children enter the list. [utils/autosearch_arb.py, L635–L654](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L635-L654)
2. For the complement, the code keeps zeros from masked-out salient entries in the quantile array. Its candidates add the two one-component children to a single alternating fit of the entire salient parent. This fit does not use the two just-selected children separately. The high then low complement masks complete the list. [utils/autosearch_arb.py, L657–L664](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L657-L664) · [utils/autosearch_arb.py, L677–L700](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L677-L700) · [utils/autosearch_arb.py, L707–L722](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/utils/autosearch_arb.py#L707-L722)

**Consequence.** Selection uses several proxies. The four fitted pieces in the final block need not attain the loss associated with either intermediate split. The four component counts are $[2,2,1,1]$. [bigptq_arb.py, L403–L413](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L403-L413)

## 8. Refit binary components within each selected mask

**Main body.** Equation (5) ([p. 5](https://openreview.net/pdf?id=sEwLB21Bgz#page=5)) fixes the row-scale, sign and column-scale form. Section 4.1 ([p. 7](https://openreview.net/pdf?id=sEwLB21Bgz#page=7)) calls for group-wise optimization after partitioning. The main text leaves the detailed alternation to the implementation.

**Released code.** [bigptq_arb.py, L447–L476](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L447-L476) · [binary_arb.py, L1087–L1094](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L1087-L1094)

[binary_arb.py, L1151–L1158](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L1151-L1158) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        elif order == 2:
            w = high_order_residual_alternating_order2_rc_nomean(
                w, mask, order=order, iter=self.iterations
            )
        else:
            w = high_order_residual_alternating_order1_rc_nomean(
                w, mask, order=order, iter=self.iterations
            )
```

The final solver clones the working block. Empty masks return zeros. A nonempty group initializes each component from the residual left by earlier components. It takes the masked mean absolute residual by row, then the mean absolute row-normalized residual by column. Undefined scale means are replaced by zero. The signs begin as `torch.sign` of the residual, including zero for an exact zero. The solver does not carry over the provisional additive row offsets. [binary_arb.py, L52–L91](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L52-L91) · [binary_arb.py, L157–L193](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L157-L193)

[binary_arb.py, L194–L205](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L194-L205) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    for k in range(iter):
        # 1-1. Fix mean, alpha column, and B, update alpha row
        alpha_c_B = new_alpha_c[None, :] * new_binary * mask
        new_alpha_r = torch.sum(alpha_c_B * new_matrix, dim=1) / (
            torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-8
        )

        # 1-2. Fix mean, alpha row, and B, update alpha column
        alpha_r_B = new_alpha_r[:, None] * new_binary * mask
        new_alpha_c = torch.sum(alpha_r_B * new_matrix, dim=0) / (
            torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-8
        )
```

**Comparison.** For one component, 15 rounds update the row scale by a masked least-squares ratio then the column scale using those new rows. Each denominator includes $10^{-8}$. The initial sign tensor stays fixed. With two components, each update subtracts the other component’s contribution, fits the first component’s scales and then the second’s, and chooses a joint sign pair by the nearest of four values. [binary_arb.py, L93–L126](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L93-L126)

[binary_arb.py, L129–L141](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L129-L141) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
        new_matrix_expanded = new_matrix.unsqueeze(-1)
        comb0 = alpha_list_r[0].reshape(-1, 1) @ alpha_list_c[0].reshape(1, -1)
        comb1 = alpha_list_r[1].reshape(-1, 1) @ alpha_list_c[1].reshape(1, -1)
        v = torch.stack(
            [-comb0 - comb1, -comb0 + comb1, comb0 - comb1, comb0 + comb1], dim=2
        )

        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)

        binary_list[0] = torch.ones_like(min_indices)
        binary_list[0][(min_indices == 0) | (min_indices == 1)] = -1
        binary_list[1] = torch.ones_like(min_indices)
        binary_list[1][(min_indices == 0) | (min_indices == 2)] = -1
```

The four choices are ordered $--,-+,+-,++$. The final output sums the two decoded contributions and applies the mask. The custom whitening affects how the groups were chosen. No whitening gradient updates the sign or scales in this invocation. [binary_arb.py, L144–L153](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L144-L153) · [binary_arb.py, L208–L213](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/binary_arb.py#L208-L213)

## 9. Send the residual to later column blocks

**Main body.** Section 5 ([p. 7](https://openreview.net/pdf?id=sEwLB21Bgz#page=7)) describes GPTQ-style compensation. The exact scope of its updates matters because a changed weight also changes a later search reference.

**Released code.** [bigptq_arb.py, L378–L385](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L378-L385) · [bigptq_arb.py, L447–L452](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L447-L452)

[bigptq_arb.py, L478–L494](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L478-L494) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
            for i in range(n_cols):
                w = W1[:, i]
                d = Hinv1[i, i]
                q = torch.zeros_like(w)
                for j in range(mask.shape[0]):
                    q += q_part_groups[j][:, i] * mask[j, :, i]
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d**2
                err1 = (w - q) / d
                Err1[:, i] = err1
            W[:, col_st:col_ed] = Q1
            Losses += torch.sum(Losses1, 1) / 2
            self.evaluate_error(W, col_ed)
            block_weight = Q1
            W[:, col_ed:] += build_compensation_update(
                Err1, col_st, col_ed, block_weight
            )
```

**Comparison.** Let $J$ denote the current columns and $F$ the later columns. The code constructs $Q_J$ once from the four fitted masks, reads each current $w_j$ from the clone `W1` and stores $E_{:,j}=(w_j-q_j)/U_{jj}$. It then writes $Q_J$ and updates $W_F\leftarrow W_F-EU_{J,F}$. The loop does not compensate other columns **within** $J$ before their signs are chosen. The cross-block update runs despite the CLI’s `using_gptq=0`. The calls to `evaluate_error` temporarily install weights for diagnostics and restore them. Their logged values do not select a candidate. [bigptq_arb.py, L255–L276](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L255-L276) · [bigptq_arb.py, L309–L328](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L309-L328)

## 10. Propagate the two streams, save and evaluate

**Main body.** Section 5 ([p. 8](https://openreview.net/pdf?id=sEwLB21Bgz#page=8)) quantizes weights while keeping activations at model precision. The reported bit convention needs a separate check against the stored representation.

**Released code.** [bigptq_arb.py, L495–L506](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L495-L506) · [run_arb.py, L417–L445](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L417-L445) · [run_arb.py, L5–L11](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L5-L11) · [run_arb.py, L513–L520](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L513-L520)

[run_arb.py, L536–L544](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L536-L544) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    if args.save:
        save_path = os.path.dirname(save_file)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_file)
    for dataset in ["c4", "wikitext2", "ptb"]:
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, seqlen=model.seqlen, model=args.model
        )
```

**Comparison.** Each projection receives the reshaped decoded matrix cast to the original weight dtype. The completed block runs again on student inputs, while its FP outputs were saved before editing. Both buffers advance separately. The cache setting is restored at the end. `save_pretrained` uses a path ending in `.pt` as a directory. The entry point saves ordinary model parameters with no separate packed signs, scales, masks or tokenizer export. It evaluates that same model directly. The README’s external QA invocation would load a checkpoint and request a tokenizer separately. [README.md, L42–L52](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/README.md#L42-L52) · [run_arb.py, L545–L557](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L545-L557)

The Llama evaluator uses full 2,048-token windows without the KV cache, replays each block, applies the model’s final normalization and reads logits from the untouched vocabulary head. C4 uses at most 256 windows from the first 1,100 validation texts. WikiText-2 joins test texts with two newlines. PTB joins test sentences with spaces. [eval_ppl_utils.py, L119–L165](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/eval_ppl_utils.py#L119-L165) · [eval_ppl_utils.py, L166–L187](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/eval_ppl_utils.py#L166-L187) · [datautils.py, L67–L88](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/datautils.py#L67-L88) · [datautils.py, L129–L132](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/datautils.py#L129-L132)

[run_arb.py, L558–L564](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/run_arb.py#L558-L564) · commit `ca828d3dc45a185d0ecae16618e0ab35e80bb0f3`

```python
    if quantization_bit_stats is not None:
        counts = quantization_bit_stats["mask_bit_counts"]
        total = quantization_bit_stats["mask_weight_count"]
        if total > 0:
            average_bits = (counts[1] + 2 * counts[2]) / total
            print(
                f"Average quantized weight bit width: {average_bits:.6f} bits (1-bit mask: {counts[1] / total:.2%}, 2-bit mask: {counts[2] / total:.2%}, weights: {total})"
```

**Accounting.** The numerator counts nominal sign components, and the denominator counts fitted projection entries. A full 128-column block with a salient prefix of size $t$ contributes $1+t/128$ signs per weight. Repartitioning within either parent cannot change that total. Scale arrays, partition metadata, untouched parameters and the actual floating-point checkpoint size are outside this count. [bigptq_arb.py, L429–L433](https://github.com/Yurushia1531998/DistriQuant/blob/ca828d3dc45a185d0ecae16618e0ab35e80bb0f3/bigptq_arb.py#L429-L433)

## Source coverage and limits

The manuscript anchors are §§3–5, especially Eqs. (5)–(11). This source trace is confined to the README Llama command. All code blocks use the recorded commit. The model, token cache, external dependencies, binary kernels and checkpoint reload were not executed. The stated discrepancies compare the archived submission and the pinned release. They do not identify which implementation produced the reported paper results. The [separate paper and reviewer record](../../reviews/readings/batch-019/sEwLB21Bgz.md) preserves the discussion and reviewer evidence.
