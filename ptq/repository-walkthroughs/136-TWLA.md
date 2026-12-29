# TWLA | Rotate each linear, ternarize its weights and allocate activation bits

**Zhixiong Zhao, Zukang Xu, Zhixuan Chen, Xing Hu, Zhe Jiang and Dawei Yang.** *TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via Post-Training Quantization*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf)

[§3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=3) and [Figure 3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=4) combine three operations. A learned orthogonal change of coordinates shapes the weights and spreads activation outliers. The weight quantizer chooses ternary codes and adjusts reconstruction levels in the metric induced by calibration inputs. A dynamic program gives different decoder blocks different activation widths under a total budget.

**Execution path.** [Kishon-zzx/TWLA at `805cbb9887c66fb894f88935e2bcfd5399f384a5`](https://github.com/Kishon-zzx/TWLA/tree/805cbb9887c66fb894f88935e2bcfd5399f384a5) is checked out at `ptq/codebases/git-clones/Kishon-zzx/TWLA/HEAD`. [The four Qwen3-8B commands](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/README.md#L57-L97) reveal an important dependency. The rotation export feeds two separate computations. The ILA-AMP script measures activation costs on the rotated model. The first invocation of `run_twla.py` makes a weight checkpoint with activation quantization disabled. The second invocation loads both results.

[README.md, L90–L96](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/README.md#L90-L96) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```bash
    python run_twla.py \
    --model Qwen/Qwen3-8B \
    --import_rotated checkpoints/qwen3_8b_rotated.pt \
    --dp_cache dp_cache/qwen3_8b \
    --load_quant_model save_models/Qwen3-8B \
    --eval_qa \
    --dp_avg_abits 4
```

Thus “A4” is an average budget. The final command uses [the default `abits=8` to enter the allocation branch](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L558-L570) and [the selected per-block widths for evaluation](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L609-L634). It does not refit the weights under those selected widths.

## 1. Learn a two-sided rotation separately for each weight matrix

**Main body.** [§3.3, Eqs. (11)–(15), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=5) constrains the input-axis rotation to a Kronecker product. [Eqs. (16)–(17), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=6) use skew-symmetric generators and the Cayley transform to preserve orthogonality. The same change of coordinates on weight rows and activation rows preserves their inner product in exact arithmetic.

**Released code.** [The first command](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/README.md#L59-L68) enables Gaussian-mixture fitting for 100 iterations at learning rate 0.01 on each factor. [The script](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L243-L258) enumerates linears under `model.model` and [queues their weights and biases individually](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L287-L305). Each [worker](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L171-L205) operates on one FP32 linear at a time. The transform is shared between that linear's weights and inputs. Nothing in this loop ties Q, K and V to one learned pair.

[The preprocessor](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L103-L116) selects dimensions $l,r$ with $lr$ equal to the input width. Its right dimension is the largest divisor below a bound set by both matrix dimensions.

[quantize/k_preprocessor_ternary.py, L18–L24](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L18-L24) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
    r0 = int(math.isqrt(max(1, (oc * ic) // 64)))  # floor(sqrt(.))
    r0 = max(1, min(r0, ic))

    for r in range(r0, 0, -1):
        if ic % r == 0:
            l = ic // r
            return l, r
```

[The factor-size discussion, pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=9) says the dimensions are chosen as close together as possible. For a hypothetical $4096\times4096$ matrix the source rule starts at 512, which divides 4,096, yielding $8\times512$. A closest-pair rule gives $64\times64$. The former stores 262,208 factor entries, the latter 8,192. These are direct counts from the two rules.

[quantize/k_preprocessor_ternary.py, L44–L51](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L44-L51) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        self.S_r = torch.nn.Parameter(torch.zeros(r, r, device=device, dtype=dtype))
        self.S_l = torch.nn.Parameter(torch.zeros(l, l, device=device, dtype=dtype))

    def _make_ortho(self, S: torch.Tensor) -> torch.Tensor:
        A = S - S.transpose(-1, -2)  # skew
        if self.ortho_method == "cayley":
            I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
            O = torch.linalg.solve(I + A, I - A)
```

[The weight transform](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L58-L73) reshapes each row into an $l\times r$ matrix $V$ and evaluates $CVB$. [The linear setup](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L95-L117) stores $C$ as `L` and $B$ as `R`. Applying the same operations to activation matrix $X$ gives $\langle CXB,CVB\rangle_F=\langle X,V\rangle_F$ for orthogonal factors. This explains the apparently identical multiplication order on the two sides.

## 2. Fit the three-mode objective and export the rotated model

**Main body.** [Eqs. (12)–(13), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=5) use Gaussian components at $-c_i,0,c_i$ and a penalty on the central responsibility. The text defines $c_i$ by the row mean absolute value and the component width by its standard deviation. [§4.1, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=7) mentions the same 128 WikiText-2 calibration windows for the rotation and the activation allocation.

**Released code.** [The configuration builder](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L59-L73) supplies [script defaults](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L228-L235) of 0.25 for both width ratios and 0.1 for the balance coefficient. Adam updates only the two initially zero free matrices. The mixture sees row-centered rotated weights, with the anchors and widths recomputed outside autograd.

[quantize/k_preprocessor_ternary.py, L125–L133](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L125-L133) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        X2d, B, C = rot(W2d)
        Xc = X2d - X2d.mean(dim=1, keepdim=True)
        x = Xc

        # per-row scale proxy (detach for stability)
        with torch.no_grad():
            c = x.abs().mean(dim=1, keepdim=True).clamp_min(eps)   # [oc,1]
            sigma0 = (sigma0_ratio * c).clamp_min(eps)             # [oc,1]
            sigma1 = (sigma1_ratio * c).clamp_min(eps)             # [oc,1]
```

[quantize/k_preprocessor_ternary.py, L143–L153](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L143-L153) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        logps = torch.stack([logp_neg, logp_zero, logp_pos], dim=-1)  # [oc,ic,3]
        log_mix = torch.logsumexp(logps, dim=-1) - math.log(3.0)
        nll = -(log_mix.mean())

        resp = torch.softmax(logps, dim=-1)
        resp_mean = resp.mean(dim=(0, 1))
        bal = (resp_mean - target_resp).pow(2).sum()

        loss = nll + balance_w * bal
        loss.backward()
        opt.step()
```

**Comparison.** [The three densities](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L139-L145) have equal prior mass and both widths are $0.25c_i$. [The target](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L112-L120) is uniform across all three responsibilities averaged over the whole matrix. There is no calibration-text input to this optimizer. [The final transform](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/k_preprocessor_ternary.py#L161-L169) returns the uncentered rotated weights. [The assembly loop](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L356-L405) restores them to the model and [exports](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/KOTMS.py#L120-L138) weights, biases, both factors and reshape dimensions in a per-linear package.

## 3. Measure isolated and adjacent activation perturbations before ternarization

**Main body.** [§3.4, Eq. (18), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=6) defines the value of a bit configuration by validation negative log-likelihood per token. [Eqs. (19)–(20), p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=7) compare changing one block or two neighbors against a uniform eight-bit baseline.

**Released code.** [The ILA-AMP command](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/README.md#L70-L76) provides the rotation package. [The script defaults](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L364-L382) select WikiText-2, 2,048-token windows, candidate widths 2, 4, 6 and 8, and a clipping multiplier of 0.9. Each [worker](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L290-L305) loads the rotated weights and converts the model to half precision. It has no ternary checkpoint argument.

[scripts/ILA_AMP.py, L295–L305](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L295-L305) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="cpu", torch_dtype="auto")
    model.seqlen = int(args.seqlen)
    _ = export_import_rotated(model, args.import_rotated, args)
    model.half()
    model.eval()

    _, testloader = get_loaders(dataset, seed=int(args.seed), seqlen=int(args.seqlen), model=args.model)
    L = len(model.model.layers)

    for i in range(L):
        set_block_abits(model, args, i, baseline_abits)
```

**Data split.** [The data dispatcher](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/datautils.py#L115-L135) returns a sampled training loader first and the tokenized test split second. [The WikiText-2 implementation](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/datautils.py#L34-L54) draws random training windows and joins the test documents with double newlines. Both the workers and [baseline computation](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L418-L432) use the second object. [The NLL routine](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L198-L205) takes complete windows and [averages shifted-token cross-entropy by token count](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L265-L287). The source therefore fits the allocation costs on the **WikiText-2 test split**, also used for final perplexity. This recipe does not provide an independent held-out WikiText-2 estimate for the selected configuration.

[One block setting](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L188-L197) changes all transformed linears in that decoder block. [Each forward](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L27-L59) rotates, dynamically quantizes the input per token and evaluates the rotated linear. [Single-block trials](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L317-L326) restore the baseline after measurement. Neighbor trials do likewise.

[scripts/ILA_AMP.py, L337–L344](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L337-L344) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
                set_block_abits(model, args, i - 1, bp)
                set_block_abits(model, args, i, b)

                nll = llama_eval_return_nll(model, testloader, device)
                result_queue.put(("pair", i, bp, b, float(nll)))

                set_block_abits(model, args, i - 1, baseline_abits)
                set_block_abits(model, args, i, baseline_abits)
```

[The cache writer](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/scripts/ILA_AMP.py#L505-L558) reuses the baseline or a single-block measurement whenever one or both requested widths are eight. The remaining pair trials store absolute NLLs. The subtraction that isolates the interaction occurs later.


## 4. Collect two input moments and partition each weight block

**Main body.** [§3.2, Eqs. (6)–(7), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=4) measures output distortion using the input Gram matrix. [§4.1, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=7) specifies 128 WikiText-2 sequences of length 2,048. The released weight pass [uses these defaults with seed zero](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L541-L551) and [takes the training loader](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L582-L599). It first [restores rotated linears, including both factors](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L185-L229). The [package import](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L18-L23) assumes a directory importable as `TWLA`. The archive's final `HEAD` directory name has no such significance in the upstream instructions.

[run_twla.py, L601–L606](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L601-L606) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
    if args.load_quant_model is not None:
        info = load_quantized_model(model, args.load_quant_model, strict=False)
    else:
        gptq_fwrd.twla_fwrd(model, tokenizer, trainloader, "cuda", args)
        if args.save_quant_model is not None:
            save_quantized_model(model, args.save_quant_model)
```

[The first decoder block is intercepted](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/gptq_fwrd.py#L23-L75). Each layer then processes [Q/K/V together, attention output, up/gate together, then down](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/gptq_fwrd.py#L89-L108). The nominal `wbits=4` is read into a local variable. The [actual constructor](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/gptq_fwrd.py#L109-L128) selects a ternary quantizer with 128-column groups. [Hooks rerun the decoder layer for each group of projections](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/gptq_fwrd.py#L130-L151), so later projections see earlier replacements.

[quantize/tra_gptq.py, L49–L53](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L49-L53) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        if hasattr(self.layer, "L") and self.layer.L is not None:
            init_shape = inp.shape
            inp = inp.reshape(-1, self.layer.dim_l, self.layer.dim_r)
            inp = self.layer.L @ inp @ self.layer.R
            inp = inp.reshape(init_shape)
```

The hook sees the input **before** the linear's own rotation. Repeating the factors there puts calibration and weight columns in the same basis. [The accumulator](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L57-L75) keeps the rotated inputs and ordinarily builds twice the sum of token outer products divided by the sequence count. A failed Cholesky check triggers symmetrization and rescaling. [The fitting routine](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L91-L116) zeros dead columns, adds 0.1 times the mean diagonal to the repaired diagonal under the caller's settings and factors the inverse. It separately recomputes `S` as the FP32 mean of within-block Gram matrices from the stored inputs. That second matrix has no GPTQ damping.

[quantize/tra_gptq.py, L118–L123](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L118-L123) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
            if self.order2_group:
                num_mask = 2 * (num_p+1)
                orders = [2]*(num_p+1) + [1]*(num_p+1)
            else:
                num_mask = 1 + num_p + 1
                orders = [2] + [1]*(num_p+1)
```

**Comparison.** With `order2_group=True` and `num_p=1`, the [partitioner receives a limit of 64](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L124-L130) and the local orders become **2, 2, 1, 1**. This supersedes the tuple passed to `fasterquant`. There are three consequential choices inside the search.

1. [The search target](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/structure_arb.py#L10-L19) is squared weight divided by the squared diagonal of the upper factor of the inverse moment. [The column search](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/autosearch.py#L19-L51) ranks column sums of that salience and tests prefixes of size 1 through 63 using reconstruction MSE on this proxy.
2. [The selected columns](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/autosearch.py#L57-L96) split into two masks using 81 candidate quantiles between 10% and 90% of their nonzero absolute scores. Each side uses two ternary terms. [The mask boundary](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/mask.py#L6-L17) sends equality to the upper group.
3. [The complementary columns](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/autosearch.py#L102-L140) split into two single-term masks using [a Gram-weighted residual score](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/autosearch.py#L13-L17). These quantiles include zeros introduced by masking. Only the resulting masks are carried into the actual weight fit.

## 5. Fit ternary codes, freeze them and update the levels

**Main body.** [§§3.1–3.2, Eqs. (1)–(3), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=3) give one row shift, one scale and a ternary assignment. [Eqs. (4)–(5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=4) alternate a residual-mean correction, scale and pattern. [Eqs. (8)–(10), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=5) hold the pattern fixed and obtain the continuous parameters from a two-variable normal system in the calibration metric.

[Dispatch depends on the mask's order](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L431-L436). In the [single-term case](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L158-L182), the fit starts from the masked mean and a threshold of 0.75 times mean absolute centered weight. [Strict comparisons leave ties at zero](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L64-L82). The scale is the signed inner product with centered weights divided by the nonzero count plus a small stabilizer.

[quantize/E2M_ATQ.py, L184–L192](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L184-L192) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
    for _ in range(int(iter)):
        R = W - W_hat
        mu = mu + row_nanmean(R, mask)

        Wc = W - mu[:, None] * mask
        delta = 0.75 * row_nanabsmean(Wc, mask)
        T = ternary_threshold(Wc, mask, delta)
        alpha = alpha_from_ternary(Wc, T, mask)
        W_hat = (alpha[:, None] * T + mu[:, None]) * mask
```

The code updates **shift, pattern, scale**. The prose after Eq. (5) puts scale before pattern. The implementation immediately fits the scale to the freshly thresholded pattern.

[quantize/E2M_ATQ.py, L202–L207](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L202-L207) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        for _ in range(int(iter2)):
            mu = torch.sum(
                S * (W - alpha[:, None] * T * mask)[:, :, None] * MM,
                dim=(1, 2),
                dtype=torch.float32,
            ) / mu_den
```

[The next lines solve for the scale given that new shift](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L209-L217). [Both denominators](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L195-L200) use the restricted Gram matrix and a stabilizer. This is a sequence of conditional scalar solutions. Fifteen sweeps per stage do not ensure the same answer as a joint two-by-two solve. Separate mask fits also omit residual cross terms between masks.

[The two-term route](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L308-L350) initializes a second pattern on the residual. It alternates continuous updates and [chooses the nearest of nine candidate sums](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L356-L381).

[quantize/E2M_ATQ.py, L378–L381](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L378-L381) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
        T0 = T0 * mask
        T1 = T1 * mask

        W_hat = (mu[:, None] + alpha0[:, None] * T0 + alpha1[:, None] * T1) * mask
```

[The output-metric sweeps](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/E2M_ATQ.py#L384-L415) now adjust the shift and both scales in turn with both patterns fixed. A selected weight can therefore take up to nine distinct values within a row and mask. The single ternary alphabet of Eq. (3) describes one component. It does not account for two index streams on some columns, the masks, or their level parameters.

## 6. Feed residuals forward and save a dense weight checkpoint

[quantize/tra_gptq.py, L156–L164](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L156-L164) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
                q_part_groups = [self.braq_quantizer.quantize(W1, mask[i], order=orders[i], S=S) for i in range(mask.shape[0])]

                for i in range(col_ed - col_st):
                    w = W1[:, i]
                    d = Hinv1[i, i]
                    q = torch.zeros_like(w)
                    for j in range(mask.shape[0]):
                        q += q_part_groups[j][:, i] * mask[j, :, i]
                    Q1[:, i] = q
```

The routine fits every mask **before** the column loop. [Feedback](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L165-L172) divides the current column residual by the corresponding factor diagonal, subtracts its outer product from the remaining block, then compensates later blocks in one multiplication. Inside a block the current `w` can change while `q` stays precomputed. Later blocks start their own fits from compensated weights. This ordering matters for a reproduction that would otherwise reselect each code after compensation.

[The final assignment](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/tra_gptq.py#L187-L195) casts a dense reconstructed matrix to the original dtype. [The driver replays the modified decoder layer](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/gptq_fwrd.py#L153-L170), passes its outputs forward and keeps the language-model head outside ternarization. [Checkpoint I/O](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L508-L517) stores a state dictionary. The [first command](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/README.md#L79-L86) disables activation quantization with `--abits 16`. The second restores this state with `strict=False`, bypassing the weight fit.

## 7. Choose clipping and solve the activation budget

[The mixed-precision branch](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L609-L626) loads a separate WikiText-2 training stream for clipping. For each candidate bit width [the driver accepts a cached table or sets every linear to that width](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L326-L357), [replays the layers](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L293-L308) and [stores a coefficient per linear](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L359-L379). [Its grid](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L28-L32) starts at 0.5, advances by 0.005 and excludes 1.0. The cap is eight batches.

[run_twla.py, L133–L139](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L133-L139) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
            y_ref = F.linear(xb, self.weight, self.bias)

            for p in self._cali_p_list:
                self._cali_quant.lac = float(p)
                xq = self._cali_quant(xb)
                yq = F.linear(xq, self.weight, self.bias)
                sse = (yq - y_ref).float().pow(2).sum().item()
```

[The winning clip minimizes mean squared output deviation](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L140-L165) using the same already reconstructed weights on both sides. These trials do not recompute the earlier NLL tables with the new weights and clipping.

**Main body.** [§3.4, Eqs. (19)–(21), p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhao26bi/zhao26bi.pdf#page=7) isolate the neighboring interaction by removing the two individual costs from the pair's excess NLL, then add the interactions and individual terms under a total bit cap.

[run_twla.py, L445–L448](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L445-L448) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
                pair_nll = float(pair_table[i][int(bp)][int(b)])
                pair_delta = pair_nll - float(base_nll)
                kij = pair_delta - float(delta1[i - 1][int(bp)]) - float(delta1[i][int(b)])
                k[i][int(bp)][int(b)] = float(kij)
```

[The loader](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L396-L436) converts the singles to baseline differences. [The dynamic program](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L452-L474) rounds the average target times the block count to form the budget. A state holds the best cost for a prefix, an exact number of bits used and the last width.

[run_twla.py, L474–L481](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L474-L481) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
                for kbp, bp in enumerate(abits_list):
                    val_prev = dp[i - 1][c - b][kbp]
                    if val_prev >= INF / 2:
                        continue
                    val = val_prev + float(delta1[i][b]) + float(beta) * float(k[i][bp][b])
                    if val < best:
                        best = val
                        best_prev = (c - b, kbp)
```

[Backtracking](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L482-L506) starts at the best terminal state across all feasible budgets. The chain optimization is exact for the stored costs with the selected coefficient. [The default pair coefficient is 0.5](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L563-L567), whereas Eq. (21) gives the interactions unit weight. The objective can therefore rank two allocations differently even with identical measurements.

[One width is installed throughout each block](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L232-L238), then [each linear receives its own clipping coefficient](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L382-L393). The [dynamic asymmetric quantizer](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L86-L101) [scales token extrema](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/quantizer.py#L124-L158) and [rounds, clamps and dequantizes](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/quantize/quantizer.py#L97-L122).

[run_twla.py, L175–L182](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L175-L182) · commit `805cbb9887c66fb894f88935e2bcfd5399f384a5`

```python
            x = x.reshape(-1, self.dim_l, self.dim_r)
            x = L @ x @ R
            x = x.reshape(init_shape)
        if getattr(self, "_cali_enabled", False):
            self.cali_update(x)
        if getattr(self, "act_quant", None) is not None:
            x = self.act_quant(x)
        return super().forward(x)
```

**Inference boundary.** Rotation remains an online operation. [The final calls](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L629-L634) run [WikiText-2 perplexity and optionally seven QA tasks](https://github.com/Kishon-zzx/TWLA/blob/805cbb9887c66fb894f88935e2bcfd5399f384a5/run_twla.py#L521-L537) with dense floating-point linear operations. The weight checkpoint precedes the final assignment. Recreating the evaluated model also requires the rotation metadata, activation costs, clipping and allocation settings. This static trace establishes neither packed ternary storage nor low-bit kernel performance.
