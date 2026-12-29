# SLiM | What the low-rank factors correct and which weights remain sparse

**Mohammad Mozaffari, Amir Yazdanbakhsh and Maryam Mehri Dehnavi.** *SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight Compression*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf)

**Source.** [Mohammad-Mozaffari/slim at `d5ae86762db4f75d2f1fb83c9f23849ce489811a`](https://github.com/Mohammad-Mozaffari/slim/tree/d5ae86762db4f75d2f1fb83c9f23849ce489811a) is checked out at `ptq/codebases/git-clones/Mohammad-Mozaffari/slim/HEAD`. This static walkthrough distinguishes the shipped launcher, the README example and the executable branch that combines all three operations. The last branch scores the mask on the original weight, fits a correction to a first compressed approximation and then **recomputes the sparse weight after subtracting that correction**.

## 1. Identify the branch that implements Figure 1

**Main body.** [§2, Eq. (1) and Figure 1, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=3) target layer-output fidelity for examples X and weights W. The paper multiplies X by W on the right. PyTorch stores W transposed, with output rows and input columns. The desired approximation for one projection has two paths, a sparse low-precision matrix and an additive product LR. The figure orders weight quantization, pruning and low-rank correction, with optional training afterward.

[scripts/run.sh, L61–L67](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/scripts/run.sh#L61-L67) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```bash
                for LORA_RANK in 0 #0.1
                do
                    for SLIM_LORA in '--slim_lora' #''
                    do
                        for NUM_CALIBRATION_SAMPLES in 128
                        do
                            for QUANTIZE_WEIGHT in '' #'--quantize_weight' # ''
```

With the checked-in [model and structure loops](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/scripts/run.sh#L45-L60), [settings](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/scripts/run.sh#L73-L91) and [command](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/scripts/run.sh#L123-L146), the launcher selects Qwen2.5-0.5B, 2:4 Wanda pruning, zero adapter rank and an empty weight-quantization flag. A four-bit argument alone does not activate SLiM-Quant. The separate [batch submission settings](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/scripts/submit_jobs.sh#L6-L20) also turn weight quantization off.

[README.md, L78–L86](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/README.md#L78-L86) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```bash
    prune_method="wanda",
    sparsity_ratio=0.5,
    quantize_weight=False,
    bitwidth=quantization_bitwidth,
    slim_quant=True,
    lora_rank=0.1,
    sparsity_type="2:4",
    weight_tiled_quantization=quantize_lora_flag,
    quantize_lora=lora_tile_size,
```

The [quick-start call](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/README.md#L71-L87) takes a different path. Rank 0.1 activates the adapter but `quantize_weight=False` prevents creation of a base quantizer. The Boolean for the adapter flag is passed to the tiled weight option and the tile size is passed to the adapter flag. A later [explicit adapter quantization call](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/README.md#L109-L121) is separate.

**Comparison path.** The following steps trace a supported combination selected through [the parser](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L89-L142) and [argument forwarding](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L305-L331). For 2:4 Wanda at 50% sparsity it uses `--quantize_weight --bitwidth 4 --slim_quant` with tiled base quantization off, `--shift_zero_metrics --lora_rank 0.1 --slim_lora --separate_lora` and, for §3.3, `--quantize_lora --lora_tile_size 128`. This configuration describes a source branch. It is distinct from the as-shipped example. The [dense branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L905-L922) explicitly rejects quantization-only adapters. The [structured branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L927-L940) converts the supplied number kept into the number pruned, verifies the sparsity ratio and eventually [calls `prune_wanda`](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L1000-L1024).

## 2. Collect the projection inputs used by both ranking and SVD

**Main body.** [§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=5) introduces a diagonal saliency transform from the average absolute input per channel. [Algorithm 2, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=6) writes a sample mean and a shift. **Appendix T, [pp. 25–26](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=25),** specifies 128 C4 sequences.

The [model helper](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/utils/model.py#L15-L45) sets the context length to 2,048 and moves the model to CPU. [The driver](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L285-L303) converts it to BF16. The [C4 sampler](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/data.py#L113-L127) draws seeded contiguous windows from records longer than the requested length. [A first-layer catcher](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L36-L69) records hidden states and forwarded keyword arguments. The [outer loop](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L224-L258) brings one decoder block to GPU, attaches hooks to linear layers, replays each example and removes the hooks.

[slim/layerwrapper.py, L38–L41](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/layerwrapper.py#L38-L41) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples
```

For the [flattened, transposed inputs](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/layerwrapper.py#L25-L37), this recurrence averages the **sum of squares over sequence positions** across examples. If Hⱼ denotes the resulting value, the factor used below is dⱼ = √Hⱼ after any shift. This is proportional to RMS at a fixed context length. Its channel ordering can differ from that of a mean absolute value. The separately accumulated `inp_sum` is absent from this factor.

[slim/utils.py, L78–L81](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/utils.py#L78-L81) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    min_positive = x.clone().detach()
    min_positive[min_positive == 0] = 1
    min_positive = min_positive.min()
    return x + min_positive
```

When [the shift is enabled](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L260-L269), zeros in a temporary copy become ones. Its minimum is added to every original Hⱼ before taking the square root. This places the shift on the second moment. With the shift disabled and any zero channel, [the saliency branch condition](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L140-L148) fails for the whole matrix, sending the fit to the [unweighted alternative](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L166-L178).

## 3. Fix the mask before fitting the scale

**Main body.** [Figure 1, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=3) and [§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=5) describe sparsifying the quantized matrix. In this branch the [weight quantizer is constructed](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L212-L222) before the block loop. Instantiation alone does no rounding.

[slim/prune.py, L267–L269](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L267-L269) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1))
            )
```

[slim/utils.py, L92–L97](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/utils.py#L92-L97) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    mask = torch.zeros_like(mat) == 1
    for ii in range(mat.shape[1]):
        if ii % m == 0:
            tmp = mat[:, ii : (ii + m)].float()
            mask.scatter_(1, ii + torch.topk(tmp, n, dim=1, largest=False)[1], True)
    return mask
```

For each output row, each consecutive run of four input columns loses the two smallest |Wᵢⱼ|dⱼ entries. [Preloaded masks and unstructured pruning](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L274-L285) follow different rules. This mask is fixed before [`add_lora` receives the weight quantizer](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L287-L301). The [default `quantize_first=True`](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L163-L169) concerns when an already selected mask is applied. Rounding first and then *ranking* the rounded weights could change which entries survive, particularly near ties.

## 4. Search for a cap and distinguish the estimated grid from the applied grid

**Main body.** [§3.1, Eqs. (2)–(7) and Algorithm 1, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=4) separate in-range reconstruction error from tail clipping error. A coarse histogram search followed by a finer local search selects one cap α for a weight matrix.

[slim/quantization/quantization.py, L189–L195](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L189-L195) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
        max_q = 2 ** (num_bits - 1) - 1
        if slim_quant:
            abs_max = find_optimal_quantiztion_cap(
                mat, num_bits, num_bins=max(512, min(torch.numel(mat) // 1000, 20000))
            )
        else:
            abs_max = mat.abs().max()
```

The [default integration branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L46-L58) builds a density histogram of flattened absolute weights on CPU and scores bin midpoints on GPU 0. The number of bins is the matrix size divided by 1,000 with integer truncation and bounds 512 and 20,000. [The alternate exact-tensor error path](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L77-L99) is inactive.

[slim/quantization/quantization.py, L60–L67](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L60-L67) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
        for i in range(0, num_bins, num_bins // 10):
            losses[j] = compute_average_error(pdf, val, i, q)
            indices[j] = i
            j += 1

        _, turning_point = torch.min(losses, 0)
        start = indices[max(turning_point - 1, 0)]
        end = indices[min(turning_point + 1, 10)]
```

The coarse stride is the bin count divided by ten with integer truncation. This produces ten or eleven candidate indices. [The second pass](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L69-L76) searches the half-open interval between neighboring coarse indices. One boundary case matters. With exactly ten coarse candidates, index slot 10 still contains its initial zero. If slot 9 wins, the upper refinement bound is zero, leaving no evaluated fine candidates and an all-infinite fine loss array. This is a branch-level prediction. No frequency of occurrence is established here.

[slim/quantization/quantization.py, L15–L19](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L15-L19) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    pdf_quantization = pdf[:index]
    accurate_val_quantization = val[:index]
    quantized_val_quantization = (val[:index] // (alpha / (2 ** (q)))) * (
        alpha / (2 ** (q))
    )
```

The [remaining in-range sum and tail term](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L20-L32) weight squared errors by density and bin width. For four bits the in-range surrogate floors nonnegative magnitudes to steps of α/16. The applied quantizer uses another rule.

[slim/quantization/quantization.py, L199–L205](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L199-L205) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
        scaling_factor = max_q / abs_max
        quantized_mat = torch.round((mat * scaling_factor).float())
        if slim_quant:
            max_q = 2 ** (num_bits - 1) - 1
        quantized_mat = torch.clamp(quantized_mat, -max_q - 1, max_q)

        return quantized_mat.to(dtype), scaling_factor
```

**Comparison.** The stored scaling factor for SLiM-Quant is 7/α at four bits. It multiplies the signed weight before rounding and clipping to [−8, 7]. [Dequantization](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L207-L219) divides by that factor. The estimator and reconstruction differ in both step size and rounding. The chosen cap minimizes a local histogram surrogate, with no guarantee of minimizing the realized matrix error. The [tiled branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L142-L152) explicitly rejects SLiM-Quant.

**Optional output-aware variant.** [§3.1, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=4) proposes scaling about 1% of channels using activation and weight magnitudes. In the [adapter branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L132-L139) the optional score multiplies the accumulated squared-input statistic by the sum of absolute weights per input channel. The [factor is one half](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L119-L124). The [column helper](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L173-L184) thus doubles selected columns when called in [the quantization step](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L190-L200) after estimating the cap. It undoes the scaling on reconstructed columns. This realizes the compensating factor on the weight side. The comparison path above leaves this option off.


## 5. Resolve the residual sign, truncate once and refit the base

**Main body.** [§3.2, Eqs. (8)–(11), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=5) require LR to approximate W − Wᶜ in saliency coordinates. The prose defines Eᑫ as W − Wᑫ and Eˢ as Wᶜ − Wᑫ, whereas [Algorithm 2, line 3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=6) identifies their sum with Wᶜ − W. Using that prose definition would give Wᶜ − W = Eˢ − Eᑫ. The executable subtraction resolves which direction the additive correction takes.

[slim/lora.py, L149–L158](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L149-L158) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
            W_metric = module.weight.data * (
                torch.sqrt(activations.scaler_row.reshape((1, -1)))
            )
            new_weight = module.weight.data
            if quantize_first:
                new_weight = quantizer.quantize_weight(new_weight, important_weights)
                new_weight = quantizer.dequantize_absmax(new_weight) * (
                    torch.sqrt(activations.scaler_row.reshape((1, -1)))
                )
                new_weight[W_mask] = 0
```

With D = diag(d), the [subtraction](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L159-L165) forms (W − B₀)D in PyTorch storage. B₀ is the reconstructed quantized matrix after applying the preselected mask. A positive weight dropped by the mask therefore contributes a positive residual. The [unweighted branch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L166-L178) uses the same original-minus-compressed order without D.

[slim/lora.py, L181–L190](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L181-L190) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    U, S, V = torch.svd(error_mat.float())

    rank = int(rank_ratio * min(error_mat.shape))

    if lora_tile_size is not None:
        tile_dim = lora_tile_size
        residue = rank % tile_dim
        if residue != 0:
            rank = rank + (tile_dim - residue)
        assert rank % tile_dim == 0
```

Rank starts as the integer part of the ratio times the smaller dimension. A tile size rounds the requested rank upward **before** truncation. For a 4,096-square matrix, ratio 0.1 gives 409, which becomes 512 with a 128-wide tile. The extra 103 components can carry signal. Treating this as merely padding with zeros would give the wrong rank and cost.

[slim/lora.py, L192–L197](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L192-L197) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    if separate_lora:
        lora_left = (
            torch.diag_embed(S[:rank]).to(torch.bfloat16)
            @ V[:, :rank].to(torch.bfloat16).T
        ).t()
        lora_right = U[:, :rank].to(torch.bfloat16).t()
```

The BF16 factors are VᵣΣᵣ and Uᵣᵀ in the paper's input-to-output orientation. [Undoing saliency](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L208-L215) divides rows of the first factor by d. Consequently LR approximates (W − B₀)ᵀ and can be added to the sparse projection.

[slim/lora.py, L216–L220](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L216-L220) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    new_weight = module.weight.data - low_rank_weight
    new_weight[W_mask] = 0
    if quantizer is not None:
        new_weight = quantizer.quantize_weight(new_weight, important_weights)
        new_weight = quantizer.dequantize_absmax(new_weight)
```

**Additional update.** The implementation subtracts the reconstructed low-rank matrix from the original weight, clears the same masked positions, then runs the quantizer again. Denoting the retained-position operation by P and quantize/dequantize by Q, the two bases are B₀ = P(Q(W)) and B₁ = Q(P(W − (LR)ᵀ)). Their histogram caps can differ. [Separate storage](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L222-L231) keeps B₁ and the two factors. Merged storage adds the low-rank term back into the weight, potentially filling the zeros. No second SVD refits the factors to B₁.

## 6. Propagate the corrected block, then convert the adapters

**Main body.** [§3.3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=6) calls for 4-bit group AbsMax on the adapters with groups of 128. The timing matters for the inputs seen by later blocks.

[slim/prune.py, L334–L343](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L334-L343) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
                    subset[name].lora_rank = torch.tensor(
                        subset[name].lora_left.shape[1]
                    )
                    subset[name].lora_left = torch.nn.Parameter(
                        subset[name].lora_left * torch.sqrt(subset[name].lora_rank)
                    )
                    subset[name].lora_right = torch.nn.Parameter(
                        subset[name].lora_right * torch.sqrt(subset[name].lora_rank)
                    )
                    subset[name].register_forward_hook(add_lora_hook)
```

Both stored factors absorb √rank. The [floating hook](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L325-L332) divides each factor by √rank and adds the two-stage product to the base output. [A second pass through the changed block](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L383-L396) swaps its output into the next block's input buffer. Thus subsequent statistics already include upstream base errors and adapter corrections. They precede final group quantization of the adapters.

[main.py, L349–L355](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L349-L355) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    if args.quantize_weight and args.quantize_lora and args.lora_rank > 0.0:
        quantize_lora(
            model,
            args.bitwidth,
            args.lora_tile_size,
            column_wise_grouping=args.column_wise_grouping,
        )
```

In the driver, adapter conversion requires weight quantization, the adapter flag and positive rank. [The group quantizer](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L68-L74) receives the chosen tile size and [processes both factors](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/lora.py#L84-L102), storing floating reconstructions and attaching a quantizer. The [grouping switch](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L154-L166) selects 1 × tile or tile × 1. The [Triton reduction](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/utils.py#L286-L297) takes the local absolute maximum. [Integer rounding](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/utils.py#L20-L33) and [reconstruction](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/utils.py#L44-L49) use this separate scale per group. The [quantized hook](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/prune.py#L310-L323) now invokes the custom multiplication twice.

## 7. Check what remains trainable

**Main body.** [§3.4, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=6) describes optional adapter-only fine-tuning with frozen sparse weights and straight-through gradients through quantization. The [driver calls training after adapter conversion](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L357-L372). [The trainer setup](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/fine_tune.py#L480-L500) applies this parameter policy.

[slim/fine_tune.py, L41–L50](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/fine_tune.py#L41-L50) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
            if name == "lm_head":
                module.weight.requires_grad = True
                print("Skipping lm_head")
                continue
            elif hasattr(module, "lora_left"):
                module.weight.requires_grad = False
                module.weight.data = module.weight.half()
                if module.bias is not None:
                    module.bias.data = module.bias.half()
                    module.bias.requires_grad = False
```

The sparse weight and bias of an adapted layer are frozen. The language-model head is explicitly enabled, and [unadapted linear weights](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/fine_tune.py#L57-L89) also have a trainable branch. These conditions alone do not establish an adapters-only optimizer. [The forward function](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L310-L322) uses a rounded and reconstructed weight in a floating multiplication.

[slim/quantization/quantization.py, L325–L331](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L325-L331) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    def backward(ctx, grad_output):
        input, weight, transpose_weight = ctx.saved_tensors
        grad_input = torch.matmul(grad_output, weight.t())
        grad_weight = torch.matmul(
            input.view(-1, input.shape[-1]).t(),
            grad_output.view(-1, grad_output.shape[-1]),
        )
```

Using Xᵀ times the upstream derivative for the weight implements the straight-through step. The input derivative uses the reconstructed weight saved by the forward pass. The [return statement](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/quantization/quantization.py#L332-L334) supplies no derivative for the quantizer.

## 8. Distinguish a saved checkpoint from a sparse-kernel invocation

**Main body.** [§4, Speedup, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/mozaffari25a/mozaffari25a.pdf#page=7) distinguishes sparse Marlin for the base from dense Marlin or PyTorch for adapters. Three stages intervene before this kernel path is possible.

1. [The initial save](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L332-L345) precedes adapter conversion and optional training. It is unconditional on rank zero even though [the checkpoint argument defaults to `None`](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L219-L224). A usable output directory matters. The [final save](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/main.py#L444-L448) can capture updated factors. [The writer](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/save_model.py#L16-L44) records reconstructed BF16 factors and separate scaling buffers when a quantizer exists, saves the model and writes `args.json`.
2. [Ordinary reload](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L53-L88) reconstructs a BF16 architecture and separate adapters from the saved arguments. [Safetensors loading](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L89-L135) restores tensors, registers otherwise unmatched buffers and optionally installs input hooks. This is still a floating model.
3. [Accelerated loading](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L394-L424) checks quantization, grouping and four-bit support, casts to FP16 and removes adapter hooks. [The conversion loop](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L438-L460) selects linear modules with scaling factors. For SLiM-Quant it [recovers signed codes](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L274-L290) and shifts them into the unsigned kernel format.

[slim/load_model_with_acceleration.py, L311–L318](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L311-L318) · commit `d5ae86762db4f75d2f1fb83c9f23849ce489811a`

```python
    q_w_24_comp, marlin_24_meta = compress_quantized_24_weight(
        (int_weight.t() + midpoint).to(torch.int32), size_k, size_n, quant_type
    )

    # Reformat to marlin
    weight_perm = get_weight_perm_24(quant_type.size_bits)
    marlin_24_q_w_comp = marlin_weights(
        q_w_24_comp, size_k_comp, size_n, quant_type.size_bits, weight_perm
```

[Scale permutation](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L321-L341) expands the scalar scale and supplies dequantization factors. [Adapter conversion](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L352-L391) removes the √rank factors, optionally packs both matrices and replaces the forward method. The old dense base weight is deleted. [Inference](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L174-L193) flattens tokens and dispatches a 2:4 sparse GEMM. It adds either the ordinary adapter products or [two dense Marlin products](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L193-L237), then [restores the output shape and bias](https://github.com/Mohammad-Mozaffari/slim/blob/d5ae86762db4f75d2f1fb83c9f23849ce489811a/slim/load_model_with_acceleration.py#L239-L247).

**Scope.** These operations establish the source-level distinction between a simulated reconstruction and a packed 2:4 path. The latter depends on compatible external vLLM kernels, dimensions and a suitable mask. Neither checkpoint round-trip fidelity nor runtime performance was tested. No downloaded code was executed.
