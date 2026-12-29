# BiLLM | Which weights get a second binary approximation?

**Wei Huang, Yangdong Liu, Haotong Qin, Ying Li, Shiming Zhang, Xianglong Liu, Michele Magno and Xiaojuan Qi.** *BiLLM: Pushing the Limit of Post-Training Quantization for LLMs*, ICML 2024. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf) · [Pinned source tree](https://github.com/Aaronhuang-778/BiLLM/tree/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb)

[Fig. 3 and Eqs. (1)–(2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=3) start with a scaled sign approximation to a linear weight matrix. BiLLM gives some input columns a second approximation of their remaining error. In every other column, an element belongs to one of two ranges and uses the binary fit for its range. The purpose of both decisions is to reduce distortion while controlling how many values need a second sign. [§3.3, Algorithm 1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6) combines this assignment with blockwise error compensation.

The released LLaMA-2 command appears at [README.md, L35–L42](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/README.md#L35-L42) and in the launcher.

[run.sh, L2–L2](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.sh#L2-L2)

```bash
python3 run.py meta-llama/Llama-2-7b-hf c4 braq --blocksize 128 --salient_metric hessian --device "cuda:0"
```

The checkout is `ptq/codebases/BiLLM` at `dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb`. The distinction that governs this example is **what each function receives**. With the explicit `hessian` argument, both searches approximate a matrix of nonnegative sensitivity scores. Only after fixing the masks does the driver fit binary values to the signed weights. This walkthrough follows that path by static inspection.

## 1. Calibrate a decoder block at a time

The CLI chooses `braq` and overrides the default `magnitude` metric. The defaults supply seed zero, 128 calibration sequences, damping fraction 0.01 and enabled GPTQ compensation ([run.py, L197–L238](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L197-L238)). Layer and name filters accept every standard decoder projection, and `groupsize` is set from `blocksize` ([run.py, L239–L261](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L239-L261)). There are two distinct uses of 128 here. The sequence count controls the statistics. The column count controls how often the masks and fits change.

The driver loads LLaMA weights at their automatic dtype, sets length 2,048 and calls the loader before `quant_sequential` ([run.py, L25–L30](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L25-L30), [run.py, L269–L280](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L269-L280)). The loader first checks a cache keyed by dataset, count, seed, length and model ([datautils.py, L103–L123](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/datautils.py#L103-L123)). On a miss it selects the LLaMA tokenizer and the first English training and validation shards of C4 ([datautils.py, L17–L29](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/datautils.py#L17-L29), [datautils.py, L72–L78](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/datautils.py#L72-L78)).

[datautils.py, L82–L90](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/datautils.py#L82-L90)

```python
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
```

The seeded draw rejects documents with at most 2,048 tokens. The target tensor masks all but the last token ([datautils.py, L91–L93](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/datautils.py#L91-L93)), but calibration feeds only `batch[0]`. No label loss or gradient step determines the weights.

Cache use is switched off. A temporary module intercepts the inputs to the first Transformer block, retains the last attention mask and aborts that forward call with a caught exception ([run.py, L36–L44](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L36-L44), [run.py, L62–L91](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L62-L91)). The driver stages one decoder block on the device, discovers its linear modules recursively and creates one `BRAGPTQ` object per selected module ([run.py, L112–L138](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L112-L138), [modelutils.py, L8–L16](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/modelutils.py#L8-L16)). The head and token embedding lie outside that loop.

[run.py, L146–L152](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L146-L152)

```python
        handles = []
        for name in gptq:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()
```

All hooks observe the same pre-conversion pass through the current decoder block. No projection is converted until those handles are removed. Each hook forwards the module's input to the statistics routine ([run.py, L140–L144](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L140-L144)). After all projections are processed, a second pass and a buffer swap propagate the converted block's outputs to the next decoder block ([run.py, L154–L173](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L154-L173)). Consequently, later blocks inherit earlier quantization errors while projections in the same block share one calibration pass.

## 2. Recover the exact denominator of the sensitivity score

[Algorithm 1, lines 1–2, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6) starts from `2XXᵀ` for input features arranged in rows and forms a Cholesky factor of the regularized inverse. The implementation allocates a square matrix with side equal to the input width ([bigptq.py, L22–L35](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L22-L35)). It records the batch dimension before flattening tokens.

[bigptq.py, L47–L53](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L47-L53)

```python
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

Here `tmp` counts sequences ([bigptq.py, L41–L46](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L41-L46)). With `N` sequences seen, the recurrence gives `H = (2/N) Σ XᵢXᵢᵀ`, with tokens in the columns of each `Xᵢ`. This is a scalar normalization of the paper's Gram matrix for fixed `N`. For a feature whose diagonal is zero, the driver sets that diagonal to one and zeros the corresponding weight column ([bigptq.py, L70–L74](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L70-L74)). The 1% regularizer is computed after that repair.

[bigptq.py, L78–L84](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L78-L84)

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

Despite its name, `Hinv` at this point is the upper-triangular factor `U` satisfying `UᵀU = (H + λI)⁻¹`. For each consecutive block of at most 128 columns, the driver passes its matching diagonal block of this factor and the current weights to the partition search ([bigptq.py, L86–L96](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L86-L96)).

[utils/structure.py, L8–L12](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/structure.py#L8-L12)

```python
def structural_guassian_distribution(tmp, H=None, metric="magnitude", up_lim=30):
    if metric == "hessian":
        target_weights = tmp ** 2 / (torch.diag(H).reshape((1, -1))) ** 2
    elif metric == "magnitude":
        target_weights = tmp
```

The denominator is `Uⱼⱼ²`. [§3.1, Eq. (3), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=4) writes the squared diagonal of the inverse Hessian, while Algorithm 1 passes the factor `Hc`. The release follows the factor convention, also used in [Appendix A, Algorithm 2, p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=12). In general the inverse diagonal is `Σᵢ Uᵢⱼ²`. Squaring that sum again would change the scores. A triangular factor with second column `[3,2]ᵀ` gives a code denominator of 4 and a squared inverse-diagonal denominator of 169.

## 3. Identify the approximation used inside both searches

The search helper and the final `braq` method call the same `high_order_residual` routine ([utils/autosearch.py, L1–L10](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L1-L10), [binary.py, L56–L64](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/binary.py#L56-L64)). For a supplied matrix `Z` and mask, it starts with zero reconstruction and forms the remaining error at each requested order ([binary.py, L15–L24](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/binary.py#L15-L24)).

[binary.py, L26–L30](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/binary.py#L26-L30)

```python
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(torch.isnan(mean_tensor_all), torch.zeros_like(mean_tensor_all), mean_tensor_all)
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
        scale_tensor_all = torch.where(torch.isnan(scale_tensor_all), torch.zeros_like(scale_tensor_all), scale_tensor_all)
```

[binary.py, L32–L35](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/binary.py#L32-L35)

```python
        binary= torch.sign(masked_x_tensor)
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary*mask
```

The reduction axis is the column axis within each row and mask. Excluded entries are made NaN for these reductions, and an empty row gets zero statistics. For active residuals `e` the increment is `μ + a sign(e − μ)`, with `μ = mean(e)` and `a = mean(|e − μ|)`. With two orders the second increment is fitted after subtracting the first.

[§3.1, Eqs. (4) and (6), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=4) and [Eqs. (7)–(8), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=5) describe a second fit on the residual too. The elementary fit in the paper uses mean absolute magnitude times the raw sign. The implementation adds a fitted offset and takes the sign after centering. It also uses `torch.sign(0) = 0` where [Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=3) assigns the positive sign to zero.

**Independent arithmetic.** For a masked row `[1,4,7]` the first centered fit has `μ=4` and `a=2`. It produces `[2,4,6]`, leaving `[−1,0,1]`. The second fit adds `[−2/3,0,2/3]` and lowers the sum of squared errors from 2 to `2/9`. The raw-sign first fit of Eq. (4) would have produced `[4,4,4]`. This example also exposes the middle value equal to the fitted mean, which a two-valued representation would need to handle explicitly.

## 4. Search for a number of salient columns

[§3.1, Eq. (5), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=4) sorts columns by salience and chooses how many to retain in the salient subset by comparing two groupwise binary reconstructions against the weight matrix. The column restriction allows one decision to apply across output rows. Although Algorithm 1 calls its index set `rows`, the release selects input columns.

[bigptq.py, L92–L93](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L92-L93)

```python
            mask = torch.zeros_like(W[:, st:ed], dtype=torch.bool).unsqueeze(0).repeat_interleave(partition, dim=0)
            mask1, mask2, mask3 = structural_guassian_distribution(W[:, st:ed], H[st:ed, st:ed], self.salient_metric, 50)
```

[utils/structure.py, L16–L17](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/structure.py#L16-L17)

```python
    optimal_split, mask3 = structural_searching(target_weights, up_lim)
    mask1, mask2 = generate_structural_mask(target_weights, mask3, optimal_split)
```

The active input named `origin_matrix` inside `structural_searching` is therefore `Sᵢⱼ = Wᵢⱼ²/Uⱼⱼ²`. The alternative `magnitude` path would pass the signed weights. For the Hessian path, summing absolute entries down the rows ([utils/autosearch.py, L32–L32](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L32-L32)) ranks a column by `‖W[:,j]‖²/Uⱼⱼ²`.

[utils/autosearch.py, L37–L44](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L37-L44)

```python
    _, top_braq_2_columns = torch.topk(true_counts, up_lim)
    for i in range(1, up_lim):
        mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(origin_matrix.device)
        mask3[:, top_braq_2_columns[:i]] = True
        group3 = high_order_residual(origin_matrix, mask3, order=2)

        group4 = high_order_residual(origin_matrix, ~mask3, order=2)
        quantize_error_0 = error_computing(origin_matrix, group4+group3)
```

The caller's limit of 50 replaces the helper's default of 30. It takes the top 50 columns and tests prefixes of length **1 through 49**. Neither zero nor 50 is a candidate. A final block narrower than 50 would fail the initial `topk` before the later divisibility check ([bigptq.py, L86–L98](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L86-L98)). The usual 128-column blocks meet this requirement.

Both the selected set and its complement receive **two** centered residual orders during this search. The reduction is mean squared error over the entire score matrix ([utils/autosearch.py, L8–L10](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L8-L10)). Replacing a fixed-size sum by its mean preserves the minimizer. The change from raw weights to scores and the change in fitting orders can both alter it. The strict improvement test keeps the first winning count on an exact tie. The function then calls `topk` again with that count and recomputes the salient reconstruction ([utils/autosearch.py, L45–L54](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L45-L54)). Tied column identities depend on that second selection.

## 5. Choose a breakpoint for the other entries

[§3.2, Fig. 5 and Eqs. (9)–(13), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=5) partition the nonsalient magnitudes into a concentrated center and sparse tails. In the paper each region fits its own sign scale and the sum of the two squared errors determines the breakpoint. The main text proposes a percentile search. The release uses empirical quantiles of the transformed matrix.

[utils/autosearch.py, L56–L62](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L56-L62)

```python
    search_matrix = origin_matrix * (~mask3)

    flat_abs_tensor = torch.abs(search_matrix).view(-1)
    percentiles = torch.linspace(0.10, 0.90, 81).to(origin_matrix.device)
    percentile_values = torch.tensor(
        np.quantile(flat_abs_tensor.detach().cpu().numpy(), q=percentiles.cpu().numpy(), axis=None, keepdims=False)
    ).to(origin_matrix.device)
```

Multiplication by the complement mask inserts zeros at all salient entries. Flattening retains them in the quantile population. For example, if 16 of 128 columns are salient, at least one eighth of the values are zero, so the 10th percentile is zero even if every remaining entry is positive. There are 81 candidate percentiles at one percentage-point intervals. The separate maximum-based routine ([utils/autosearch.py, L78–L95](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L78-L95)) is outside the selected path. [Appendix A, Algorithm 2, p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=12) describes multiples of the maximum, a different grid from the empirical quantiles used here.

[utils/mask.py, L10–L16](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/mask.py#L10-L16)

```python
    binary_group = torch.abs(origin_matrix*mask1_2)

    mask2 = binary_group >= braq1_border
    mask1 = binary_group < braq1_border

    mask1 = mask1 * mask1_2
    mask2 = mask2 * mask1_2
```

For a positive threshold `p` on the score matrix, the lower mask selects `|Wᵢⱼ| < Uⱼⱼ√p` outside the salient columns. Thus a single threshold on scores induces a **different magnitude threshold per input column**. Equality joins the upper mask, reversing the boundary convention in [Algorithm 1, lines 9–10, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6). Both ordinary masks explicitly exclude the salient set.

[utils/autosearch.py, L65–L73](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L65-L73)

```python
    for split_value in percentile_values:
        mask1, mask2 = generate_structural_mask(origin_matrix, mask3, split_value)
        group1 = high_order_residual(origin_matrix, mask1, order=1)
        group2 = high_order_residual(origin_matrix, mask2, order=1)

        quantize_error = error_computing(origin_matrix, group1+group2+group3)
        if quantize_error < minimal_value:
            minimal_value = quantize_error
            optimal_split = split_value
```

This time the ordinary groups receive one order each, while the two-order salient contribution stays fixed. The helper returns the winning threshold and column mask ([utils/autosearch.py, L76–L76](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L76-L76)). The caller constructs the ordinary masks again ([utils/structure.py, L16–L20](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/structure.py#L16-L20)). The search products themselves are discarded.

## 6. Refit signed weights and compensate subsequent blocks

The driver sets the group orders to `(1,1,2)` ([bigptq.py, L56–L61](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L56-L61)). With compensation enabled it clones the current **signed weight block** into `W1` and allocates reconstruction and error buffers ([bigptq.py, L114–L120](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L114-L120)).

[bigptq.py, L122–L125](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L122-L125)

```python
                q_part_groups = []

                for i in range(mask.shape[0]):
                    q_part_groups.append(self.braq_quantizer.quantize(W1, mask[i], order=orders[i]))
```

Each reconstructed group is available before the loop over individual columns begins. For each column, the driver takes the diagonal `d = Uⱼⱼ` and combines the masked outputs ([bigptq.py, L127–L137](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L127-L137)). This realizes the three-way assembly in [Algorithm 1, line 11, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6). The two searches determined membership using scores, but the means, scales and signs used here come from `W1`. Earlier blocks may already have modified these weights.

[bigptq.py, L140–L146](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L140-L146)

```python
                    err1 = (w - q) / d
                    Err1[:, i] = err1

                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2

                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

The collected error for column `j` is `(W[:,j] − Q[:,j])/Uⱼⱼ`. No write changes the unprocessed columns of `W1` inside this loop. Only after placing the whole reconstructed block does the update subtract `E U[block,future]` from subsequent columns. This matches the deliberate omission of within-block compensation in [§3.3 and Algorithm 1, lines 12–13, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6). The reported loss accumulator is half the sum of squared normalized errors ([bigptq.py, L136–L144](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L136-L144)). It is distinct from the two search objectives.

The disabled branch still constructs the same masks and fits the same orders, then writes the reconstruction without feedback ([bigptq.py, L100–L113](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L100-L113)). For one projection only a block wide there are no later columns to change. For a wider projection the next block's sensitivity ranking, breakpoint and signs can all change because its incoming weights changed.

## 7. Separate bit accounting from the inference tensor

[§3.3, Eq. (14), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/huang24q/huang24q.pdf#page=6) counts `1 + r_salient` parameter bits per weight and a separate `1 + 1/blocksize` flag bits. For the illustrative 16-of-128 split, that gives 1.125 parameter bits and 1.0078125 flag bits per weight before any additional scale and offset representation. This is independent arithmetic under the paper's accounting. The command selects the fraction per block.

[bigptq.py, L158–L162](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L158-L162)

```python
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
```

The original layer receives a dense tensor converted to its existing dtype. The mask and scratch tensors are released ([bigptq.py, L166–L179](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L166-L179)). No packed signs, flags or row offsets are attached to the projection. In the model loop, the driver replays the converted decoder block on the same incoming states.

[run.py, L163–L171](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L163-L171)

```python
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
        del layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps
```

The launcher omits `--save`. If requested, `save_pretrained` receives a directory name ending in `.pt`, and `--load_quantized` routes the derived path back to the ordinary pretrained loader ([run.py, L252–L270](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L252-L270), [run.py, L283–L287](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L283-L287), [run.py, L20–L30](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L20-L30)). The name contains model, dataset, method, group size and metric. It omits the seed, damping fraction and compensation switch, so these choices alone do not distinguish saved directories.

The default driver calls the LLaMA evaluator for WikiText-2, PTB and C4 ([run.py, L289–L301](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L289-L301)). The evaluator replays dense decoder layers, applies the final norm and language-model head and computes shifted token losses ([eval_ppl_utils.py, L12–L46](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/eval_ppl_utils.py#L12-L46), [eval_ppl_utils.py, L52–L85](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/eval_ppl_utils.py#L52-L85)). The active path establishes the values used for inference. Packed checkpoint size, a binary inference kernel and execution on the cited model remain unverified.
