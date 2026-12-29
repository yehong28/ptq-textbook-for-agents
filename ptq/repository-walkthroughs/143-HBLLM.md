# 143 · HBLLM: Wavelet-Enhanced High-Fidelity 1-Bit Quantization for LLMs

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf) · [Yeyke/HBLLM at `0134c29c182534239bac98aaf76f7d6b6edbc5e6`](https://github.com/Yeyke/HBLLM/tree/0134c29c182534239bac98aaf76f7d6b6edbc5e6)

HBLLM compresses a linear projection by representing pairs of weights through their sums and differences. A selected set of input columns gets a second reconstruction. The key to interpreting that extra capacity is to distinguish three objects in the implementation. A sensitivity matrix chooses the columns, a filled weight matrix supplies the first set of coefficients, and a residual supplies the second set.

## 1. Locate the active path and collect the input statistics

**Main body.** [Figure 2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=4) and [Algorithm 1, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=5) describe the two regions and the blockwise update. The row example for OPT fixes both axes of the recipe. The first option chooses how to pair weights. The last chooses how to group the resulting coefficients.

[README.md L20–20](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/README.md#L20-L20)

```bash
python3 run.py opt-1.3b /home/models/opt-1.3b c4 row-hbraq --blocksize 128 --salient_metric l2 --group_partition row 
```

The launcher obtains the group size directly from `blocksize`, builds the C4 calibration loader and calls the sequential quantizer ([run.py L292–311](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L292-L311)). Defaults give 128 samples, seed zero and relative damping 0.01. The command leaves GPTQ enabled ([run.py L217–263](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L217-L263)). Each projection that survives the layer and name filters gets its own quantizer and accumulator ([run.py L125–144](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L125-L144)).

[run.py L151–158](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L151-L158)

```python
        handles = []
        for name in gptq:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()
```

Within one decoder block, all those hooks see the forward pass before any of the selected weights are replaced. Each hook flattens sequence positions, transposes to feature rows and accumulates $2XX^\top/N$ with a running rescaling. Here $N$ counts batch items before flattening, while all the token columns contribute to the product ([bigptq.py L33–49](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L33-L49)). After replacing the weights, a second pass supplies inputs to the next decoder block ([run.py L160–179](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L160-L179)).

[bigptq.py L71–82](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L71-L82)

```python
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        Losses = torch.zeros(self.rows, device=self.dev)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

Dead features first get a unit diagonal and zero weight column. Damping then uses the mean of the edited diagonal. The last operation produces an upper triangular $U$ with $U^\top U=(H+\lambda I)^{-1}$. Both `H` and `Hinv` now refer to that factor. Reading the second variable as a full inverse would change both selection and feedback.

## 2. Determine which columns count as salient

**Paper.** [§3.4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=6) gives an L2 column rule and discusses a parameter sensitivity involving a squared inverse diagonal. The call chain resolves which tensor receives the norm and which diagonal enters it.

[bigptq.py L96–100](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L96-L100)

```python
            mask1, mask2 = structural_guassian_distribution(
                W[:, st:ed], H[st:ed, st:ed], self.salient_metric, 50
            )
            mask[1] = mask1
            mask[0] = ~mask1
```

[utils/structure.py L7–12](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/structure.py#L7-L12)

```python
def structural_guassian_distribution(tmp, H=None, metric="l2", up_lim=30):
    target_weights = tmp ** 2 / (torch.diag(H).reshape((1, -1))) ** 2
    mask1 = structural_searching(target_weights, up_lim, metric)
    mask2 = ~mask1
    print(mask1.sum() / mask1.numel(), mask2.sum() / mask2.numel())
    return mask1, mask2
```

[utils/autosearch.py L14–17](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/autosearch.py#L14-L17)

```python
    if metric == "l1":
        true_counts = origin_matrix.abs().sum(dim=0)
    elif metric == "l2":
        true_counts = torch.norm(origin_matrix, p=2, dim=0)
```

For column $j$ of the current 128-wide block the actual ranking statistic is

$$
S_{ij}=W_{ij}^2/U_{jj}^2,\qquad
r_j=\lVert S_{:j}\rVert_2=\frac{\sqrt{\sum_i W_{ij}^4}}{U_{jj}^2}.
$$

Even at equal unit diagonals, the columns $(3,0)$ and $(2.2,2.2)$ switch order. Direct weight norms are $3$ and about $3.11$. The release scores are $9$ and about $6.84$. A single large entry gets greater influence. Also, the squared diagonal of $U$ generally differs from the square of the corresponding diagonal of $U^\top U$.

[utils/autosearch.py L23–31](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/autosearch.py#L23-L31)

```python
    _, top_braq_2_columns = torch.topk(true_counts, up_lim)
    for i in range(1, up_lim):
        mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(
            origin_matrix.device
        )
        mask3[:, top_braq_2_columns[:i]] = True
        group3 = high_order_residual(origin_matrix, mask3, order=2)
        group4 = high_order_residual(origin_matrix, ~mask3, order=2)
        quantize_error_0 = error_computing(origin_matrix, group4 + group3)
```

The caller passes 50, so the candidates are prefixes of lengths 1 through 49. A final block with fewer than 50 columns cannot satisfy the initial `topk` call ([bigptq.py L84–98](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L84-L98)). Each trial fits two rounds of residual binarization separately in the selected and complementary regions of **S**, using the mean absolute centered residual per row ([utils/binary.py L49–84](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L49-L84)). The criterion is matrix mean squared error on S. Strict improvement keeps the earliest minimizing prefix ([utils/autosearch.py L6–8](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/autosearch.py#L6-L8), [utils/autosearch.py L32–43](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/autosearch.py#L32-L43)). The selected mask returns to the weight quantizer. The trial reconstructions are discarded. Thus the prefix decision is a proxy for the eventual wavelet reconstruction.

## 3. Construct the ordinary reconstruction

**Paper.** The row subroutine in [Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=5) fills selected positions before taking the row transform. The implementation routes the requested `row` partition through the separate-mean branch ([haarbinary.py L19–36](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/haarbinary.py#L19-L36)).

[utils/split_search.py L17–26](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L17-L26)

```python
def fill_significant_columns_with_avg(matrix_block, mask1, mask2, window=7):
    filled_matrix_block = matrix_block.clone()
    n_cols = matrix_block.shape[1]
    salient_matrix_block = torch.full_like(matrix_block, float("nan"))

    for col_idx in range(n_cols):
        if mask1[:, col_idx].any():
            start = max(0, col_idx - window // 2)
            end = min(n_cols, col_idx + window // 2 + 1)
            non_significant_cols = mask2[:, start:end].any(dim=0)
```

A selected column takes the average of the original unselected columns within three positions on either side, clipped to the current block. A single neighbor is copied. With no such neighbor, the search prefers the last available column to the left, otherwise the first to the right ([utils/split_search.py L28–73](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L28-L73)). Earlier fills never become donors. A second matrix retains the original selected weights and NaNs elsewhere ([utils/split_search.py L74–76](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L74-L76)).

[utils/haar_search.py L32–45](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_search.py#L32-L45)

```python
    W_low = haar_wavelet_transform_row_low(unsalient_block)
    W_low_binary, _ = process_with_double_row_optimal_split(W_low)
    
    W_unsalient_block_low = unsalient_block - inverse_haar_wavelet_transform_row(
        W_low_binary, torch.zeros_like(W_low_binary)
    )

    W_high = haar_wavelet_transform_row_high(W_unsalient_block_low)
    W_high_binary, _ = process_with_double_row_optimal_split(W_high)
    W_unsalient_haar = inverse_haar_wavelet_transform_row(W_low_binary, W_high_binary)

    salient_diff = salient_block - W_unsalient_haar
    W_salient_haar = process_with_optimal_split_salient(salient_diff)
    W_billm_haar = W_unsalient_haar + W_salient_haar
```

For each adjacent pair $(u,v)$, the forward factors are $a(u+v)$ and $a(u-v)$ with $a=0.70710677$ ([utils/haar_transform.py L9–16](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_transform.py#L9-L16), [utils/haar_transform.py L22–36](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_transform.py#L22-L36)). The low band is fitted first. Its inverse with zero high band subtracts exactly the same value from each member of a pair. Therefore the high coefficient computed from the residual is still $a(u-v)$ in real arithmetic, independent of the fitted low coefficient. Finite precision can affect the subtraction.

[utils/haar_transform.py L70–72](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_transform.py#L70-L72)

```python
    norm_factor = 0.70703125
    W_filled_haar[:, ::2] = torch.mul(W_low + W_high, norm_factor)
    W_filled_haar[:, 1::2] = torch.mul(W_low - W_high, norm_factor)
```

The inverse uses $b=0.70703125$. With unchanged coefficients the literal constants give a round-trip gain $2ab$ of about $0.99989$. Rounding of the scalar to the working dtype matters when testing this small difference. A row transform needs an even block width.

## 4. Fit each band with two magnitude groups

**Paper.** [§3.3, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=5) describes group selection and [Eq. 4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=6) prints a sign centered at a group mean. The following search runs independently on the low and high bands.

[utils/split_search.py L151–161](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L151-L161)

```python
    abs_tensor = torch.abs(matrix)
    percentiles = torch.linspace(0.10, 0.90, 41).to(matrix.device)
    row_split_values = torch.quantile(abs_tensor, percentiles, dim=1)

    for split_value in row_split_values:
        mask1, mask2 = generate_structural_nomask_row_abs(matrix, split_value)

        group1 = high_order_residual_rms(matrix, mask1, order=1)
        group2 = high_order_residual_rms(matrix, mask2, order=1)
        W_binary = group1 + group2
        quantize_error_row = error_computing_row(matrix, W_binary)
```

Each coefficient row tries 41 quantiles of absolute value between 10% and 90% inclusive. Equality belongs to the upper group ([utils/mask.py L47–54](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/mask.py#L47-L54)). Per-row sums of squared reconstruction errors determine the winner, with the first minimum retained ([utils/split_search.py L12–14](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L12-L14), [utils/split_search.py L163–169](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L163-L169)). The best threshold need not be the same across rows.

[utils/binary.py L27–30](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L27-L30)

```python
        valid_counts = torch.sum(mask, dim=1).float()
        scale_tensor_all = torch.sqrt(
            torch.nansum(masked_x_tensor**2, dim=1) / valid_counts
        )
```

[utils/binary.py L38–41](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L38-L41)

```python
        binary = torch.sign(masked_x_tensor)
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask
```

For the active one-round fit, the masked mean $\mu$ is removed first ([utils/binary.py L15–25](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L15-L25)). The scale is the root mean square of the centered values, whereas the earlier saliency proxy used mean absolute deviation. The decoded coefficient is $\mu+\alpha\,\mathrm{sign}(c-\mu)$. The additive mean is consequential when interpreting the displayed equation. For example a constant group at 3 has zero scale and reconstructs to 3. A coefficient at the exact mean gets sign zero. Empty groups have NaN statistics replaced with zeros ([utils/binary.py L18–23](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L18-L23), [utils/binary.py L32–36](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L32-L36)).

**Optional variant.** [§3.5, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=6) describes sharing a mean between groups. The separate Llama command adds `--share_mean` ([README.md L28–36](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/README.md#L28-L36)). Its ordinary bands use one mean over the whole row within that band, while the two masks still give distinct scales ([utils/haar_search.py L49–61](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_search.py#L49-L61), [utils/split_search.py L183–215](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L183-L215), [utils/binary.py L87–120](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/binary.py#L87-L120)). The selected correction still calls the separate-mean helper ([utils/haar_search.py L63–66](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_search.py#L63-L66)).

## 5. Restore the selected residual and distinguish the column variant

[utils/split_search.py L218–232](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L218-L232)

```python
def process_with_optimal_split_salient(matrix):
    mask, cleaned_matrix = remove_nan_columns(matrix)
    W_low = haar_wavelet_transform_col_low(cleaned_matrix)
    W_low_binary, _ = process_with_double_row_optimal_split(W_low)

    W_diff = cleaned_matrix - inverse_haar_wavelet_transform_col(
        W_low_binary, torch.zeros_like(W_low_binary)
    )

    W_high = haar_wavelet_transform_col_high(W_diff)
    W_high_binary, _ = process_with_double_row_optimal_split(W_high)
    W_haar = inverse_haar_wavelet_transform_col(W_low_binary, W_high_binary)
    W_haar_binary = restore_matrix(W_haar, mask)

    return W_haar_binary
```

Subtracting the ordinary reconstruction from the matrix containing NaNs leaves finite differences only in selected columns. The helper removes the other columns, pairs adjacent **output rows**, then restores zeros in the omitted positions ([utils/mask.py L20–39](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/mask.py#L20-L39), [utils/haar_transform.py L78–110](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_transform.py#L78-L110), [utils/haar_transform.py L133–146](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_transform.py#L133-L146)). This second transform needs even output height. Adding the result leaves the ordinary reconstruction unchanged everywhere else. At a selected position the target of the second fit is the original weight minus the approximation to its fill.

The other OPT command chooses `col-hbraq` ([README.md L23–25](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/README.md#L23-L25)). It separates columns immediately ([haarbinary.py L38–54](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/haarbinary.py#L38-L54), [utils/split_search.py L78–90](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/split_search.py#L78-L90)). The ordinary transform pairs output rows and restores zero in each selected column before subtraction ([utils/haar_search.py L92–113](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/utils/haar_search.py#L92-L113)). Consequently the selected fit now sees the original selected weights. The `row` grouping flag in both commands controls threshold selection and does not force the same transform direction.

## 6. Follow the error past the block boundary

**Paper.** Lines 11–12 of [Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/e1b45fc5715c2b2ba878ea744b5ef267-Paper-Conference.pdf#page=5) update later blocks. The code resolves the division in the displayed update one column at a time.

[bigptq.py L125–139](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L125-L139)

```python
                Losses1 = torch.zeros_like(W1)
                Hinv1 = Hinv[col_st:col_ed, col_st:col_ed]
                Q1 = self.braq_quantizer.quantize(W1, mask[1], mask[0])

                for i in range(n_cols):
                    w = W1[:, i]
                    d = Hinv1[i, i]

                    q = torch.zeros_like(w)
                    q = Q1[:, i]

                    Losses1[:, i] = (w - q) ** 2 / d**2

                    err1 = (w - q) / d
                    Err1[:, i] = err1
```

[bigptq.py L141–144](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L141-L144)

```python
                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2

                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

The entire reconstruction $Q_B$ exists before the loop. For $j$ in the block, $E_{:j}=(W_{:j}-Q_{:j})/U_{jj}$. No later column inside that block is refitted during this loop. Only the remaining suffix $R$ changes through $W_R\leftarrow W_R-E_B U_{B,R}$. That update can change the saliency ranking when the next block begins.

**Storage boundary.** The reconstructed dense tensor is reshaped and cast back to the layer dtype ([bigptq.py L158–162](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/bigptq.py#L158-L162)). The example omits the optional save path. When enabled, the driver uses the ordinary pretrained-model writer ([run.py L279–286](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L279-L286), [run.py L332–337](https://github.com/Yeyke/HBLLM/blob/0134c29c182534239bac98aaf76f7d6b6edbc5e6/run.py#L332-L337)). This path establishes the numerical reconstruction used by the next layer. It does not establish a packed layout for signs, thresholds, group means and selected-column indices or a kernel that consumes such a layout.
