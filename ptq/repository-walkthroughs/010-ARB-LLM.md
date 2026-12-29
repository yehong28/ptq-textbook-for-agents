# ARB-LLM | What is fitted before the next block changes?

**Zhiteng Li, Xianglong Yan, Tianao Zhang, Haotong Qin, Dong Xie, Jiang Tian, Zhongchao Shi, Linghe Kong, Yulun Zhang and Xiaokang Yang.** *ARB-LLM: Alternating Refined Binarizations for Large Language Models*, ICLR 2025. [Conference manuscript](https://openreview.net/pdf?id=ZU8OdDLTts) · [Local extracted text](https://openreview.net/pdf?id=ZU8OdDLTts) · [Pinned source tree](https://github.com/ZHITENGLI/ARB-LLM/tree/55701970b9d881238b45bdf3cc6daf0a96a89f7e)

ARB-LLM takes a pretrained decoder and calibration sequences. It represents most weights by one sign and selected weights by two signed terms. The first problem is to decide which entries share parameters. The second is to fit their signs, scales and any offsets. ARB-X fits continuous parameters using calibration activations. ARB-RC fits separate row and column scales using weight error. Both use activations to decide where to spend the extra sign and how to correct later blocks.

**Execution path.** The two Llama 2 7B examples in the README use the same launcher, calibration data, block width and grouping options. The method name chooses the final solver. The checkout is `ptq/codebases/git-clones/ZHITENGLI/ARB-LLM/55701970b9d881238b45bdf3cc6daf0a96a89f7e` at commit `55701970b9d881238b45bdf3cc6daf0a96a89f7e`. Source links and literal excerpts refer to that revision.

**Notation.** A projection's weight has output rows and input columns. $W$ denotes its working value after any earlier corrections, $Q$ the current reconstruction, $M$ a mask and $B$ a matrix of signs. The inner solver works on a block of $k=128$ input columns. For a row, $m$ denotes its mask, $w=m\odot W_{i,:}$ its masked values and $b=m\odot B_{i,:}$ its masked signs, written as vectors.

## 1. Select the calibration and grouping recipe

**Main body.** [§3, p. 3](https://openreview.net/pdf?id=ZU8OdDLTts#page=3) combines a column and group bitmap with either of two extensions to alternating binarization. [§4.1, p. 7](https://openreview.net/pdf?id=ZU8OdDLTts#page=7) specifies 128 C4 samples and 15 iterations.

**Released code.**

[README.md, L69–L69](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/README.md#L69-L69)

```bash
  python3 run_arb.py meta-llama/llama-2-7b-hf c4 arb-x --blocksize 128 --salient_metric hessian --device "cuda:0" --save --num_p 1 --order2_group
```

[README.md, L74–L74](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/README.md#L74-L74)

```bash
  python3 run_arb.py meta-llama/llama-2-7b-hf c4 arb-rc --blocksize 128 --salient_metric hessian --device "cuda:0" --save --num_p 1 --order2_group
```

The launcher sets `groupsize = args.blocksize`, so each fit sees one block. The two commands enable the extra split for salient columns and set one threshold per class. GPTQ compensation remains enabled. The filters cover all decoder layers of the selected model and admit every matching module name. The model loader chooses the checkpoint dtype automatically, sets 2,048 positions and enters evaluation mode. [run_arb.py, L45–L55](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L45-L55) · [run_arb.py, L234–L276](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L234-L276) · [run_arb.py, L283–L304](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L283-L304) · [run_arb.py, L321–L351](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L321-L351)

**Comparison.** Both implementations use 128 samples by default. The 15 iterations refer to a loop inside an individual fit. ARB-X has two consecutive loops with that default. The separate search for masks invokes several cheaper fits before either final solver runs.

## 2. Sample windows and collect every projection's inputs

**Main body.** [§3.2, Eq. (9), p. 5](https://openreview.net/pdf?id=ZU8OdDLTts#page=5) summarizes token activations using the uncentered second moment $S=\sum_b X_b^\top X_b$ for token-by-feature $X_b$. [§3.4, pp. 6–7](https://openreview.net/pdf?id=ZU8OdDLTts#page=6) also uses curvature to identify important columns.

**Released code.** A loader cache keyed by dataset, row count, seed, length and model takes precedence. On a miss, the Llama 2 route constructs the slow tokenizer, reads the first C4 training shard and seeds Python's sampler with 0. Each draw rejects documents of length at most 2,048, then samples a start between zero and document length minus 2,049 inclusive. The last possible complete window is excluded. The quantizer consumes the input IDs only. [datautils.py, L17–L32](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/datautils.py#L17-L32) · [datautils.py, L81–L105](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/datautils.py#L81-L105) · [datautils.py, L115–L135](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/datautils.py#L115-L135) · [run_arb.py, L110–L116](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L110-L116)

The launcher disables the KV cache and temporarily replaces block zero with a catcher. It saves the incoming hidden states and a single attention mask, overwritten on each call. For each decoder block, the same first pass collects the inputs of all selected linears. The hooks are removed before any of that block's weights change. [run_arb.py, L65–L69](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L65-L69) · [run_arb.py, L87–L116](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L87-L116) · [run_arb.py, L137–L165](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L137-L165) · [modelutils.py, L8–L16](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/modelutils.py#L8-L16) · [run_arb.py, L167–L191](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L167-L191)

[bigptq_arb.py, L58–L71](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L58-L71)

```python
        if self.method == 'arb-x':
            self.inp.append(inp)
            
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(
            self.layer, transformers.Conv1D
        ):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

**Comparison.** The running update gives $H=(2/B_{\rm seq})\sum_b X_b^\top X_b$ after $B_{\rm seq}$ sequences. It counts sequences even though the matrix product includes every token. ARB-X additionally retains the original activations, concatenates them and forms an FP32 block moment by averaging over sequences. Its $S$ is the paper's sum divided by $B_{\rm seq}$. A common positive factor cancels in the unregularized ratios of Eq. (11). ARB-RC sets `S = None` but keeps $H$. [bigptq_arb.py, L104–L119](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L104-L119)

## 3. Identify the matrix used in the salience denominator

**Main body.** [§3.4, pp. 6–7](https://openreview.net/pdf?id=ZU8OdDLTts#page=6) writes a weight sensitivity of $W_{ij}^2/([H^{-1}]_{jj})^2$ and selects entire columns.

**Released code.** The working weights are converted to FP32. Zero-diagonal columns are set to zero and their diagonal entries to one. The solver then adds 1% of the updated mean diagonal.

[bigptq_arb.py, L96–L102](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L96-L102)

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

[bigptq_arb.py, L129–L130](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L129-L130)

```python
            mask = torch.zeros_like(W[:, st:ed], dtype=torch.bool).unsqueeze(0).repeat_interleave(num_mask, dim=0)
            mask_list = structural_guassian_distribution_multip_alternating_group_x(W[:, st:ed], H[st:ed, st:ed], self.salient_metric, 50, num_p, S, self.method, self.order2_group)
```

[utils/structure_arb.py, L10–L12](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/structure_arb.py#L10-L12)

```python
def structural_guassian_distribution_multip_alternating_group_x(tmp, H=None, metric="magnitude", up_lim=30, num_p=1, inp=None, method='arb', order2_group=False):
    if metric == "hessian":
        target_weights = tmp ** 2 / (torch.diag(H).reshape((1, -1))) ** 2
```

**Comparison.** The object named `H` at the call site is already the upper Cholesky factor $U$ of the inverse damped Hessian, with $U^\top U=H_{\rm damp}^{-1}$. Thus the actual score is $D_{ij}=W_{ij}^2/U_{jj}^2$. In general $[H_{\rm damp}^{-1}]_{jj}=\sum_{i\leq j}U_{ij}^2$. Even a diagonal matrix can change the ranking. For inverse diagonal $(1,4)$ and squared weights $(1,8)$, the printed scores are $(1,0.5)$ while the factor-based scores are $(1,2)$. This arithmetic uses the same inverse on both sides to isolate the choice of denominator. [bigptq_arb.py, L80–L92](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L80-L92) · [run_arb.py, L253–L258](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L253-L258)

## 4. Search over counts of salient columns

**Main body.** [§3.4, Fig. 5 and Eq. (14), p. 7](https://openreview.net/pdf?id=ZU8OdDLTts#page=7) distinguish the salient columns, where the representation has two sign terms, from the rest, where it has one.

**Released code.** Both searches receive the sensitivity matrix $D$ as `origin_matrix`. They rank columns by its absolute column sums. The caller passes `up_lim=50`. Each candidate count from 1 through 49 creates a column mask whose rows are identical. [utils/structure_arb.py, L18–L26](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/structure_arb.py#L18-L26) · [utils/autosearch_arb.py, L221–L244](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L221-L244) · [utils/autosearch_arb.py, L342–L365](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L342-L365)

[utils/autosearch_arb.py, L350–L358](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L350-L358)

```python
    # search for the optimal split for the first group, high order=2,, structured search
    _, top_braq_2_columns = torch.topk(true_counts, up_lim)
    for i in range(1, up_lim):
        mask3 = torch.full((origin_matrix.shape[0], origin_matrix.shape[1]), False).to(origin_matrix.device)
        mask3[:, top_braq_2_columns[:i]] = True
        group3 = high_order_residual(origin_matrix, mask3, order=2)   # for fair comparison and accelerate
        group4 = high_order_residual(origin_matrix, ~mask3, order=2)   # for fair comparison and accelerate

        quantize_error_0 = error_computing(origin_matrix, group4+group3)
```

**Comparison.** The search temporarily fits **two** residual terms on each side of the partition and measures mean squared reconstruction error on the score matrix. Each term subtracts the preceding fit, centers the selected residuals by row and scales their signs by the mean absolute centered residual. The first strictly better candidate wins. A new `topk` call recreates the winner's mask, so equal column totals need consistent tie handling. This procedure estimates a useful split before the one-term budget is applied to ordinary columns. It also requires at least 50 columns in every searched block. [binary_arb.py, L16–L37](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L16-L37) · [utils/autosearch_arb.py, L10–L12](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L10-L12) · [utils/autosearch_arb.py, L247–L251](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L247-L251) · [utils/autosearch_arb.py, L363–L372](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L363-L372)

## 5. Split each class again and restore the signed weights for fitting

**Main body.** [§3.4, Eq. (14), p. 7](https://openreview.net/pdf?id=ZU8OdDLTts#page=7) intersects a group bitmap with each of the two column masks. Both classes can consequently have a sparse and a concentrated group.

**Released code.**

[utils/mask.py, L7–L18](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/mask.py#L7-L18)

```python
def generate_structural_mask(origin_matrix, mask3, braq1_border):
    mask1_2 = ~mask3

    binary_group = torch.abs(origin_matrix*mask1_2)

    mask2 = binary_group >= braq1_border
    mask1 = binary_group < braq1_border

    mask1 = mask1 * mask1_2
    mask2 = mask2 * mask1_2

    return mask1, mask2
```

Each class searches 81 percentiles from 10% through 90%. Equality goes to the upper group. The salient search excludes zeros from its flattened candidates. The ordinary search includes zeros, including the positions suppressed by the column mask. With `--num_p 1`, the returned masks are salient high, salient low, ordinary high and ordinary low. Their orders are $(2,2,1,1)$. [utils/autosearch_arb.py, L257–L296](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L257-L296) · [utils/autosearch_arb.py, L301–L340](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L301-L340) · [utils/autosearch_arb.py, L378–L417](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L378-L417) · [utils/autosearch_arb.py, L422–L463](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L422-L463) · [bigptq_arb.py, L123–L132](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L123-L132)

The salient split uses two-term trial fits and squared score error for both variants. Ordinary candidates use one-term trial fits. ARB-RC scores them by mean squared score error, whereas ARB-X uses the contraction of the trial residual's column Gram matrix with $S$, divided by the fixed constant $2048\times4096\times128$. This denominator is common to the candidates. ARB-X includes the unsplit salient approximation `group3` in that calculation, so cross-column terms in $S$ can affect the winning ordinary mask. [utils/autosearch_arb.py, L8–L18](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L8-L18) · [utils/autosearch_arb.py, L247–L251](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L247-L251) · [utils/autosearch_arb.py, L313–L325](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L313-L325) · [utils/autosearch_arb.py, L434–L447](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/utils/autosearch_arb.py#L434-L447)

[bigptq_arb.py, L159–L162](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L159-L162)

```python
                q_part_groups = []

                for i in range(mask.shape[0]):
                    q_part_groups.append(self.braq_quantizer.quantize(W1, mask[i], order=orders[i], S=S))
```

**Comparison.** These are thresholds on sensitivity, which depends on both magnitude and column curvature. The final solver gets the signed, possibly compensated weight block `W1`. It does not reuse the search's fitted values. The dispatcher chooses the first- or second-order routine independently for every mask. [bigptq_arb.py, L150–L156](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L150-L156) · [binary_arb.py, L456–L471](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L456-L471)

## 6. Initialize signs and remove the residual mean

**Main body.** [§3.1, Eqs. (1)–(4), p. 4](https://openreview.net/pdf?id=ZU8OdDLTts#page=4) fits a row offset $\mu$, sign vector $b$ and scale $\alpha$. [Algorithm 1, p. 5](https://openreview.net/pdf?id=ZU8OdDLTts#page=5) then updates the offset, scale and signs, in that order.

**Released code.** The ordinary ARB-X routine initializes by replacing unselected entries with NaNs for the mean reductions. It centers the row on its selected mean, takes the mean absolute deviation as the scale and copies the centered signs before scaling. Empty-row reductions that produce a NaN receive zero. [binary_arb.py, L122–L147](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L122-L147)

[binary_arb.py, L149–L161](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L149-L161)

```python
    for k in range(iter):
        # 1. Fix alpha and B, update mean
        residual = new_matrix - sum_order_alternating
        masked_x_tensor = torch.where(mask, residual, torch.tensor(float('nan')))
        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(torch.isnan(mean_tensor_all), torch.zeros_like(mean_tensor_all), mean_tensor_all)
        refine_mean += mean_tensor_all.clone()
        
        # 2. Fix mean and B, update alpha
        new_alpha = 1. / (torch.sum(new_binary * mask * new_binary * mask, dim=1) + 1e-8) * torch.sum(new_binary * mask * (new_matrix - refine_mean[:, None] * mask), dim=1)
        
        # 3. Fix mean and alpha, update B
        new_binary = torch.sign(new_matrix - refine_mean[:, None] * mask)
```

**Comparison.** Each of the 15 weight-error updates adds the selected residual mean, then computes $\alpha=b^\top(w-\mu m)/(b^\top b+10^{-8})$ using the old signs. Only then does it refresh signs and reconstruct. The sums run across input columns, yielding one value per output row, as in the `refine alpha` routine in Algorithm 1. The use of `nanmean` makes the divisor the selected count. At a zero centered value, `torch.sign` gives zero, an edge case outside the paper's two-symbol sign set. A packed representation would need an explicit convention for that case. [binary_arb.py, L163–L169](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L163-L169)

## 7. Fit two signs for the salient ARB-X entries

**Main body.** [§3.1, Eqs. (6)–(8), p. 5](https://openreview.net/pdf?id=ZU8OdDLTts#page=5) represents each selected value as $\mu+\alpha_1 b_1+\alpha_2 b_2$. The scale updates are sequential. The nearest of the four signed sums determines both new signs.

**Released code.** The initialization fits the first signed term, then a second term to its residual, accumulating the two offsets. Each weight-error iteration corrects the shared mean, refits the first scale with the second term removed, then refits the second scale with the new first term removed. [binary_arb.py, L354–L379](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L354-L379) · [binary_arb.py, L381–L395](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L381-L395)

[binary_arb.py, L397–L406](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L397-L406)

```python
        new_matrix_expanded = (new_matrix - refine_mean[:, None] * mask).unsqueeze(-1)
        v = torch.stack([-alpha_list[0] - alpha_list[1], -alpha_list[0] + alpha_list[1], 
                    alpha_list[0] - alpha_list[1], alpha_list[0] + alpha_list[1]], dim=1).unsqueeze(1)

        min_indices = torch.argmin(torch.abs(new_matrix_expanded - v), dim=-1)

        binary_list[0] = torch.ones_like(min_indices)
        binary_list[0][(min_indices == 0) | (min_indices == 1)] = -1
        binary_list[1] = torch.ones_like(min_indices)
        binary_list[1][(min_indices == 0) | (min_indices == 2)] = -1 
```

**Comparison.** The implementation enumerates all four values. The minimizer of scalar absolute error is also a minimizer of its square. The first matching index resolves ties, in the order $(-,-),(-,+),(+,-),(+,+)$. The code performs 15 such refinements before using calibration covariance. [binary_arb.py, L408–L416](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L408-L416)

## 8. Hold signs fixed for the activation-weighted fit

**Main body.** [§3.2, Eqs. (9) and (11), pp. 5–6](https://openreview.net/pdf?id=ZU8OdDLTts#page=6) use $\mathrm{tr}(RSR^\top)$ and alternate continuous updates with a fixed binary matrix. This phase sees correlations among the selected columns.

**Released code.**

[binary_arb.py, L166–L178](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L166-L178)

```python
    MM = mask[:, :, None] * mask[:, None, :]
    refine_mean_den = torch.sum(S * MM, dim=(1,2), dtype=torch.float32) + 1e-10
    masked_B = new_binary * mask
    new_alpha_den = torch.sum(S * masked_B[:, :, None] * masked_B[:, None, :], dim=(1,2)) + 1e-10
    # diag_S = torch.diag(S)
    for kk in range(iter2):
        # X error update mean
        refine_mean = torch.sum(S * (new_matrix - new_alpha[:, None] * new_binary * mask)[:, :, None] * MM, dim=(1,2)) / refine_mean_den

        # X error update alpha
        new_alpha = torch.sum(S * masked_B[:, :, None] * (new_matrix - refine_mean[:, None] * mask)[:, None, :], dim=(1,2)) / new_alpha_den

    sum_order_alternating = torch.zeros_like(x) + (new_alpha[:, None] * new_binary + refine_mean[:, None]) * mask
```

**Comparison.** In row notation the two updates are
$$
\mu\leftarrow\frac{m^\top S(w-\alpha b)}{m^\top Sm+10^{-10}},\qquad
\alpha\leftarrow\frac{b^\top S(w-\mu m)}{b^\top Sb+10^{-10}}.
$$
The mask replaces the paper's all-ones direction. For two signs, the mean update removes both signed terms. The first scale update removes the second term and the second removes the updated first. Both repeat 15 times with fixed signs. Because each group is solved independently, cross terms between *different* masks are absent from the final fit, even though the earlier ARB-X threshold search can see them. [binary_arb.py, L410–L427](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L410-L427)

## 9. Fit row and column scales in ARB-RC

**Main body.** [§3.3, Eqs. (12)–(13), p. 6](https://openreview.net/pdf?id=ZU8OdDLTts#page=6) omits the mean and represents each selected value as $r_i c_j B_{ij}$. The weight-space objective makes each continuous update a scalar least-squares fit.

**Released code.** Initialization computes a row mean of absolute values over the mask, then a column mean of absolute values after dividing by those row scales. The signs come from the original masked values. With a single term the routine keeps those signs fixed. [binary_arb.py, L253–L279](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L253-L279)

[binary_arb.py, L280–L290](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L280-L290)

```python
    for k in range(iter):        
        # 1-1. Fix mean, alpha column, and B, update alpha row
        alpha_c_B = new_alpha_c[None, :] * new_binary * mask
        new_alpha_r = torch.sum(alpha_c_B * new_matrix, dim=1) / (torch.sum(alpha_c_B * alpha_c_B, dim=1) + 1e-8)
        
        # 1-2. Fix mean, alpha row, and B, update alpha column
        alpha_r_B = new_alpha_r[:, None] * new_binary * mask
        new_alpha_c = torch.sum(alpha_r_B * new_matrix, dim=0) / (torch.sum(alpha_r_B * alpha_r_B, dim=0) + 1e-8)

        # Final refine results
        sum_order_alternating = torch.zeros_like(x) + new_alpha_c[None, :] * new_alpha_r[:, None] * new_binary * mask
```

**Comparison.** Each row update uses its current signed column scales as the design vector. Each column update immediately uses the new row scales. The denominators add $10^{-8}$. The column factors belong to this block and mask. The main body's first-order equation leaves the extension to two terms to the supplement.

For two terms the code initializes sequentially on residuals. Each round fits row and column factors for term one against the residual after removing term two, then fits both factors for term two against the updated residual. The four candidates are now built separately at each position from the two outer products. The nearest candidate supplies both signs, so the signs can change in the two-term ARB-RC path. [binary_arb.py, L183–L209](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L183-L209) · [binary_arb.py, L214–L231](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L214-L231) · [binary_arb.py, L233–L250](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/binary_arb.py#L233-L250)

## 10. Apply the error to later blocks

**Main body.** [§3.4, p. 7](https://openreview.net/pdf?id=ZU8OdDLTts#page=7) adopts block-wise compensation after the bitmap partition. The boundary of the update determines which weights can absorb an earlier error.

**Released code.**

[bigptq_arb.py, L164–L183](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L164-L183)

```python
                for i in range(n_cols):
                    # shape of w: [oc, 1]
                    w = W1[:, i]
                    d = Hinv1[i, i]

                    q = torch.zeros_like(w)
                    for j in range(mask.shape[0]):
                        q += q_part_groups[j][:, i] * mask[j, :, i]

                    Q1[:, i] = q
                    Losses1[:, i] = (w - q) ** 2 / d**2
                    # breakpoint()

                    err1 = (w - q) / d
                    Err1[:, i] = err1

                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2

                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

**Comparison.** All candidate reconstructions are available before column traversal. The loop assembles each decoded column by masking and summing. It stores $E_{:,j}=(W_{:,j}-Q_{:,j})/U_{jj}$. Once the entire block $J$ has been replaced, later columns $K$ receive $W_{:,K}\leftarrow W_{:,K}-E U_{J,K}$. No update modifies `W1` between two columns of the same block. At the next block, both the sensitivity scores and the final fits use the corrected weights.

## 11. Replay the fitted decoder and identify what the checkpoint contains

**Main body.** [§3.4, p. 7](https://openreview.net/pdf?id=ZU8OdDLTts#page=7) specifies bitmap membership and [§4.4, p. 10](https://openreview.net/pdf?id=ZU8OdDLTts#page=10) discusses storage using raw or compressed bitmaps. These describe a logical representation. The storage path determines what the released example actually reads.

**Released code.**

[bigptq_arb.py, L199–L203](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/bigptq_arb.py#L199-L203)

```python
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
```

Each solver writes decoded values back to the existing layer parameter using its previous dtype. After fitting all projections in a decoder block, the launcher replays that block, swaps the input and output buffers and proceeds to the next block. Thus a later decoder block sees earlier binarization, whereas the original hooks for siblings in the same block ran together. [run_arb.py, L181–L194](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L181-L194) · [run_arb.py, L203–L210](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L203-L210)

[run_arb.py, L356–L360](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L356-L360)

```python
    if args.save:
        save_path = os.path.dirname(save_file)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_file)
```

**Comparison.** The launcher calls `save_pretrained` with a directory name ending in `.pt`. Reload uses the model loader on that directory. The traced path stores dense reconstructed parameters. It contains no packer for the signs, scales or bitmap, and supplies no one-bit inference kernel. The in-memory evaluation uses complete 2,048-token windows with caching disabled, runs the decoder layers, applies the final normalization and vocabulary head, and shifts logits and targets by one position. [run_arb.py, L321–L329](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L321-L329) · [run_arb.py, L362–L374](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/run_arb.py#L362-L374) · [eval_ppl_utils.py, L9–L26](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/eval_ppl_utils.py#L9-L26) · [eval_ppl_utils.py, L53–L90](https://github.com/ZHITENGLI/ARB-LLM/blob/55701970b9d881238b45bdf3cc6daf0a96a89f7e/eval_ppl_utils.py#L53-L90)

## Source coverage and remaining gaps

This comparison uses the local ICLR manuscript extraction for the method overview, §§3.1–3.4 and §4.1 on pp. 3–7 and the storage discussion on p. 10. The separately referenced supplement was not verified. Details of two-term ARB-RC, the two ARB-X loops and all threshold searches above come from the released code. The comparison covers the two documented Llama commands. The original environment, cached data, model weights, packed storage and runtime behavior remain unverified. No model or downloaded source code was executed.
