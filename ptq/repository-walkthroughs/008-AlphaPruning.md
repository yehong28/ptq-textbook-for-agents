# AlphaPruning | How a spectrum sets a block’s removal budget

**Haiquan Lu, Yefan Zhou, Shiwei Liu, Zhangyang Wang, Michael W. Mahoney and Yaoqing Yang.** *AlphaPruning: Using Heavy-Tailed Self Regularization Theory for Improved Layer-wise Pruning of Large Language Models*, NeurIPS 2024. [Conference paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf) · [Pinned repository](https://github.com/haiquanlu/AlphaPruning/tree/5f0e9845549ec8ee6dc395f1410566f26cc9e54e)

AlphaPruning allocates a fixed pruning budget across transformer blocks. The pretrained weights supply one estimate of the power-law exponent for each matrix. Blocks with smaller mean exponents retain more weights. In the Llama 2 example, Wanda then uses calibration activations to decide **which** weights to remove within each row. This separates a weight-only allocation from a data-dependent mask.

**Execution path.** This reading follows the middle command in `scripts/llama2_7b.sh` at `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`, checkout `ptq/codebases/git-clones/haiquanlu/AlphaPruning/5f0e9845549ec8ee6dc395f1410566f26cc9e54e`. The checkout already contains the selected spectral cache. Steps 3 and 4 trace the alternative computation on a cache miss so the definition of the estimator can be compared with the paper. They do not establish how the checked-in values were generated.

## 1. Resolve the Llama 2 and Wanda invocation

**Main body.** Figure 1 ([p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=2)) separates spectral estimation, allocation and pruning. Sections 4.1–4.2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=6)) include Llama 2, Wanda and a target of 70% sparsity. The choice of pruning rule affects how the budget is spent within each block.

**Released code.** [scripts/llama2_7b.sh, L3–L9](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/scripts/llama2_7b.sh#L3-L9) · [scripts/llama2_7b.sh, L25–L38](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/scripts/llama2_7b.sh#L25-L38) · [README.md, L26–L40](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/README.md#L26-L40)

[scripts/llama2_7b.sh, L12–L22](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/scripts/llama2_7b.sh#L12-L22) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```bash
run_python_command () {
    python  main.py \
    --model $model \
    --cache_dir llm_weights/ \
    --prune_method $1 \
    --sparsity_ratio $sparsity_ratio \
    --save $3 \
    --ww_metric alpha_peak \
    --ww_metric_cache ./data/llama2-7b-hf/ \
    --epsilon $2
}
```

[scripts/llama2_7b.sh, L30–L32](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/scripts/llama2_7b.sh#L30-L32) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```bash
# llama2-7b with wanda pruning method
echo "Running with wanda pruning method"
run_python_command "wanda_ww" 0.3 "results/llama2_7b/"
```

**Comparison.** The invocation sets `meta-llama/Llama-2-7b-hf`, `wanda_ww`, target $S=0.7$, `alpha_peak`, `epsilon=0.3` and a results directory. The surrounding magnitude and SparseGPT calls each launch a fresh Python process. They do not operate on this command’s pruned weights. The parser supplies seed 0, 128 samples, unstructured pruning, block-wise allocation and WikiText evaluation. It leaves `use_variant`, zero-shot evaluation and model export disabled. [main.py, L27–L51](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L27-L51)

## 2. Decide whether to estimate any exponents

**Main body.** Section 3.2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=5)) assigns a PL Alpha Hill value to each dense weight matrix. Once computed, the statistic depends only on those weights and the estimator.

**Released code.**

[main.py, L53–L56](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L53-L56) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
    # get the layerwise metric values of the model
    if "ww" in args.prune_method and not os.path.exists(f"{args.ww_metric_cache}/{args.ww_metric}.npy"):
        metric_values = get_esd_metrics(args.model, args.ww_metric, args.cache_dir)
        np.save(f"{args.ww_metric_cache}/{args.ww_metric}.npy", metric_values)
```

[lib/prune.py, L164–L170](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L164-L170) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
    layer_num_in_block = int(len(prunables) / len(blocks))

    metrics = np.load(f"{args.ww_metric_cache}/{args.ww_metric}.npy")
    
    if args.mapping_type == 'block_wise':
        block_metrics = [np.mean(metrics[i:i+layer_num_in_block]) for i in range(0, len(metrics), layer_num_in_block)]
        metrics = [i for i in block_metrics for j in range(layer_num_in_block)]
```

**Comparison.** The method name contains `ww`. The release checks the metric file’s existence before it constructs the model used for pruning. For this command, [the checked-in array](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/data/llama2-7b-hf/alpha_peak.npy) is a 224-element little-endian float64 vector, Git blob `ee2fcac569910db7d41cb1dc3094768dd45f9b7e`. A run from the checkout root with that file in place skips the estimator and loads these values in their saved order. The array has no module names or checkpoint identifier. The loader assumes the same matrix order as the recursive traversal. A changed checkpoint can silently reuse an older allocation.

## 3. On a cache miss, construct the spectrum of each linear

**Main body.** Section 2.1, Eq. (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=3)), orients $W$ to have at least as many rows as columns and defines the empirical spectral density by the eigenvalues of $W^\top W$. The block is the unit of allocation, but the individual matrix is the unit of spectral estimation. Section 3.1 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=4)) explains the authors’ assumption that heavier-tailed spectra identify layers worth protecting.

**Released code.** [lib/esd_utils.py, L9–L28](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L9-L28) · [lib/esd_utils.py, L30–L42](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L30-L42) · [lib/esd_utils.py, L69–L76](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L69-L76) · [lib/esd_utils.py, L101–L109](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L101-L109)

[lib/esd_utils.py, L110–L115](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L110-L115) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
            matrix = matrix.to(torch.float32)
            eigs = torch.square(torch.linalg.svdvals(matrix).flatten())
            # ascending order 
            eigs, _ = torch.sort(eigs, descending=False)
            spectral_norm = eigs[-1].item()
            fnorm = torch.sum(eigs).item()
```

**Comparison.** The miss path loads a separate model in FP16 on CPU, selects the decoder blocks and sends `alpha_peak` to `net_esd_estimator` with `fix_fingers='xmin_peak'`. The direct routine handles the selected metric. The generic WeightWatcher analysis is a different branch. Each linear’s stored weights are cloned and converted to FP32 before the SVD. Squared singular values yield the eigenvalues of the smaller Gram matrix for rectangular weights, equivalent to the orientation in Eq. (1). A wide matrix therefore contributes no extra structural zero eigenvalues from forming the larger Gram. The default `filter_zeros=False` still retains any genuinely zero singular values in the returned list. A zero would make the log histogram’s lower endpoint nonfinite. [lib/esd_utils.py, L117–L127](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L117-L127)

## 4. On a cache miss, inspect the actual tail threshold and count

**Main body.** Section 3.2, Eqs. (2)–(3) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=5)), models a tail density proportional to $\lambda^{-\alpha}$. For ascending eigenvalues, the printed formula divides $k$ by the sum of log ratios for the $k$ observations above the cutoff $\lambda_{n-k}$, then adds one. Fix-finger aligns the cutoff with the spectral peak.

**Released code.** [lib/esd_utils.py, L138–L158](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L138-L158)

[lib/esd_utils.py, L141–L150](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L141-L150) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
                if fix_fingers == 'xmin_peak':
                    hist_nz_eigs = torch.log10(nz_eigs)
                    min_e, max_e = hist_nz_eigs.min(), hist_nz_eigs.max()
                    counts = torch.histc(hist_nz_eigs, bins, min=min_e, max=max_e)
                    boundaries = torch.linspace(min_e, max_e, bins + 1)
                    h = counts, boundaries
                    ih = torch.argmax(h[0])  # 
                    xmin2 = 10 ** h[1][ih]
                    xmin_min = torch.log10(0.95 * xmin2)
                    xmin_max = 1.5 * xmin2
```

[lib/esd_utils.py, L159–L170](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L159-L170) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
                    n = float(N - i)
                    seq = torch.arange(n)
                    alpha = 1 + n / (torch.sum(log_nz_eigs[i:]) - n * log_nz_eigs[i])
                    alphas[i] = alpha
                    if alpha > 1:
                        Ds[i] = torch.max(torch.abs(
                            1 - (nz_eigs[i:] / xmin) ** (-alpha + 1) - seq / n     
                        ))

                min_D_index = torch.argmin(Ds)
                final_alpha = alphas[min_D_index]
                final_D = Ds[min_D_index]
```

**Comparison.** The implementation uses 100 equal-width bins in $\log_{10}\lambda$, then exponentiates the left edge of the most populated bin. Call that result $a$. It scans observed eigenvalues, excluding the largest candidate, and minimizes the maximum absolute difference between a fitted CDF and the empirical ranks `seq / n`. Thus the peak restricts a search. It need not be the final cutoff.

Two details can move the estimate.

- **Units of the lower endpoint.** The comparison at lines 152–157 uses raw `xmin` against $\log_{10}(0.95a)$ and $1.5a$. For $a=0.1$ the lower bound is negative, so it admits every positive eigenvalue below the peak. It does not enforce a lower bound of $0.095$.
- **The observation at the cutoff.** At zero-based index $i$, `n = N - i` includes the cutoff in the numerator. The first log ratio is zero. For a fixed cutoff with $k=N-i-1$ larger observations, the code’s numerator is $k+1$ where Eq. (3) has $k$. The denominator is unchanged in exact arithmetic. For a positive log sum $D$, the difference at that cutoff is $1/D$.

The returned array uses the selected exponent per matrix. The fit distances and module names assembled inside the estimator are left out of the cache. These source-level differences matter when recomputing scores. Without the producing run they cannot explain a particular cached value. [lib/esd_utils.py, L172–L184](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L172-L184) · [lib/esd_utils.py, L35–L39](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/esd_utils.py#L35-L39)

## 5. Convert block estimates to parameter-weighted sparsities

**Main body.** Section 3.3, Eq. (4) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=5)), first averages matrix scores within each block, maps those means into a prescribed interval, then scales them so the weighted average meets $S$. **Appendix F** ([p. 21](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=21)) writes the endpoints as $1-\tau,1+\tau$. **Appendix G**, Table 8 ([p. 23](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=23)), gives $\tau=0.3$ for this model and pruning rule.

**Released code.** [main.py, L60–L76](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L60-L76) · [main.py, L88–L97](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L88-L97) · [lib/prune.py, L16–L36](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L16-L36) · [lib/prune.py, L152–L175](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L152-L175)

[lib/prune.py, L415–L421](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L415-L421) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
def prune_wanda_ww(args, model, tokenizer, device=torch.device("cuda:0"), prune_n=0, prune_m=0):
    s1 = 1.0 - args.epsilon
    s2 = 1.0 + args.epsilon

    all_layer_ratio = ww_sparsity(args, model, device, s1, s2)
    # wanda pruning
    prune_wanda(args, model, tokenizer, device, ratios=all_layer_ratio)
```

[lib/prune.py, L177–L187](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L177-L187) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
    # linear mapping
    max = torch.max(scores)
    min = torch.min(scores)
    
    layerwise_pruning_ratios = (((scores - min) / (max - min)) * (s2 - s1) + s1)
    scaler = torch.sum(prunables) * args.sparsity_ratio / (torch.sum(prunables * layerwise_pruning_ratios))  
    layerwise_pruning_ratios = layerwise_pruning_ratios * scaler
    layerwise_pruning_ratios = layerwise_pruning_ratios.cpu().numpy().tolist()
    
    print(layerwise_pruning_ratios)
    return layerwise_pruning_ratios
```

**Comparison.** The pruning model is a fresh FP16 load using automatic device placement, sequence length 2,048, evaluation mode and the slow tokenizer. The function enumerates exact `nn.Linear` descendants within the decoder blocks. It divides the number of matrices by the number of blocks, assumes a constant count per block, and repeats each consecutive group’s unweighted mean for every matrix in that group. This average gives each matrix one vote. Parameter counts enter only when rescaling the global budget. [main.py, L12–L22](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L12-L22)

For block score $q_b$, let $u_b=0.7+0.6(q_b-q_{\min})/(q_{\max}-q_{\min})$. A matrix $j$ with $d_j$ parameters in block $b(j)$ receives the removal fraction

$$
r_j=\frac{S\sum_j d_j}{\sum_j d_j u_{b(j)}}\,u_{b(j)}.
$$

The implementation uses the left-hand side of the paper’s parameter-count constraint as the number to **remove**. The sentence following Eq. (4) calls it the number remaining. The mask in Step 7 resolves the wording. The code supplies no constant-score fallback and no clipping to $[0,1]$. The interval $[0.7,1.3]$ precedes normalization.

**Independent arithmetic on the supplied cache.** Grouping the 224 entries into 32 blocks of seven and assuming equal total block sizes, the smallest block mean is about 2.13563 at zero-based block 0. The largest is about 4.33394 at block 20. The unscaled $u_b$ average is 1.060903. Thus the continuous removal fractions range from $0.7^2/1.060903\approx46.19\%$ to $0.7(1.3)/1.060903\approx85.78\%$. This is a check of the budget arithmetic under the stated grouping, before integer row lengths or pre-existing zeros enter.

## 6. Prepare the activations for the within-row decision

**Main body.** Sections 3.4 and 4.1 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=5), [p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=6)) assign within-layer selection to the chosen pruning algorithm. The PL exponent does not depend on calibration tokens. Wanda’s within-layer score does.

**Released code.** [lib/prune.py, L217–L240](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L217-L240) · [lib/data.py, L41–L53](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/data.py#L41-L53) · [lib/data.py, L72–L77](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/data.py#L72-L77)

[lib/data.py, L54–L64](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/data.py#L54-L64) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
```

[lib/prune.py, L86–L91](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L86-L91) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError
```

**Comparison.** With the KV cache disabled, the loader uses Python’s random generator seeded with 0. It repeatedly draws a document from the first English C4 training shard until the token count exceeds 2,048. Each selected document supplies a random 2,048-token span. The loader also prepares labels and a validation stream. Pruning uses only the sampled input IDs. A temporary replacement for decoder block zero intercepts its inputs, then raises `ValueError` to end the forward early. The capture buffer has a hard-coded 128 slots, which agrees with this invocation. The final captured attention mask and position IDs are reused across all fixed-length windows. [lib/prune.py, L70–L105](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L70-L105)

## 7. Select the exact row masks with Wanda

**Main body.** The intra-layer pruning distinction in §3.4 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=5)) permits several rules at the same allocation. With Wanda the issue is which individual weights carry a large input-weighted magnitude.

**Released code.** [lib/prune.py, L242–L270](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L242-L270) · [lib/layerwrapper.py, L10–L29](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/layerwrapper.py#L10-L29)

[lib/layerwrapper.py, L31–L35](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/layerwrapper.py#L31-L35) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples
```

[lib/prune.py, L272–L276](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L272-L276) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
```

[lib/prune.py, L305–L311](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L305-L311) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*ratios[k])]
                    k+=1
                    W_mask.scatter_(1, indices, True)
#             print ("W_mask",W_mask)
            subset[name].weight.data[W_mask] = 0  ## set weights to zero 
```

**Comparison.** Hooks on all linears in a block receive their actual input activations. Each wrapper flattens batch and token axes, computes an FP32 squared norm per input channel and keeps a running average over sequences. For $B$ sampled windows the score for weight $w_{rc}$ is

$$
M_{rc}=|w_{rc}|\sqrt{\frac{1}{B}\sum_{b=1}^{B}\sum_t x_{btc}^2}.
$$

The denominator counts windows, not individual tokens. Its common square-root factor leaves within-row ordering unchanged. All hooks are removed before masking. In this unstructured path `torch.sort(..., stable=True)` ranks by increasing score, preserving original column order on ties. The first $\lfloor d_{\mathrm{in}}r_j\rfloor$ indices in every output row receive zero. The matrix counter `k` advances once per matrix. Here `d_in` counts input columns, whereas $d_j$ in Step 5 counts all matrix entries. [lib/prune.py, L277–L287](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L277-L287)

The budget is exact for the real-valued fractions, up to numeric precision. Truncating the count independently in every row can leave fewer mask entries than requested. There is no redistribution of the fractional remainder. Existing zeros can also make the count of zeros differ from the number of newly removed nonzero weights. The separate `use_variant` branch searches a cumulative score threshold and does not execute here. [lib/prune.py, L286–L305](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L286-L305)

## 8. Replay the edited block and evaluate the stored weights

**Main body.** Section 4.1 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=6)) describes a held-out WikiText validation set. Section 4.3 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=8), [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=9)) discusses separate follow-on experiments. The basic allocator needs no spectral data during inference.

**Released code.** [lib/prune.py, L38–L68](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L38-L68) · [main.py, L99–L114](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L99-L114) · [lib/data.py, L18–L27](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/data.py#L18-L27) · [lib/eval.py, L15–L31](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/eval.py#L15-L31)

[lib/prune.py, L313–L322](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L313-L322) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        for j in range(args.nsamples):
            with torch.no_grad():
                if "OPT" in model.__class__.__name__:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

    model.config.use_cache = use_cache 
    torch.cuda.empty_cache()
```

[lib/eval.py, L57–L66](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/eval.py#L57-L66) · commit `5f0e9845549ec8ee6dc395f1410566f26cc9e54e`

```python
        # Prepare inputs and move to device
        inputs = testenc[:,(i * model.seqlen):(j * model.seqlen)].to(device)
        inputs = inputs.reshape(j-i, model.seqlen)

        # Forward pass through the model
        lm_logits = model(inputs).logits

        # Shift logits and labels for next token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]
```

**Comparison.** After modifying all linears in one block, the code runs the block again on its original input buffer and swaps input and output buffers. Later Wanda scores reflect upstream pruning. The spectral allocation remains fixed. The code restores the cache setting, then counts the fraction of entries equal to zero across decoder linear weights only. The embedding table, normalization weights and vocabulary head are outside that denominator.

The evaluation path explicitly loads the WikiText-2 raw **test** split. That differs from the validation label in §4.1. It joins the texts with blank lines, uses full consecutive 2,048-token windows one at a time and compares each logit with the next token inside that window. The model call reads ordinary FP16 matrices with zeros written into their existing storage. No masks or exponent array are passed to the forward call. [lib/eval.py, L36–L79](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/eval.py#L36-L79)

The shell command’s `--save` writes a text report. A separate `--save_model` branch would save the modified model and tokenizer via `save_pretrained`. This command neither invokes that branch nor reloads a sparse checkpoint. The README’s ONNX export and DeepSparse workflow require additional steps. [main.py, L130–L136](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L130-L136) · [README.md, L58–L73](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/README.md#L58-L73)

## What carries over to quantization?

The main paper mentions mixed precision in §4.3 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=9)). **Appendix I.7** ([p. 27](https://proceedings.neurips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=27)) allocates higher precision to heavier-tailed layers. The direction agrees with preserving more weights when the fitted exponent is lower. The release’s LLM dispatcher calls magnitude, Wanda or SparseGPT pruning with either uniform or spectral budgets. Those branches supply no discrete bit allocator, quantizer, packing layout or mixed-precision reload path. A continuous removal fraction does not determine the bit assignment. The quantization comparison remains unverified. [main.py, L76–L97](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/main.py#L76-L97) · [lib/prune.py, L406–L429](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/lib/prune.py#L406-L429)

## Source coverage and limits

The comparison uses the NeurIPS manuscript’s Figure 1, §§2.1–3.4 and configuration passages in §§4.1–4.3, with the appendix material marked separately. The source reading covers the selected shell invocation, metric cache and alternative estimator, allocation, calibration, mask, replay, evaluator and save gate. All source excerpts are literal lines at the pinned commit. The independent arithmetic uses the checked-in numeric cache only. The original dense checkpoint, cache provenance, token samples, runtime libraries and trained model outputs remain unverified. [Installation assumptions](https://github.com/haiquanlu/AlphaPruning/blob/5f0e9845549ec8ee6dc395f1410566f26cc9e54e/INSTALL.md#L7-L14)
