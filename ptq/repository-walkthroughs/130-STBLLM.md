# STBLLM | Does the 4:8 demonstration preserve its pruning mask?

**Peijie Dong, Lujun Li, Yuedong Zhong, Dayou Du, Ruibo Fan, Yuhan Chen, Zhenheng Tang, Qiang Wang, Wei Xue, Yike Guo and Xiaowen Chu.** *STBLLM: Breaking the 1-Bit Barrier with Structured Binary LLMs*, ICLR 2025. [Paper](https://openreview.net/pdf?id=6XUSDvBFkV) · [Archived text](https://openreview.net/pdf?id=6XUSDvBFkV) · [Pinned source](https://github.com/pprp/STBLLM/tree/6fe628759852ffb993ad1113577ef1f118ef9a2c)

The demonstration makes three separate selections. It assigns each decoder block a removal count, selects weights to zero within groups of eight, then partitions 128-column tiles for binary approximation. The final partition covers every entry, including the earlier zeros. Consequently the nominal sparsity, the number of zeros immediately after pruning and the number remaining after binarization can differ.

**Source boundary.** The snapshot is `ptq/codebases/collection/pprp/STBLLM/6fe628759852ffb993ad1113577ef1f118ef9a2c` at commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`. The cited files were checked against the saved Git objects in `tmp/repo-sweep/objects/pprp/STBLLM`. Windows cannot materialize the colon in the [authors' demo log filename](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/logs/stbllm_series/stbllm_wikitext2_si-structure-4%3A8-0.5-wrec_hessian-4mask-billm-160_main.log). The log was read directly from blob `148ad71f05c623330113c256bcb298694e9a405c`. Its observations are attributed to the authors' run.

## 1. Resolve the paper's block loop into the release's passes

**Main body.** Algorithm 1 ([p. 5](https://openreview.net/pdf?id=6XUSDvBFkV#page=5)) presents standardized importance, semi-structured pruning, salient selection, regional binarization and error compensation within a block loop. Section 4.1 ([p. 8](https://openreview.net/pdf?id=6XUSDvBFkV#page=8)) specifies C4 calibration and WikiText-2 evaluation for Tables 2 and 3.

[scripts/run_demo.sh, L24–L31](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/scripts/run_demo.sh#L24-L31) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```bash
CUDA_VISIBLE_DEVICES=${GPUS[0]} python3 run.py ${MODEL_NAME} wikitext2 braq --blocksize 128 \
    --salient_metric hessian \
    --prune_method si_structure \
    --reconstruction \
    --Lamda 2 \
    --Hyper_m 6 \
    --sparsity_ratio ${SPARSITY_RATIO} \
    --sparsity_type ${SPARSITY_TYPE} > $LOG_PATH/stbllm_wikitext2_si-structure-${SPARSITY_TYPE}-${SPARSITY_RATIO}-wrec_hessian-4mask-billm-160_main.log 2>&1
```

The README directs readers to this script for Llama 2 at 4:8 ([README.md, L36–L51](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/README.md#L36-L51)). It sets a machine-local model path, GPU 3, a nominal 0.5 ratio and `4:8` ([scripts/run_demo.sh, L14–L19](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/scripts/run_demo.sh#L14-L19)). It uses **WikiText-2 for calibration**. The Llama loader selects FP16 with 2,048-token sequences, while the parser supplies 128 samples, seed zero, 128-column groups and damping 0.01 ([run.py, L45–L51](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L45-L51), [run.py, L431–L465](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L431-L465)). The loader samples contiguous windows from the training split and tokenizes the test split separately ([datautils.py, L33–L49](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/datautils.py#L33-L49), [datautils.py, L111–L128](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/datautils.py#L111-L128)).

[run.py, L668–L679](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L668-L679) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
            elif 'si_structure' in args.prune_method:
                prune_ria_outlier_structure_special(
                    args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m
                )
            else:
                raise NotImplementedError
        end_time = time.time()
        print('pruning time: ', end_time - start_time)

        print('Begin quantizing ...')
        tick = time.time()
        model = quant_sequential_braqgptq(model, dataloader, device)
```

A positive `sparsity_ratio` enters the pruning branch after parsing the two integers in the sparsity type ([run.py, L600–L612](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L600-L612), [run.py, L632–L644](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L632-L644)). The selected routine first estimates decoder-block outlier rates, then traverses the model again to prune. The binary calibration call starts after both passes. Thus a later layer's pruning statistics include earlier pruning but precede earlier binarization.

## 2. Locate the importance score used for the pruning decision

**Main body.** Section 3.2, Eq. (3) ([p. 6](https://openreview.net/pdf?id=6XUSDvBFkV#page=6)) adds the row- and column-normalized magnitudes, standardizes the resulting values, then multiplies by the corresponding input feature norm. The active source uses the following expression in its first pass.

[utils/prune.py, L1044–L1049](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1044-L1049) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
            W_metric = (
                torch.abs(W) / torch.sum(torch.abs(W), dim=0)
                + torch.abs(W) / torch.sum(torch.abs(W), dim=1).reshape(-1, 1)
            ) * (torch.sqrt(wrapped_layers[name].scaler_row.reshape((1, -1)))) ** args.a

            layer_wmetric.append(W_metric)  # step2
```

A temporary first layer captures hidden states, attention masks and position IDs. Its storage is hardcoded for 128 sequences ([utils/prune.py, L98–L128](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L98-L128)). Input hooks on each block's linears then supply feature statistics before any masks are applied ([utils/prune.py, L1004–L1033](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1004-L1033)). The wrapper flattens tokens and maintains the average sum of squared feature values over sequences ([utils/layerwrapper.py, L70–L102](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/layerwrapper.py#L70-L102)).

The two magnitude fractions match the components of $\mu$ in Eq. (3). The active expression omits mean subtraction and standard deviation scaling. It also raises the square root of `scaler_row` to `args.a`, which defaults to 0.5 ([run.py, L526–L533](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L526-L533)). For $N$ equally shaped sequences, the resulting feature multiplier is $(\sum_t x_{tj}^2/N)^{1/4}$. The same expression recurs during actual pruning ([utils/prune.py, L1254–L1257](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1254-L1257)). A distinct `ria` branch does invoke standardization inside the later salience routine, but this script selects `hessian` there ([utils/structure.py, L17–L31](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/structure.py#L17-L31)).

## 3. Compute the adaptive count and check it against the released log

**Main body.** Section 3.3 ([p. 6](https://openreview.net/pdf?id=6XUSDvBFkV#page=6)) describes assigning a retained fraction using each layer's relative weight L2 norm, with mixed ratios intended to preserve the global target. The code instead concatenates all linear scores in a decoder block and measures the percentage exceeding six times their mean ([utils/prune.py, L29–L42](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L29-L42), [utils/prune.py, L1066–L1075](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1066-L1075)). The factor six comes from `--Hyper_m 6`.

[utils/prune.py, L1083–L1091](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1083-L1091) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
    all_layer_ratio = np.array(all_layer_ratio)
    all_layer_ratio = (all_layer_ratio - all_layer_ratio.min()) * (
        1
        / (all_layer_ratio.max() - all_layer_ratio.min())
        * args.Lamda  # 0.08 by default
    )
    all_layer_ratio = all_layer_ratio - np.mean(all_layer_ratio)

    all_layer_ratio = np.round(all_layer_ratio)
```

[utils/prune.py, L1094–L1098](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1094-L1098) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
    for i in range(len(all_layer_ratio)):
        if all_layer_ratio[i] == 1.0:
            all_layer_ratio[i] = 2.0

    all_layer_ratio = prune_n - all_layer_ratio
```

With `Lamda=2` the min–max adjustment spans two before centering. After rounding, positive one is remapped to two. Subtracting that adjustment from four gives **how many entries to remove** from each eight. The rounding and remapping need not preserve the original mean. There is also no fallback here if all outlier rates coincide.

The [logged allocation](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/logs/stbllm_series/stbllm_wikitext2_si-structure-4%3A8-0.5-wrec_hessian-4mask-billm-160_main.log#L278) at lines 278–279 of the Git blob yields the following counts.

| Decoder layers, zero-based | Number of layers | Removed per eight | Retained per eight |
|---|---:|---:|---:|
| 0–3 and 6 | 5 | 2 | 6 |
| 4–5, 7–26 and 31 | 23 | 4 | 4 |
| 27–30 | 4 | 5 | 3 |

For equally sized Llama 2 7B decoder blocks, the scheduled removal fraction is $(5\cdot2+23\cdot4+4\cdot5)/(32\cdot8)=47.65625\%$. This calculation covers the targeted decoder linears at mask creation. Embeddings, the output head, metadata and any changes during binarization lie outside it.

## 4. Apply the structured mask and replay the pruned block

The routine reloads calibration windows, captures the starting inputs and obtains the block-specific integer `prune_n` ([utils/prune.py, L1105–L1127](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1105-L1127), [utils/prune.py, L1144–L1152](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1144-L1152)). The script's `--reconstruction` flag makes the wrapper accumulate a Gram matrix. The script leaves the separate `--gptq`, `--pbllm` and `--billm` switches off ([run.py, L529–L549](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L529-L549)). Consequently the optional quantization calls immediately preceding mask construction are bypassed ([utils/prune.py, L1193–L1222](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1193-L1222), [utils/prune.py, L1224–L1247](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1224-L1247)).

[utils/prune.py, L1268–L1278](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1268-L1278) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:, ii: (ii + prune_m)].float()
                        W_mask.scatter_(
                            1,
                            ii + torch.topk(tmp, prune_n, dim=1,
                                            largest=False)[1],
                            True,
                        )

            subset[name].weight.data[W_mask] = 0  # set weights to zero
```

Each output row loses the lowest-scored entries in each consecutive eight-column slice. The local variable `layer_sparsity_ratio` computed just above this loop does not determine the mask ([utils/prune.py, L1259–L1266](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1259-L1266)). The routine directly zeroes selected entries, reruns the block, then swaps activation buffers ([utils/prune.py, L1280–L1295](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/prune.py#L1280-L1295)). There is no call here to reconstruct the surviving weights using the pruning wrapper's accumulated Hessian. The subsequent binary pass computes new curvature.

## 5. Select salient columns in a different coordinate system

**Main body.** Section 3.4 ([p. 6](https://openreview.net/pdf?id=6XUSDvBFkV#page=6), [p. 7](https://openreview.net/pdf?id=6XUSDvBFkV#page=7)) gives salient weights a second binary residual term and divides the rest into three regions. Algorithm 1 uses a regularized inverse-Cholesky factor for compensation.

The binary pass recaptures inputs from the pruned model and creates a `Binarization` object and a `BRAGPTQ` wrapper for each eligible linear ([run.py, L111–L134](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L111-L134), [run.py, L172–L192](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L172-L192)). It gathers all statistics in a decoder block before fitting any of its linears, then replays the completed block for the next layer ([run.py, L194–L229](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L194-L229)). The Gram update is $2XX^\top/N$ with token positions flattened into columns and $N$ counting sequences ([utils/bigptq.py, L60–L71](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L60-L71), [utils/bigptq.py, L86–L90](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L86-L90)).

[utils/bigptq.py, L148–L154](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L148-L154) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

The variable `H` now holds an upper factor $F$ of the regularized inverse. The caller passes its diagonal tile and a search limit of 50 into the mask procedure ([utils/bigptq.py, L156–L176](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L156-L176)).

[utils/structure.py, L17–L23](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/structure.py#L17-L23) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
def structural_guassian_distribution(
    tmp, H=None, X_dict=None, metric='magnitude', up_lim=30, engine=None
):
    if metric == 'hessian':
        target_weights = tmp**2 / (torch.diag(H).reshape((1, -1))) ** 2
    elif metric == 'magnitude':
        target_weights = tmp
```

The salience tensor is $T_{ij}=W_{ij}^2/F_{jj}^2$. The search sums each column of this nonnegative tensor and considers between one and 49 of the highest-scoring columns as a group. It approximates both sides of each trial split with two residual terms and selects the smallest mean-squared error ([utils/autosearch.py, L37–L66](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/autosearch.py#L37-L66)). The salient set therefore consists of entire **input columns** within a tile. Both the column search and the regional search operate on $T$, even though the final binary approximation acts on $W$.

## 6. Recover the restricted trisection search

**Main body.** Equation (5) ([p. 7](https://openreview.net/pdf?id=6XUSDvBFkV#page=7)) describes approximation error over three regions separated by two breakpoints in absolute weight magnitude.

[utils/autosearch.py, L70–L81](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/autosearch.py#L70-L81) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
    search_matrix = origin_matrix * (~mask4)

    flat_abs_tensor = torch.abs(search_matrix).view(-1)
    percentiles = torch.linspace(0.10, 0.90, 160).to(origin_matrix.device)
    percentile_values = torch.tensor(
        np.quantile(
            flat_abs_tensor.detach().cpu().numpy(),
            q=percentiles.cpu().numpy(),
            axis=None,
            keepdims=False,
        )
    ).to(origin_matrix.device)
```

The salient columns are zeroed before taking quantiles. Their slots remain part of the flattened array, alongside any zeros from pruning. The code samples 160 quantiles between the 10th and 90th percentiles.

[utils/autosearch.py, L84–L92](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/autosearch.py#L84-L92) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
    for split_value_1 in percentile_values:
        split_value_2 = 2 * split_value_1
        if split_value_2 > percentile_values[-1]:
            # To prevent out of range
            continue

        mask1, mask2, mask3 = generate_structural_mask(
            search_matrix, mask4, split_value_1, split_value_2
        )
```

The second breakpoint must equal twice the first, and pairs exceeding the last candidate are skipped. For each pair the three nonsalient groups receive one binary term each. The objective compares their sum plus the two-term salient approximation with the score tensor ([utils/autosearch.py, L93–L105](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/autosearch.py#L93-L105)). The masks place boundary ties in the higher interval and explicitly exclude salient columns ([utils/mask.py, L23–L36](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/mask.py#L23-L36)). This is a constrained one-dimensional search over scores. It does not explore arbitrary breakpoint pairs on absolute weights.

## 7. Check whether an earlier zero must stay zero

**Main body.** Equations (1)–(2) ([p. 5](https://openreview.net/pdf?id=6XUSDvBFkV#page=5)) depict a scale times a binary sign. Equation (4) ([p. 7](https://openreview.net/pdf?id=6XUSDvBFkV#page=7)) adds a second sign approximation of the residual for salient weights. The code adds a fitted offset at each order.

[utils/binary.py, L21–L34](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/binary.py#L21-L34) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
    new_matrix = new_matrix * mask
    for od in range(order):
        residual = new_matrix - sum_order
        masked_x_tensor = torch.where(
            mask, residual, torch.tensor(float('nan')))

        mean_tensor_all = torch.nanmean(masked_x_tensor, dim=1)
        mean_tensor_all = torch.where(
            torch.isnan(mean_tensor_all),
            torch.zeros_like(mean_tensor_all),
            mean_tensor_all,
        )
        masked_x_tensor -= mean_tensor_all[:, None]
        scale_tensor_all = torch.nanmean(torch.abs(masked_x_tensor), dim=1)
```

[utils/binary.py, L41–L46](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/binary.py#L41-L46) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
        binary = torch.sign(masked_x_tensor)
        binary *= scale_tensor_all[:, None]
        binary += mean_tensor_all[:, None]
        sum_order = sum_order + binary * mask

    return sum_order
```

Within each masked output row, the routine subtracts the mean of the residual, takes the mean absolute centered value as scale and adds the mean back after signing. Empty-group mean and scale estimates fall back to zero ([utils/binary.py, L27–L39](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/binary.py#L27-L39)). A centered value exactly equal to zero gives `torch.sign(0)=0`, whereas Eq. (2) assigns positive one at zero. The `braq` selector calls this helper with orders $(1,1,1,2)$ ([utils/binary.py, L66–L75](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/binary.py#L66-L75), [utils/bigptq.py, L113–L119](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L113-L119), [utils/bigptq.py, L209–L223](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L209-L223)).

A one-term group containing $[0,0,3]$ illustrates why the earlier zero mask matters. Its mean is 1, its centered values are $[-1,-1,2]$, and its mean absolute deviation is $4/3$. It decodes to $[-1/3,-1/3,7/3]$. In the release, the four regional masks cover the tile and the pruning mask is never reapplied when their approximations are summed. A mixed group can therefore repopulate zeros. The example demonstrates a possibility, without quantifying its frequency in any checkpoint.

## 8. Locate the error update, stored dtype and evaluation

**Main body.** Algorithm 1, lines 15–17 ([p. 5](https://openreview.net/pdf?id=6XUSDvBFkV#page=5)) propagates binary error to later tiles. Section 3.4 ([p. 7](https://openreview.net/pdf?id=6XUSDvBFkV#page=7)) counts binary parameters and group information, while Section 4.3 ([p. 9](https://openreview.net/pdf?id=6XUSDvBFkV#page=9)) describes specialized sparse hardware execution.

[utils/bigptq.py, L230–L243](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L230-L243) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
                    q = torch.zeros_like(w)
                    for j in range(mask.shape[0]):
                        q += q_part_groups[j][:, i] * mask[j, :, i]

                    Q1[:, i] = q
                    Losses1[:, i] = (w - q) ** 2 / d**2

                    err1 = (w - q) / d
                    Err1[:, i] = err1

                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2

                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

All region approximations are prepared before the column loop. The loop divides each error by its pivot and stores it without updating other columns of the current tile. The only matrix correction shown reaches later tiles. This can also change previously pruned entries awaiting binarization. The final parameter is the reconstructed floating matrix in the original dtype ([utils/bigptq.py, L251–L259](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/utils/bigptq.py#L251-L259)).

[run.py, L716–L725](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L716-L725) · commit `6fe628759852ffb993ad1113577ef1f118ef9a2c`

```python
        elif 'llama' in args.model or 'mistral' in args.model or 'Llama' in args.model:
            from eval_ppl_utils import llama_eval

            llama_eval(model, testloader, device, dataset, args.log_wandb)

    if args.save:
        save_path = os.path.dirname(save_file)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_file)
```

The driver runs WikiText-2 by default. Zero-shot evaluation and saving require separate switches ([run.py, L682–L711](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/run.py#L682-L711)). The evaluator moves blocks in sequence, applies the final norm and head, then computes perplexity from shifted cross-entropy ([eval_ppl_utils.py, L66–L108](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/eval_ppl_utils.py#L66-L108)). The [authors' log](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/logs/stbllm_series/stbllm_wikitext2_si-structure-4%3A8-0.5-wrec_hessian-4mask-billm-160_main.log#L10593) ends with a reported perplexity of 20.604595. The optional save branch calls `save_pretrained` on that floating model. The README explicitly defers release of the specialized kernel ([README.md, L19–L20](https://github.com/pprp/STBLLM/blob/6fe628759852ffb993ad1113577ef1f118ef9a2c/README.md#L19-L20)). The demonstration supplies no packed size or sparse-kernel timing to verify the paper's storage and throughput figures.

**Verification limits.** The source ranges, literal excerpts and the separately recovered log were checked against the pinned Git object database. The reported run belongs to the repository authors. No downloaded source, model, tests, calibration or kernel was executed.
