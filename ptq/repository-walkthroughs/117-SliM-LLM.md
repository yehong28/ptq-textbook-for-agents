# SliM-LLM | Trade precision between equally sized groups of input columns

**Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang and Xiaojuan Qi.** *SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf)

[Figure 2 and §3, p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=3) give two decisions for a weight matrix $W$ and calibration inputs $X$. Salience-Determined Bit Allocation (SBA) assigns a width to each contiguous group of input columns. Salience-Weighted Quantizer Calibration (SQC) chooses how to represent the individual weights within a group. With a target of two bits, promoting one group to three bits costs as much as demoting an equal-sized group to one bit saves. This arithmetic concerns logical precision. The optional packer has a different storage cost.

**Execution path.** [Aaronhuang-778/SliM-LLM at `cfdf5ff9a1785ba93197761e47ea66b8786790f2`](https://github.com/Aaronhuang-778/SliM-LLM/tree/cfdf5ff9a1785ba93197761e47ea66b8786790f2) is checked out at `ptq/codebases/SliM-LLM`. [The README](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/README.md#L72-L89) runs the GPTQ variant from `slim-llm`. The Llama 2 example calls the following after substituting the checkpoint path.

[README.md, L87–L89](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/README.md#L87-L89) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```bash
python run.py \
{your top file for LLaMA-2}/llama2/Llama-2-7b-hf wikitext2 2bit --groupsize 128 \
--device "cuda:0" --tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[The parser](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L273-L315) selects 128 samples, seed zero, 1% GPTQ damping, all decoder layers and GPTQ enabled. [The remaining defaults](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L316-L355) leave the number of promoted and demoted groups unspecified, `lambda_salience=1`, saving off and packing off. The first runtime decision is whether a precomputed width map exists.

[slim-llm/run.py, L362–L369](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L362-L369) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
    groupsize = args.groupsize
    net = args.model.split("/")[-1]
    block_configurations = f'../SliM-LLM_group-precision/block_precision_{args.groupsize}_{args.low_quant_method}/{net}.pt'
    if os.path.exists(block_configurations):
        block_precision = torch.load(block_configurations)
    else:
        print(f'Block precisions of {net} does not exist. Start aware!')
        block_precision = None
```

A loaded map bypasses the SBA search. Both paths still collect activation statistics, fit grids and compensate weight errors. The trace follows the fresh search and identifies where the cached path rejoins it.

## 1. Collect a separate activation Gram for every linear

**Main body.** [§3.1, Eq. (3), p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=4) measures the output discrepancy $\|XW^\top-X\widehat W^\top\|^2$. [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=6) specifies 128 WikiText-2 windows of 2,048 tokens and groups of 128 weights per output channel.

**Released code.** [The model loader](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L26-L34) takes the checkpoint dtype and fixes length 2,048. [The driver](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L379-L389) requests [random windows from space-joined training text](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/datautils.py#L33-L50). With [caching disabled](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L44-L48), a [first-layer catcher](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L66-L95) retains hidden states and the attention mask. [One object per linear](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L123-L150) collects inputs through [simultaneous forward hooks](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L152-L164).

[slim-llm/slim_gptq.py, L54–L60](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L54-L60) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

[The sample count](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L44-L53) advances by batch size before token flattening. After $P$ sequences the matrix is $(2/P)\sum_k X_k^\top X_k$. The factor of two scales the entire Gram relative to Definition 3.1. It also matters that the first damping term below is absolute.

## 2. Rank the contiguous groups by sensitivity

**Main body.** [Definition 3.1 and §3.2.1, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=4) score individual weights by $w_{ij}^2/([H^{-1}]_{jj})^2$. [§3.2.2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=5) ranks groups by their average score, motivated by the clustering of salient input channels.

**Released code.** When no map exists and the user has left `salient_block` at −1, [the driver calls `get_salience`](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L167-L181) before replaying the decoder block a second time.

[slim-llm/slim_gptq.py, L63–L73](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L63-L73) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
        h = self.H
        w = self.layer.weight.data.clone()
        dead = torch.diag(h) == 0
        h[dead, dead] = 1
        diag = torch.arange(self.columns, device=self.dev)
        damp = 0.01
        h[diag, diag] += damp
        h = torch.linalg.cholesky(h)
        h = torch.cholesky_inverse(h)
        h = torch.linalg.cholesky(h, upper=True)
        Hinv = h
```

[slim-llm/slim_gptq.py, L78–L79](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L78-L79) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
            block_value = w[:, st:ed] ** 2 / (torch.diag(Hinv[st:ed, st:ed]).reshape((1, -1))) ** 2
            self.block_salience.append(torch.sum(block_value).item())
```

**Comparison.** The denominator uses the diagonal of an upper Cholesky factor $R$ with $R^\top R=(H+0.01I)^{-1}$ after dead-diagonal repair. Its diagonal is generally different from the diagonal of the inverse in Definition 3.1. [Appendix Algorithms 1–2, p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=13) explicitly use the factor. Summing over every row and all 128 columns ranks full groups exactly as their means would. [Group boundaries](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L74-L79) follow the input axis, so the chosen bit width is shared across output rows.

## 3. Search the balanced assignments using actual layer outputs

**Main body.** [Eq. (4), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=5) minimizes the divergence of original outputs from quantized outputs with equally many groups at $N-1$ and $N+1$ bits. A pair count $p$ determines the assignment once the group order is known.

**Released code.** [The second hook](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L82-L90) passes the current linear's input and output to `activation_aware_search`. Each trial starts with nominal-width labels, then [changes the low and high tails](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/bitsearch.py#L145-L161) and reconstructs that candidate weight matrix. [The binary approximation](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/bitsearch.py#L7-L15) centers each row. The [multibit approximation](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/bitsearch.py#L60-L81) uses row extrema including zero. These trial reconstructions precede SQC and GPTQ.

[slim-llm/utils/bitsearch.py, L137–L144](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/bitsearch.py#L137-L144) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
    max_round = salience_array.shape[0] // 2

    errors = []
    search_bits = []
    for i in range(1, max_round):
        tmp = torch.zeros_like(w)
        min_indices = salience_array.argsort()[:i]
        max_indices = salience_array.argsort()[-i:]
```

With 32 full groups this visits $p=1,\ldots,15$. Both the all-two-bit assignment and the 16-pair endpoint described in the main text are excluded. [Appendix Algorithm 2, p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=13) starts at one and includes the upper endpoint.

[slim-llm/utils/bitsearch.py, L163–L166](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/bitsearch.py#L163-L166) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
        error = kl_div(activation_in@tmp.T, activation_out)
        errors.append(error.item())

    return errors
```

[slim-llm/utils/reconstruct.py, L12–L19](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/reconstruct.py#L12-L19) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
def kl_div(quantized_matrix, origin_matrix):
    tensor1 = F.softmax(quantized_matrix, dim=-1)
    tensor2 = F.softmax(origin_matrix, dim=-1)
    
    tensor1 = tensor1.clamp(min=1e-6)
    tensor2 = tensor2.clamp(min=1e-6)
    kl_div = F.kl_div(torch.log(tensor2), tensor1, reduction='batchmean')
    return kl_div
```

**Comparison.** The helper normalizes over output channels and floors both softmax results at $10^{-6}$ without a second normalization. Since the log argument to `F.kl_div` is the original output and the target is the candidate, the sum takes the direction $\sum q_{\rm cand}\log(q_{\rm cand}/q_{\rm orig})$. This reverses Eq. (4). The helper returns one score per trial per window.

[slim-llm/slim_gptq.py, L146–L149](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L146-L149) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
                zipped = zip(*self.block_errors)
                average_error = [np.mean(item) for item in zipped]
                high_bit_num = average_error.index(min(average_error)) + 1
                low_bit_num = high_bit_num
```

The first minimum of the mean errors sets the pair count. The source then [recomputes the ranking](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L151-L169) with the factor used for final rounding. The chosen count transfers, but the exact group membership can change.


## 4. Fit one grid per output row of each selected group

**Main body.** [§3.3.2, Eq. (5), p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=6) describes a three-standard-deviation mask, separate salient and ordinary error terms and a common grid adjusted by $\tau$. [§3.1, Eqs. (1)–(2), pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=3) distinguish affine multibit codes from a scaled sign for binary groups.

**Released code.** [The second factorization](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L103-L120) applies `percdamp` times the mean diagonal. The earlier search assigned `h = self.H` and edited its diagonal in place. Thus a fresh search leaves the absolute 0.01 addition in the matrix before this relative damping. Loading a width map skips the earlier edit. Even the zero-diagonal test can therefore differ between paths. [The bit selection and fit](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L192-L215) take the current, error-corrected block and the matching diagonal block of the factor.

For one bit, [the fit returns the row's mean absolute weight and signed mean](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L66-L76) using [these statistics](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L9-L12). The sign threshold and the reconstructed values are shifted by the signed mean. Eq. (2) uses a sign about zero. The binary branch bypasses the mask and range search.

[slim-llm/utils/mixed_quantizer.py, L15–L21](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L15-L21) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
def binary(x, scale, zero):
    binary = torch.zeros_like(x)
    binary += x
    binary -= zero
    binary_slice = torch.sign(binary) * scale
    binary_slice += zero
    return binary_slice
```

For higher widths, [the mask receives squared weights divided by squared factor diagonals](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L78-L87). The score statistics pool all elements of the block.

[slim-llm/utils/salient_mask.py, L11–L18](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/salient_mask.py#L11-L18) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
def saliency_mask(hessian_matrix):
    threshold = 2

    mean = torch.mean(hessian_matrix)
    std_dev = torch.std(hessian_matrix)
    z_scores = (hessian_matrix - mean) / std_dev
    outliers = hessian_matrix[torch.abs(z_scores) > threshold]
    ourlier_min_values = torch.min(outliers)
```

[The returned mask](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/salient_mask.py#L4-L9) marks every score at least as large as the smallest selected outlier. This is a two-standard-deviation test on sensitivity followed by a one-sided cutoff. If the outlier set is empty, the minimum has no defined value and the function has no fallback.

[The row ranges include zero](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L110-L129). The search takes one central value, 50 upward steps and 50 downward steps, covering 0.9 through 1.1.

[slim-llm/utils/mixed_quantizer.py, L134–L140](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L134-L140) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
            p_left = 1 - tau_range
            p_right = 1 + tau_range
            for p in torch.cat([torch.ones(1),torch.linspace(1.0,p_right,tau_n+1)[1:],torch.linspace(1.0,p_left,tau_n+1)[1:]]):
                xmin1 = p * xmin
                xmax1 = p * xmax
                scale1 = (xmax1 - xmin1) / maxq
                zero1 = torch.round(-xmin1 / scale1) if not self.sym else zero
```

Scaling both extrema also scales the step. In the asymmetric case the ratio defining the zero point cancels the multiplier in exact arithmetic. This follows [Appendix Algorithm 2, p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=13) more closely than a literal multiplication of the integer zero point by $\tau$ in Eq. (5).

[slim-llm/utils/mixed_quantizer.py, L151–L161](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L151-L161) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
                w_q_ns -= w_ns
                w_q_ns.abs_()
                w_q_ns.pow_(self.norm)
                err_ns = torch.nansum(w_q_ns, 1)
                #error salience 
                w_q_s -= w_s
                w_q_s.abs_()
                w_q_s.pow_(self.norm)
                err_s = torch.nansum(w_q_s, 1) 
                    
                err = err_ns + self.lambda_salience*err_s 
```

**Comparison.** [The constructor](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L48-L64) defaults to an absolute-error power of 2.4 even though the parser calls its metric `mse`. The two [complementary masked sums](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L142-L148) have equal weight under the default multiplier of one. For finite inputs they add up to the whole row's power loss, apart from floating-point summation order. There is no extra local weight on the salient set in this command. [The best candidate updates each row's scale and zero point](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/utils/mixed_quantizer.py#L163-L184). The mask is temporary.

## 5. Round sequentially and propagate the residual

**Main body.** [§3.4, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=6) integrates SBA and SQC into GPTQ. [Appendix Algorithm 1, p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=13) places compensation after the group fit.

**Released code.** [The column loop](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L213-L223) holds the fitted grid fixed and rounds the latest value of each column. It divides the error by the corresponding factor diagonal, compensates the remaining columns inside the group, then applies the accumulated correction to later groups.

[slim-llm/slim_gptq.py, L224–L230](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L224-L230) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
                    err1 = (wi - qi) / d
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    Err1[:, i] = err1

                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2
                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

[The layer receives reconstructed weights in its original dtype](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/slim_gptq.py#L243-L256). [The caller](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L184-L209) retains group widths, scales, offsets and column-to-group indices. It replays the newly quantized decoder block on all windows before swapping buffers. Earlier decoder blocks therefore affect later calibration. All projections inside one block collected statistics before any of that block's projections were replaced.

## 6. Distinguish a width map, a dense checkpoint and a packed checkpoint

[The default evaluation](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L392-L407) uses the modified dense model for perplexity and the named tasks. A fresh search also writes the width map.

[slim-llm/run.py, L211–L217](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L211-L217) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
    if saved_block_precision is None:
        net = args.model.split("/")[-1]
        save_path = os.path.join(f'./block_precision_{args.groupsize}_{args.low_quant_method}/',f'{net}.pt')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(mixed_block_precision, save_path)
    model.config.use_cache = use_cache
    return quantizers
```

The local output directory differs from the parent-directory lookup above. The function returns only `quantizers`. [The optional save branch](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L409-L419) uses `save_pretrained` for the dense model, which [the loading branch](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L372-L379) opens with the regular model loader. For packing, however, it passes the caller's original `block_precision` to [a loop over the map](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm/run.py#L229-L240). On a fresh search that variable is still `None`. Packing in the same invocation therefore lacks the map even after the file has been written.

**Optional packed path.** With a preloaded map, [the bundled AutoGPTQ adapter](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/AutoGPTQ/auto_gptq/modeling/_base.py#L420-L447) prepares per-layer metadata and [hands it to the packer](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/AutoGPTQ/auto_gptq/modeling/_utils.py#L309-L328). The CUDA linear [stores two-bit width tags and extracts signed binary codes](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/AutoGPTQ/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L124-L159).

[AutoGPTQ/auto_gptq/nn_modules/qlinear/qlinear_cuda.py, L164–L172](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/AutoGPTQ/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L164-L172) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
        while row < qweight.shape[0]:
            bits = block_bits[g_idx[i]].item()
            if bits == 1:
                bits = 2
            if bits in [2, 4, 8]:
                for j in range(i, i + (32 // bits)):
                    qweight[row] |= (intweight[j] & (2 ** bits - 1)) << (bits * (j - i))
                i += 32 // bits
                row += 1
```

One-bit groups consume **two physical bits per weight** in this packing loop. With $G$ equal groups and $p$ pairs, the two-bit target therefore costs $2+p/G$ weight bits in this layout before scales, offsets and width tags. [CUDA dispatch](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/AutoGPTQ/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L239-L274) chooses the mixed 1/2/3 or 2/3/4 kernel by nominal width. The ordinary evaluation above never calls these kernels.

## 7. Identify what changes for SliM-LLM+

**Main body.** [§3.4 and §4, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=6) give the plus variant the same allocation with OmniQuant's learnable quantizer and AdamW.

**Released code.** [The Llama 2 plus example](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/README.md#L146-L149) requests 50 epochs, learnable weight clipping and augmented loss. [Its driver](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/main.py#L323-L355) loads an existing width file. [The linear wrapper](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/int_linear.py#L39-L42) selects [mixed grids with sigmoid-controlled clipping](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/mixed_quantizer.py#L128-L166). [The unquantized block](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/omniquant.py#L208-L216) produces targets on both the reference and the propagated quantized inputs.

[slim-llm-plus/quantize/omniquant.py, L258–L263](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/omniquant.py#L258-L263) · commit `cfdf5ff9a1785ba93197761e47ea66b8786790f2`

```python
                    with traincast():
                        smooth_and_quant_temporary(qlayer, args, is_llama)
                        quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
```

[AdamW and the gradient scaler](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/omniquant.py#L244-L270) fit the block, then [in-place quantization and replay](https://github.com/Aaronhuang-778/SliM-LLM/blob/cfdf5ff9a1785ba93197761e47ea66b8786790f2/slim-llm-plus/quantize/omniquant.py#L276-L290) prepare the next block. This optimization belongs to the plus recipe. The base recipe uses forward passes and the explicit grid search.

**Evidence boundary.** This comparison traces the checked-in programs and derives the logical and physical bit counts from their loops. It does not verify any downloaded width map, runtime compatibility, checkpoint round trip or measured model quality.
