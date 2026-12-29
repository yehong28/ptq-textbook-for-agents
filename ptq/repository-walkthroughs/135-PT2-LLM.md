# PT²-LLM | Choose columns together, fit three levels, then align the outputs

**Xianglong Yan, Chengzhu Bao, Zhiteng Li, Tianao Zhang, Kaicheng Yang, Haotong Qin, Ruobing Xie, Xingwu Sun and Yulun Zhang.** *PT²-LLM: Post-Training Ternarization for Large Language Models*, ICLR 2026. [Paper](https://openreview.net/pdf?id=7QZanjCD6M) · [Local manuscript text](https://openreview.net/pdf?id=7QZanjCD6M)

[§3.2, Eqs. (4)–(7), p. 4](https://openreview.net/pdf?id=7QZanjCD6M#page=4) represents each weight row in the current block by $\widehat w=\alpha t+\mu\mathbf 1^\top$, where $t_j\in\{-1,0,1\}$. The three reconstruction levels are equally spaced around a learned offset. Iterative Ternary Fitting (ITF) reduces weight error. Activation-aware Grid Alignment (AGA) holds the final codes fixed and refits the two continuous parameters for output error. [§3.3, p. 6](https://openreview.net/pdf?id=7QZanjCD6M#page=6) addresses which columns should share that grid. In execution, column selection precedes the fit and repeats after each block's compensation.

**Execution path.** [XIANGLONGYAN/PT2-LLM at `9e943e68bdb27469929a4fe7e5720926b9d952d7`](https://github.com/XIANGLONGYAN/PT2-LLM/tree/9e943e68bdb27469929a4fe7e5720926b9d952d7) is checked out at `ptq/codebases/git-clones/XIANGLONGYAN/PT2-LLM/HEAD`. [The README](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/README.md#L109-L124) and [the shell recipe](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/bash/quantize.sh#L5-L12) select the complete asymmetric ternary quantizer with Structural Similarity-based Reordering (SSR) for Llama 2 7B.

[README.md, L115–L116](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/README.md#L115-L116) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```bash
CUDA_VISIBLE_DEVICES=0 python quantize.py /path/to/Llama-2-7b-hf wikitext2 atq \
    --blocksize 128 --ssr --save
```

[Parser defaults](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L317-L370) choose 128 calibration windows, length 2,048, seed zero, 1% damping and GPTQ enabled. [The main routine](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L404-L434) sets the grid group size equal to the block size, 128. This matches [§4.1, p. 7](https://openreview.net/pdf?id=7QZanjCD6M#page=7). [Method dispatch](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L398-L411) calls `atq`. The separate `atq_itf` and `atq_aga` functions are ablation paths.

## 1. Preserve a full-precision input stream alongside the quantized stream

**Main body.** [Algorithm 1 and Eq. (11), p. 5](https://openreview.net/pdf?id=7QZanjCD6M#page=5) take weights and calibration activations as input. The surrounding decoder loop determines which activations reach each grid fit.

**Released code.** [Data preparation](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/prepare_data.py#L29-L33) writes WikiText-2 train and test splits below [a root defaulting to `./data`](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/prepare_data.py#L59-L71). There is a path discrepancy with [the README](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/README.md#L99-L105). The loader defaults to the `data` directory next to `pt2_llm/data.py`. Setting `PT2_DATA_ROOT` to the prepared directory resolves it.

[pt2_llm/data.py, L11–L13](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/data.py#L11-L13) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
DATA_ROOT = os.environ.get(
    "PT2_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
)
```

[The loader](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/data.py#L127-L147) tries a cached sample set before [drawing windows from tokenized, space-joined training text](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/data.py#L48-L63). [The checkpoint loader](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L51-L55) takes the stored dtype. With [KV caching disabled](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L67-L75), a [first-block catcher](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L105-L136) retains hidden states, attention mask, position IDs and rotary embeddings.

[quantize.py, L177–L185](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L177-L185) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
        sequential = [
            ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
            ['self_attn.o_proj'],
            ['mlp.up_proj', 'mlp.gate_proj'],
            ['mlp.down_proj']
        ]

    fp_inputs_cache = model_utils.FPInputsCache(sequential)
    fp_inps = inps.clone()
```

[Before modifying a decoder block](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L189-L200), the code propagates `fp_inps` through it and [stores each linear's reference inputs](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/model_utils.py#L47-L70) as feature-by-token tensors. On the other stream [four successive hook passes](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L241-L266) collect inputs for K/V/Q together, then O, then up/gate together, then down. Later groups see the changes made to earlier groups in the same block.

**An extra correction.** [Both solver constructors](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L209-L240) turn on `gptaq=True`. Let $X$ denote the current feature-by-token inputs and $X_f$ the reference. [The reordered solver](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L212-L238) accumulates $H=(2/N)\sum XX^\top$ and $D=(2/N)\sum(X_f-X)X^\top$ over $N$ sequences. It also retains the current activations for AGA.

[pt2_llm/gptq_ssr.py, L229–L238](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L229-L238) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        if self.gptaq:
            self.dXXT *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
        if self.gptaq:
            dX = self.fp_inp[0].float() * math.sqrt(2 / self.nsamples) - inp
            self.dXXT += dX.matmul(inp.t()) 
            del self.fp_inp[0]
```

The full-precision input difference enters the outer compensation step. The AGA fit itself uses the current block's input Gram. Conflating those two statistics changes the objective.

## 2. Pick a new block from the remaining corrected weights

**Main body.** [§3.3, Eqs. (14)–(16), p. 6](https://openreview.net/pdf?id=7QZanjCD6M#page=6) pairs a column permutation of the weights with the same input permutation. It replaces repeated full clustering with selecting the columns most similar to the mean of the remaining weight columns.

**Released code.** The `--ssr` branch [exempts `mlp.down_proj` and OPT's `fc2`](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L209-L220), which use the ordinary solver with reordering off. [The other six Llama projections](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L221-L230) use `GPTQ_SSR`. After [handling zero diagonals and initializing the permutation](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L261-L278), the solver [selects only from the unprocessed suffix](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L287-L300).

[pt2_llm/gptq_ssr.py, L113–L118](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L113-L118) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    W_norm = torch.nn.functional.normalize(W_left, dim=0)  # [out_dim, n_cols]
    
    mean_vec = W_norm.mean(dim=1, keepdim=True)  # shape: [out_dim, 1]
    similarity = torch.matmul(mean_vec.T, W_norm).squeeze(0)  # [n_cols]
    
    topk_indices = torch.topk(similarity, k=blocksize, largest=True).indices
```

**Comparison.** Eq. (16) forms a reference from raw columns. The code first normalizes every column, then averages those unit directions. Thus a large-norm column has less influence on the reference than in the written formula. Omitting normalization of the reference itself multiplies every score by the same positive constant when its norm is nonzero. [The helper](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L109-L125) puts the selected indices first and leaves the remaining indices in their previous order. If one block or less remains, it returns the identity.

[pt2_llm/gptq_ssr.py, L302–L306](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L302-L306) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
            W = W[:, perm]
            H_perm = H[perm][:, perm]
            dXXT_perm = self.dXXT[perm][:, perm]
            invperm = torch.argsort(perm)
            inp_perm = self.inp[:, :, perm]
```

[The solver](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L308-L318) adds 1% of the mean diagonal, computes the upper Cholesky factor $R$ of the inverse damped Gram and prepares the input-difference correction. This factorization takes place inside the block loop. The mean-vector selection avoids reclustering, but the code still refactors the entire permuted matrix for each selection.

## 3. Initialize the ternary grid and alternate the two least-squares steps

**Main body.** [§3.1, Eqs. (1)–(3) and §3.2, Eqs. (4)–(6), p. 4](https://openreview.net/pdf?id=7QZanjCD6M#page=4) center each row of the current weight block, threshold relative to its mean absolute deviation and fit a scale to the nonzero codes.

**Released code.** [The block caller](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L318-L329) passes the current, previously compensated weight slice and its activation statistic to `TernaryQuantizer`. [The full ATQ routine](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L47-L66) returns zeros immediately for an all-zero block. Otherwise it initializes the three parameters.

[pt2_llm/quantizer.py, L16–L23](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L16-L23) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    mean = x.mean(dim=1, keepdim=True)
    x_centered = x - mean
    
    threshold = 0.75 * x_centered.abs().mean(dim=1, keepdim=True)

    ternary_matrix = torch.zeros_like(x, dtype=torch.int)
    ternary_matrix[x_centered > threshold] = 1
    ternary_matrix[x_centered < -threshold] = -1
```

[pt2_llm/quantizer.py, L25–L28](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L25-L28) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    masked_x = x_centered * ternary_matrix
    numerator = masked_x.sum(dim=1, keepdim=True)
    denominator = ternary_matrix.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
    scale = numerator / denominator
```

The strict comparisons leave equality in the middle bin. The scale is the mean absolute centered weight among selected coordinates. The small denominator floor protects an empty selection at initialization.

**Iterative Ternary Fitting.** [Eqs. (8)–(10) and Algorithm 1, p. 5](https://openreview.net/pdf?id=7QZanjCD6M#page=5) alternate a rowwise two-parameter linear regression with assignment to the nearest of three levels. [The implementation](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L367-L385) divides both the numerator and denominator of the slope in Eq. (9) by the row length $d$ and then computes the intercept from the means.

[pt2_llm/quantizer.py, L380–L382](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L380-L382) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    denom = sum_B2 - (sum_B ** 2) / d
    alpha = (sum_Bx - (sum_B * sum_x) / d) / denom
    mu = (sum_x - alpha * sum_B) / d
```

[pt2_llm/quantizer.py, L305–L312](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L305-L312) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    d_neg1 = torch.abs(x - (mean[:, None] - alpha[:, None]))
    d_0    = torch.abs(x - mean[:, None])
    d_pos1 = torch.abs(x - (mean[:, None] + alpha[:, None]))

    distances = torch.stack([d_neg1, d_0, d_pos1], dim=0)   # [3, B, D]
    indices = torch.argmin(distances, dim=0)               # [B, D]

    ternary = (indices - 1).to(torch.float32)
```

Using absolute distances in weight units gives the same nearest level as Eq. (10) for nonzero scale. The stack order resolves exact ties in favor of the first listed level. [The loop](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L72-L95) stops when the whole code matrix is unchanged or after 100 iterations. The paper's observation of about ten iterations is not a hard-coded stopping rule. The ITF denominator has no corresponding floor for an individual constant-code row.


## 4. Freeze the codes and solve the output-weighted equations once

**Main body.** [§3.2, Eqs. (11)–(13), p. 5](https://openreview.net/pdf?id=7QZanjCD6M#page=5) switch objectives from weight error to calibration output error. For fixed codes $t$ and a block Gram $S$, the design consists of the two rows $t$ and $\mathbf 1^\top$. The $2\times2$ normal matrix has entries $a=tSt^\top$, $b=tS\mathbf 1$ and $d=\mathbf 1^\top S\mathbf 1$. The right side is $y_1=wSt^\top$, $y_2=wS\mathbf 1$.

**Released code.** The solver constructs $S$ from exactly the selected input coordinates. It sums across token positions by matrix multiplication, then averages across sequences.

[pt2_llm/gptq_ssr.py, L318–L318](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L318-L318) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
            S = torch.matmul(inp_perm[:, :, st:ed].to(torch.float32).transpose(1, 2), inp_perm[:, :, st:ed].to(torch.float32)).mean(dim=0)   # avoid overflow
```

Replacing a sum over sequences by its mean rescales every term of the system by the same factor. For a nonsingular system the solution is unchanged. This statistic is separate from the damped full Gram used for compensation.

[pt2_llm/quantizer.py, L109–L118](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L109-L118) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    T = T.to(dtype=torch.float64)
    S = S.to(dtype=torch.float64)
    x = x.to(dtype=torch.float64)
    one = torch.ones((S.shape[0], 1), device=device, dtype=torch.float64)
    a = torch.sum((T @ S) * T, dim=1) 
    
    b = T @ S @ one  # shape: (M, 1)
    b = b.squeeze(-1)  # shape: (M,)
    
    d = (one.T @ S @ one).squeeze() 
```

[The right side and determinant](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L120-L135) use the full matrix products of Eq. (12). In particular, the code evaluates `sum((x @ S) * T)` for each weight row `x`. Replacing this by $(x\circ t)S\mathbf 1$ as a literal reading of the compact Eq. (13) suggests would generally change the result when $S$ contains off-diagonal terms.

[pt2_llm/quantizer.py, L128–L135](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L128-L135) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    denom = ad - bc
    
    num_alpha = d * y1 - b * y2
    
    num_mu = a * y2 - b * y1

    new_alpha_try = num_alpha / denom  # shape: (M,)
    refine_mean_try = num_mu / denom        # shape: (M,)
```

[The acceptance check](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L138-L161) falls back to the previous ITF grid for the entire block if either candidate vector contains a NaN. Otherwise it reconstructs with the new scale and offset. There is no further code reassignment. [The return](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L163-L171) converts the reconstruction to FP32.

## 5. Correct later columns with both quantization and inherited input errors

**Main body.** [§3.3, p. 6](https://openreview.net/pdf?id=7QZanjCD6M#page=6) motivates reselecting the next group after GPTQ compensation. The release specifies the update more precisely, including the second term that uses the full-precision stream.

**Released code.** For the selected block $J$ and remaining suffix $K$, [the caller](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L329-L341) takes the entire ATQ reconstruction at once and divides each error column by its diagonal entry of $R$. The numerator comes from the current block, including earlier compensation. There is no greedy round-and-correct loop inside this block.

[pt2_llm/gptq_ssr.py, L316–L316](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L316-L316) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
            P = alpha * ((dXXT_perm @ Hinv.T).triu_(diagonal=1)) @ Hinv
```

[pt2_llm/gptq_ssr.py, L346–L351](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L346-L351) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
            if self.gptaq:
                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:]) - W1.matmul(P[col_st:col_ed, col_ed:])
            else:
                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])

            W = W[:, invperm]
```

[The coefficient](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L240-L248) is 0.25. Writing $P=0.25\,\mathrm{triu}(DR^\top,1)R$ in the current permutation, the live update is

$$
W_K \leftarrow W_K -
\big[(W_J-\widehat W_J)\,\mathrm{diag}(R_{JJ})^{-1}\big] R_{JK}
+ W_J P_{JK}.
$$

Here $\mathrm{diag}(R_{JJ})$ denotes the diagonal matrix formed from the block diagonal entries. The second term on the source line is **added** because it occurs inside a subtraction. It uses the pre-rounding $W_J$. This input-mismatch term goes beyond the plain GPTQ description surrounding Eq. (16). The down projection [builds its factor once](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq.py#L266-L289) and [uses the same two-term update](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq.py#L333-L350) with fixed column order.

**Order restoration.** The working weights return to original coordinates after every block. The quantized buffer remains in selection order until the final inverse permutation, since later selections leave the earlier prefix untouched.

[pt2_llm/gptq_ssr.py, L351–L353](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/gptq_ssr.py#L351-L353) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
            W = W[:, invperm]
        Q = Q[:, invperm]
        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
```

The result preserves the original input ordering for ordinary inference. [The decoder replay](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L268-L281) propagates the fully modified block to the next layer and restores the model cache setting at the end.

## 6. Check what the saved model can establish

**Main body.** [§§4.4–4.5, p. 9](https://openreview.net/pdf?id=7QZanjCD6M#page=9) discuss compressed storage and a `llama.cpp` throughput experiment. An alphabet of three states carries $\log_2(3)$ bits per code before scales, offsets and any packing overhead. The artifact emitted by this command has a different purpose.

**Released code.** The quantizer returns the reconstructed tensor and a zero-filled placeholder in the position named `T`.

[pt2_llm/quantizer.py, L407–L411](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/quantizer.py#L407-L411) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
        elif self.method == "atq":                 # full ATQ = ITF + AGA
            w = atq(w, S=S, logger=logger)

        T = torch.zeros_like(w, dtype=torch.float32)
        return w, T
```

The solver copies the reconstruction into ordinary model weights in their prior dtype. [The output path](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L415-L421) ends in `.pt`, but `save_pretrained` uses it as a directory.

[quantize.py, L437–L441](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L437-L441) · commit `9e943e68bdb27469929a4fe7e5720926b9d952d7`

```python
    if args.save:
        save_path = os.path.dirname(save_file)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        model.save_pretrained(save_file)
```

[The same process](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/quantize.py#L443-L452) evaluates WikiText-2 and C4 with [shifted-token cross-entropy](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/eval_ppl.py#L83-L99). [The standalone PPL script](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/run_ppl_eval.py#L176-L187) instead [requests both a tokenizer and an FP16 causal model](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/pt2_llm/eval_utils.py#L73-L92) from the saved path. The save branch writes the model only. A fresh output directory may therefore lack the tokenizer files. On [a loader cache miss](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/run_ppl_eval.py#L114-L122), that separate script also uses hard-coded paths for [WikiText-2](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/run_ppl_eval.py#L16-L30) and [C4](https://github.com/XIANGLONGYAN/PT2-LLM/blob/9e943e68bdb27469929a4fe7e5720926b9d952d7/run_ppl_eval.py#L39-L54), bypassing the calibration loader's environment variable.

**Evidence boundary.** This static trace establishes a dense, fake-quantized model and its intended evaluation. The pinned command does not establish a packed ternary checkpoint, a working standalone reload on a fresh machine or the separate inference kernel used for the paper's throughput measurements.
