# ResComp | Which weight belongs in the compensation residual?

**Shuaiting Li, Juncan Deng, Kedong Xu, Rongtao Deng, Hong Gu, Minghan Jiang, Haibin Shen and Kejie Huang.** *Rethinking Residual Errors in Compensation-based LLM Quantization*, ICLR 2026. [Paper](https://openreview.net/pdf?id=LWYZ1nNkJl) · [Local text](https://openreview.net/pdf?id=LWYZ1nNkJl)

ResComp keeps a copy of a projection's original weights as the other copy changes through columnwise compensation. This lets the update distinguish a change in the input caused by earlier layers from a change in the weight caused by earlier columns.

**Source boundary.** The local checkout `ptq/codebases/git-clones/list0830/ResComp/354a96255e1738e4063212599402503e43e2013d` is `list0830/ResComp` at [commit `354a96255e1738e4063212599402503e43e2013d`](https://github.com/list0830/ResComp/tree/354a96255e1738e4063212599402503e43e2013d). The [README commands](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/README.md#L7-L15) name `weight_group_3bit.sh` and `weight_group_2bit.sh`. The [tracked directory](https://github.com/list0830/ResComp/tree/354a96255e1738e4063212599402503e43e2013d/fake_quant) instead contains `gptaq_r_3bit.sh` and `gptaq_r_2bit.sh`.

[fake_quant/main_r.py, L5–L9](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L5-L9) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
import transformers
import quant_utils
import rotation_utils
import gptq_utils_r as gptq_utils
import gptaq_utils_r as gptaq_utils
```

The tree supplies `gptq_utils.py` and `gptaq_utils_r.py` but lacks `quant_utils.py` and `gptq_utils_r.py`. Both imports above are unconditional. The following trace describes the **intended path in the available source**. A standalone run, the exact quantizer and the activation wrappers cannot be verified from this checkout. All excerpts come from that commit.

## 1. Select the weight-only experiment

**Main body.** [§5, Table 1 and setup, p. 7](https://openreview.net/pdf?id=LWYZ1nNkJl#page=7) specify symmetric three-bit weights grouped by 128, MSE-based clipping and 128 C4 sequences of length 2,048. [§5.1, Table 2, p. 8](https://openreview.net/pdf?id=LWYZ1nNkJl#page=8) uses rotation and WikiText2 calibration for two-bit weights.

**Released code.** [The three-bit script](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_r_3bit.sh#L7-L27) targets a local Llama-2-7B directory and calls `main_r.py`.

[fake_quant/gptaq_r_3bit.sh, L10–L16](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_r_3bit.sh#L10-L16) · commit `354a96255e1738e4063212599402503e43e2013d`

```bash
python main_r.py --model $MODEL_PATH  \
 --w_bits 3 \
 --w_groupsize 128 \
 --w_clip \
 --a_bits 16 \
 --v_bits 16 \
 --k_bits 16 \
```

[fake_quant/gptaq_r_3bit.sh, L23–L27](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_r_3bit.sh#L23-L27) · commit `354a96255e1738e4063212599402503e43e2013d`

```bash
 --asym_calibrate \
 --enable_aq_calibration \
 --cal_dataset c4 \
 --act_order --bsz 8 \
 --lm_eval --tasks arc_easy arc_challenge hellaswag winogrande boolq piqa --lm_eval_batch_size 4
```

[Parser defaults](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/utils.py#L110-L136) leave weight asymmetry, nearest-only rounding, static groups and the eight-bit down-projection override off. [The dispatcher](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L98-L129) requests activation wrappers and selects `gptaq_fwrd` through `--asym_calibrate`. [Activation configuration](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L16-L62) requires fewer than 16 bits for the relevant operand. All activation and KV widths here are 16, so the listed activation clipping ratios have no effect in that function.

**Comparison.** Asymmetric **calibration** means pairing two input streams, independently of the symmetric weight grid. [The two-bit script](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_r_2bit.sh#L10-L28) also selects C4, differing from Table 2. It enables [norm fusion, rotation and online Hadamard flags](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L77-L97) before fitting. [The offline rotation](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/rotation_utils.py#L216-L250) changes embeddings, the language head, attention and MLP projections. The online wrapper implementation is unavailable.

## 2. Establish the original output as the reference

**Main body.** [§3.3, Eqs. (5)–(8), p. 4](https://openreview.net/pdf?id=LWYZ1nNkJl#page=4) compares a quantized path with inputs $X$ against a floating-point path with inputs $\widetilde X$. [§4.1, Eqs. (9)–(14), p. 5](https://openreview.net/pdf?id=LWYZ1nNkJl#page=5) identifies the drift that arises when the reference itself uses the compensated weight $W^{(j)}$ in place of $W^{(0)}$.

For the current projection the reference residual is
$$
W^{(0)}\widetilde X-W^{(j)}X
= W^{(j)}(\widetilde X-X) + (W^{(0)}-W^{(j)})\widetilde X.
$$
The first term measures upstream input error. The second is the compensation-aware error. It starts at zero but can be nonzero even with identical inputs.

**Released code.** [Model loading](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/model_utils.py#L41-L50) fixes 2,048 tokens. [The parser](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/utils.py#L76-L83) defaults to seed zero. [C4 sampling](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/data_utils.py#L33-L72) uses a hard-coded local training shard, samples documents and takes one random window per accepted document. A document of exactly 2,048 tokens passes the length check but gives a negative upper bound for the offset. The script's batch size of eight is for evaluation. Calibration uses one sequence at a time.

[fake_quant/gptaq_utils_r.py, L20–L27](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L20-L27) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
        W = layer.weight.data.clone()
        self.W_org = W.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.dXXT = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.fp_inp = []
```

**Comparison.** `W_org` is captured when the projection's solver is constructed. In the rotated run this means **after** rotation. The later solver [clones the working weight](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L49-L67) and promotes both copies to FP32. The original copy is protected from compensation, subject to identical dead-column removal and permutation.

## 3. Replay the teacher once and the student once per projection group

**Main body.** [Figure 1, p. 4](https://openreview.net/pdf?id=LWYZ1nNkJl#page=4) shows two streams. [§4.2, Eqs. (15)–(17), p. 5](https://openreview.net/pdf?id=LWYZ1nNkJl#page=5) expands the residual as a sum of column contributions.

**Released code.** [The interceptor](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L223-L270) disables cache use, captures inputs to decoder block zero and reuses the last attention mask, position IDs and position embeddings.

[fake_quant/gptaq_utils_r.py, L273–L281](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L273-L281) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
    sequential = [
        ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
        ['self_attn.o_proj.module'],
        ['mlp.up_proj.module', 'mlp.gate_proj.module'],
        ['mlp.down_proj.module']
    ]

    fp_inputs_cache = model_utils.FPInputsCache(sequential)
    fp_inps = inps.clone()
```

[The teacher pass](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L283-L294) requests that activation quantization be disabled. It advances `fp_inps` through the untouched block while [the hooks](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/model_utils.py#L186-L219) store transposed **inputs** to all seven projections. The returned activation settings are then restored. [Student replay](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L296-L342) hooks just the first member of each group. The other members reuse its two moment tensors.

**Comparison.** K/V/Q share a single input, as do up/gate. The output projection sees already changed attention projections and the down projection sees the changed MLP expansion. This is sequential calibration within a decoder block. The teacher activations were captured before any of these changes.

## 4. Build the two products needed for the correction

**Main body.** [§4.2, Eqs. (18)–(20) and Algorithm 1, lines 1–3, p. 6](https://openreview.net/pdf?id=LWYZ1nNkJl#page=6) need $XX^\top$, $(\widetilde X-X)X^\top$ and $\widetilde X X^\top$. Only the first two need separate accumulation.

**Released code.** [The hook](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L29-L47) counts sequences before flattening tokens into columns and consumes one cached teacher matrix after each update.

[fake_quant/gptaq_utils_r.py, L39–L47](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L39-L47) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.dXXT *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
        dX = self.fp_inp[0].float() * math.sqrt(2 / self.nsamples) - inp
        self.dXXT += dX.matmul(inp.t())

        del self.fp_inp[0]
```

**Comparison.** After $N$ single-sequence calls, the moments are $H=(2/N)XX^\top$ and $D=(2/N)(\widetilde X-X)X^\top$ for concatenated token columns. The denominator counts sequences. [The solver](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L52-L67) clones $T=D+H$ as `xhat_x` before setting dead diagonals to one, zeroing affected columns of $D$ and clearing those columns in both weight copies. The identity $T=(2/N)\widetilde X X^\top$ therefore refers to the moments before those edits for the first member.

[The shared tensors](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L330-L342) are assigned by reference. Dead-diagonal replacement happens before [the permutation makes fresh tensors](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L77-L84). If any exact zero diagonal is present, a later sibling can inherit a one and skip the same dead-column check. This is a conditional consequence of the assignment order. Actual dead columns were not measured.


## 5. Precompute two strictly upper correction matrices

**Main body.** [§4.2, Eq. (20), p. 6](https://openreview.net/pdf?id=LWYZ1nNkJl#page=6) applies an upper triangular mask to a product involving the inverse Cholesky factor. This avoids recomputing a full residual against every calibration token for every column.

**Released code.** [Activation ordering](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L77-L84) processes decreasing diagonal entries of $H$ and applies the same permutation to both weights and both axes of the three matrices. This changes which features occupy a group of 128. [Damping and factorization](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L89-L94) give the upper factor $U$ satisfying $U^\top U=(H+0.01\operatorname{mean}(\operatorname{diag}H)I)^{-1}$.

[fake_quant/gptaq_utils_r.py, L99–L102](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L99-L102) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
        P = alpha * ((self.dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv
        B = alpha * torch.diag(self.dXXT @ Hinv.T) * torch.diag(Hinv.T)
        C = alpha * torch.diag(self.xhat_x @ Hinv.T) * torch.diag(Hinv.T) 
        R = alpha2 * ((self.xhat_x @ Hinv.T).triu_(diagonal=1)) @ Hinv 
```

**Comparison.** With $\mathcal U$ retaining only entries strictly above the diagonal, the two active corrections are
$$
P=0.25\,\mathcal U(DU^\top)U,\qquad
R=0.25\,\mathcal U(TU^\top)U.
$$
The code names the paper's $P_1,P_2$ as `P,R`. [The method default](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L49-L51) supplies the first 0.25, [the local assignment](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L94-L102) fixes the second and [the call](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L335-L340) passes neither coefficient. Eq. (20) prints no such multipliers. A common normalization of both moments cancels against the two inverse factors under proportional damping, so the quarter factors change correction strength. The two diagonal vectors `B,C` are [sliced](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L127-L134) but absent from the active updates.

## 6. Quantize one column and update its neighbors

**Main body.** [Eq. (21) and Algorithm 1, lines 4–10, p. 6](https://openreview.net/pdf?id=LWYZ1nNkJl#page=6) add the two correction terms to a GPTQ-style update. [§5, p. 7](https://openreview.net/pdf?id=LWYZ1nNkJl#page=7) describes the weight clipping criterion.

**Released code.** [The quantizer call site](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L299-L314) requests per-channel symmetric fitting with `mse=args.w_clip`. [The inner loop](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L119-L151) uses 128-column blocks and refreshes parameters at every group boundary from the already corrected working matrix. The group size and block size coincide here. The submitted tree leaves the actual MSE search, rounding ties, step and zero-point rules unresolved.

[fake_quant/gptaq_utils_r.py, L172–L177](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L172-L177) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d

                WF1[:, i] = w.clone()
```

[fake_quant/gptaq_utils_r.py, L179–L182](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L179-L182) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
                if mode == 'org':
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0)) - (W_org1[:,i]-w).unsqueeze(1).matmul(R1[i, i:].unsqueeze(0))
                elif mode == 'allw':
                    W1[:, i+1:] -= err1.unsqueeze(1).matmul(Hinv1[i, i+1:].unsqueeze(0)) - w.unsqueeze(1).matmul(P1[i, i+1:].unsqueeze(0)) - (W_org1[:,i]-w).unsqueeze(1).matmul(R1[i, i+1:].unsqueeze(0))
```

**Comparison.** Write $w$ for the current continuous column, $q$ for the quantizer's return and $w_0$ for the matching original column. The update on later columns is
$$
-\frac{w-q}{U_{jj}}U_{j,>j} + wP_{j,>j} + (w_0-w)R_{j,>j}.
$$
The third term is the addition to [the bundled GPTAQ update](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils.py#L113-L129). It uses the drift **before** rounding the current column. The sign of the correction follows from subtracting a difference in the source. For the first column $w=w_0$, so this addition vanishes. By the second column previous corrections can already make it nonzero.

## 7. Inspect the values used in the delayed matrix update

**Main body.** [Algorithm 1, line 11 and discussion below Eq. (21), p. 6](https://openreview.net/pdf?id=LWYZ1nNkJl#page=6) delay all corrections to columns beyond the block.

**Released code.** [The branch selection](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L106-L117) uses `allw` for three bits and `org` for two bits. [The signed bounds](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L151-L160) come from the quantizer's scale and maximum code.

[fake_quant/gptaq_utils_r.py, L189–L192](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L189-L192) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
            if mode == 'org':
                W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:]) - (W_org1 - W1).matmul(R[i1:i2, i2:])
            elif mode == 'allw':
                W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:]) - (W1.clamp(min=fq_min, max=fq_max)).matmul(P[i1:i2, i2:]) - (W_org1 - W1.clamp(min=fq_min, max=fq_max)).matmul(R[i1:i2, i2:])
```

**Comparison.** The two paths differ in the contents of `W1` when this product runs.

| Path | Column retained in the working block | Operand multiplied into the two delayed corrections |
|---|---|---|
| W3, `allw` | The inner update starts at $j+1$, leaving $w$ at $j$. | Clamp each continuous column to its row's representable bounds. Use this clamped matrix and its difference from the original. |
| W2, `org` | The update starts at $j$. The correction matrices have zero diagonal, so subtracting $(w-q)U_{jj}/U_{jj}$ leaves $q$ up to floating-point error. | Use this updated matrix and its difference from the original. |

Both paths use the same scaled rounding-error matrix for the standard tail correction. The explicit `WF1` copy is unused in that product. `Q1` supplies the actual saved weight in both cases. The distinction affects **future columns**, even if a current column has already received the same quantizer output. The manuscript's compact update does not specify this bit-dependent clamp or operand choice.

## 8. Restore column order, replay the block and evaluate

**Main body.** [§5, pp. 6–7](https://openreview.net/pdf?id=LWYZ1nNkJl#page=6) specifies perplexity and downstream evaluation.

**Released code.** [The solver](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L194-L204) reverses the activation permutation and overwrites the projection weight with the returned values in the original dtype. [The driver](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L341-L366) stores a quantizer object per projection and replays the modified block before advancing the student.

[fake_quant/gptaq_utils_r.py, L347–L354](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/gptaq_utils_r.py#L347-L354) · commit `354a96255e1738e4063212599402503e43e2013d`

```python
        error_list = []        
        for j in range(args.nsamples):
            error = torch.mean((outs[j] - fp_inps[j]) ** 2).item()
            error_list.append(error)
        mean_error = sum(error_list) / len(error_list)
        print(f'\nLayer {i} Mean Squared Error after GPTAQ: {mean_error:e}')

        fp_inputs_cache.clear_cache()
```

**Comparison.** This mean output discrepancy is logged after the block. It does not train the quantizers or correct the measured error again. The [optional save branch](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L131-L149) is off in the two scripts. The evaluator takes [complete windows in batches of eight](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/eval_utils.py#L43-L76), [replays each layer and computes shifted cross entropy](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/eval_utils.py#L95-L149), then [the driver](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/main_r.py#L154-L178) requests six zero-shot tasks. [WikiText2 and C4 evaluation](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/data_utils.py#L6-L53) depend on local files. The driver loops over both names, but the final log uses [the parser's `eval_dataset` field](https://github.com/list0830/ResComp/blob/354a96255e1738e4063212599402503e43e2013d/fake_quant/utils.py#L78-L83), which defaults to WikiText2. The printed label alone cannot identify the second corpus.

**Verification boundary.** The paired moments, residual algebra, update order and intended evaluation are inspectable. Missing imports, local model and dataset paths and the unavailable wrapper and quantizer implementations prevent verification of a complete executable pipeline. The available writeback is to dense weights. No packed inference implementation, numerical stability claim or benchmark result was verified.
