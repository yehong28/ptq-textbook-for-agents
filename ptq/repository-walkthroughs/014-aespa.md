# aespa | How a single projection sees the rest of attention

**Junhan Kim, Chungman Lee, Eulrang Cho, Kyungphil Park, Ho-young Kim, Joonyoung Kim and Yongkweon Jeon.** *Towards Next-Level Post-Training Quantization of Hyper-Scale Transformers*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf)

aespa assigns discrete weights to one projection at a time. Its objective uses information from the other projections in the same attention module. A single pass over calibration windows supplies the matrices that the rounding optimizer will reuse for every iteration. A second pass carries the newly quantized block's outputs into the next block.

**Execution path.** The [OPT-125M example](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/README.md#L25-L36) comes from `SamsungLabs/aespa` at [commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`](https://github.com/SamsungLabs/aespa/tree/7f62dbe8c29862afa622379a3d20d161d4d58a43). The local source snapshot is `ptq/codebases/collection/SamsungLabs/aespa/7f62dbe8c29862afa622379a3d20d161d4d58a43`. Each code block quotes that snapshot.

**Notation.** $X$ holds input tokens in columns. $A_h$ is the attention probability matrix for head $h$. $Q_h,K_h$ have tokens in rows. $E$ is the current decoded weight minus the reference weight. Below, $H$ denotes the implementation's input-side moment and $G_h$ its output-side moment.

## 1. Choose the weight-only path

**Main body.** [§3.2, Eqs. (7)–(8), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=4) proposes separate projection fits with the other projections held fixed. [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=7) combines Z-FOLD grid selection, OPTQ initialization and AdaRound on 128 C4 segments of length 2,048.

**Released code.**

[README.md, L35–L35](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/README.md#L35-L35) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```bash
python main.py --model_path facebook/opt-125m --calib_data c4 --nsamples 128 --seqlen 2048 --seed 0 --w_bits 2 --block_v --use_zfold --optq_init --act_order --learn_rounding
```

[The parser](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/utils.py#L20-L53) leaves `w_sym` and `save_model` false, so this is a two-bit asymmetric fit with no model export by default. [The option builder](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/utils.py#L56-L75) passes activation ordering through because OPTQ initialization is on. It passes both rounding penalties because learned rounding is on. [The entry point](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/main.py#L10-L31) loads [OPT at the checkpoint dtype](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/model_utils.py#L9-L13), switches to evaluation mode and takes the `w_bits < 16` branch. [Decoder selection](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/model_utils.py#L44-L71) resolves to `model.model.decoder.layers`.

**Comparison.** The command enables all three fitting stages and the attention-specific value objective. The generic parser defaults leave those switches off. No activation grid is fitted.

## 2. Draw the windows and cache block inputs

**Main body.** [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=7) specifies the sample count and length. It leaves the file choice and exact token offsets open.

**Released code.** [The calibration cache](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/data_utils.py#L129-L141) uses model family, dataset, sample count, length and seed. A cache hit bypasses tokenization. A miss loads the model tokenizer, [seeds Python's random generator](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/data_utils.py#L114-L123) with zero and draws documents with replacement from the first English training shard.

[data_utils.py, L52–L65](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/data_utils.py#L52-L65) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        traindata = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
```

The start bound excludes the last otherwise valid window. If an accepted document contains exactly 2,048 tokens, `randint(0,-1)` would have no valid value. This is a conditional source-level edge case. The [first-block catcher](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L84-L126) consumes only the token IDs, ignoring the constructed labels.

[quantize.py, L111–L117](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L111-L117) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        def forward(self, inp, **kwargs):
            inps[self.n_data] = inp[0]
            if self.n_data == 0:
                for key, value in kwargs.items():
                    block_kwargs[key] = value
            self.n_data += 1
            raise ValueError
```

**Comparison.** The cache stores one FP32 hidden-state array per segment and keyword arguments from the first call. The [quantization driver](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L17-L38) disables the KV cache, leaves rotary processing inactive for OPT and moves the current decoder block into FP32. Later replay uses the first window's metadata throughout. Equal-length unpadded causal windows are the intended setting. The data cache key does not pin a tokenizer revision.

## 3. Initialize the asymmetric grid and collect the common moment

**Main body.** [Eq. (3), p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=2) rounds a scaled weight, adds a zero point, clamps the code and decodes. [Eqs. (5)–(6), pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=3) rewrite layer output error as a weight trace against the input second moment.

**Released code.** [Each linear layer](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L38-L50) receives a wrapper and a per-output-row quantizer. Its [initial range](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantizer.py#L25-L54) includes zero. A constant zero row receives endpoints $-1$ and $1$. The initial step is $(x_{\max}-x_{\min})/3$, the zero point is the nearest integer to $-x_{\min}/s$, and the [input-coordinate multiplier](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantizer.py#L81-L95) starts at one. These are initial values for the later grid search.

[aespa.py, L27–L35](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L27-L35) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))  # shape = [BL, d]
        inp = inp.t()  # shape = [d, BL]

        n_current = inp.shape[-1]
        self.H *= self.n_data_in / (self.n_data_in + n_current)
        self.n_data_in += n_current
        inp = math.sqrt(2 / self.n_data_in) * inp.float()
        self.H += inp.matmul(inp.t())
```

**Comparison.** If $N$ tokens have been seen, the accumulator represents $H=2\sum XX^\top/N$. The old total is rescaled by its token-count fraction before adding the new contribution. No mean is subtracted. The [hook installer](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L176-L198) omits separate Q and K input hooks because V receives the same input. The output projection and the two feed-forward matrices each get their own ordinary input statistics, as specified by footnote 6 on [p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=6).

## 4. Compute the value projection's head-specific metric

**Main body.** Holding Q and K fixed makes the value error $E_V X A_h^\top$ in [Eqs. (9)–(10), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=5). [Eqs. (17)–(18), p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=6) give the associated row Hessian $2\mathbb E[XA_h^\top A_hX^\top]$.

**Released code.** [The value branch](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L182-L193) copies the block keyword arguments, requests attention probabilities and captures the input to the value projection. The original block runs once per window.

[quantize.py, L212–L223](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L212-L223) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
    for j in range(len(inps)):
        if block_v:
            attn_probs = transformer_block(inps[j].unsqueeze(0), **block_kwargs)[-1]  # shape = [B, H, L, L]
            inps_value = hook_inps.pop().unsqueeze(dim=1)  # shape = [B, 1, L, d]
            inps_value = attn_probs @ inps_value  # shape = [B, H, L, d]
            inps_value = inps_value.transpose(0, 1).view((n_heads, -1, inps_value.shape[-1])).transpose(-1, -2).contiguous()  # shape = [H, d, BL]

            n_current = inps_value.shape[-1]
            H_value *= n_data / (n_data + n_current)
            n_data += n_current
            inps_value = math.sqrt(2 / n_data) * inps_value.float()
            H_value += inps_value @ inps_value.transpose(-1, -2)
```

**Comparison.** The captured operand is $X^\top$ with a singleton head dimension. Multiplication computes $A_h X^\top$ directly, and the following transpose and Gram product give the matrix in Eq. (18), averaged per token. Forming $A_h^\top A_h$ explicitly is unnecessary. [The final assignments](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L240-L248) first give Q and K the ordinary V input moment, then replace V's own moment with the head-specific result. The three wrappers therefore do not all use the same Hessian.

## 5. Exchange the query and key moments

**Main body.** [Eqs. (11)–(16), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=5) linearize softmax and use an upper bound to obtain a surrogate for each projection. [Eqs. (19)–(22), p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=6) factor an expected Kronecker product into separate moments. This second approximation lets the implementation avoid storing the full joint matrix.

**Released code.** With `learn_rounding` enabled and no rotary transformation, [the output hooks](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L195-L198) receive the Q and K projection outputs before attention.

[aespa.py, L43–L51](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L43-L51) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        head_dim = outs.shape[-1] // n_heads
        outs = outs.view(outs.shape[0], outs.shape[1], n_heads, head_dim).transpose(1, 2).contiguous()  # [B, H, L, d_h]
        outs = outs.transpose(0, 1).view(n_heads, -1, head_dim).transpose(-1, -2).contiguous()  # [H, d_h, BL]

        n_current = outs.shape[-1]
        self.cov_out *= self.n_data_out / (self.n_data_out + n_current)
        self.n_data_out += n_current
        outs = math.sqrt(2 / self.n_data_out) * outs.float()
        self.cov_out += outs @ outs.transpose(-1, -2)
```

[quantize.py, L255–L257](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L255-L257) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        if rot_emb is None:
            wrappers[QKV_NAMES["query"]].cov_G = wrappers[QKV_NAMES["key"]].cov_out
            wrappers[QKV_NAMES["key"]].cov_G = wrappers[QKV_NAMES["query"]].cov_out
```

**Comparison.** Q's left factor is the head-wise key moment and K's is the query moment. These are taken from the full-precision current block on inputs supplied by the already processed prefix. No softmax Jacobian is stored. Each $G_h$ and $H$ carries a factor of two with token normalization. Before damping, the Q/K trace therefore has a factor of four relative to the product of token-averaged raw moments. V has a factor of two. Such scaling matters when combining the reconstruction loss with a fixed rounding penalty. The exact V identity and the approximate Q/K objectives have different justifications.

## 6. Prepare the curvature and choose which scales are shared

**Main body.** [§3.4, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=5) first fixes quantization parameters and then learns integer assignments. [Appendix A, Algorithm 1 and Table 4, p. 14](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=14) distinguish the row Hessian used for setting the grid from the full reconstruction loss used during rounding.

**Released code.** [The OPT mapping](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/model_utils.py#L90-L101) enables Z-FOLD for Q, K, V, the attention output, `fc1` and `fc2`. [The dispatcher](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L214-L238) fits one shared input multiplier vector $\zeta$ for Q/K/V, then [individual vectors](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L54-L67) for the other three. The [group fit](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L144-L163) clones weights and moments before modifying them.

[quant_utils.py, L38–L47](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L38-L47) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
    diagonals = torch.diagonal(H, dim1=-2, dim2=-1)  
    idx_dead = (diagonals == 0)  

    # Set the corresponding columns of W to 0 and replace the dead neurons in H with the given value  
    mask = ~idx_dead.unsqueeze(-2)
    W *= mask  
    H.diagonal(dim1=-2, dim2=-1)[idx_dead] = replace  

    if apply_damping:
        H = damping(H, percdamp)
```

**Comparison.** Exactly zero diagonal entries zero the corresponding columns in that head and receive the [default replacement](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/utils.py#L45-L51) $1/2048$. [Damping](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L22-L29) adds one percent of the post-replacement mean diagonal separately per Hessian. The [rounding path](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L92-L113) starts from fresh clones, so this damping is applied once to each working copy. The multiplier sharing in this stage still couples Q/K/V grids even though their discrete decisions will be learned separately.


## 7. Alternate input multipliers and row grids

**Main body.** [§3.4, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=5) and [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=7) adopt Z-FOLD for scale estimation. [Appendix A, Algorithm 1, step 4, p. 14](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=14) places this before optimizing integer assignments.

**Released code.** Starting from [row scales and unit multipliers](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L132-L163), concatenate the matrices that share an input, divide each column by its current $\zeta_j$, then round and decode on the current row grids.

[quant_utils.py, L206–L211](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L206-L211) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
    W_hat = uniform_quantize(W_stack / zeta, scale, zero, n_bits)
    p = torch.bmm(W_hat.T.unsqueeze(-2), W_stack.T.unsqueeze(-1))
    q = torch.bmm(W_hat.T.unsqueeze(-2), W_hat.T.unsqueeze(-1))
    q = eps * torch.ones_like(q) + q

    return p / q
```

**Comparison.** With decoded column $u_j$ and original column $w_j$, this is $\zeta_j=u_j^\top w_j/(\|u_j\|^2+10^{-10})$. [The outer loop](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L166-L198) substitutes one for an exact zero using an explicit CUDA allocation. It refits each projection's row grids separately. [Ranges](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L99-L129) of $W/\zeta$ include zero and use $[-1,1]$ for an all-zero row. [The search](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L72-L96) shrinks both bounds together from 100% to 1% in one-point steps. Each candidate has step $(\max-\min)/3$ and tests both neighboring integer zero points.

[quant_utils.py, L88–L94](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L88-L94) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
                w_hat = new_scale * (torch.clamp((w_flat / new_scale + new_zeropoint).round(), 0, 2**n_bits - 1) - new_zeropoint)
                delta_w = (w_hat - w_flat) * zeta
                score = torch.sum((delta_w @ H) * delta_w, dim=-1, keepdim=True)

                best_scale = torch.where(score < best_score, new_scale, best_scale)
                best_zero_point = torch.where(score < best_score, new_zeropoint, best_zero_point)
                best_score = torch.minimum(score, best_score)
```

The row score restores the multiplier and uses only $H$. It omits the Q/K output coupling used in the next stage. This search rounds after adding the zero point. [The decoding helper](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L5-L11) rounds first, so an odd zero point can change the decision at exact half ties. [Total perturbation](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L14-L20) sums over the group. A strict increase stops the outer loop, retaining the previous parameters. A tie is accepted. After 30 accepted iterations the reported count would still be 29 because the counter [always subtracts one](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quant_utils.py#L183-L198).

## 8. Seed the rounding choices using OPTQ

**Main body.** [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=7) uses OPTQ to update the full-precision initialization. The distinction between the updated and original weights determines what the later loss measures.

**Released code.** [The wrapper](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L102-L125) arranges rows by head where needed. [Activation ordering](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L133-L153) sorts columns by decreasing diagonal of $H$, permuting both axes of $H$ and the matching $\zeta$ entries. A shared Hessian induces one order. Head-specific V Hessians can induce different orders. [The factorization](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L156-L170) gives upper triangular $U$ with $U^\top U=H^{-1}$ and processes 128 columns per block.

[aespa.py, L172–L179](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L172-L179) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
            for i in range(count):
                W_update[..., i1+i] = W1[..., i]
                
                q = quantize_zfold(W1[..., i].unsqueeze(-1), scale, zero, zeta[..., i1+i].unsqueeze(-1), n_bits).squeeze(-1)
                err1 = (W1[..., i] - q) / U1[..., i, i].unsqueeze(-1)
                W1[..., i:] -= torch.matmul(err1.unsqueeze(-1), U1[..., i, i:].unsqueeze(-2))
                Err1[..., i] = err1
            W[..., i2:] -= torch.matmul(Err1, U[..., i1:i2, i2:])
```

**Comparison.** The assignment to `W_update` saves the current continuous column before its own rounding. The provisional decoded value `q` supplies feedback to the columns still being processed. The inner update handles the current block and the last matrix product updates the remaining blocks. [Undoing the permutation](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L181-L188) puts the continuous seed back in the original input order. Earlier rounding errors can now change which two neighboring grid points are available to a later column.

## 9. Learn one decision per weight with fixed statistics

**Main body.** [§3.4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=6) uses a precomputed reconstruction loss. [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=7) specifies the optimization setup. The detailed rounding relaxation appears in [Appendix F, Eqs. (27)–(28), p. 19](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=19).

**Released code.** [Initialization](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L190-L202) forms the product of row scale and column multiplier. It maps each fractional part of the seed divided by this product through the inverse of [the rectified sigmoid](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L270-L286), $h(s)=\operatorname{clip}(1.2\sigma(s)-0.1,0,1)$. Adam updates only the resulting logits at learning rate 0.015.

[aespa.py, L204–L213](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L204-L213) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
            for i in range(num_iters):
                q = torch.clamp(torch.floor(W_update / scale) + sigm(sb) + zero, 0, 2**n_bits-1)
                q = scale * (q - zero)
                e = q - W_org
                recon_loss = ((e @ H) * e).sum() if cov_G is None else (cov_G * (e @ H @ e.transpose(-1, -2))).sum()
                round_loss = round_loss_func(i, sigm(sb))
                total_loss = recon_loss + round_weight * round_loss
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
```

**Comparison.** The seed fixes the floor. The target is the original weight after dead-column handling. V and ordinary layers use $\sum(EH)\odot E$, where the sum runs over all entries. With a symmetric output moment $G$, the second branch sums $\operatorname{tr}(GEHE^\top)$ over heads. Neither branch reruns attention during optimization. [The command defaults](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/utils.py#L45-L51) and [name test](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L190-L194) choose a rounding coefficient of 1.5 on Q/K/V and 1.0 elsewhere. This distinction matters when using the general settings from §4.1.

[The schedule](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L234-L268) disables the penalty for the first 400 of 2,000 updates. Thereafter it sums $1-|2h-1|^\beta$ with $\beta$ decreasing linearly from 20 toward 2. The last zero-based iteration uses 2.01125. A logit of exactly zero rounds up at hardening.

[aespa.py, L222–L225](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L222-L225) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        Q = torch.clamp(torch.floor(W_update / scale) + (sb >= 0).float() + zero, 0, 2**n_bits-1)
        Q = scale * (Q - zero)

        return Q
```

## 10. Write the weights and advance the calibration stream

**Main body.** [§3.4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=6) describes weight-only reconstruction. [Appendix A, Algorithm 1, p. 14](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=14) gives the block loop.

**Released code.** [Each wrapper](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/aespa.py#L116-L130) overwrites the dense weight in place. [The block driver](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L49-L67) computes all statistics and fits grids before it overwrites any weight in that block.

[quantize.py, L69–L73](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L69-L73) · commit `7f62dbe8c29862afa622379a3d20d161d4d58a43`

```python
        print(f">>> Update inputs for the next Transformer block")
        for j in range(len(inps)):
            inps[j] = transformer_block(inps[j].unsqueeze(0), **block_kwargs)[0]
        
        transformer_blocks[idx_block] = transformer_block.to(device="cpu", dtype=org_dtype)
```

**Comparison.** The next block sees activations from a joint replay with all six projections changed. That replay precedes conversion back to the original parameter dtype. [The driver restores cache behavior](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/quantize.py#L73-L80) and returns the quantizers. Inference already has the decoded product of row and column scales in the dense weights. This path contains no separate folding pass into the preceding layer, integer packing or activation quantization.

[Evaluation and optional saving](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/main.py#L35-L44) operate on the modified model. The example leaves `--save_model` off. [Evaluation](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/eval_utils.py#L8-L30) uses complete test windows, [retains the last captured mask](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/eval_utils.py#L54-L80), and [replays blocks before final normalization, any output projection, the language head and shifted next-token loss](https://github.com/SamsungLabs/aespa/blob/7f62dbe8c29862afa622379a3d20d161d4d58a43/eval_utils.py#L99-L150).

**Verification boundary.** This is a static trace of the linked OPT path. The manuscript and local source support the calculations above. Checkpoint loading, external Transformers behavior, numerical convergence, memory use and deployment on a packed kernel remain untested. No repository code was imported or run.
