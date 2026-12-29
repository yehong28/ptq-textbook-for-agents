# STAR-KV | How does a learned threshold become a stored cache width?

**Priyansh Bhatnagar, Ashkan Moradifirouzabadi, Se-Hyun Yang, SeungJae Lee, Jungwook Choi and Mingu Kang.** *STAR-KV: Low-Rank KV Cache Compression via Soft Thresholding for Adaptive Rank Control*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf)

**Release.** [PriyanshBhatnagar/STAR-KV at `7ac7611534ff611d303d1fc790027aecb2205177`](https://github.com/PriyanshBhatnagar/STAR-KV/tree/7ac7611534ff611d303d1fc790027aecb2205177) is checked out at `ptq/codebases/git-clones/PriyanshBhatnagar/STAR-KV/7ac7611534ff611d303d1fc790027aecb2205177`. The LongChat recipe trains ranks, freezes and rounds them, then fits the smaller model further. Quantization is a later option. Its nominal average precision and the bytes written by the decode kernels differ.

## 1. Factorize on two different axes

**Main body.** [§4.3, Eqs. (6)–(10), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=5) compare the relative spectral truncation error of K and V and explain why a joint basis can fit at least as well as separate head bases at the same aggregate rank. [§4.3.3, Figure 7 and Eq. (11), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=6) spend the more flexible basis on V, whose reconstruction can follow attention weighting. Keys use cheaper headwise reconstruction.

[README.md, L84–L90](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/README.md#L84-L90) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```bash
python train.py \
--model lmsys/longchat-7b-v1.5-32k \
--output fused_weights.pt \
--epochs 1 --lr 2e-5 --seq-len 8192 --num-samples 5000 \
--alpha-lr 1e-2 --alpha-samples 3000 --comp-weight-k 0.01 --comp-weight-v 0.01 --kd-weight 1.0 \
--comp-ratio 0.75 --skip-layers 0 1 2 31 \
--rank-multiple-k 16 --rank-multiple-v 32
```

[The teacher is frozen in BF16](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L279-L289). [The student is converted to FP32 for replacement and returned to BF16](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L292-L295). [The replacement walks unskipped layers](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L914-L933), so layers 0, 1, 2 and 31 in this command stay outside the decomposition.

[model.py, L333–L338](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L333-L338) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
        H = Out // Hd
        W_heads = W.view(H, Hd, In)

        U_blocks, S_blocks, V_blocks = [], [], []
        for h in range(H):
            Uh, Sh, Vh = torch.linalg.svd(W_heads[h], full_matrices=False)
```

[The K factors preserve head boundaries](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L343-L359) and [receive separate trainable diagonals](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L268-L285). [V uses a single SVD and diagonal over the whole projection](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L370-L386). In PyTorch orientation the right factor first projects token rows to latent coordinates. The learned diagonal then scales these coordinates and the left factor reconstructs the head outputs.

## 2. Learn the cutoffs under a teacher loss

**Main body.** [§4.1.2, Eqs. (1)–(2), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=4) distinguish a final hard cutoff from a shifted tanh during fitting. [The layer constructor sets sharpness 50 and c = 0](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L164-L175).

[soft_thres_layer.py, L23–L26](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/soft_thres_layer.py#L23-L26) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
        tanh = torch.tanh(s * (x - alpha))
        coef = torch.where(x > alpha, x, -c)
        output = coef * tanh
        return output
```

The sign of the code's −c has no effect here. Equality returns zero and [the custom backward uses the lower branch there](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/soft_thres_layer.py#L29-L44). [The search counts entries strictly above α](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L207-L210). Eq. (1) includes equality in its hard indicator, which would matter at a positive exact tie.

[§5.1, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=7) describes learning thresholds on 3,000 FineWeb-Edu samples. The [release streams the training split and separates validation blocks](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L435-L450) from [token sequences concatenated to fixed length](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L101-L121). [Dataset and batch defaults](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L156-L172) and the command above give 5,000 blocks of length 8,192 at batch size one. The first phase has a 3,000-step ceiling. The remaining blocks allow recovery.

[train.py, L551–L555](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L551-L555) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
            mask = shift_labels != tokenizer.pad_token_id
            kd_loss = F.kl_div(
                F.log_softmax(shift_s, dim=-1)[mask],
                F.softmax(shift_t, dim=-1)[mask],
                reduction="batchmean",
```

This implements teacher-to-student KL from [§4.2, Eqs. (3)–(5), pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=4) over valid next-token positions. The student supplies log probabilities and the teacher supplies probabilities. [Separate exponential sums](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L138-L145) implement Eq. (11), using one parameter per K head and one per joint V.

[train.py, L562–L567](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L562-L567) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
            if not phase2_entered:
                if not k_frozen:
                    c_loss_k = comp_loss_k(model)
                if not v_frozen:
                    c_loss_v = comp_loss_v(model)
                loss = loss + args.comp_weight_k * c_loss_k + args.comp_weight_v * c_loss_v
```

The recipe weights each active compression term by 0.01 and KL by one. [The first optimizer also updates non-threshold parameters](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L459-L488). The initial singular vectors and values need not remain an exact SVD during training.

## 3. Budget the rounded ranks and freeze them

**Release choice.** [Cache elements per token are the default accounting unit](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L228-L231). [The counters sum aligned K head widths and joint V widths](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L689-L718) over [the decomposed projections only](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L732-L745). [K is charged at least its exported tile width](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L313-L320). The configured 75% operates on this subset.

[train.py, L385–L389](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L385-L389) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    W = full_k_params + full_v_params
    k_comp_rate = min(T + 2.0 * delta * full_v_params / W, 0.99)
    v_comp_rate = max(T - 2.0 * delta * full_k_params / W, 0.01)
    k_budget = int((1.0 - k_comp_rate) * full_k_params)
    v_budget = int((1.0 - v_comp_rate) * full_v_params)
```

[Slack is 0.015](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L79-L79), and [at C = 0.75 the default offset is 0.05](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L363-L374). For equal original K and V widths this gives target reductions of 78.5% and 68.5%, hence 73.5% jointly before integer budgets. This arithmetic describes the stopping rule. Actual checkpoint widths depend on the training trajectory.

After each update [a floor of eight is requested](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L188-L190) and [applied to K and V thresholds](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L565-L581). [Each side freezes its α parameters when its own budget is met](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L584-L616). [Both sides meeting budget or hitting the step ceiling initiates the next phase](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L618-L631).

[model.py, L186–L191](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L186-L191) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
        rank = max(1, min(int(rank), self.diag.numel()))
        idx = torch.topk(self.diag.detach().float(), rank).indices
        mask = torch.zeros_like(self.keep_mask)
        mask[idx] = 1.0
        self.keep_mask.copy_(mask)
        self.rank_frozen.fill_(True)
```

[The code rounds K ranks up to multiples of 16 and V ranks to multiples of 32 for this command](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L638-L651). It chooses the largest learned diagonal entries by value. [A frozen mask restores their full learned coefficients](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L194-L205). Rounding can bring back directions attenuated or excluded by the soft gate.

[model.py, L518–L521](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L518-L521) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
        cols = col + keep
        VS_blocks.append(V_eff[cols] * s_eff[keep, None])
        U_blocks.append(U_eff[h * Hd:(h + 1) * Hd][:, cols])
        ranks.append(int(keep.numel()))
```

[The key conversion concatenates the reduced right factors and rebuilds the block-diagonal left factor](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L524-L533). [Joint V receives the same diagonal fusion](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L480-L498). The release calls the combined down-projection `VS`. [Recovery starts a new optimizer at 5 × 10⁻⁶](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L636-L653), with the compression losses now inactive. [Validation KL selects the saved state dictionary](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/train.py#L514-L525).

## 4. Rotate two unequal parts of the latent space

**Main body.** [§4.4, Figure 8 and Eq. (12), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=6) protect the leading high-energy coordinates separately. The size inequality printed after Eq. (12) puts the outlier block on the larger side. The accompanying 20% rule and [quantization description on p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=8) instead allocate four bits to the leading fifth and three to the remainder.

[Reload detects the fused format and infers skipped layers from the checkpoint](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L857-L874). [The evaluation driver folds rotations only under `--kv-quant`](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/eval.py#L266-L274). [The width is floor(0.2r)](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L70-L77), using leading positions directly, without remeasuring channel magnitudes on a fresh input.

[kv_quant.py, L93–L102](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L93-L102) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    T = torch.eye(rank, dtype=torch.float64)
    for a, n in ((0, n_out), (n_out, rank - n_out)):
        if n <= 1:
            continue
        m = 1 << (n.bit_length() - 1)
        H = torch.ones(1, 1, dtype=torch.float64)
        while H.shape[0] < m:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        signs = torch.where(torch.rand(m, generator=generator) < 0.5, -1.0, 1.0).to(torch.float64)
        T[a:a + m, a:a + m] = signs[:, None] * H / math.sqrt(m)
```

Within each part, the largest leading power-of-two subspace gets a signed, normalized Hadamard transform. The remainder remains an identity. For example, rank 32 splits into 6 and 26 channels, of which 4 and 16 are rotated.

[model.py, L1642–L1647](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1642-L1647) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
        for r in ranks:
            no = kv_quant.n_outlier(r, outlier_ratio)
            T = kv_quant.block_hadamard(r, no, gen).to(VS.device)
            VS[a:a + r] = (T.T @ VS[a:a + r].double()).to(VS.dtype)
            U[:, a:a + r] = (U[:, a:a + r].double() @ T).to(U.dtype)
            blocks.append((a, no, r))
```

The [folding routine uses a seeded generator and rejects repeated application](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1624-L1641). Orthogonality cancels the paired factors before rounding. K has one partition per head and V one per layer.

## 5. Distinguish the grid from the storage format

[The evaluation switch](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/eval.py#L288-L300) selects [round-and-restore simulation](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L123-L137) unless Triton is requested as well. [The packed decode implementation requires multi-head attention](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1478-L1483). The [cache update packs both latent projections and appends their scale tensors](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L87-L101).

[kv_quant.py, L233–L237](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L233-L237) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    is_out = lane < NOUT
    a_out = tl.maximum(tl.max(tl.where(is_out, tl.abs(x), 0.0), 0), EPS_)
    a_in = tl.maximum(tl.max(tl.where((lane >= NOUT) & (lane < W_H), tl.abs(x), 0.0), 0), EPS_)
    s_out = tl.extra.cuda.libdevice.div_rn(a_out, 7.0)
    s_in = tl.extra.cuda.libdevice.div_rn(a_in, 3.0)
```

[The K packer rounds into signed four- and three-bit ranges](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L241-L243). Both then receive an offset of eight.

[kv_quant.py, L244–L246](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L244-L246) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    n = (q + 8.0).to(tl.int32)
    even, odd = tl.split(tl.reshape(n, (BLOCK // 2, 2)))
    byte = (even | (odd << 4)).to(tl.uint8)
```

[The K arrays allocate one byte per pair plus two BF16 scales per head and token](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L254-L262). [V packs its parts separately](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L276-L291), [rounds the row to eight bytes](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L191-L198) and [stores two BF16 scales per token](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L294-L304). Thus 3.2 bits is the ideal weighted precision at a 20/80 split. The payload uses four-bit slots throughout, before alignment and scale overhead.

## 6. Read the packed history

[Multi-token prefill follows the regular attention implementation](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1712-L1714), which [writes low-rank states](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1251-L1258) but [computes the current prompt with dense projections and SDPA](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1266-L1300). A single-token step [rotates Q and appends the new latents](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1715-L1724).

[model.py, L1726–L1727](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1726-L1727) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    ab = kv_quant.fold_q(q, self.k_proj.U, m.head_of_lane, self.scaling, self.rope_attn_scaling)
    logits = kv_quant.abx_z(ab, lay.keys, lay.key_scales, m.tiles, self.rope_inv_freq)
```

[The key kernel combines position factors and projected queries with the unpacked, rescaled K coordinates](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/kv_quant.py#L390-L412). It accumulates across rank tiles until the last tile of a head. After masking and softmax, value weighting precedes reconstruction, as motivated by [§3.3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=3).

[model.py, L1730–L1733](https://github.com/PriyanshBhatnagar/STAR-KV/blob/7ac7611534ff611d303d1fc790027aecb2205177/model.py#L1730-L1733) · commit `7ac7611534ff611d303d1fc790027aecb2205177`

```python
    p = F.softmax(logits, dim=-1).to(q.dtype)
    pv = kv_quant.pv_fold(p.squeeze(2), lay.values, lay.value_scales, m.nout_v, m.rank_v)
    out = torch.bmm(pv.to(q.dtype).transpose(0, 1), self.v_proj.U_by_query_head).transpose(0, 1)
    return self.o_proj(out.reshape(B, 1, -1)), None
```

**Evidence boundary.** The release distinguishes trained factors, simulated quantization and the packed MHA cache. The stopping calculation and storage accounting above are derived from source. No checkpoint was trained or loaded and no latency, accuracy or kernel equivalence was measured.
