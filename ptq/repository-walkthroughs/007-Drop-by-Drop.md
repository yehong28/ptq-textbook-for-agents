# Drop-by-Drop | Which steps actually train the shorter prefixes?

**Liza Babaoglu, Shuangyi Chen and Ashish Khisti.** *Multi-Bitwidth Quantization for LLMs Using Additive Codebooks*, ICLR 2027. [Manuscript](https://openreview.net/pdf?id=HWi9uA3nEe) · [Archived text](https://openreview.net/pdf?id=HWi9uA3nEe) · [Pinned source](https://github.com/liza-babaoglu/Drop-by-Drop/tree/e1d5412dfe40a924125446eaef07f5971f202ffb)

Drop-by-Drop fits a single ordered sequence of additive codebooks for several deployment budgets. Given a pretrained weight matrix and calibration activations, it makes the first few codebooks useful on their own by directly penalizing the errors of selected partial sums. The README’s five-codebook example trains the three- and five-codebook reconstructions together. The four-codebook version is an intermediate operating point with no direct loss term.

**Source boundary.** The local checkout `ptq/codebases/git-clones/liza-babaoglu/Drop-by-Drop/HEAD` resolves to commit `e1d5412dfe40a924125446eaef07f5971f202ffb`. The trace follows Qwen2.5-0.5B-Instruct through calibration, a new layer fit, the raw checkpoint and optional Hugging Face conversion. The two consequential implementation choices are the block-diagonal activation statistic after rotation and the use of full-width reconstruction for both integer assignment search and block fine-tuning.

## 1. Resolve Hadamard plus 35W and split calibration data

**Main body.** Section 5, Figure 4 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6)), introduces loss weights $\alpha_k$ on reconstructions formed from the first $k$ codebooks. Section 6 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6), [p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)) defines 35W and its rotated variant. Algorithm 1, line 1 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), starts from embedded inputs.

**Released code.** [README.md, L75–L88](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/README.md#L75-L88) · [main.py, L39–L56](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L39-L56) · [main.py, L896–L916](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L896-L916) · [main.py, L945–L961](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L945-L961)

[README.md, L79–L80](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/README.md#L79-L80) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```bash
bash scripts/quantize.sh Qwen/Qwen2.5-0.5B-Instruct 5 checkpoints/q05-35W --alpha 35W
for k in 3 4 5; do bash scripts/eval_ppl.sh Qwen/Qwen2.5-0.5B-Instruct checkpoints/q05-35W $k; done
```

[scripts/quantize.sh, L21–L27](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/scripts/quantize.sh#L21-L27) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```bash
python main.py "$MODEL" wikitext2 \
  --nsamples=1024 --val_size=32 --model_seqlen=4096 \
  --num_codebooks="$NCB" --nbits_per_codebook=8 --in_group_size=8 --out_group_size=1 \
  --relative_mse_tolerance=0.01 --lr=1e-4 --steps_per_epoch=100 --init_max_iter=100 --beam_size=1 \
  --finetune_batch_size=32 --finetune_max_epochs=10 --finetune_early_stop=3 --finetune_keep_best --finetune_lr=1e-5 \
  --local_batch_size=1 --offload_activations --seed=0 \
  --resume --save "$SAVE" "$@"
```

[main.py, L41–L41](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L41-L41) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
    "35W": [0, 0, 0.5, 0, 0.5],  # DbyD (35W), 5x8, serves 3/4/5 bits
```

The shell forwards `--alpha 35W` after its defaults. The parser checks the length against the number of codebooks and uses Hadamard unless `--no_hadamard` is present. The actual preset is $(0,0,1/2,0,1/2)$. Calling the same wrapper without an alpha argument would use the single full-width AQLM objective. The second README command is a loop of evaluations of the same fitted checkpoint.

[src/datautils.py, L16–L19](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/datautils.py#L16-L19) · [src/datautils.py, L43–L57](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/datautils.py#L43-L57) · [src/datautils.py, L210–L231](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/datautils.py#L210-L231) · [main.py, L59–L81](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L59-L81) · [main.py, L145–L168](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L145-L168) · [main.py, L187–L210](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L187-L210)

[main.py, L72–L76](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L72-L76) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
    if args.val_size > 0:
        all_ids = torch.randperm(len(data))
        train_ids, val_ids = all_ids[args.val_size :], all_ids[: args.val_size]
        train_data = [data[i] for i in train_ids]
        val_data = [data[i] for i in val_ids]
```

The loader seeds Python, NumPy and PyTorch with zero, joins the WikiText-2 training documents, then samples 1,024 random windows of 4,096 tokens. Windows can overlap. A random permutation reserves 32 sampled sequences for validation, leaving 992 for the fit. A catcher at the first transformer block saves its inputs and forward arguments. The driver disables the KV cache during compression.

## 2. Capture linear inputs and the uncompressed block’s outputs

**Main body.** Algorithm 1, lines 2–4 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), collects an input second moment for each linear. In §5 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6)), samples are columns of $X$, and the matrix in the output error is $H=XX^\top/n$.

**Released code.** [main.py, L691–L695](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L691-L695) · [main.py, L224–L277](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L224-L277) · [src/modelutils.py, L164–L180](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/modelutils.py#L164-L180) · [main.py, L473–L510](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L473-L510) · [aq_engine.py, L56–L79](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L56-L79)

[aq_engine.py, L72–L79](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L72-L79) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        tmp = inp.shape[0]
        inp = inp.t()
        self.XTX *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(1 / self.nsamples) * inp.to(self.XTX.dtype)
        self.XTX += inp.matmul(inp.t())
```

Without `--true-sequential`, the program collects all linear sublayers of a Qwen block in one group. It wraps them temporarily and runs the block on its incoming calibration states before fitting any of them. Each wrapper observes that linear’s own input. The same forward pass saves the target block output. The validation pass separately prepares validation targets. Because `--resume` is active, any existing layer file bypasses this fitting stage. A fresh output directory is needed to infer all layers’ settings solely from the command.

The code flattens batch and sequence dimensions and transposes token rows before multiplying. It rescales the previous mean by the fraction of old tokens and adds the new Gram matrix divided by the total count. This is the normalized second moment in the paper despite the variable name `XTX`. The initial accumulator uses FP64. Multiple devices combine means with sample-count weights ([main.py, L539–L549](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L539-L549)).

## 3. Rotate the weights and inspect which covariances survive

**Main body.** Section 5 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6)) motivates the optional rotation using the Gaussian successive-refinement argument in §4 ([p. 5](https://openreview.net/pdf?id=HWi9uA3nEe#page=5)). Algorithm 1, lines 5–7 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), samples signs, applies a one-dimensional block transform to weights and a two-dimensional block transform to the signed second moment. **Appendix F** ([p. 31](https://openreview.net/pdf?id=HWi9uA3nEe#page=31)) gives the candidate block sizes.

**Released code.** [aq_engine.py, L25–L50](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L25-L50) · [aq_engine.py, L87–L116](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L87-L116)

[aq_engine.py, L99–L105](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L99-L105) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            self.signs = torch.randint(0, 2, (d_in,), device=self.device) * 2 - 1

        if BLOCK > 1:
            W_signed = self.W_raw * self.signs.unsqueeze(0)  # [out, d_in]
            W_blocks = W_signed.view(-1, d_in // BLOCK, BLOCK)  # [out, nblocks, BLOCK]
            W_rotated = fast_walsh_hadamard_transform(W_blocks).view(-1, d_in)
            self.layer.weight.data = W_rotated.to(dtype=self.layer.weight.dtype)
```

The implementation takes the largest divisor of the input dimension among 256, 128, 64 and 32. It samples one sign per input feature and applies an orthonormal butterfly transform along contiguous blocks. With $D$ the diagonal sign matrix and $F$ the block-diagonal normalized Hadamard transform, the rotated weight is $WDF$. Applying the same transform to an input row preserves its dot product with the corresponding unquantized row.

[aq_engine.py, L107–L114](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L107-L114) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            XTX_raw = self.XTX.clone().float()
            XTX_signed = XTX_raw * self.signs.unsqueeze(0) * self.signs.unsqueeze(1)
            XTX_out = torch.zeros_like(XTX_signed)
            for i in range(d_in // BLOCK):
                s, e = i * BLOCK, (i + 1) * BLOCK
                block = XTX_signed[s:e, s:e]
                XTX_out[s:e, s:e] = fast_walsh_hadamard_transform(fast_walsh_hadamard_transform(block).T).T
            self.XTX = XTX_out.to(dtype=self.XTX.dtype)
```

For the exact rotated statistic $F^\top D H D F$, each cross-block submatrix would be transformed on both sides. The code instead initializes zeros and writes only the diagonal squares `[s:e, s:e]`. It preserves correlations within a rotation block and discards correlations between blocks. The full trace objective on [p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6) therefore becomes a block-diagonal approximation when there are nonzero cross-block moments. A one-block matrix has no such omissions. As a simple independent check, two scalar error coordinates in separate blocks with covariance $\rho$ would contribute $2\rho e_1e_2$ to the full quadratic form. That cross term is absent here.

The transformation casts the accumulated statistic to FP32 and writes it back in the accumulator dtype. At block size one the rotation body is skipped. The fit is a finite-codebook construction motivated by the Gaussian result. The theoretical successive-refinement argument alone does not guarantee an optimal operating point for any fitted prefix.

## 4. Initialize one row scale and five residual dictionaries

**Main body.** Section 3.2 ([p. 3](https://openreview.net/pdf?id=HWi9uA3nEe#page=3), [p. 4](https://openreview.net/pdf?id=HWi9uA3nEe#page=4)) describes groups of consecutive weights and sums of codewords. Algorithm 1, line 8 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), calls k-means for the codebooks, assignments and scale.

**Released code.** [aq_engine.py, L118–L131](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L118-L131) · [main.py, L720–L756](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L720-L756) · [src/aq.py, L74–L116](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L74-L116) · [src/aq.py, L119–L134](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L119-L134)

[src/aq.py, L101–L104](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L101-L104) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            if scale_nbits > 0:
                scales = weight_groupwise.norm(dim=(2, 3), keepdim=True) + self.EPS
            else:
                scales = weight_groupwise.flatten(1, -1).norm(dim=-1).view(-1, 1, 1, 1) + self.EPS
```

The shell selects $1\times8$ groups and eight index bits. For $W$ of shape $d_{\rm out}\times d_{\rm in}$, the dictionary tensor has shape $[5,256,1,8]$ and the index tensor has shape $[d_{\rm out},d_{\rm in}/8,5]$. The parser’s zero scale-bit setting means one trainable scale per output row. It is initialized from the entire rotated row’s Euclidean norm plus $10^{-9}$. All groups of that row are normalized by the same scale. The assignment indices have gradients disabled. Both the scales and dictionary values are trainable.

[src/aq.py, L336–L374](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L336-L374) · [src/kmeans.py, L24–L34](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/kmeans.py#L24-L34) · [src/kmeans.py, L48–L104](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/kmeans.py#L48-L104)

[src/aq.py, L374–L380](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L374-L380) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            codes_i, reconstructed_weight_i = find_nearest_cluster(weight_residue, codebook_i, devices=devices)

        codes_i = codes_i.reshape(num_out_groups, num_in_groups, 1)
        codebook_i = codebook_i.reshape(1, codebook_size, out_group_size, in_group_size)
        weight_residue -= reconstructed_weight_i
        codes.append(codes_i)
        codebooks.append(codebook_i)
```

K-means starts from randomly chosen residual vectors, assigns them by nearest squared distance and updates cluster means for up to 100 iterations. Each stage subtracts its reconstruction before the next dictionary is fitted. This is a residual initialization. Subsequent joint updates can change earlier vectors and assignments.

## 5. Optimize continuous parameters against the selected prefixes

**Main body.** Section 5 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6)) and Algorithm 1, lines 9–15 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), aggregate the activation-weighted errors of partial sums. Each group in prefix $k$ is reconstructed as $s_i\sum_{m=1}^k C_m[b_{ijm}]$ in the release’s row-scale convention.

**Released code.** [aq_engine.py, L133–L161](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L133-L161) · [aq_engine.py, L178–L182](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L178-L182) · [aq_engine.py, L209–L235](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L209-L235) · [src/aq.py, L218–L237](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L218-L237) · [src/utils.py, L76–L96](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/utils.py#L76-L96) · [src/utils.py, L99–L124](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/utils.py#L99-L124)

[aq_engine.py, L227–L234](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L227-L234) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
        for k in range(1, total_codebooks + 1):
            codebook_weight = codebook_weights[k - 1]
            if codebook_weight.item() == 0:
                continue
            quantized_weight_k = self.quantized_weight(selection, num_codebooks=k)
            delta_weight = (quantized_weight_k - reference_weight).to(self.XTX.dtype)
            mse_k = (delta_weight @ self.XTX).flatten() @ delta_weight.flatten() / self.quantized_weight.out_features
            total_loss = total_loss + codebook_weight.to(self.device) * mse_k.to(self.device)
```

The pointwise difference is decoded minus reference. Reversing both signs in the quadratic form leaves its value unchanged. Flattening the product and taking a dot product computes $\operatorname{tr}(\Delta_k H\Delta_k^\top)/d_{\rm out}$ with the statistic from step 3. Its token normalization was already applied while accumulating $H$. For 35W the loop evaluates only prefixes 3 and 5. The first three dictionaries receive gradients from both terms. Dictionaries four and five receive only the full-width term. Changing the fourth dictionary can therefore improve the fifth-stage result without improving the fourth-stage result.

[aq_engine.py, L154–L157](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L154-L157) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
                if step == 0 and args.relative_mse_tolerance is not None:
                    if loss.item() / previous_best_loss > (1.0 - args.relative_mse_tolerance):
                        return self.quantized_weight  # early stopping; no updates after last epoch's beam search
                    previous_best_loss = min(previous_best_loss, loss.item())
```

Adam with AMSGrad, betas $(0,0.95)$ and learning rate $10^{-4}$ updates the differentiable parameters for 100 steps in each completed epoch. The relative improvement test runs at the first step of an epoch, before the next optimizer update, comparing against the best previous epoch-start loss. The threshold is 1% and the outer cap is 1,000 epochs ([main.py, L764–L779](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L764-L779)). This test uses the composite loss, even though the intervening discrete search uses a different score.

## 6. Update integer assignments against the full reconstruction

**Main body.** Algorithm 1, line 15 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), puts beam search beside the gradient update. **Appendix F**, Algorithm 2, lines 18–19 ([p. 31](https://openreview.net/pdf?id=HWi9uA3nEe#page=31)), explicitly distinguishes their objectives.

**Released code.** [aq_engine.py, L166–L174](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L166-L174) · [aq_engine.py, L275–L312](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/aq_engine.py#L275-L312) · [src/aq.py, L264–L280](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L264-L280) · [src/beam_search_xtx.py, L63–L80](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L63-L80)

[src/beam_search_xtx.py, L67–L71](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L67-L71) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
    assert reference_weight.shape == (out_features, in_features)
    prev_weight = _dequantize_weight(prev_codes, codebooks, scales)

    # initialize all beam codes as previous codes - so they can be updated during beam search
    beam_codes = prev_codes.unsqueeze(0)
```

The call passes the rotated reference, the accumulated activation statistic, all scales and all codebooks. There is no prefix length or alpha vector. The non-null statistic selects activation-weighted beam search. It starts from the current complete reconstruction and its channelwise errors. This confirms the distinction made in Appendix F.

[src/beam_search_xtx.py, L88–L123](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L88-L123) · [src/beam_search_xtx.py, L195–L233](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L195-L233) · [src/beam_search_xtx.py, L243–L280](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L243-L280) · [src/beam_search_xtx.py, L320–L345](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L320-L345)

[src/beam_search_xtx.py, L270–L272](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/beam_search_xtx.py#L270-L272) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
        candidate_squared_errors = (
            beam_losses[beam_id, None, :] - 2 * dot_products + XnewBkC_norms_sq - XoldBkC_norms_sq
        )  # shape: [codebook_size, num_out_groups]
```

The routine shuffles input groups and codebook coordinates. For a chosen coordinate it removes the old vector’s contribution from the residual, scores all possible replacements using a cross term and the change in weighted squared norm, then selects the lowest losses. A beam size of one keeps a single candidate per output group at each step. This is a greedy coordinate pass over the five dictionaries. The winner updates the integer codes for the next round of continuous optimization.

## 7. Replace the linears and fit the whole transformer block

**Main body.** Algorithm 1, lines 17–19 ([p. 7](https://openreview.net/pdf?id=HWi9uA3nEe#page=7)), stores the compressed layer and rotation metadata. **Appendix F**, Algorithm 2, lines 24–29 ([p. 31](https://openreview.net/pdf?id=HWi9uA3nEe#page=31)), adds the block-level fine-tuning and propagation omitted from the shorter algorithm.

**Released code.** [main.py, L288–L312](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L288-L312) · [main.py, L320–L342](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L320-L342) · [src/finetune.py, L67–L90](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/finetune.py#L67-L90) · [src/finetune.py, L129–L165](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/finetune.py#L129-L165) · [src/finetune.py, L196–L210](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/finetune.py#L196-L210)

[main.py, L296–L300](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L296-L300) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
                    new_linear = QuantizedLinear(quantized_weight, handler.layer.bias)
                    if handler.signs is not None:  # block-Hadamard: the forward pass rotates the input instead
                        new_linear.register_buffer("rotation_signs", handler.signs)
                        new_linear.rotation_d_in = handler.columns
                        new_linear.rotation_block_size = handler.block_size
```

[src/finetune.py, L268–L270](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/finetune.py#L268-L270) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
    outs_prediction, *_unused = layer(inps_batch, **kwargs)
    assert outs_prediction.shape == outs_batch.shape
    return F.mse_loss(outs_prediction, outs_batch)
```

The new linear retains its bias and registers the signs as a buffer. The driver converts the whole block to FP32, enables TF32 for the block fit and passes the recorded original outputs as targets. The fine-tuner gathers all parameters whose gradients are enabled. It uses the block’s ordinary forward pass, which defaults to all five codebooks. No 35W sum occurs in this loss. Adam uses learning rate $10^{-5}$ and an effective batch of 32, accumulating from local batches of one. It restores the best validation parameters after up to ten epochs with patience three.

[main.py, L346–L374](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L346-L374) · [main.py, L384–L395](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L384-L395) · [src/modelutils.py, L317–L325](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/modelutils.py#L317-L325)

After restoring the original block dtype, the driver saves the block, recomputes its output and swaps the input and output buffers. The next block thus trains on the current **five-codebook** prefix of preceding layers. It does not receive a separate activation stream for each inference width. The checkpoint also contains `args.pt` and parameters outside the transformer blocks. The separate Matryoshka fine-tuning program ([README.md, L229–L240](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/README.md#L229-L240), [finetune/matryoshka_ft.py, L183–L198](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/finetune/matryoshka_ft.py#L183-L198)) switches a student prefix and matches teacher distributions. The traced 35W wrapper does not invoke it.

## 8. Reload and choose how many codebooks to read

**Main body.** The inference paragraph in §5 ([p. 6](https://openreview.net/pdf?id=HWi9uA3nEe#page=6)) permits reconstruction from the first $k$ dictionaries without retraining. **Appendix F**, Algorithms 3–4 ([p. 32](https://openreview.net/pdf?id=HWi9uA3nEe#page=32)), specifies sign and input transforms.

**Raw evaluation.** [scripts/eval_ppl.sh, L4–L8](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/scripts/eval_ppl.sh#L4-L8) · [main.py, L945–L982](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L945-L982) · [src/modelutils.py, L98–L110](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/modelutils.py#L98-L110) · [src/modelutils.py, L300–L314](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/modelutils.py#L300-L314) · [src/aq.py, L46–L51](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L46-L51) · [src/aq.py, L228–L237](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L228-L237)

[src/utils.py, L106–L107](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/utils.py#L106-L107) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
        selected_codes = codes[..., :effective_num_codebooks]
        selected_codebooks = codebooks[:effective_num_codebooks]
```

[src/aq.py, L31–L36](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L31-L36) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            x = input.float()
            x_signed = x * self.rotation_signs.to(x.device)
            x_blocks = x_signed.view(*x.shape[:-1], d_in // BLOCK, BLOCK)
            x_rotated = fast_walsh_hadamard_transform(x_blocks).view(*x.shape[:-1], d_in)
            input = x_rotated.to(input.dtype)
        return F.linear(input, self.quantized_weight(), self.bias)
```

The raw loader restores every serialized block before setting the active prefix. The decoder slices both codes and dictionaries, offsets indices into a combined table, sums the selected vectors, applies the row scale and reshapes to a dense matrix. The forward pass signs and transforms the input with the stored block size, then uses `F.linear`. The full-width path uses the same summation without slicing. Changing the active prefix after raw loading does not free the other dictionaries or code tensors. Perplexity evaluation processes complete 4,096-token windows, shifts labels by one position and exponentiates the average window cross-entropy ([main.py, L401–L443](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/main.py#L401-L443)).

**Storage and Hugging Face reload.** [src/aq.py, L58–L83](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L58-L83) · [src/aq.py, L128–L134](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L128-L134) · [src/aq.py, L283–L308](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/src/aq.py#L283-L308) · [hf/to_hf.py, L109–L122](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/to_hf.py#L109-L122) · [hf/to_hf.py, L135–L143](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/to_hf.py#L135-L143) · [hf/to_hf.py, L161–L186](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/to_hf.py#L161-L186)

[hf/to_hf.py, L115–L119](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/to_hf.py#L115-L119) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
            codes = qw.codes.data
            for c in range(codes.shape[-1]):
                tensors[f"{p}.{name}.codes.{c}"] = codes[..., c].to(torch.uint8).contiguous()
            tensors[f"{p}.{name}.codebooks"] = qw.codebooks.data.contiguous()
            tensors[f"{p}.{name}.scales"] = qw.scales.data.contiguous()
```

One eight-bit index for eight weights costs one *nominal* bit per weight per dictionary. The raw class stores int32 codes by default. The conversion command in [README.md, L83–L88](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/README.md#L83-L88) emits one uint8 index tensor per level, int8 rotation signs, dictionaries, scales, biases and other model weights. Counting just the chosen indices omits that additional storage.

[hf/dbyd_hf.py, L168–L186](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L168-L186) · [hf/dbyd_hf.py, L223–L238](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L223-L238) · [hf/dbyd_hf.py, L248–L266](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L248-L266) · [hf/dbyd_hf.py, L285–L296](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L285-L296) · [hf/dbyd_hf.py, L88–L118](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L88-L118)

[hf/dbyd_hf.py, L233–L237](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/hf/dbyd_hf.py#L233-L237) · commit `e1d5412dfe40a924125446eaef07f5971f202ffb`

```python
    lo = q["greedy"]["base_num_codebooks"] if "greedy" in q else 1
    bits = full if bits is None else bits
    need = bits if isinstance(bits, int) else max([bits.get("default", full)] + [v for v in bits.values()])
    max_bits = need if max_bits is None else max_bits
    assert lo <= need <= max_bits <= full, f"bits must be between {lo} and {full} (need {need}, max_bits {max_bits})"
```

A Hugging Face load with `bits=3` alone requests three resident levels. Specifying `max_bits=5` also permits a later `set_bits(5)` because all five index tensors and tables are available. The implementation validates this bound before changing active levels. The supplied evaluation paths reconstruct dense weights at each call. The optional fused batch-one kernels described in [README.md, L330–L338](https://github.com/liza-babaoglu/Drop-by-Drop/blob/e1d5412dfe40a924125446eaef07f5971f202ffb/README.md#L330-L338) are separate.

**Verification limits.** This is a source comparison of the identified revision with the manuscript and cited appendix, with independent algebra for the covariance omission. No training run, serialized model load, numerical equivalence test or kernel benchmark was executed.
