# LEMS and KFAC-SVD | How does a layer earn a larger rank?

**Moritz Thoma et al.** *Advancing SVD-based LLM Compression via Layer-Wise Error Model Search*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf) · [Pinned source tree](https://github.com/lems-svd/lems/tree/6374320ce4b7ae697d975264b778b82940abc163). The local checkout is `ptq/codebases/git-clones/lems-svd/lems/HEAD`.

[§3, Eqs. (1)–(5), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=3) asks which rank-`r` product `CB` best approximates a projection `W[out,in]`. With `E = W − CB`, the paper approximates the local cost by `vec(E)ᵀ(A ⊗ G)vec(E) = tr(EᵀGEA)`. The input moment `A` and the output-gradient moment `G` determine which singular directions to keep. [§4.2, Fig. 1, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=4) asks a second question. Given every layer's possible truncations, which ranks should share the available parameters? LEMS combines each spectrum with an isolated model perturbation and a block-depth multiplier, then solves a discrete allocation problem. This path changes the dimensions of dense products. It has no bit grid to fit.

## 1. Resolve the calibration and search passes

The Mistral example sets a **retention** target of 0.8 for the participating weights.

[README.md, L90–L90](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/README.md#L90-L90)

```bash
python run.py model=mistral_7b svd=kfac_svd search=lems compression_target=0.8 eval=extended
```

Hydra selects `unsloth/mistral-7b` with gradient checkpointing off, the WikiText-2 train split, seed 42, parameter counting and no external export ([configs/config.yaml, L9–L36](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/config.yaml#L9-L36), [configs/model/mistral_7b.yaml, L1–L3](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/model/mistral_7b.yaml#L1-L3), [configs/data/wikitext2.yaml, L1–L5](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/data/wikitext2.yaml#L1-L5), [all_utils/data_utils.py, L70–L72](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/data_utils.py#L70-L72)). The driver constructs an LLM factorizer and sends different data to the two stages ([run.py, L65–L95](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L65-L95), [run.py, L152–L174](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L152-L174)).

[run.py, L124–L135](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L124-L135)

```python
    calib_data = get_calib_train_data(
        cfg.data.calib_dataset, tokenizer,
        nsamples=cfg.data.calib_bs, seqlen=cfg.data.seq_len,
        seed=cfg.seed, mode=cfg.data.calib_data_mode,
        output_dir=os.path.join(cfg.output_dir, "cache", "datasets"),
    )
    eval_data = get_calib_train_data(
        cfg.data.calib_dataset, tokenizer,
        nsamples=cfg.data.search_samples, seqlen=cfg.data.seq_len,
        seed=cfg.seed + 1000, batch_size=1,
        mode=cfg.data.calib_data_mode,
    )
```

The requested counts are 256 calibration and 32 search sequences of length 2,048. The seeds differ by 1,000. Both calls sample random **character** offsets in the same joined training text, tokenize a window, and keep its first 2,048 tokens. The `v1` loader increments the requested count once, appends the previous window when the next batch starts, and skips short draws without extending the loop ([all_utils/data_utils.py, L47–L63](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/data_utils.py#L47-L63), [all_utils/data_utils.py, L94–L109](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/data_utils.py#L94-L109)). Thus 524,288 is the nominal number of calibration positions in [§4.1, Eq. (9), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=4). The loader does not ensure disjoint splits or replace every rejected draw.

The default is one simultaneous collection across the original model, followed by factorization, restoration of the dense weights, sensitivity estimation and search ([configs/svd/_common_svd.yaml, L3–L6](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/svd/_common_svd.yaml#L3-L6), [compression/factorization/_interface.py, L129–L147](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L129-L147), [compression/factorization/_interface.py, L295–L335](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L295-L335), [compression/factorization/_interface.py, L395–L428](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L395-L428), [compression/svd_core.py, L73–L98](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/svd_core.py#L73-L98)). The following trace assumes empty caches. Existing factor dictionaries or sensitivity tables can skip their respective estimation passes ([compression/factorization/_interface.py, L270–L303](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L270-L303), [compression/search/_sensitivity_base.py, L335–L365](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L335-L365)). KFAC's cache name distinguishes the corrected row orientation and the gradient window ([compression/factorization/kfac_svd.py, L194–L207](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L194-L207)). The displayed factor filename lacks the calibration seed and sequence count.

## 2. Accumulate the two token moments

[§4.1, Eqs. (6)–(10), pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=3) contrasts one outer product of a vectorized weight gradient per sequence with two much smaller sums over tokens. If the hidden input is `x` and the gradient arriving at the linear output is `δ`, a token contributes `xxᵀ` and `δδᵀ` separately. Their aggregate Kronecker product approximates a Fisher block. This discards cross-token terms and the dependence between the two outer products. The rank bound for the unregularized sample moments now depends on token count, without requiring independent token observations.

[configs/svd/kfac_svd.yaml, L5–L10](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/svd/kfac_svd.yaml#L5-L10)

```yaml
fast: false
truncate: true
fix_row_whitening: true    # whiten the output side with Lᵀ (G = LLᵀ); false: v1 of the paper
grad_window: false         # output gradients from all positions; true: middle 75% only (v1)
token_clip: true           # clip/boost per-token gradient norms into [0.1, 10] × mean
damp_mode: shrinkage       # shrinkage: (1−α)M + α·mean(diag)·I; additive: M + λ·mean(diag)·I (OBD-LLM)
```

The normal hook path caches the activation for each named projection and reads `goutput[0]` on backward ([compression/factorization/kfac_svd.py, L45–L75](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L45-L75), [compression/factorization/kfac_svd.py, L209–L224](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L209-L224)). It differentiates **summed** next-token cross-entropy with temperature one. The final logit lacks a target and the first token acts as context. A batch with nonfinite logits is skipped ([configs/svd/kfac_svd.yaml, L11–L13](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/svd/kfac_svd.yaml#L11-L13), [compression/factorization/_interface.py, L227–L244](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L227-L244)).

[compression/factorization/kfac_svd.py, L77–L84](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L77-L84)

```python
            cutoff = self._window_cutoff(seq_len)
            gout_middle = gout[:, cutoff:seq_len - cutoff, :]

            if self.token_clip:
                gout_middle = self.clip_token_norms(gout_middle)

            batch_column_scaling = x.transpose(1, 2) @ x
            batch_row_scaling = gout_middle.transpose(1, 2) @ gout_middle
```

With no gradient window, the slice covers the sequence. Before forming `G`, the helper rescales each non-negligible token gradient toward a norm inside [0.1, 10] times the sequence's mean nonzero norm ([compression/factorization/_interface.py, L812–L820](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L812-L820), [compression/factorization/_interface.py, L830–L854](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L830-L854)). This changes relative token weights beyond Eq. (9). The input moment receives no analogous clipping. Each matrix product sums over positions. The hook averages over batch elements, accumulates across batches in CPU buffers and flushes the last pending pair ([compression/factorization/kfac_svd.py, L86–L89](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L86-L89), [compression/factorization/_interface.py, L856–L877](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L856-L877), [compression/factorization/kfac_svd.py, L232–L243](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L232-L243)). For equal-length, single-sequence batches, omitting the outer `1/N` multiplies each moment by a constant. That scale cancels in the unwhitened approximation and normalized spectral tail in exact arithmetic. Clipping does not generally cancel.

## 3. Orient the whitening factors and cache the spectrum

The release shrinks each moment `M` toward `mean(diag(M)) I`, with coefficients 0.1 for inputs and 0.3 for output gradients ([compression/factorization/kfac_svd.py, L163–L180](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L163-L180)). Cholesky failures trigger diagonal shifts before retrying. Triangular solves produce the inverses ([compression/factorization/_interface.py, L47–L50](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L47-L50), [compression/factorization/_interface.py, L73–L92](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L73-L92)).

[compression/factorization/_interface.py, L67–L71](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L67-L71)

```python
    if alpha > 0.0:
        reg_term = torch.mean(raw_scale_mat.diag()) * alpha
        if not additive:
            raw_scale_mat.mul_(1.0 - alpha)
        raw_scale_mat.diagonal().add_(reg_term)
```

Let the regularized matrices be `A = L_A L_Aᵀ` and `G = L_G L_Gᵀ`. For [§3, Eq. (3), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=3), the needed squared norm is `‖L_Gᵀ E L_A‖²_F`. Expanding the trace puts `L_G L_Gᵀ` between `Eᵀ` and `E`. Using `L_G E` there would instead weight the rows by `L_Gᵀ L_G`. The repository identifies that earlier orientation as the one used by `v1-paper` ([README.md, L32–L32](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/README.md#L32-L32)). This pin transposes the row factor **and its inverse**.

[compression/factorization/kfac_svd.py, L257–L263](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L257-L263)

```python
        column_scale_diag, column_scale_diag_inv = whitening(
            dev, self.column_scaling_dict, name, alpha=self.col_damp, additive=additive)
        row_scale_diag, row_scale_diag_inv = whitening(
            dev, self.row_scaling_dict, name, alpha=self.row_damp, additive=additive)
        if self.fix_row_whitening:
            # G = L Lᵀ  →  left whitening Lᵀ, un-whitening (Lᵀ)⁻¹ = (L⁻¹)ᵀ
            row_scale_diag, row_scale_diag_inv = row_scale_diag.T.contiguous(), row_scale_diag_inv.T.contiguous()
```

The SVD sees the transformed matrix ([all_utils/compression_utils.py, L137–L142](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/compression_utils.py#L137-L142)). A retry can replace nonfinite scaling pairs by identities ([all_utils/compression_utils.py, L143–L153](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/compression_utils.py#L143-L153)). The successful path distributes the singular values exactly as in [Eqs. (4)–(5)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=3).

[all_utils/compression_utils.py, L155–L158](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/compression_utils.py#L155-L158)

```python
    s_val = torch.sqrt(s)
    mat_l = row_scale_diag_inv @ (u * s_val.unsqueeze(0))[:, :rank]
    mat_r = (s_val.unsqueeze(1) * torch.matmul(vh, column_scale_diag_inv))[:rank, :]
    return mat_l, mat_r, s
```

The first full-cost candidate uses `q = floor(out × in / (out + in))`, the largest rank whose factors fit in the original weight count ([all_utils/compression_utils.py, L22–L29](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/all_utils/compression_utils.py#L22-L29), [compression/factorization/_interface.py, L437–L453](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L437-L453), [compression/factorization/_interface.py, L468–L488](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L468-L488)). At this stage `ratio=1` requests a decomposition up to `q`. The cached factors have the weight dtype and at most `q` components. The returned vector `s` retains **all** singular values, including directions beyond that limit ([compression/factorization/kfac_svd.py, L267–L287](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L267-L287), [compression/factorization/_dataclasses.py, L27–L33](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_dataclasses.py#L27-L33), [compression/factorization/_dataclasses.py, L43–L62](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_dataclasses.py#L43-L62)). The search therefore has the denominator needed for the full-matrix tail error.

## 4. Give each layer one empirical scale

[§4.2, Eqs. (11)–(13), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=5) separates the cost curve's shape from its amplitude. Its shape `S(r)` is the fraction of squared singular values beyond rank `r`. The amplitude measures the model's response to changing one projection at a reference ratio of 0.1.

[configs/search/lems.yaml, L5–L12](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/search/lems.yaml#L5-L12)

```yaml
method: lems
sensitivity_loss: energy2_normal_klscaled
measurements_points: "0.1"
crosslayer_term: harmonicv2
halpha: 0.0
hgamma: 5.0
enforce_rank_multiples_of: 8
solver: gurobi
```

The search first saves the original logits as BF16 CPU tensors ([compression/search/_sensitivity_base.py, L136–L155](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L136-L155), [compression/search/_sensitivity_base.py, L178–L193](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L178-L193)). It visits linear modules outside the name exclusions, skips output widths below ten and counts each weight's elements ([compression/search/_sensitivity_base.py, L367–L399](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L367-L399)). Squaring the whitened spectrum and taking a cumulative sum gives the retained energy at every rank from `floor(0.1q)` up to, and excluding, `floor(0.95q)` ([compression/search/_sensitivity_base.py, L69–L73](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L69-L73), [compression/search/_sensitivity_base.py, L95–L96](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L95-L96), [compression/search/_sensitivity_base.py, L402–L423](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L402-L423)). The implementation divides each tail by a **floored** reference tail. Eq. (13) adds ε to that tail.

[compression/search/_sensitivity_base.py, L428–L430](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L428-L430)

```python
                        elif "scaled" in self.sensitivity_loss and "normal_" in self.sensitivity_loss:
                            denom = torch.max(1 - klscaled_reference_point_energy / total_energy, torch.tensor(1e-6, device=dev))
                            removed_energies = (1 - remaining_energies / total_energy) / denom
```

A temporary sequential pair at rank `floor(0.1q)` replaces that one module. The measured KL multiplies all its candidate scores and the original module goes back before the next probe ([compression/search/_sensitivity_base.py, L440–L469](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L440-L469)). The exact metric matters for the meaning of the scale.

[compression/search/_sensitivity_base.py, L235–L243](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L235-L243)

```python
                        elif "kl" in self.sensitivity_loss:
                            probs_target = batched_refs.float() / 0.6
                            probs_cp = outputs_cp.logits / 0.6
                            if torch.isfinite(probs_target).all() and torch.isfinite(probs_cp).all():
                                probs_target = F.softmax(probs_target[:, 256:, :], dim=-1).flatten(0, 1)
                                probs_cp = F.log_softmax(probs_cp[:, 256:, :], dim=-1).flatten(0, 1)
                                loss = F.kl_div(probs_cp, probs_target, reduction='batchmean')
                            else:
                                loss = torch.tensor(0.0, device=dev)
```

The target is the reference distribution. The code evaluates `KL(reference ‖ candidate)` at temperature 0.6 after dropping 256 initial positions, flattening the remaining batch and time positions and averaging over them. It weights chunk means by sample count ([compression/search/_sensitivity_base.py, L208–L230](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L208-L230), [compression/search/_sensitivity_base.py, L264–L290](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L264-L290)). The temperature and crop are distinct from those used to collect `G`. Assigning a nonfinite chunk a zero contribution can understate the damage of a candidate.

## 5. Set a depth profile, then solve for a discrete allocation

The paper multiplies the calibrated score by `1 + κ H_d/H_1`, with `H_d = ∑_{k=d}^B k^(−γ)` ([§4.2, Eq. (14), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=5)). The code calls the exponent `alpha` and the gain `gamma`. It infers depth by dividing a projection's enumeration index by the count of linear modules in the first decoder block ([compression/search/lems.py, L182–L191](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L182-L191), [compression/search/lems.py, L206–L219](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L206-L219)). That relies on regular blocks and compatible exclusions.

[compression/search/lems.py, L50–L56](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L50-L56)

```python
        curr_scale_val = sum(1.0 / (k + 1) ** alpha for k in range(current_block, total_blocks))
        start_val = sum(1.0 / (k + 1) ** alpha for k in range(0, total_blocks))
        end_val = sum(1.0 / (k + 1) ** alpha for k in range(total_blocks - 1, total_blocks))
        min_val, max_val = min(end_val, start_val), max(end_val, start_val)
        denom = max(max_val - min_val, 1e-12)
        curr_scale_val_norm = (curr_scale_val - min_val) / denom
        depth_multiplier = 1.0 + gamma * curr_scale_val_norm
```

For multiple blocks this gives `1 + gamma × (H_d − H_B)/(H_1 − H_B)`. Both forms penalize early errors more. The release pins the last multiplier to exactly one, while Eq. (14) retains a positive final correction for a positive gain.

The 0.8 recipe retains candidate ratios at least 0.3 and tests whether `int(c × q)` is divisible by eight ([compression/search/lems.py, L169–L181](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L169-L181)). A separate dense option keeps the original weight with zero modeled error.

[compression/search/lems.py, L192–L193](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L192-L193)

```python
            layer_data = [(size_dict[layer_name], 0.0)]+[(compression * size_dict[layer_name], sensitivity * depth_multiplier) for compression, sensitivity in sensitivity_data.items() if compression >= lower_bound and compression <= upper_bound]
            layer_compression_list = [1.0] + [key for key in sensitivity_data.keys() if key >= lower_bound and key <= upper_bound]
```

Code assigns `c = r/q` and charges `c × out × in`. The paper's exact factor count is `r(out + in)`. Flooring `q` can slightly overcharge compressed options. The global cap is 80% of the participating weight count, excluding embeddings and omitted heads ([compression/search/_sensitivity_base.py, L440–L441](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L440-L441), [compression/search/lems.py, L195–L203](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L195-L203)). It cannot be read as an 80% whole-checkpoint size guarantee.

[Eq. (15), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=5) selects one option per layer. The Gurobi path creates binary indicators, minimizes the weighted sum of estimated errors, caps the total cost and enforces one choice per layer ([compression/search/lems.py, L274–L309](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L274-L309), [compression/search/lems.py, L444–L470](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L444-L470)). Optional lower-budget and monotonicity constraints are disabled ([compression/search/lems.py, L96–L102](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L96-L102), [compression/search/lems.py, L142–L152](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L142-L152)).

[compression/search/lems.py, L478–L482](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L478-L482)

```python
            for i in range(num_variables):
                model.addConstr(
                    quicksum(variables[i][j] for j in range(len(data[i]))) == 1,
                    f"Select_One_From_Var_{i}"
                )
```

A 180-second time limit applies. The code prints solver status and reads indicator values equal to one without requiring proof of optimality ([compression/search/lems.py, L579–L606](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L579-L606)). An optimum of this program would concern the surrogate and its discrete menu.

## 6. Compare whole models, then install two projections

The configured depth parameters are provisional. With `one_shot=False` and a nonconstant profile, `grid_search` runs ten Optuna trials through a TPE sampler seeded with 42. Each proposes an exponent in [0, 3] and gain in [0, 7] ([compression/search/lems.py, L125–L140](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L125-L140), [compression/search/lems.py, L216–L244](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L216-L244), [compression/search/lems.py, L82–L93](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L82-L93)).

[compression/search/lems.py, L246–L254](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L246-L254)

```python
            search_ranks = self.single_search(layers_per_block, default_param_ratio)
            self._compress_model_ratios(module_dict, module_bkup_dict, search_ranks, self.lrd_method)

            if self.lrd_method.vision:
                metric = self._eval_vision(model, original_outputs)
            else:
                metric = self._eval_llm(model, original_outputs)

            trial.set_user_attr("search_ranks", copy.deepcopy(search_ranks))
```

For each allocation, the trial overwrites a dense weight by the product of the chosen cached factors or restores its backup for a dense choice ([compression/search/_sensitivity_base.py, L489–L503](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/_sensitivity_base.py#L489-L503)). The same KL routine now measures the **joint** effect. The lowest measured trial supplies the winning dictionary, and the search restores the original model ([compression/search/lems.py, L258–L270](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/search/lems.py#L258-L270)). Multiplying factors into a dense weight for a trial can round differently from executing two projections separately.

The truncating KFAC default skips post-search refitting ([compression/factorization/kfac_svd.py, L184–L192](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/kfac_svd.py#L184-L192), [compression/svd_core.py, L111–L138](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/svd_core.py#L111-L138)). Final installation treats ratio 1.0 as a request to keep the original dense module. Otherwise it selects active factor slices and replaces the named projection ([compression/factorization/_interface.py, L561–L595](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L561-L595)).

[compression/factorization/_interface.py, L532–L534](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L532-L534)

```python
        weight_l, weight_r = factorized_matrix.mat_l, factorized_matrix.mat_r
        module_l.weight.data.copy_(weight_r[: factorized_matrix.active_rank, :].to(dev))
        module_r.weight.data.copy_(weight_l[:, :factorized_matrix.active_rank].to(dev))
```

The input-facing layer receives the right factor `B` and the output-facing layer receives `C`, despite the local module names. Each linear is bias-free. The wrapper carries the original bias ([compression/factorization/_interface.py, L515–L527](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L515-L527), [compression/factorization/_interface.py, L541–L542](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L541-L542)).

[compression/factorization/_interface.py, L613–L618](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/compression/factorization/_interface.py#L613-L618)

```python
    def forward(self, x):
        x = self.mod_a(x)
        x = self.mod_b(x)
        if self.bias is not None:
            x += self.bias
        return x
```

This is the two-stage inference path of [Eq. (5), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/thoma26a/thoma26a.pdf#page=3). The driver stores the model object and tokenizer in `checkpoint.pt`, then evaluates that model. Setting `re_model` and finding the file would load the saved model and skip factorization. The independent Hugging Face export requires a save directory, absent here ([run.py, L138–L174](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L138-L174), [run.py, L180–L200](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L180-L200), [run.py, L213–L221](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/run.py#L213-L221), [configs/export/none.yaml, L2–L4](https://github.com/lems-svd/lems/blob/6374320ce4b7ae697d975264b778b82940abc163/configs/export/none.yaml#L2-L4)). The spectra, sensitivity tables and integer solver are preparation tools. Inference reads the selected dense weights or their two factors. This comparison follows the pinned source without running model calibration, solving the ILP or loading a checkpoint.
