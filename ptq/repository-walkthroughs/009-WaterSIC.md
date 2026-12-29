# WaterSIC | From calibration statistics to the decoded projection

**Egor Lifar, Semyon Savkin, Or Ordentlich and Yury Polyanskiy.** *WaterSIC: Information-Theoretically (Near) Optimal Linear Layer Quantization*, ICML 2026. [Proceedings](https://proceedings.mlr.press/v306/lifar26a.html) · [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf)

WaterSIC chooses integer codes for a linear layer under a budget expressed in bits per weight. A finer grid on one input channel can be worth more than a finer grid on another. The method uses calibration activations to set the relative grid spacings, measures the entropy of the resulting codes and adjusts a common scale to approach the rate budget. A second fit changes how those integer codes are decoded.

**Execution path.** The [separate Llama-3-8B commands](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/README.md#L68-L89) expose the boundary between WaterSIC and optional WaterSIC-FT. The trace assumes a fresh one-GPU run of `egorlifar/watersic` at [commit `f837398c4a3c0287a2296817791577c34fcbb5e9`](https://github.com/egorlifar/watersic/tree/f837398c4a3c0287a2296817791577c34fcbb5e9). The local checkout is `ptq/codebases/git-clones/egorlifar/watersic/f837398c4a3c0287a2296817791577c34fcbb5e9`. All excerpts are literal spans from that commit.

**Notation.** $W\in\mathbb R^{a\times n}$ maps $n$ input channels to $a$ outputs. $X$ and $\hat X$ denote aligned reference and partly quantized inputs, with tokens in columns. A hat on a residual stream or weight likewise identifies the student. The implementation flattens tokens into rows before accumulating second moments. $n_\ell$ and $n_d$ count live and erased input channels.

## 1. Select the full method and the matrices to change

**Main body.** [§3.2, Eq. (4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=4) writes the original layer distortion using $LL^\top=\Sigma_X$ and $Y=WL$. [Algorithm 2, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=6) gives PlainWaterSIC. Section 4 then changes the target, quantization feedback, decoding and rate assignment.

**Released code.**

[README.md, L72–L77](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/README.md#L72-L77) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  -m scripts.run_pipeline_job \
  --model 3-8B --method zsic --target_rate 3.0 \
  --zsic_binary_search --rate_control \
  --qronos --residual_compensation \
  --qronos_adapt --attn_weighted_qkv --attn_weighted_adapt_eps_joint
```

The [parser](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L326-L376) supplies blocks 0 through 31 and the order `wq,wk,wv,wo,w1,w3,w2`. Its [other defaults](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L383-L429) cover all blocks for drift correction, start residual compensation at block zero and enable resume. The [argument handoff](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L434-L494) feeds [the configuration builder](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L189-L249). The selected `zsic` branch sets damping to $10^{-4}$, the row fraction to 0.1 and the dead-channel threshold to 0.001. It also gives the rate controller the same global target of 3.0. The [pipeline configuration](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L283-L323) passes both adaptive flags through.

**Comparison.** [The layer list](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L3662-L3671) covers seven projections per decoder block, or 224 for this command. The embedding and output head stay outside that count. Three bits is the requested average over those projections. It neither bounds each code to eight possibilities nor places a three-bit cap on every matrix. The [manifest](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1253-L1285) and [skip check](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1699-L1713) allow saved matrices to bypass a refit, which is why the trace specifies a fresh run.

## 2. Load the checkpoint and form the calibration windows

**Main body.** [§3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=3) estimates input statistics from calibration data. 

**Appendix detail.** [Appendix C, p. 15](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=15) specifies the full WikiText-2 training split with one leading BOS, nonoverlapping windows of 2,048 tokens and the final incomplete window discarded.

**Released code.** The [model registry](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/bucket.py#L25-L34) and [Llama loader](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L205-L223) select the local `Llama-3-8B` directory. [Startup](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/parallel/start.py#L31-L66) seeds PyTorch with 58, reads the checkpoint shard, parameters and tokenizer, sets the default floating dtype to BF16 and loads the original tensors. The data settings come from the CLI.

[scripts/run_pipeline_job.py, L336–L345](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L336-L345) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
    p.add_argument("--calib_dataset", type=str, default="redpajama",
                   help="Calibration dataset: redpajama, c4, wikitext2, or mix like 'redpajama:0.5,c4:0.4,wikitext2:0.1'")
    p.add_argument("--calib_seed", type=int, default=42,
                   help="Seed for RedPajama shuffling (default: 42)")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--calib_stride", type=int, default=None,
                   help="Stride for overlapping calib windows (default: seqlen = no overlap). "
                        "E.g. --calib_stride 2048 with --seqlen 4096 gives 50%% overlap and ~2x more sequences.")
    p.add_argument("--nsamples", type=int, default=None,
                   help="Max calibration samples (default: use all available)")
```

[The dispatcher](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L318-L349) receives `nsamples=None` explicitly. [The loader](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L129-L153) reuses cached token IDs when available. Otherwise it streams `ZengXiangyu/RedPajama-Data-1T-Sample` without a token cap. [The tokenizer loop](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L67-L90) shuffles with seed 42 and a 10,000-record buffer, inserts a single BOS if available, skips blank documents and encodes each remaining text prefixed with two newlines without per-document special tokens. [Windowing](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L490-L513) defaults to stride 2,048 and discards the remainder.

**Comparison.** The selected command uses RedPajama for quantization. Its corpus differs from Appendix C even though the window lengths agree. The distinct [WikiText training branch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L354-L371) calls a [loader](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/data.py#L38-L52) that joins lines with two newlines and requests both a beginning and an end token. That branch is active later in the separate fine-tuning command.

## 3. Collect the reference and student inputs at the same token positions

**Main body.** [§4, Eqs. (16)–(17), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=6) targets $WX$ using $\hat W\hat X$. Previous layers already contribute error to $\hat X$.

**Released code.** Drift correction, residual compensation and attention weighting trigger [automatic precomputation](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1301-L1326). The [resolver](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/precompute.py#L97-L127) reuses the metadata directory or generates it. A fresh pass [caches embeddings and attention importance](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/precompute.py#L210-L257), then [saves layer outputs and second moments](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/precompute.py#L264-L305). The main loop keeps the [reference model on CPU](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1388-L1410), builds [a separate student cache](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1538-L1570) and [checks token hashes when present](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1572-L1592).

The [active replay branch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1820-L1855) loads the reference block input and calls [the paired hook path](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/hessian_runtime.py#L840-L878). Each block runs on its own hidden states. Projection inputs are detached and flattened to token rows.

[quant_layerwise/qronos_stats.py, L177–L188](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L177-L188) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        self.nseq += 1
        self.ntokens += X_flat.shape[0]

        # Accumulate: Σ_X = X^T @ X (skip if precomputed hessian was provided)
        if not self._has_precomputed_sigma_x:
            self.sigma_x.addmm_(X_flat.T, X_flat)

        # Accumulate: Σ_X̂ = X̂^T @ X̂ (quantized activations covariance)
        self.sigma_xhat.addmm_(X_hat_flat.T, X_hat_flat)

        # Accumulate: Σ_XX̂ = X^T @ X̂ (cross-covariance, order matters!)
        self.sigma_x_xhat.addmm_(X_flat.T, X_hat_flat)
```

[Normalization](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L215-L247) divides by token count and adds a small diagonal stabilizer to the two auto-moments. The cross moment uses reference coordinates on the left and student coordinates on the right. Let $C=\mathbb E[XX^\top]$, $H=\mathbb E[\hat X\hat X^\top]$ and $D=\mathbb E[X\hat X^\top]$. These are raw second moments with no mean subtraction. The [grouping rule](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1645-L1658) lets Q/K/V share an input and likewise shares the gate and up statistics.

**Comparison.** The student prefix supplies the metric $H$, while $D$ maps the reference output onto that prefix. A fit using $H$ alone would lose the pairing between the two streams.

## 4. Form the attention-weighted statistics

**Main body.** [Eq. (19), p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) gives position $j$ the average reference attention it receives over the heads and the $T-j$ queries allowed to attend to it, with positions starting at zero.

**Released code.** [The Llama path](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/hessian_runtime.py#L886-L911) normalizes the reference block input, projects Q and K, applies rotary positions, repeats grouped keys, divides dot products by the square root of head dimension and applies the mask before FP32 softmax. The [precompute defaults](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/precompute.py#L152-L159) set `sum_mode=False`.

[quant_layerwise/hessian_runtime.py, L1003–L1011](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/hessian_runtime.py#L1003-L1011) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        col_sum = probs.sum(dim=(1, 2))  # (bs, seqlen)
        if sum_mode:
            # p_j = sum_{h,i} probs[h,i,j] / n_heads
            p_j = col_sum / n_heads
        else:
            # p_j = sum_{h,i} probs[h,i,j] / (n_heads * count[j])
            count_j = torch.arange(seqlen, 0, -1, device=col_sum.device, dtype=torch.float32)
            p_j = col_sum / (n_heads * count_j.unsqueeze(0))
        all_weights.append(p_j.to(torch.float64).cpu())
```

[quant_layerwise/qronos_stats.py, L170–L174](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L170-L174) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        if weights is not None:
            # sqrt(p_j) scaling: (sqrt(p)*x)^T @ (sqrt(p)*x) = x^T diag(p) x
            sqrt_w = weights.reshape(-1).to(self.dtype).sqrt().unsqueeze(-1)  # (tokens, 1)
            X_flat = sqrt_w * X_flat
            X_hat_flat = sqrt_w * X_hat_flat
```

**Comparison.** Multiplying both activation arrays by $\sqrt{p_j}$ gives one factor of $p_j$ per outer product. The [same token denominator](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L215-L227) applies to both weighted and uniform matrices. The magnitude of the weighted matrix relative to the uniform one therefore matters when they are mixed. [The active adaptive branch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2019-L2036) keeps both sets instead of applying the parser's fixed 0.01 blend.

## 5. Define one trial of the joint Q/K/V search

**Main body.** [Eq. (20), p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=8) uses a drift coefficient $q$ and an attention coefficient $u$. Increasing $q$ moves the fitted statistics toward the original model. Increasing $u$ moves them toward uniform token weights.

**Released code.** [The joint branch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2220-L2278) starts at `wq`, saves three original matrices, shares the initial rate configuration and prepares the reference input to `wo`.

[quant_layerwise/pipeline.py, L2291–L2300](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2291-L2300) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
                _hx_w  = (1.0 - q_eps) * _stats_w.sigma_xhat  + q_eps * _stats_w.sigma_x
                _xxh_w = (1.0 - q_eps) * _stats_w.sigma_x_xhat + q_eps * _stats_w.sigma_x
                _hx_uw  = (1.0 - q_eps) * _stats_uw.sigma_xhat  + q_eps * _stats_uw.sigma_x
                _xxh_uw = (1.0 - q_eps) * _stats_uw.sigma_x_xhat + q_eps * _stats_uw.sigma_x
                # Stage 2: attnw blend
                _m = _QS(
                    sigma_x=(1.0 - a_eps) * _stats_w.sigma_x + a_eps * _stats_uw.sigma_x,
                    sigma_xhat=(1.0 - a_eps) * _hx_w + a_eps * _hx_uw,
                    sigma_x_xhat=(1.0 - a_eps) * _xxh_w + a_eps * _xxh_uw,
                    nseq=_stats_uw.nseq, ntokens=_stats_uw.ntokens,
```

For both weighted and uniform moments the code replaces $H$ by $(1-q)H+qC$ and $D$ by $(1-q)D+qC$. It then mixes weighted and uniform versions of each of $C,H,D$ with coefficients $1-u,u$. Each trial [quantizes all three projections](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2303-L2320) with those moments. Steps 6–10 describe the inner solve used in each trial and again after selection.

**Comparison.** This implements Eq. (20) through deterministic moment interpolation. The unreweighted reference $C$ remains [the source for dead-channel detection](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1889-L1907), outside this mixing process. The [separate gate/up search flag](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L410-L420) is absent from the command.

## 6. Erase weak channels and set the current bit target

**Main body.** [§4, pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) removes columns below $10^{-3}$ times the median input variance, reallocating budget to remaining weights.

**Released code.**

[quant_layerwise/methods/zsic.py, L195–L196](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L195-L196) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
    threshold = threshold_ratio * diag_abs.median()
    dead = (diag_abs < threshold) | (diag <= 0)
```

The [implementation](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L175-L202) takes the median of absolute diagonal entries and also flags nonpositive entries. That resolves a discrepancy with the [CLI help](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_pipeline_job.py#L363-L368), which says mean. [The controller](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2157-L2183) subtracts the current erased parameter count $a n_d$ from remaining parameter count. With [no weight-type multipliers](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/rate_control.py#L192-L205), it divides remaining bits by that adjusted count, then clips the result to $[0.05,16]$. The [single-layer adapter](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L453-L485) converts weights and statistics to its working dtype, FP32 for BF16 weights, before [calling the compressor](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L553-L565).

The [reduced solve](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1150-L1195) uses the [same live dimensions](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L205-L245) in the weight, both axes of the input moments and the columns of the residual cross term. The [rate-control branch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1496-L1515) subtracts $16/n_\ell+16/a$ from the proposed live rate to obtain a target code entropy.

**Comparison.** The relative values of the retained channel scales still depend on their moments. The controller provides a scalar rate for the whole projection. Its denominator shares current savings with future matrices, so it does not devote all of those savings to this one.

## 7. Set the triangular target and the grid

**Main body.** [Eqs. (16)–(18), pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=6) introduce $B=W D+F$, where $F=\mathbb E[(R-\hat R)\hat X^\top]$ for the two residual projections and zero elsewhere. [Eq. (12), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=5) sets $\alpha_i=c/L_{ii}$.

**Appendix detail.** [Appendix C, pp. 17–18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=17) adds equal diagonal damping to $C,H,D$ after mixing. It leaves $F$ unchanged.

**Released code.** The [rate search](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1530-L1544) computes and caches a lower Cholesky factor of $H+\delta I$, with $\delta=10^{-4}\operatorname{mean}(\operatorname{diag} H)$. The [sample fit](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1375-L1385) and full fit use the same target rule.

[quant_layerwise/methods/zsic.py, L780–L791](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L780-L791) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        _Sig_on_gpu = Sig_X_hX.to(_gpu) if Sig_X_hX.device != _gpu else Sig_X_hX
        W_d = W.double()  # W is already on GPU
        target = W_d @ _Sig_on_gpu
        if _Sig_on_gpu is not Sig_X_hX:
            del _Sig_on_gpu  # free temporary GPU copy
        target.add_(W_d, alpha=damp)
        if Sig_delta_R_Xhat is not None:
            if not quiet:
                print("[compress_w2q] applying residual compensation (Qronos)")
            target = target + Sig_delta_R_Xhat.to(_gpu).double()
        del W_d
        Ycur = torch.linalg.solve_triangular(L.T, target, left=False, upper=True)
```

The right-side triangular solve yields $Y=(WD+\delta W+F)L^{-\top}$. If $D=H$ and $F=0$, then $Y=WL$ in exact arithmetic. This explains when the simpler target from Algorithm 2 is equivalent.

[quant_layerwise/methods/zsic.py, L819–L828](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L819-L828) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
    wtw_diag = (W ** 2).sum(0)  # Only need diagonal of W.T @ W; avoids n×n matrix
    if sync:
        _col_allreduce(wtw_diag)
    sw_diag = wtw_diag / a_eff
    del wtw_diag
    target_rate_nats = target_rate * math.log(2)  # in nats
    c_param = torch.exp(torch.log(12 * sw_diag * (L.diag() ** 2)).mean() / 2 - target_rate_nats)

    alphas = c_param / L.diag()
    gammas = torch.ones(n, device=_gpu)
```

Writing $s_i=a^{-1}\sum_j W_{ji}^2$ over the rows used in a solve, the spacing parameter for an internal rate $r$ is

$$
c=2^{-r}\exp\left(\frac{1}{2n_\ell}\sum_i\log(12s_i L_{ii}^2)\right).
$$

**Comparison.** Equal products $\alpha_i L_{ii}=c$ implement the paper's spacing rule. The code searches an internal rate coordinate and derives $c$ from it. The [sampled estimate](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1399-L1435) and full solve use different row sets to compute $s_i$. Consequently the same $r$ can yield different $c$ values.

## 8. Round right to left, estimate entropy and refine the rate

**Main body.** [Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=5) rounds the current transformed column divided by $\alpha_i L_{ii}$. [Eq. (15), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=6) fits one reconstruction multiplier to that column's codes before updating the remaining target. [§4, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) measures one joint code distribution and adjusts the rate by secant search.

**Released code.** The [first rate probe](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1340-L1356) selects $\max(1,\lfloor0.1a\rfloor)$ rows by random permutation, including matching residual rows. [Later probes](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1564-L1585) reuse the sampled target and column moments. The [fast recursion](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1434-L1464) uses FP32 working arrays and int32 codes. Its full-matrix counterpart is shown here.

[quant_layerwise/methods/zsic.py, L891–L902](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L891-L902) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        for col in range(n - 1, -1, -1):
            wcol = Ycur_work[:, col]
            zcol = torch.round(wcol / _c_param_ldlq).long()
            Zsic[:, col] = zcol
            zcol_cast = zcol.float() if fp32_ldlq else zcol.double()
            f1 = (zcol_cast * wcol).sum()
            f2 = (zcol_cast * zcol_cast).sum()
            if f2 > 0:
                gammas[col] = f1 / f2 / _c_param_ldlq
                Ycur_work.addr_(zcol_cast, _L_ldlq[col, :], alpha=-gammas[col] * _alphas_ldlq[col])
            else:
                gammas[col] = 0
```

The update subtracts the outer product $\gamma_i\alpha_i z_i L_{i,:}$, where $\gamma_i=z_i^\top Y_{:,i}/(c\,z_i^\top z_i)$. An all-zero code column sets $\gamma_i=0$ and contributes nothing. The [full solve](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L831-L845) uses double-precision working values by default, long codes and a [default-dtype multiplier vector](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L824-L828). The Llama loader sets that default to BF16. Integer selection happens before shrinkage.

**Comparison.** The prose following Eq. (15) writes a multiplier $c$ in the recursive subtraction. With an unnormalized row $L_{i,:}$, the code needs $\alpha_i$ there. At coordinate $i$ this gives $\gamma_i\alpha_i z_i L_{ii}=\gamma_i c z_i$, exactly the fitted reconstruction. Using $c$ on the entire row would introduce an extra $L_{ii}$ at that coordinate. [Appendix Algorithm 3, p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=16) uses the spacing in this update.

The [secant loop](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1594-L1633) begins at the target entropy, subtracts the first measured offset with a unit-slope assumption, then estimates a slope from the last two probes. If either difference is tiny it keeps the old coordinate. Subsequent proposals are [bounded to $[-10,10]$](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L136-L143). The loop permits five more probes after the first, stopping when the absolute offset falls below 0.005. It keeps the closest sampled result and [repeats the solve on all rows](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1657-L1677). The saved `binary_search_iterations` is hard-coded to 3. The field `binary_search_final_diff` records a sampled entropy discrepancy, so neither field verifies the final full-matrix rate.

## 9. Optimize the decoder with codes held fixed

**Main body.** [§4, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) sets $M=Z\operatorname{diag}(\alpha)$ and alternates row and column factors in $\hat W=\operatorname{diag}(t)M\operatorname{diag}(g)$. The displayed loss preceding the updates omits the reconstruction quadratic. The subsequent row and column formulas require it.

**Appendix detail.** [Algorithm 4, p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=17) includes the quadratic and fixes the scale ambiguity by making the mean absolute row factor one.

**Released code.** [The call](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L987-L1016) strips the earlier shrinkage out of $M$ and supplies it as initial $g$. [Initialization](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L434-L457) starts $t$ at ones. The [objective](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L384-L423) includes the cross term with $B$ and the quadratic in $\hat W$. Each iteration builds $G=H\odot(M^\top\operatorname{diag}(t^2)M)$ and $d=\operatorname{diag}(M^\top\operatorname{diag}(t) B)$, then [solves a regularized system](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L469-L518) for $g$. The ridge is at least $10^{-11}$ and at least $10^{-8}$ times the mean absolute diagonal of $G$. A [step that increases loss](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L547-L587) triggers trials at fractions $1/2,1/4,1/8,1/16$ of the change.

[quant_layerwise/methods/zsic.py, L597–L608](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L597-L608) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        gamma = gamma.clamp(min=gamma_clip_min, max=gamma_clip_max)

        # ===== T-step (given Gamma) =====
        # f7_vec = diag(W_Sig_X_hX_eff @ diag(gamma) @ W_hat.T) — use (A*B).sum(1) trick
        f7_vec = ((W_Sig_X_hX_eff * gamma[None, :]) * W_hat).sum(dim=1)  # (a,)
        # f8_vec = diag(M @ Sig_hX @ M.T) where M = W_hat * gamma — use (M@S * M).sum(1)
        M = W_hat * gamma[None, :]                   # (a, n)
        f8_vec = (M @ Sig_hX * M).sum(dim=1)         # (a,)

        # Ridge for T-step (adaptive, same principle as Gamma-step)
        effective_ridge_t = max(ridge_eps, float(f8_vec.abs().mean()) * 1e-8)
        t = f7_vec / (f8_vec + effective_ridge_t)
```

[The next normalization](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L612-L619) divides $t$ by its mean absolute value when positive and multiplies $g$ by the same amount. Consequently the [bounds of $-0.1$ and $1.5$](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L310-L324) apply before normalization. The [stopping tests](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L625-L661) include relative change below $3\times10^{-4}$, rollback for an increase without clipping and a 1,000-iteration cap.

**Comparison.** This follows the appendix normalization. The main body's $\operatorname{tr}(T)=a$ agrees if the row factors are nonnegative. The Cholesky stage adds $\delta I$ to the metric and $\delta W$ to the target. The [full compression call](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1657-L1667) passes the original moments along with the cached factor. The alternating solve receives those original moments and uses its own adaptive ridges. The [reported final projection loss](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L942-L958) uses $W D$ for its cross term even on a residual projection where the optimizer uses $W D+F$. It should be read as a projection statistic.

## 10. Decode the artifact used in every trial

**Main body.** [§4, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) describes fusing column spacing with its multiplier, sending one row and one column vector and coding $Z$ jointly. [§5, p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=8) distinguishes entropy-based rates from fixed-alphabet rates.

**Released code.** The [histogram](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L970-L977) uses all entries of live $Z$. [The nominal rate](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1030-L1044) is $H_2(Z)+16/a+16/n_\ell$. For [erased inputs](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1219-L1244), the reported rate per original weight is

$$
\frac{a n_\ell H_2(Z)+16a+16n_\ell+16n_d}{an}.
$$

The [frame builder](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1283-L1299) stores the preliminary product `alpha`, the original spacing `alpha_base`, optimized `t_vec` and `g_vec`, and sets `apply_tgamma=True`.

[quant_layerwise/pipeline.py, L567–L574](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L567-L574) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        payload = {
            "Z": frame["Z"].to(torch.int32).cpu(),
            "alpha": frame["alpha"].to(torch.float16).cpu(),
            "alpha_base": frame.get("alpha_base", None).to(torch.float16).cpu() if frame.get("alpha_base", None) is not None else None,
            "zero_point": frame.get("zero_point", None).to(torch.float16).cpu() if frame.get("zero_point", None) is not None else None,
            "apply_tgamma": bool(frame.get("apply_tgamma", False)),
            "t_vec": frame.get("t_vec", None).to(torch.float16).cpu() if frame.get("t_vec", None) is not None else None,
            "g_vec": frame.get("g_vec", None).to(torch.float16).cpu() if frame.get("g_vec", None) is not None else None,
```

[quant_layerwise/methods/zsic.py, L1726–L1732](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1726-L1732) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
    if apply_tgamma:
        if alpha_base is None or t_vec is None or g_vec is None:
            raise ValueError("alpha_base, t_vec, g_vec required when apply_tgamma=True")
        W_hat_live = sic_decode(Z, alpha_base, zero_point=zero_point)
        W_hat_live = (t_vec.float().unsqueeze(1) * W_hat_live) * g_vec.float().unsqueeze(0)
    else:
        W_hat_live = sic_decode(Z, alpha, zero_point=zero_point)
```

**Comparison.** [The active decoder](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/partial_model.py#L43-L68) multiplies codes by `alpha_base` in floating point and applies the optimized vectors. Multiplying `alpha` by `g_vec` would apply the preliminary shrinkage twice. The [expansion](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/methods/zsic.py#L1735-L1754) reinstates zeros at erased columns. [Application](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/partial_model.py#L77-L89) installs the reconstructed dense weight at the model dtype. The [serializer](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/storage/artifacts.py#L54-L65) saves ordinary PyTorch tensors, including int32 codes and multiple FP16 vectors. The entropy estimate describes an anticipated coded layout. It cannot be read as the byte size of this file.

## 11. Select the blend, save Q/K/V and propagate the student

**Main body.** [Eq. (20), p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=8) uses golden-section search. [Appendix C, Eq. (60), p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=17) scores the input to the attention output projection. [Appendix D, pp. 18–19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=18) varies the drift blend first and the attention blend second.

**Released code.** Each [trial](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2303-L2320) installs all three decoded weights, [replays attention](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L1041-L1092) and restores the original matrices. The score is the sum of squared differences at the `wo` input divided by the reference squared norm floored at $10^{-30}$. This captures the effect of the softmax and value aggregation before `wo` can compensate.

The [first search](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2336-L2374) holds $u=0$. Both searches evaluate the endpoints, two interior points, nine further points and a final midpoint for the default ten-step setting. The choice handed to the second search has a narrower candidate set than the final choice.

[quant_layerwise/pipeline.py, L2369–L2372](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2369-L2372) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
            _gs_q = (_lo + _hi) / 2
            _gs_q_mse = _eval_coord_eps(_gs_q, 0.0)
            _all_evals.append((_gs_q, 0.0, _gs_q_mse))
            _best_q, _ = min([(0.0, _f_00), (1.0, _f_q1_a0), (_gs_q, _gs_q_mse)], key=lambda x: x[1])
```

[quant_layerwise/pipeline.py, L2418–L2418](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2418-L2418) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
            _best_q_eps, _best_a_eps, _best_mse = min(_all_evals, key=lambda x: x[2])
```

The [second coordinate](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2376-L2418) uses the first stage's best endpoint or final midpoint. The ultimate selection includes all recorded interior trials from both stages. At defaults this yields 28 scoring calls per block, counting repeated points. Each call makes three trial fits. The [final pass](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2424-L2478) recomputes the winning moments and refits the three matrices in order. Each gets a fresh controller target, [saves its artifact and manifest entry](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L969-L999), and installs the decoded result. The [controller update](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2505-L2520) charges the measured entropy plus side information times the [original parameter count](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/rate_control.py#L224-L244).

**Comparison.** The joint search shares the initial projection rate while scoring a trial. The final three fits use the evolving remaining budget and fresh row samples. A selected pair of mixing coefficients identifies the statistical recipe, without guaranteeing the final integer matrices equal the trial matrices.

## 12. Account for the residual branches and finish the block

**Main body.** [Eq. (18), p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) adds $F$ only to the two projections followed by a residual addition.

**Released code.** For `wo` the [capture hooks](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/hessian_runtime.py#L569-L637) read both block inputs. For `w2` they read both inputs to the FFN norm, after the attention residual addition. They also capture the student's input to the relevant projection. The [residual path](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L2057-L2106) requests token normalization. The [accumulator](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L450-L468) implements the sign explicitly.

[quant_layerwise/qronos_stats.py, L464–L468](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/qronos_stats.py#L464-L468) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        delta_R = R_flat - R_hat_flat

        # Accumulate: Σ_{ΔR,X̂} += ΔR^T @ X̂
        # Result shape: (out_features, in_features)
        self.sigma_delta_r_xhat.addmm_(delta_R.T, X_hat_flat)
```

The [ordinary dispatch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L3375-L3424) uses these cross terms when available. It runs `wo` on the corrected attention features, then `w1` and `w3` on post-attention features, then `w2` on the gated product. Each [new matrix is installed](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L3440-L3452) before the next dependent fit. The [last matrix advances the student cache](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L3543-L3559) and clears the block statistics. The [rate summary](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/pipeline.py#L3601-L3646) weights each recorded projection's rate by its original size.

**Comparison.** A positive reference-minus-student difference increases the target in step 7. This lets an output projection compensate for a discrepancy already present before its residual addition. The Q/K/V search sees none of this later compensation.

## 13. Optional WaterSIC-FT

**Main body.** [§4, p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=8) fixes $Z$ and tunes the row and column factors by teacher-to-student KL divergence. It points out that multiplying by continuous factors is differentiable.

**Released code.** The [separate fine-tuning command](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/README.md#L85-L89) builds the [frozen teacher and student replacements](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L237-L309). [Each replacement](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L65-L102) precomputes $Z\operatorname{diag}(\alpha)$, expands erased positions, retains that product as a frozen BF16 buffer and exposes FP32 row and column parameters. The constructor moves those buffers to the device. Only parameters named `t_vec` or `g_vec` remain trainable.

[quant_layerwise/finetune.py, L124–L125](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L124-L125) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
        rounded = x.detach().to(torch.float16).to(torch.float32)
        return x + (rounded - x).detach()
```

[The forward pass](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L127-L155) applies this FP16 straight-through rounding to both trainable vectors, forms the dense matrix and uses FP32 linear arithmetic during training. The [training entry point](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/finetune_zsic.py#L100-L129) enables gradient checkpointing. The [defaults](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/finetune_zsic.py#L170-L190) select the full WikiText-2 train stream, batch size eight, sequence length 2,048 and ten epochs. The [training loop](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L751-L794) shuffles sequences and caches [teacher hidden states](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L575-L602) on CPU. It uses AdamW without weight decay and a cosine schedule from $5\times10^{-4}$ toward $5\times10^{-6}$.

[quant_layerwise/finetune.py, L818–L823](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L818-L823) · commit `f837398c4a3c0287a2296817791577c34fcbb5e9`

```python
            loss = F.kl_div(
                student_log_probs.view(-1, student_logits.size(-1)),
                teacher_log_probs.view(-1, teacher_logits.size(-1)),
                log_target=True,
                reduction="batchmean",
            )
```

The [common output head](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L799-L830) turns the cached reference states into log probabilities. Flattening token positions into the batch dimension gives a token-mean teacher-to-student KL. The code clips gradient norm at 1, updates the optimizer and [steps the scheduler once per epoch](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L849-L862). It [saves the two updated vectors](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/finetune.py#L671-L709) in FP16 after removing erased positions.

**Appendix comparison.** [Appendix D, pp. 19–20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=19) specifies four epochs, on-demand code transfers and a straight-through estimator for rescaler precision. The standalone command defaults to ten epochs and keeps the fixed BF16 product on the device. No gradient through integer code selection is needed. The estimator concerns an additional rounding operation on the continuous factors. The ordinary decoder forms its base product in FP32, so the frozen BF16 product in training is another potential source of mismatch.

## 14. Reload a saved run for inference

**Main body.** [§4, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lifar26a/lifar26a.pdf#page=7) describes a weight-only reconstruction. The calibration moments, triangular targets and attention importance scores are absent from the inference expression.

**Released code.** [The evaluation command](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/README.md#L80-L83) resolves the [run and base model](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_eval_job.py#L86-L112), then [iterates the manifest](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/partial_model.py#L92-L119). For each module it loads the recorded artifact and repeats the decode in step 10. A tuned directory changes the rescaler values. The [evaluation defaults](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/scripts/run_eval_job.py#L210-L227) read WikiText-2 test windows. [Each sequence](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/quant_layerwise/eval.py#L36-L56) enters the [ordinary Llama forward](https://github.com/egorlifar/watersic/blob/f837398c4a3c0287a2296817791577c34fcbb5e9/parallel/model.py#L539-L577) at position zero, passes through the reconstructed dense projections and reaches the final norm and output head.

**Comparison.** The released evaluation path materializes dense parameters before use. Storage estimates for entropy-coded matrices cannot be translated directly into resident memory or a runtime speedup for this path.

## Source coverage and remaining gaps

The comparison covers the main weight-only method in §§3–4, the calibration, search and fine-tuning details in Appendices C–D, and the selected single-GPU commands. It is a static reading. No checkpoint, calibration cache, compressed bitstream, model result or timing was produced or verified. The distributed and Qwen-specific paths, mathematical proofs and external evaluation suites are outside this trace.
