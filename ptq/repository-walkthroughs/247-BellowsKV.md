# BellowsKV | How can four layers attend to the same packed cache?

**Jiamu Zhang and Hanjie Chen** *BellowsKV: One Latent for Many Layers, Expanded on Demand*, ICLR 2027. [Conference manuscript](https://openreview.net/pdf?id=xL7T2h9rE4#page=1) · [Local manuscript text](https://openreview.net/pdf?id=xL7T2h9rE4) · [Pinned source tree](https://github.com/MorrisZJ/BellowsKV/tree/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848). The local checkout is `ptq/codebases/git-clones/MorrisZJ/BellowsKV/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848`.

The hidden state entering each attention layer is the starting point. [§2.1, p. 3](https://openreview.net/pdf?id=xL7T2h9rE4#page=3) explains why similar inputs can still yield very different keys and values after layer-specific projections. [§2.2, p. 4](https://openreview.net/pdf?id=xL7T2h9rE4#page=4) proposes mixing those inputs before quantization. That choice moves the problem of distinguishing layers to the read side of the cache.

The release identifies two implementations in [README.md, L32–L34](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/README.md#L32-L34) and lists the paper’s BellowsKV-Quant, BellowsKV-Evict and combined configurations as outstanding in [README.md, L156–L166](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/README.md#L156-L166). **BellowsKV-A** gives the most direct path from the paper’s equations to a working INT4 layout. The separate Flash implementation in the README quick start has a different representation and a different conversion step.

## Which factors are fitted at load time?

The Transformers demonstration loads a half-precision model and uses a separate cache for the compressed generation ([examples/hf_demo.py, L26–L27](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/examples/hf_demo.py#L26-L27), [examples/hf_demo.py, L45–L52](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/examples/hf_demo.py#L45-L52)).

[examples/hf_demo.py, L58–L60](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/examples/hf_demo.py#L58-L60)

```python
bellowskv.enable(model, tok)                       # first run fits the codec (a few minutes), later runs load it
cache = model.bellowskv.new_cache()
run("BellowsKV-A", past_key_values=cache)
```

The public API checks for Llama or Mistral, rejects biases in the two cache projections and rejects key normalization ([bellowskv/api.py, L21–L30](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/api.py#L21-L30)). It resolves the dimensions, puts the model in FP16 evaluation mode and tries a saved factor file. On a miss it fits the factors and stores them ([bellowskv/api.py, L66–L86](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/api.py#L66-L86)). It patches attention and arranges for generation to supply the custom cache if none was supplied ([bellowskv/api.py, L89–L107](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/api.py#L89-L107)). A direct call without a Bellows cache falls back to the saved attention function. The custom path checks the batch size and rejects padded initial prompts ([bellowskv/runtime.py, L363–L374](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L363-L374)).

[§3, p. 4](https://openreview.net/pdf?id=xL7T2h9rE4#page=4) divides the model into consecutive groups, retaining the final shorter block. The implementation fits complete groups only and runs leftover layers with dense attention ([bellowskv/calibration.py, L40–L42](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/calibration.py#L40-L42), [bellowskv/runtime.py, L402–L403](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L402-L403)). Its default group has four layers. The quantizer groups *coordinates* in sets of 128, independently of the layer grouping.

[bellowskv/config.py, L18–L25](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L18-L25)

```python
    group_size: int = 4            # n: layers sharing one latent
    r_k: int | None = None         # key latent width; None = R_K_MULT[model_type] * kv, rounded to 128
    r_v: int | None = None         # value latent width; None = kv
    bits: int = 4                  # latent bit-width (both sides)
    qgroup: int = 128              # channels per (scale, zero)
    clip: float = 0.95             # min-max range shrink before quantizing
    sink: int = 4                  # first tokens kept exact
    recent: int = 64               # most recent tokens kept exact
```

[§3.1, Eq. 1, p. 5](https://openreview.net/pdf?id=xL7T2h9rE4#page=5) gives each block two independent shared vectors per token, one for K and one for V. With hidden width d and n layers, the down-map consumes nd inputs. The up-map for layer i returns that layer’s p cache coordinates. For grouped attention the code uses p equal to KV head count times head width. The paper sets both latent widths to p in [§3.3, p. 6](https://openreview.net/pdf?id=xL7T2h9rE4#page=6). BellowsKV-A keeps that width on the value side and chooses a wider key latent.

[bellowskv/config.py, L42–L48](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L42-L48)

```python
        if c.r_v is None:
            c.r_v = kv
        if c.r_k is None:
            mult = R_K_MULT.get(getattr(model_config, "model_type", ""), DEFAULT_R_K_MULT)
            c.r_k = int(round(mult * kv / 128)) * 128
        if c.r_k % 128 or c.r_v % 256:
            raise ValueError(f"r_k must be a multiple of 128 and r_v of 256 (kernel tiling); got {c.r_k}, {c.r_v}")
```

The multiplier is 2.5 for Llama and 2 for Mistral ([bellowskv/config.py, L12–L13](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L12-L13)). The cache key for saved factors includes widths, group size, calibration choices and ridge. It excludes the clipping factor and recent-window lengths ([bellowskv/config.py, L51–L58](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L51-L58)). Changing the latter settings reuses a fit.

## Recovering the joint second moment

[Equations 2–3, §3.2, p. 5](https://openreview.net/pdf?id=xL7T2h9rE4#page=5) minimize squared reconstruction error on the outputs HW. Here H concatenates the n input streams along the feature dimension and W places each layer’s projection on the diagonal of a block matrix. The weight on a residual direction comes from G = E[HᵀH]. Its off-diagonal blocks retain how the same token’s activations co-vary across layers.

The fitting entry in [bellowskv/api.py, L33–L44](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/api.py#L33-L44) requests 32 windows of length 2,048 by default, half reserved for code ([bellowskv/config.py, L31–L34](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L31-L34)). The sampler takes consecutive spans from WikiText-2 training text and the first available code source. If no code corpus is available, the code portion reuses the text IDs from the beginning. Incomplete windows are dropped ([bellowskv/calibration.py, L20–L37](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/calibration.py#L20-L37)). Hooks capture inputs to the key projection and accumulate squared query coordinates ([bellowskv/calibration.py, L56–L62](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/calibration.py#L56-L62)).

[bellowskv/calibration.py, L70–L76](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/calibration.py#L70-L76)

```python
            model(w.unsqueeze(0).to(dev), use_cache=False)
            h = {l: H[l].reshape(-1, d).float().to(sd) for l in grouped}
            for l in grouped:
                G[l] += h[l].T @ h[l]
            for (i, j) in X:
                X[(i, j)] += h[i].T @ h[j]
            nt += h[grouped[0]].shape[0]
```

Each window runs without a cache. The diagonal and cross-layer products accumulate in FP32. Dividing by the total token count and using transposes for the lower triangle gives the block matrix without retaining all calibration activations ([bellowskv/calibration.py, L83–L97](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/calibration.py#L83-L97)). The square-root routine symmetrizes it, adds a ridge proportional to its mean diagonal, and floors the eigenvalues before taking roots ([bellowskv/fit.py, L23–L28](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L23-L28)). The exact least-squares identity in Eq. 3 therefore applies here to a regularized metric.

[bellowskv/fit.py, L61–L63](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L61-L63)

```python
    U, S, Vh = torch.linalg.svd(Gs @ torch.block_diag(*WV), full_matrices=False)
    sr = S[:r_v].clamp_min(1e-8).sqrt()
    WdV = (Gi @ U[:, :r_v]) * sr[None, :]; WuV = sr[:, None] * Vh[:r_v]
```

On values this is the square-root split described after Eq. 3. Each factor receives √σ, so multiplying the factors recovers the truncated singular values. A different split could leave that product unchanged but change the range of each group of latent coordinates, hence the error after INT4 rounding.

## Why the key map changes

[§3.3, pp. 5–6](https://openreview.net/pdf?id=xL7T2h9rE4#page=6) describes reconstructing keys because positional rotation intervenes between the latent and the score. It also fits a sequence-specific low-rank correction to the key residual, called the whisper. BellowsKV-A instead constrains the read map to commute with RoPE ([docs/bellowskv_a.md, L19–L24](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/docs/bellowskv_a.md#L19-L24)). A pair of real coordinates that rotate together becomes a single complex coordinate. Multiplication by a complex scalar then commutes with multiplication by the position’s phase, provided mixing stays within the same frequency.

The fit pairs the first and second halves of each head and computes a separate complex SVD per frequency ([bellowskv/fit.py, L67–L76](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L67-L76)). Squared singular values are weighted by query energy in that band.

[bellowskv/fit.py, L78–L83](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L78-L83)

```python
    w = torch.zeros(half, dtype=torch.float64)
    for l in grp:
        e = stats["QE"][l].cpu().view(Hq, hd)
        w += (e[:, :half] + e[:, half:]).sum(0)
    w = (w / w.mean()).tolist()
    ranks = _greedy_ranks([s * w[i] for i, s in enumerate(spectra)], r_k // 2)
```

The greedy routine reserves one complex direction per band and spends the remaining budget on weighted singular values with contiguous prefixes ([bellowskv/fit.py, L31–L46](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L31-L46)). One complex direction costs two real coordinates. The code writes real and imaginary parts into the down-map and implements complex multiplication with signed entries of the read map ([bellowskv/fit.py, L89–L106](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/fit.py#L89-L106)). The broader key latent pays for this frequency restriction. This path stores the fitted maps and band ranks, with no per-sequence residual fit in the commit operation.

## How a prompt becomes packed bytes

At runtime each layer receives its rows of the down-maps and its output columns of the up-maps ([bellowskv/runtime.py, L60–L73](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L60-L73)). Each computes its own exact Q, K and V, applies RoPE and appends the exact K and V to a private window ([bellowskv/runtime.py, L375–L385](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L375-L385)). The implementation evaluates Eq. 1 incrementally.

[bellowskv/runtime.py, L388–L393](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L388-L393)

```python
            h16 = h.reshape(B * S, -1).half()
            pk = (h16 @ w.WdK).float().view(B, S, -1); pv = (h16 @ w.WdV).float().view(B, S, -1)
            if p == 0:
                g.acc = (pk, pv)
            else:
                g.acc[0].add_(pk); g.acc[1].add_(pv)
```

Adding the n partial products is algebraically equivalent to multiplying one stacked vector by the full down-map. The products are computed in half precision and accumulated in float. Until the group has compressed history, each layer attends to its own exact window. Only the last layer commits the shared vectors after its output projection ([bellowskv/runtime.py, L394–L408](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L394-L408)). Thus no early layer reads a partial latent from the current block.

The commit routine fills four sink slots first and counts the remaining tail ([bellowskv/runtime.py, L245–L253](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L245-L253)).

[bellowskv/runtime.py, L254–L260](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L254-L260)

```python
        if S > 1:
            m = max(0, tail - cfg.recent)                           # a prompt / chunk: compress all but the recent
        elif cfg.decode_block and tail - cfg.recent >= cfg.decode_block:
            m = tail - cfg.recent
        else:
            m = 0
        kN = rt.rot[gi](accK[:, a:], cos[:, a:], sin[:, a:]) if new else None   # rotated latents of new tail tokens
```

For a single 1,000-token prefill the default split is 4 exact sink positions, 932 packed positions and 64 exact recent positions. The paper keeps all generated tokens exact. The release waits until the tail exceeds the target by 128 tokens during single-token decoding, then compresses the oldest excess together ([bellowskv/config.py, L29–L29](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L29-L29), [bellowskv/runtime.py, L262–L275](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L262-L275)). This can eventually include generated tokens. The key latent receives the model’s positional phase through a band-specific index and partner map ([bellowskv/codec.py, L53–L70](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/codec.py#L53-L70)). That positional operation serves attention, independently of any optional rotation to flatten outliers.

For each group of 128, the quantizer contracts the extrema about their midpoint by the configured factor 0.95 ([bellowskv/codec.py, L13–L19](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/codec.py#L13-L19)). The stored offset is the lower endpoint in floating point. The code rounds both metadata values to FP16 before rounding the codes.

[bellowskv/codec.py, L20–L24](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/codec.py#L20-L24)

```python
    qmax = (1 << bits) - 1
    scale = ((hi - lo).clamp_min(1e-8) / qmax).half().float()
    lo = lo.half().float()
    q = torch.round((x - lo) / scale).clamp_(0, qmax)
    return q.reshape(*pre, R), scale.reshape(*pre, nb).half(), lo.reshape(*pre, nb).half()
```

The decoder recovers a coordinate as code × scale + offset ([bellowskv/codec.py, L27–L30](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/codec.py#L27-L30)). Two adjacent codes share a byte.

[bellowskv/codec.py, L35–L37](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/codec.py#L35-L37)

```python
    *pre, R = q.shape
    v = q.reshape(*pre, R // 2, 2).to(torch.uint8)
    return (v[..., 0] | (v[..., 1] << 4)).contiguous()
```

The writer uses that same four-bit layout on both sides, with token-contiguous value tiles arranged as 16-bit words ([bellowskv/runtime.py, L137–L147](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L137-L147), [bellowskv/runtime.py, L161–L170](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L161-L170)). The bit argument influences the quantization grid, while the packer still shifts by four. Changing that argument alone cannot implement the paper’s INT8 storage path.

For a Llama group with p = 1,024, the two widths sum to 3,584. Codes cost 1,792 bytes per compressed token and 28 pairs of FP16 metadata add 112 bytes. The resulting 1,904 bytes compare with 4 × 2 × 1,024 × 2 = 16,384 dense bytes ([bellowskv/config.py, L60–L66](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/config.py#L60-L66)). This calculation excludes the exact windows and allocation slack. The runtime distinguishes used slots and allocated capacity ([bellowskv/runtime.py, L182–L187](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L182-L187), [bellowskv/runtime.py, L298–L308](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L298-L308)). Its six packed arrays and exact windows also exclude temporary tail latents and workspaces from that counter.

## How a new query reads two regions

The single-token branch dispatches to a packed kernel. Multiple queries with existing compressed history use a PyTorch path that exposes the same operations ([bellowskv/runtime.py, L394–L401](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L394-L401)). In the latter, the layer moves its key read map onto the scaled query.

[bellowskv/runtime.py, L342–L346](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L342-L346)

```python
        qt = torch.einsum("bkgsd,kdr->bkgsr", qb, w.WuK_p).float()                      # absorbed query
        s_lat = torch.einsum("bkgsr,btr->bkgst", qt, CKf)
        s_win = torch.einsum("bkgsd,bktd->bkgst", qb.float(), Kw.float())
        i = torch.arange(s0, s1, device=q.device)[:, None]
        s_win = s_win.masked_fill(j[None, :] > (T - S) + i, float("-inf"))
```

The packed path does the same transformation and sums the transformed query coordinates in each group ([bellowskv/kernels.py, L301–L308](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L301-L308)). This makes the offset contribution cheap. If the group holds codes u with scale s and offset z, its dot product with the transformed query x is s⟨u,x⟩ + z∑x. Four nibble products supply the first term ([bellowskv/kernels.py, L125–L130](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L125-L130)).

[bellowskv/kernels.py, L131–L134](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L131-L134)

```python
                s_b = tl.load(sc + row * NB + blk, mask=valid, other=0.0).to(tl.float32)
                z_b = tl.load(zr + row * NB + blk, mask=valid, other=0.0).to(tl.float32)
                qs = tl.load(qsum + (b * NB + blk) * HQ + hh)                                   # (HQ,) fp32
                acc += part * s_b[:, None] + z_b[:, None] * qs[None, :]
```

A second kernel accumulates weighted latent values over partitions of the prefix. The exact window contributes scores to the same maximum and denominator ([bellowskv/kernels.py, L309–L319](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L309-L319)).

[bellowskv/kernels.py, L320–L325](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L320-L325)

```python
    w = torch.exp(mm - m_g[:, None, :])                                             # (B, J, Hq)
    L = (w * ll).sum(1)
    if window is not None:
        L = L + l_w
    o_lat = (w[..., None] * acc).sum(1) / L[..., None]                              # (B, Hq, R_V) permuted cols
    o = torch.einsum("bkgr,krd->bkgd", o_lat.view(B, Hkv, G, R_V).half(), WuV_p).reshape(B, Hq, hd).float()
```

The value read map acts once on the pooled latent. The weighted exact-window output is then added before the model’s output projection ([bellowskv/kernels.py, L326–L331](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/kernels.py#L326-L331), [bellowskv/runtime.py, L404–L405](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/runtime.py#L404-L405)). Separate normalizations would incorrectly grant each region unit probability mass.

[§3.3, p. 6](https://openreview.net/pdf?id=xL7T2h9rE4#page=6) also proposes scoring reconstructed keys with recent queries, summing attention mass over heads and layers, pooling over 13 positions and gathering the chosen subset once per block. BellowsKV-A’s window drop follows a chronological transfer into packed storage. It preserves those rows for later attention. That operation provides no implementation of the score-based eviction rule.

Finally, the README’s `bellowskv.flash.enable` example loads converted parameters ([README.md, L73–L89](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/README.md#L73-L89)). The Flash documentation describes a 512-coordinate latent plus 64 rotary coordinates per pair of layers ([docs/flash.md, L5–L9](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/docs/flash.md#L5-L9)). Its runtime validates the converted blocks and RoPE settings, then chooses a backend ([bellowskv/flash/hf.py, L51–L73](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/flash/hf.py#L51-L73)). The fast branch calls FlashMLA and merges the exact tail with the returned attention state ([bellowskv/flash/hf.py, L292–L315](https://github.com/MorrisZJ/BellowsKV/blob/31a0d2efab0b0be87fdf0d3a35a1fab9fa433848/bellowskv/flash/hf.py#L292-L315)). This is a separate deployment path. The source comparison establishes the data layout and inference operations for BellowsKV-A, without assuming the missing paper configurations or verifying runtime performance.
