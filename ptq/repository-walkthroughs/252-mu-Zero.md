# μ-Zero | When does the cache actually choose the compander?

**Anonymous authors.** *μ-Zero: Zero-Anchored Log Companding for KV Cache Quantization*, ICLR 2027 submission. [Paper](https://openreview.net/pdf?id=CQDc2CcjFm) · [Local manuscript text](https://openreview.net/pdf?id=CQDc2CcjFm)

**Release.** [muZeroQuant/muZero at `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`](https://github.com/muZeroQuant/muZero/tree/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2) is checked out at `ptq/codebases/git-clones/muZeroQuant/muZero/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`. The four-bit Qwen3 example makes two decisions at different granularities. Each group supplies its minimum and range, while every K and V group in this example uses the same log strength of two.

## 1. Preserve cancellation in a scalar cache

**Main body.** [§3.1, Figure 1 and Eq. (1), p. 4](https://openreview.net/pdf?id=CQDc2CcjFm#page=4) motivate denser levels around the mass near zero. [§3.2, Eqs. (2)–(3), pp. 4–5](https://openreview.net/pdf?id=CQDc2CcjFm#page=5) identify a sensitive downstream quantity. When opposing query–key products nearly cancel, a small absolute error can reverse the logit's sign. This motivates a local change of coordinates. No query sample is needed to fit the grid.

[examples/quickstart.py, L24–L30](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/examples/quickstart.py#L24-L30) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        cache_implementation="mu_zero_4bit",   # ← only change vs baseline
        cache_config={
            "q_group_size":    64,
            "residual_length": 128,
        },
        max_new_tokens=256,
        do_sample=False,
```

The [quickstart patches Transformers and loads a local BF16 Qwen3 checkpoint](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/examples/quickstart.py#L9-L18). [Generation preparation](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L331-L348) parses the width, rejects encoder–decoder models and supplies the cache object. [Configuration](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/config.py#L26-L47) adds FP16 metadata, automatic backend selection and grouped decode flushes. The [README's 1–8 bit description](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/README.md#L7-L12) extends beyond the accepted set of 1, 2, 3, 4, 7 and 8.

[muzero/integrations/transformers_patch.py, L345–L348](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L345-L348) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        cache_config["bits"] = bits
        cache = MuZeroCache(MuZeroConfig.from_dict(cache_config))
        cache.defer_prefill_quantization = True
        model_kwargs["past_key_values"] = cache
```

[The Qwen3 patch is conditional](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L523-L529). In this wrapper, [Q and K are normalized and rotated before updating the cache](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L538-L555). Multi-token prefill [defers compression](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L556-L569). The first single-token inference call [finalizes every layer](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L106-L108) before appending the new states. A prompt that fits the window can reach this point with no compressed rows.

## 2. Determine which rows leave the dense suffix

**Main body.** [§5.1, p. 7](https://openreview.net/pdf?id=CQDc2CcjFm#page=7) sets G = 64 and W = 128 with keys grouped by channel and values by token. W is a retention target. The implementation compresses only whole groups.

[muzero/cache/layer.py, L378–L382](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L378-L382) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        key_excess = max(self.keys.shape[2] - self.residual_length, 0)
        key_flush_unit = self.q_group_size
        if decode_flush and not (self.cfg.logq_compatible_layout or self.cfg.decode_flush_by_group):
            key_flush_unit = self.q_group_size * 4
        key_flush_len = (key_excess // key_flush_unit) * key_flush_unit
```

[The default V flush follows the K flush](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L383-L401). At 191 dense positions the excess is 63, so none leave. At 192, 64 leave and 128 remain. The [append and update path](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L423-L450) repeats that calculation during decoding. The alternative four-group rule requires changing the defaults.

[muzero/cache/layer.py, L275–L279](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L275-L279) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        nsg = sl // self.q_group_size
        grouped = tensor.reshape(bs, nh, nsg, self.q_group_size, hd)
        grouped = grouped.permute(0, 1, 2, 4, 3).contiguous()
        flat = grouped.reshape(-1, self.q_group_size)
        pq, mn, sc = self._quantize_rows(flat, "key")
```

[muzero/cache/layer.py, L291–L295](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L291-L295) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        if self.v_head_dim_padded != hd:
            tensor = F.pad(tensor, (0, self.v_head_dim_padded - hd), value=0)
        grouped = tensor.reshape(bs, nh, sl, self.v_num_groups, self.q_group_size)
        flat = grouped.reshape(-1, self.q_group_size)
        pq, mn, sc = self._quantize_rows(flat, "value")
```

For input [batch, KV head, time, width], K varies time within a row and V varies coordinate within a token. V pads the last group with zeros if necessary. The [packed layout retains a sequence group and channel index for K](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L280-L285) and [a token and coordinate-group index for V](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L296-L301).

## 3. Resolve α once per layer and cache type

**Main body.** [§4.4, p. 7](https://openreview.net/pdf?id=CQDc2CcjFm#page=7) starts with α = 2 and permits promotion to 4 or 16 using tail, concentration and anchor-offset statistics. The [two layer attributes](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L39-L51) begin unset unless configured explicitly.

[muzero/cache/layer.py, L223–L227](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L223-L227) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    def _ensure_alpha(self, flat_grouped: torch.Tensor, kind: str) -> float:
        attr = "_selected_alpha_key" if kind == "key" else "_selected_alpha_value"
        if getattr(self, attr) is None:
            alpha = select_alpha(
                flat_grouped,
```

[The selected value is saved for subsequent blocks](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L228-L234). On short prompts this can happen on a decode flush. The common four-bit path exits immediately.

[muzero/quantizer.py, L42–L43](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L42-L43) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    if bits == 4:
        return 2.0
```

[Other widths use subsampled absolute order statistics](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L46-L57) and [the mean distance of group anchors from one half](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L59-L63). [The K and V rules](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L65-L83) return two for two-bit inputs even after that work. One-bit K can reach 16. Three-bit V reaches four only if both the tail ratio exceeds 2.3 and the mean offset exceeds 0.12. These conditions distinguish potential adaptation from that actually used by the example.

## 4. Split the available codes and round in log coordinates

**Main body.** [§§4.1–4.3, Eqs. (4)–(9), p. 6](https://openreview.net/pdf?id=CQDc2CcjFm#page=6) normalize with the minimum m and guarded range s, locate real zero at z = clip(−m/s, 0, 1), and round Lz with L = 2ᵇ−1. The two sides have different extents and integer budgets. Both map a unit magnitude u to log(1 + αu)/log(1 + α).

[muzero/cache/layer.py, L241–L244](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L241-L244) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        alpha = self._ensure_alpha(flat_grouped, kind)
        cuda_ok   = self.backend in {"auto", "cuda"} and self._can_cuda(flat_grouped)
        triton_ok = self.backend == "triton" and self._can_triton(flat_grouped)
        return quantize_rows(
```

[Automatic selection attempts CUDA](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L101-L113). [A failed CUDA call falls through to PyTorch](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L138-L158). Triton requires explicit selection. The compiled route uses the [inline extension](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L1865-L1882), including its [row reduction](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L269-L305).

[muzero/kernels/loader.py, L308–L312](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L308-L312) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    const float rscl = round_like<scalar_t>(fmaxf(round_like<scalar_t>(rmax - rmin), veps));
    const float za   = round_like<scalar_t>(fminf(fmaxf(round_like<scalar_t>((-rmin) / rscl), 0.f), 1.f));
    const float zl   = round_like<scalar_t>(round_ties_to_even(round_like<scalar_t>(za * levels)));
    const float pb   = round_like<scalar_t>(fmaxf(round_like<scalar_t>(levels - zl), 1.f));
    const float nb   = round_like<scalar_t>(fmaxf(zl, 1.f));
```

The CUDA code [rounds intermediate results through the input type](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L125-L129), [stores m and s in the metadata type](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L317-L319) and [rounds positive and negative log distances separately](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L323-L335). The fallback exposes the same sign convention compactly.

[muzero/quantizer.py, L180–L185](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L180-L185) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    pos_n = ((norm - za) / pe).clamp(0.0, 1.0)
    neg_n = ((za - norm) / ne).clamp(0.0, 1.0)
    q_pos = zl + torch.round(torch.log1p(alpha * pos_n) / lb * pb)
    q_neg = zl - torch.round(torch.log1p(alpha * neg_n) / lb * nb)
    q     = torch.where(norm >= za, q_pos, q_neg).clamp(0.0, qmax).to(torch.uint8)
    packed_q = _pack_q(q, bits)
```

[Bit packing](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L339-L349) places two four-bit codes in each byte. For 64 entries the payload is 32 bytes and the two FP16 scalars add four bytes, giving 4.5 bits per coded scalar before the dense suffix, padding or allocation overhead.

## 5. Recover the signed magnitudes inside attention

**Main body.** [Eq. (10), p. 6](https://openreview.net/pdf?id=CQDc2CcjFm#page=6) inverts the log mapping, then restores scale and offset. [Eq. (11), p. 7](https://openreview.net/pdf?id=CQDc2CcjFm#page=7) relates the finer step near the anchor to α. The [reference inverse recomputes the integer split from stored metadata](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L239-L251).

[muzero/quantizer.py, L252–L255](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/quantizer.py#L252-L255) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    pn     = torch.expm1(pc * lb) / alpha
    nn_    = torch.expm1(nc * lb) / alpha
    norm   = torch.where(q >= zl, za + pe * pn, za - ne * nn_).clamp(0.0, 1.0)
    return (norm * scl_fp + mn_fp).to(out_dtype)
```

The exact-zero interpretation assumes a range containing zero and consistent arithmetic. In a strictly positive group z clips to zero, so the anchor decodes to the minimum. The CUDA decoder [uses a table indexed by side budget and distance for α = 2 and L ≤ 15](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L201-L224). That table represents the inverse function and requires no trained per-layer codebook.

[muzero/kernels/loader.py, L208–L211](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/kernels/loader.py#L208-L211) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
        if ((int)q >= zl_i) {
            const int denom = max(levels - zl_i, 1);
            const int numer = min(max((int)q - zl_i, 0), denom);
            norm = za + pe * MU_ZERO_ALPHA2_COMPAND[denom][numer];
```

[The evaluation hook](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L417-L427) receives the packed-prefix state for [single-token decode](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/integrations/transformers_patch.py#L556-L579). The [combined prefix kernel is opt-in](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L83-L102). The ordinary route [attempts packed QK](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L183-L209) and [appends dense-suffix logits](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L229-L234) before one common normalization.

[muzero/cache/attention.py, L237–L239](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L237-L239) · commit `e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2`

```python
    attn_weights = F.softmax(
        torch.cat(logits_parts, dim=-1), dim=-1, dtype=torch.float32
    ).to(query.dtype)
```

[Packed V consumes its slice of probabilities](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L245-L272) and [dense V adds the remaining contribution](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L286-L295). [Chunked key reconstruction](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L213-L226) and [chunked value reconstruction](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/attention.py#L274-L283) cover extension failures. Disabling the specialized decode path permits [full prefix materialization](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L449-L459).

**Evidence boundary.** These are live cache updates. Reuse requires the packed rows, per-group metadata, layer α values, lengths and dense suffix. [Reset clears layer state](https://github.com/muZeroQuant/muZero/blob/e5cf4dfe5e0253b7db59bcb77b6cb45718f8ded2/muzero/cache/layer.py#L543-L559). No extension was compiled, and backend agreement, generation and cache serialization remain untested.
