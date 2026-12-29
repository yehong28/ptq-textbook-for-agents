# LeapQuant | Which state gets rounded on the sixteenth token?

**Anonymous submission.** *LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization*, ICLR 2027 submission. [Paper](https://openreview.net/pdf?id=9a4dEL5xo8) · [Local manuscript text](https://openreview.net/pdf?id=9a4dEL5xo8)

**Release.** [leapquant/LeapQuant at `cd137e74928ce7284aef087233a390360d3ff073`](https://github.com/leapquant/LeapQuant/tree/cd137e74928ce7284aef087233a390360d3ff073) is checked out at `ptq/codebases/git-clones/leapquant/LeapQuant/HEAD`. This reading follows the installed vLLM plugin from prefill through an ordinary Qwen Gated DeltaNet (GDN) decode window, with the GLM Kimi Delta Attention (KDA) path as a check on the decay convention. It is a static trace of the 8-bit release. No model, compiler or benchmark was run.

## 1. Route the recurrent layer through the plugin

**Main body.** [§3.1, Eq. (1), p. 3](https://openreview.net/pdf?id=9a4dEL5xo8#page=3) updates one matrix per linear-attention head by diagonal decay and a rank-one correction, then reads the new state with the query. [§4.1, pp. 6–7](https://openreview.net/pdf?id=9a4dEL5xo8#page=6) places the optimization in the linear-attention decode path of vLLM, using TileLang. The model's projection weights remain outside the transformation.

[pyproject.toml, L12–L15](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/pyproject.toml#L12-L15) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```toml
dependencies = ["vllm==0.30.0", "tilelang==0.1.12"]

[project.entry-points."vllm.general_plugins"]
leapquant = "leapquant.vllm:register"
```

The [entry point installs two class-specific hooks](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/__init__.py#L22-L34) and [records a batch bound from scheduler and graph sizes](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/__init__.py#L8-L19). The [shell launcher disables prefix caching](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/serve.sh#L3-L8). This matters because [state lookup keys off the storage and view and rejects recurrent prefix caching](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L172-L189). Copying the slot alone would omit its live window.

[leapquant/vllm/gdn.py, L58–L60](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/gdn.py#L58-L60) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        if (self.enable_packed_recurrent_decode and md.spec_sequence_masks is None
                and md.num_prefills == 0 and md.num_decodes > 0):
            return decode(self, mixed_qkv, b, a, core_attn_out, md)
```

The [GDN hook](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/gdn.py#L53-L81) uses the direct branch for packed, nonspeculative, pure decode. [The original convolution still runs](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/gdn.py#L25-L36) on its own cache. The second cache entry carries the recurrent matrix. A mixed batch [can route its decode subset through the patched fused update](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/gdn.py#L38-L51), while the selected prefill slots go through an FP32 round trip. The speculative branch reconstructs **all touched slots** around the original implementation. The sixteen-step interval below describes uninterrupted ordinary decode.

## 2. Separate the checkpoint from the live window

**Main body.** [§3.2, Eqs. (2)–(4), p. 4](https://openreview.net/pdf?id=9a4dEL5xo8#page=4) contrasts feeding a newly rounded state into every subsequent update with keeping a fixed checkpoint plus higher-precision updates. [§4.1, p. 7](https://openreview.net/pdf?id=9a4dEL5xo8#page=7) sets the window to 16 and the 8-bit compensator count to four.

[leapquant/state.py, L16–L17](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L16-L17) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
WINDOW = 16          # tokens per window (L)
RANK = 4             # Compensator Tokens per head (R)
```

[leapquant/state.py, L34–L35](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L34-L35) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        Sq=_view(ssm, torch.int8, (NS, HV, V, K), (4 * SS, 4 * V * K, K, 1), 4 * off),
        q32=_view(ssm, torch.int32, (NS, HV, V, K // 4), (SS, V * K, K // 4, 1), off),
```

[leapquant/state.py, L37–L40](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L37-L40) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        Sk=_view(ssm, torch.float32, (NS, HV, K), (SS, V * K, 1), sc),
        Sv=_view(ssm, torch.float32, (NS, HV, V), (SS, V * K, 1), sc + K),
        skv=_view(ssm, torch.float32, (NS, HV, K + V), (SS, V * K, 1), sc),
        uq=_view(ssm, torch.float16, (NS, HV, R, K + V), (2 * SS, 2 * V * K, K + V, 1), 2 * (sc + K + V)))
```

**Comparison.** The [underlying tensor must have FP32 storage and packed inner dimensions](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L50-L55). The code stores the transpose of the paper's `K × V` state. `Sq` and `q32` alias the same residual bytes, with four INT8 entries per 32-bit load. Two FP32 vectors and four pairs of FP16 vectors share the rest of the slot. For `K = V = 128`, the checkpoint payload uses 16,384 residual bytes, 1,024 scale bytes and 2,048 factor bytes. The existing FP32 allocation remains 65,536 bytes per head. Smaller checkpoint traffic does not by itself imply a smaller vLLM allocation.

[leapquant/state.py, L61–L64](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L61-L64) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        self.Kbuf = torch.zeros(NS, HV, L, K, device=dev, dtype=torch.bfloat16)
        self.Ubuf = torch.zeros(NS, HV, L, V, device=dev, dtype=torch.bfloat16)
        self.Wbuf = torch.zeros(NS, HV, L, device=dev)
        self.Pbuf = torch.zeros(NS, HV, KA, device=dev) if kda else torch.ones(NS, HV, 1, device=dev)
```

The [gate history, counters and deterministic initial projection](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L66-L70) live separately. The two BF16 buffers alone add 8,192 bytes per 128-by-128 head for 16 updates. Their entries are keys and **computed corrections**, so reconstructing an earlier update never needs another model forward pass.

## 3. Encode the prefill state

**Main body.** [§3.3, Eqs. (5)–(6), pp. 5–6](https://openreview.net/pdf?id=9a4dEL5xo8#page=5) remove the dominant rank-one terms before quantization. [§3.4, Eq. (7), p. 6](https://openreview.net/pdf?id=9a4dEL5xo8#page=6) divides the remaining key rows by the square root of their mean absolute residual. Those scales must be inverted on just the residual.

The [prefill wrapper calls the original core between reconstruction and quantization](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/gdn.py#L61-L78). The [state methods](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L144-L165) dispatch GDN to [compiled kernels with one iteration](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L72-L82). The encoder [loads the FP32 slot and projects from the fixed random seed matrix](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2161-L2169), [orthogonalizes both subspaces](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2170-L2203), then [rounds both factors to FP16 before subtracting their product](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2204-L2217). This implements a finite approximation to the Frobenius objective. The residual absorbs the discrepancy from rounding the factors.

[leapquant/kernels.py, L2218–L2225](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2218-L2225) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                for v, c in T.Parallel(V, K):
                    col_fr[v, c] = T.abs(S_sh[v, c])
                T.reduce_sum(col_fr, colk_fr, dim=0)
                for c in T.Parallel(K):
                    sk_sh[c] = T.max(T.sqrt(colk_fr[c] / V), EPS)
                for v, c in T.Parallel(V, K):
                    col_fr[v, c] = T.abs(S_sh[v, c] / sk_sh[c])
                T.reduce_max(col_fr, colv_fr, dim=1)
```

[leapquant/kernels.py, L2226–L2229](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2226-L2229) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                for v in T.Parallel(V):
                    sv_sh[v] = T.max(colv_fr[v], EPS)
                for v, c in T.Parallel(V, K):
                    Sq[slot, hv, v, c] = T.cast(T.clamp(T.nearbyint(S_sh[v, c] / (sk_sh[c] * sv_sh[v]) * QMAX), -QMAX, QMAX), I8)
```

The first reduction averages absolute residuals over values for each key. The second finds a maximum across smoothed keys for each value. Thus a stored byte `z[v,k]` represents `z[v,k] Sk[k] Sv[v] / 127`. The [positive floor and integer range](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L12-L23) handle zero channels and symmetric quantization. The [encoder saves both scales and both factors, clears weights and sets the decay product to one](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2230-L2241). No synthetic token enters the model's input sequence.

## 4. Compute the next output before writing the next checkpoint

**Main body.** [§3.2, Eqs. (3)–(4), p. 4](https://openreview.net/pdf?id=9a4dEL5xo8#page=4) require the old checkpoint to experience every decay since the boundary, and each real update to experience only decays after insertion. [Fig. 4, p. 5](https://openreview.net/pdf?id=9a4dEL5xo8#page=5) includes the compensators with the checkpoint.

[leapquant/state.py, L111–L116](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L111-L116) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        else:
            self.kstep(v["q32"], v["Sk"], v["Sv"], v["skv"], self.Kbuf, self.Ubuf, self.Wbuf, self.Pbuf, self.hcnt,
                       mixed, a, b, A_log, dt_bias, v["uq"], idx, out)
            G = self.Gd
        self.kflush(v["q32"], v["Sk"], v["Sv"], v["skv"], self.Kbuf, self.Ubuf, self.Wbuf, self.Pbuf, G, self.hcnt,
                    v["sq16"], v["uq"], self.Q0, idx)
```

On the GDN branch, the [kernel computes the scalar gate and sigmoid coefficient](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L136-L144). It [loads the window and factor pairs](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L183-L201), [normalizes key and query and folds the key scale into the two projections](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L239-L267), then advances the live decay weights.

[leapquant/kernels.py, L268–L274](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L268-L274) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                                h = h_s[it]
                                at = a_s[it]
                                if lane < L:
                                    wj = Wb_s[s, lane] * T.if_then_else(lane < h, at, 1.0)
                                    w_s[s, lane] = wj
                                    if lane < h:
                                        Wbuf[slot, hv, lane] = wj
```

The [checkpoint product](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L389-L411), [buffer dot products](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L412-L440) and [factor projections](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L457-L483) contribute separately to the read. For the 128-dimensional branch [accumulators 4 and 5 represent buffered updates, 6 and 7 the rank-four term](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L536-L550).

[leapquant/kernels.py, L573–L576](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L573-L576) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                        u = beta * (v0 - (pn * (mq + acc[6]) + acc[4]))
                        y = pn * (yq + acc[7]) + acc[5] + kq * u
                        o[n, hv, t] = T.cast(y, BF16)
                        Ubuf[slot, hv, h, t] = T.cast(u, BF16)
```

The symbol `beta` here is a scalar GDN gate multiplying the innovation. Eq. (1)'s read vector absorbs model-specific factors. `pn` scales both residual and compensator projections, while the buffer already carries individual weights. The term `kq * u` includes the current token in its own output.

[leapquant/kernels.py, L582–L585](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L582-L585) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                        if t == 0:
                            Wbuf[slot, hv, h] = 1.0
                            Pbuf[slot, hv, 0] = pn
                            hcnt[slot, hv] = h + 1
```

The [normalized key is saved in BF16](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L577-L581). The new update starts with weight one and the count advances **after** the output calculation. At count 15 the current step therefore still reads the old checkpoint, then creates the sixteenth buffer entry.

## 5. Select the full heads and refit

**Main body.** [§§3.3–3.4, Eqs. (6)–(7), p. 6](https://openreview.net/pdf?id=9a4dEL5xo8#page=6) retain the old factors' contribution during reconstruction, replace the factors and quantize a freshly smoothed residual.

[leapquant/kernels.py, L1199–L1203](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1199-L1203) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
            for k in T.unroll(KMAX):
                f = T.if_then_else((k < kn[0]) & (wid + NWARPS * k < N * NHG) & (slk[k] > 0) & (hck[k] == L)
                                   & (((wid + NWARPS * k) % NHG) * 32 + wlane < HV), 1, 0)
                mk[k] = T.call_extern("uint32", "__ballot_sync", T.uint32(0xFFFFFFFF), f)
                cnt[0] += T.call_extern(I32, "__popc", mk[k])
```

A flush kernel is **called every step**. Its [device-side work selection](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1180-L1216) admits valid slots with a full window. A launch and a requantization are different events. The [supported dimensions and rank limits](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1089-L1096) also constrain the compiled variants.

1. The [rebuild combines the decayed byte residual and the buffered outer products](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1513-L1556) into an FP16 working tile. The old low-rank part remains separate.
2. [Subspace iteration](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1579-L1619) incorporates the old factors through small correction products on [the reverse multiplication as well](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1660-L1698). [Two-pass Cholesky orthogonalization](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1741-L1770) and [factor storage](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1836-L1856) implement the refit. One iteration plus a final projection explains the `ITERS + 1` loop.
3. The [residual computation](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1880-L1928) adds the decayed old factors and subtracts the new factors. The [key-scale reduction](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1945-L1969) and [value maximum and packed byte stores](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L1989-L2013) refresh the checkpoint.

[leapquant/kernels.py, L2021–L2025](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2021-L2025) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
                        else:
                            if t == 0:
                                Pbuf[slot, hv, 0] = 1.0
                        if t == 0:
                            hcnt[slot, hv] = 0
```

[The old weights are zeroed](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2014-L2031). Step 17 sees a new checkpoint with an empty effective window. The mathematical unrolling is exact before numerical approximation. BF16 update storage, FP16 factors and intermediate tiles, and INT8 residual rounding are separate sources of approximation.

## 6. Check the vector-gated case and the release boundary

[§3.1, Eq. (1), p. 3](https://openreview.net/pdf?id=9a4dEL5xo8#page=3) permits a distinct decay on each key channel. [The GLM adapter requires a bounded gate](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/glm.py#L21-L40), [splits decode and prefill](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/glm.py#L45-L70) and [calls the KDA step on pure decode](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/vllm/glm.py#L71-L77). The [step accumulates log decay per channel](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L879-L902). The corresponding prefill reconstruction is particularly explicit.

[leapquant/state.py, L123–L128](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L123-L128) · commit `cd137e74928ce7284aef087233a390360d3ff073`

```python
        E = self.Gbuf[sl].float(); h = self.hcnt[sl]
        E = torch.where(torch.arange(self.L, device=E.device)[None, None, :, None] < h[..., None, None], E, torch.ones_like(E))
        D = torch.flip(torch.cumprod(torch.flip(E, [2]), 2), [2]) / E
        kdec = self.Kbuf[sl].float() * D
        return (torch.exp(self.Pbuf[sl])[..., None, :] * S0
                + torch.einsum("nhj,nhjv,nhjc->nhvc", self.Wbuf[sl], self.Ubuf[sl].float(), kdec))
```

The reverse cumulative product divided by the current factor excludes an update's own decay. [Checkpoint encoding on this path](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L130-L142) uses [a helper defaulting to three iterations](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/kernels.py#L2321-L2331), while [the shared decode flush uses one](https://github.com/leapquant/LeapQuant/blob/cd137e74928ce7284aef087233a390360d3ff073/leapquant/state.py#L73-L82). This distinction would be lost by reading only the prefill formula.

[§4.1 and Table 1, pp. 6–7](https://openreview.net/pdf?id=9a4dEL5xo8#page=7) cover more models and bit widths. The pinned plugin registers Qwen GDN and GLM KDA and the inspected checkpoint uses INT8. A KDA kernel option alone does not show an installed Kimi model adapter. The 6-bit and 4-bit experiments, full evaluation pipeline and measured speedups remain outside this trace.
