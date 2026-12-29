# LinQuant | What stays in FP32 when the stored state is INT8?

**LinQuant: Functional Invariances for Low-Precision Linear Recurrences**, ICLR 2027. [Manuscript](https://openreview.net/pdf?id=6egpMpGwZE) · [Archived text](https://openreview.net/pdf?id=6egpMpGwZE) · [Pinned source](https://github.com/ntumm120/LinQuant/tree/d40076e2bfd5e2a315a5edd0742fe79261cb3df7)

LinQuant rearranges a recurrent computation before rounding its operands. The inputs are a pretrained recurrence, calibration sequences, a choice of basis and decay placement, and a precision policy for the write, read and within-chunk operations. The transformations preserve the unrounded operator while changing the values that the quantizer sees. The main issue for deployment is which representation crosses each boundary.

**Source boundary.** The checkout is `ptq/codebases/git-clones/ntumm120/LinQuant/d40076e2bfd5e2a315a5edd0742fe79261cb3df7` at commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`. The first README example compares two INT8 prefill variants for Nemotron-H. It leaves projections in BF16. The W4A8 production path in §4.2 is a separate entry point, discussed in step 7. Both paths are distinct from autoregressive cache generation.

## 1. Resolve the actual transformation stack

**Main body.** Table 1 ([p. 3](https://openreview.net/pdf?id=6egpMpGwZE#page=3)) and §§3.1–3.3 ([p. 4](https://openreview.net/pdf?id=6egpMpGwZE#page=4), [p. 5](https://openreview.net/pdf?id=6egpMpGwZE#page=5), [p. 6](https://openreview.net/pdf?id=6egpMpGwZE#page=6)) classify the four basis changes and three ways of moving multiplicative factors. Section 4 ([p. 7](https://openreview.net/pdf?id=6egpMpGwZE#page=7), [p. 8](https://openreview.net/pdf?id=6egpMpGwZE#page=8)) distinguishes the controlled study from production projections.

**Released code.** [linquant/run.py, L24–L51](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/run.py#L24-L51) · [linquant/run.py, L56–L86](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/run.py#L56-L86) · [linquant/hybrids/nemotron.py, L16–L39](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L16-L39)

[README.md, L56–L58](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/README.md#L56-L58) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```bash
A="policy=kernel_static,readpost=1,state=8,spass=fp32carry,bits=8"
python -m linquant.run --model nemotron --size 8b-4k --calib pile --native --kernel \
    --arms "eta=1,rot=none,$A" "eta=1,rot=v,sv=1,$A"        # naive; D_V and R_V. --size 8b-128k: Reasoning
```

Both configurations use static scales, post-product read decay, INT8 operands, an INT8 stored state, FP32 carry and scalar tail decay entirely on the value side. The second adds value rescaling with exponent one and a value rotation. It leaves the key basis unchanged. The parser defaults to rotated storage, zero rotation seed, no reciprocal key scaling and `rho=tau=1`. Setting `--kernel` controls the actual execution backend. The `policy` string separately selects the rounding and scale conventions used by the reference.

The label `8b-4k` maps to `nvidia/Nemotron-H-8B-Base-8K`. The loader disables cache use. The native model is evaluated first, then the code hooks only Mamba mixers and replaces the internal combined scan. The kernel configuration fixes 64-token chunks unless overridden. The patched call returns the output and five empty auxiliary slots. It does not expose a final recurrent state for generation.

## 2. Form the operands and calibrate in the right order

**Main body.** Section 3.1 ([p. 4](https://openreview.net/pdf?id=6egpMpGwZE#page=4)) separates the current chunk’s write, its incoming-state read, local scores and local output. Section 3.2, transformations 3 and 4 ([p. 5](https://openreview.net/pdf?id=6egpMpGwZE#page=5)), changes the value basis and redistributes range among its channels.

**Released code.** [linquant/hybrids/nemotron.py, L45–L66](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L45-L66) · [linquant/run.py, L89–L113](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/run.py#L89-L113) · [linquant/harness.py, L192–L223](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L192-L223)

[linquant/hybrids/nemotron.py, L53–L57](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L53-L57) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
        H = x.shape[2]
        g = dtf * A.float()  # [B,T,H] log-decay
        rep = H // B.shape[2]
        q, k = C.repeat_interleave(rep, dim=2), B.repeat_interleave(rep, dim=2)
        v = x.float() * dtf.unsqueeze(-1)
```

The mixer supplies $C$ as queries and $B$ as keys, repeating grouped heads to match the value heads. It applies the configured bias, softplus and limits to the time step before computing log decay $g=A\,dt$ and values $v=x\,dt$. Thus the write multiplier is already inside the value operand here. The paper’s state is value-by-key. The reference and kernel store its transpose, key-by-value, so their write is $K^\top V$. A partial final chunk is padded and the output sliced back to the real length.

[linquant/harness.py, L209–L218](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L209-L218) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    if arm.need_stats_pass():  # diagonal scaling: absmax pre-pass on the un-scaled operands, quantizer fully off
        arm.stats_pass = True
        arm.quant.disabled = True
        try:
            for w in windows:
                model(w.to(device))
        finally:
            arm.quant.disabled = False
            arm.stats_pass = False
        arm.finalize_smooth()
```

The Pile option samples 2,000 validation documents, concatenates them and draws eight 2,048-token windows with seed zero. Selection uses a second draw with seed one. For the transformed configuration a statistics pass runs before static scale calibration. It disables quantization and measures the maximum of each channel over batch and time, independently per layer and head. The baseline can skip this pass.

[linquant/harness.py, L65–L90](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L65-L90) · [linquant/harness.py, L92–L97](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L92-L97) · [linquant/reference.py, L232–L243](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L232-L243)

[linquant/harness.py, L78–L80](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L78-L80) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
            if self.smooth_v > 0 and (L, "v") in self.smooth_stats:
                v = self.smooth_stats[(L, "v")].clamp_min(1e-8)
                self.smooth_D[(L, "v")] = (v.log().mean(dim=-1, keepdim=True).exp() / v) ** self.smooth_v
```

If $a_p$ is the maximum magnitude for channel $p$, the value factor is $(\exp(\operatorname{mean}_j\log a_j)/a_p)^\kappa$, with a floor on the input maxima. At $\kappa=1$ this equalizes the measured maxima before the rotation. The value rotation follows the diagonal change. The harness maps the default zero seed to a plain normalized Hadamard matrix. A nonzero seed enables random input signs. This detail matters when interpreting the random signed rotations described in §3.2.

## 3. Fit separate scales for local products, writes and state reads

**Main body.** Section 3.1 ([p. 4](https://openreview.net/pdf?id=6egpMpGwZE#page=4)) places quantization around particular matrix operands. **Appendix B.1** ([p. 14](https://openreview.net/pdf?id=6egpMpGwZE#page=14)) specifies static symmetric scales and separates the carried state from the copy used for reads.

**Released code.** [linquant/harness.py, L219–L223](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L219-L223) · [linquant/hybrids/nemotron.py, L67–L74](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L67-L74) · [linquant/invariances.py, L13–L16](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/invariances.py#L13-L16) · [linquant/invariances.py, L66–L81](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/invariances.py#L66-L81) · [linquant/invariances.py, L102–L113](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/invariances.py#L102-L113) · [linquant/invariances.py, L133–L139](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/invariances.py#L133-L139)

[linquant/invariances.py, L77–L81](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/invariances.py#L77-L81) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
        if self.calibrating:
            a = x.abs()
            a = a.amax(dim=(0, 2)) if scheme == "pc_static" else a.amax(dim=(0, 2, 3)) if scheme == "ph_static" else a.amax()
            self.absmax[key] = torch.maximum(self.absmax[key], a) if key in self.absmax else a
            return x
```

The second pass resets the quantizer and runs the transformed reference computation. Calibration returns the incoming operands after recording their ranges. It avoids compounding integer rounding while collecting the scales. Query and local key scales are per head. Write keys use a scale per head and key channel. Local values, write values and stored state use separate scales per head and value channel. For the selected eight-bit settings the maxima are divided by 127. Kernel export casts scales to FP32 and floors them at $10^{-6}$.

[linquant/kernels/zoo/simple_gla.py, L36–L37](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L36-L37) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    y = tl.maximum(tl.minimum(x * inv_scale, qmax), -qmax)
    return (y + tl.where(y >= 0, 0.5, -0.5)).to(tl.int8)
```

The actual integer kernel multiplies by the reciprocal scale, clips to the symmetric code range and rounds ties away from zero before casting to int8. Operand precision and state precision are separate. Reducing this adapter’s `bits` to four narrows the range to $[-7,7]$ while still using int8 containers. Packed four-bit execution requires another path ([README.md, L65–L69](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/README.md#L65-L69), [linquant/hybrids/qwen35.py, L125–L134](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/qwen35.py#L125-L134)).

## 4. Move the scalar decay and store the incoming state

**Main body.** Section 3.3, transformation 5 ([p. 6](https://openreview.net/pdf?id=6egpMpGwZE#page=6)), splits terminal decay $\Omega$ as $\Omega^{1-\eta}$ on the key and $\Omega^\eta$ on the value. Their product always gives $\Omega$ before rounding.

**Released code.** [linquant/hybrids/nemotron.py, L83–L100](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L83-L100) · [linquant/kernels/zoo/simple_gla.py, L335–L369](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L335-L369) · [linquant/kernels/zoo/simple_gla.py, L68–L83](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L68-L83) · [linquant/kernels/zoo/simple_gla.py, L86–L108](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L86-L108)

[linquant/kernels/zoo/simple_gla.py, L93–L98](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L93-L98) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
                d = b_g_last - b_g  # (BT,) log of the terminal-write decay Ω_j; split in log space (no exp/log round trip)
                b_k = b_k * tl.exp((1.0 - eta) * d)[None, :]
                b_v = b_v * tl.exp(eta * d)[:, None]
                b_h *= tl.exp(b_g_last)
            kq = _q8(b_k, inv_skw[:, None], qmax)  # (BK, BT) int8, per-key-channel scale (output dim)
            vq = _q8(b_v, inv_svw[None, :], qmax)  # (BT, BV) int8, per-value-channel scale (output dim)
```

The adapter enters `chunk_simple_gla_int8` without prepacked codes. The state kernel computes the difference between the terminal cumulative log decay and each token’s cumulative log decay. At $\eta=1$ the key factor is unity. The entire exponential multiplies the write value before rounding. Separately, the prior carry receives the whole chunk’s decay. The integer write product accumulates into int32, then returns to FP32 using the key and value scales.

[linquant/kernels/zoo/simple_gla.py, L76–L79](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L76-L79) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
        o_h = ((i_n * NT + i_t) * H + i_h).to(tl.int64) * K * V
        p_h = tl.make_block_ptr(h_i8 + o_h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        # INT8 stored copy read by this chunk's output kernel
        tl.store(p_h, _q8(b_h, inv_ss[None, :], 127.0), boundary_check=(0, 1))
```

[linquant/kernels/zoo/simple_gla.py, L102–L108](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L102-L108) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
            acc = tl.dot(kq, vq, out_dtype=tl.int32)
        acc = acc.to(tl.float32) * b_skw[:, None] * b_svw[None, :]
        if USE_UNROT:
            p_r = tl.make_block_ptr(unrot, (V, V), (V, 1), (0, 0), (BV, BV), (1, 0))
            b_r = tl.load(p_r, boundary_check=(0, 1))
            acc = tl.dot(acc.to(tl.float16), b_r).to(tl.float32)  # dequantized product → canonical basis
        b_h += acc
```

The write to `h_i8` occurs at the start of each chunk, before its update. The buffer has shape $[B,N_{\rm chunks},H,K,V]$. A distinct FP32 tile `b_h` is initialized to zero and updated across chunks. Its value is never replaced by the dequantized copy. Thus stored-state rounding changes the reader’s input without feeding that particular rounding error into future carries. The quantized write operands still affect future states. The reference implements the same distinction by returning a pair of read state and carry ([linquant/reference.py, L84–L103](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L84-L103)). The compact state-pass expression in §3.1 needs this qualification.

## 5. Read state, construct causal scores and return to the original basis

**Main body.** The illustrative state read in §3.1 ([p. 4](https://openreview.net/pdf?id=6egpMpGwZE#page=4)) quantizes the query after applying incoming decay. The example explicitly selects a different placement with `readpost=1`. Section 3.2 ([p. 5](https://openreview.net/pdf?id=6egpMpGwZE#page=5)) distinguishes storing the value axis in its rotated or canonical basis.

**Released code.** [linquant/reference.py, L167–L171](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L167-L171) · [linquant/kernels/zoo/simple_gla.py, L174–L199](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L174-L199) · [linquant/kernels/zoo/simple_gla.py, L200–L214](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L200-L214)

[linquant/kernels/zoo/simple_gla.py, L187–L191](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L187-L191) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
            b_A += tl.dot(qq, kq, out_dtype=tl.int32)
        hq = tl.load(p_h, boundary_check=(0, 1))  # (BK, BV) int8
        b_o += tl.dot(qq, hq, out_dtype=tl.int32)
    b_of = b_o.to(tl.float32) * b_sq * b_ss[None, :]  # state read, dequantized
    b_Af = b_A.to(tl.float32) * (b_sq * b_sk)  # C·Bᵀ kept fp32 (no requant in the zoo lineage)
```

[linquant/kernels/zoo/simple_gla.py, L194–L199](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L194-L199) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    if USE_G:
        b_g = tl.load(g + bos * H + o_t * H + i_h, mask=m_t, other=0.0)
        b_of = b_of * tl.exp(b_g)[:, None]  # read-side decay after the product
        b_Af = b_Af * tl.exp(b_g[:, None] - b_g[None, :])
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_Af = tl.where(m_A, b_Af, 0.0)
```

The same quantized query tile participates in both the local score and the state read. After integer accumulation the code restores each product’s scales. For scalar decay the incoming factor is applied *after* the product. In unrounded arithmetic that commutes with the read. With rounding it exposes the bare query to the grid. The score path applies pairwise decay from differences of cumulative log decays, then masks future positions.

[linquant/kernels/zoo/simple_gla.py, L208–L208](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L208-L208) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    b_loc = tl.dot(b_Af.to(tl.float16), vq.to(tl.float16)) * b_svl[None, :]  # ... fp16 dot (production convention)
```

The last contraction casts scores and value codes to FP16 and multiplies by the per-channel scale afterward. A quantized value operand therefore does not imply an integer instruction for this contraction. The result is added to the inter-chunk read.

[linquant/hybrids/nemotron.py, L67–L78](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L67-L78) · [linquant/hybrids/nemotron.py, L95–L100](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L95-L100)

[linquant/hybrids/nemotron.py, L95–L100](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L95-L100) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    Rv = arm.rotation(V, 10_000 + layer, q.device) if arm.rot_v else None
    canonical = Rv is not None and arm.storage == "canonical"
    o = chunk_simple_gla_int8(q, k, v if Rv is None else rot(v, Rv), g, qz.kernel_scales(layer, q.shape[2], K, V), eta=arm.eta,
                              scale=1.0, chunk_size=chunk_size, unrot=Rv.T if canonical else None, bits=qz.bits,
                              out_dtype=torch.float32)[0]
    return o if Rv is None or canonical else (o.double() @ Rv.T).float()
```

With the default rotated storage, the kernel combines both contributions before applying the transpose of the value rotation on exit. The adapter divides out the value diagonal explicitly, adds the original $D x$ skip and casts back to the model dtype. The inverse scale has not been folded into a downstream projection on this path. Canonical storage instead undoes the rotation on each write and local product inside the kernel, changing the state seen by its static channel scales ([linquant/kernels/zoo/simple_gla.py, L104–L108](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L104-L108), [linquant/kernels/zoo/simple_gla.py, L209–L213](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/simple_gla.py#L209-L213)).

## 6. Locate the remaining invariances without enabling them by implication

**Main body.** Sections 3.2–3.3 ([p. 5](https://openreview.net/pdf?id=6egpMpGwZE#page=5), [p. 6](https://openreview.net/pdf?id=6egpMpGwZE#page=6)) restrict key-side transformations according to the decay and write rule. These distinctions explain why the seven transformations do not appear together in the Nemotron example.

| Transformation | Executable condition and effect |
|---|---|
| 1. Key rotation | [linquant/reference.py, L39–L46](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L39-L46) · [linquant/reference.py, L135–L151](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L135-L151). The reference rotates both Q and K persistently for scalar or absent decay. For diagonal decay it can rotate weighted operands of local cross-tile products instead. A dense basis change generally fails to commute with a channel-dependent decay. |
| 2. Reciprocal key scaling | [linquant/harness.py, L73–L90](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L73-L90). The factor is $(\max\lvert k\rvert/\max\lvert q\rvert)^\kappa$ per channel. Q multiplies and K divides. The paper limits this identity to linear writes. The parser accepts the setting independently, so the caller must respect that condition. |
| 3–4. Value rotation and scaling | [linquant/hybrids/nemotron.py, L59–L78](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L59-L78) · [linquant/hybrids/nemotron.py, L90–L100](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/nemotron.py#L90-L100). Both are active only in the second of the two traced configurations. The inverse operations run in reverse order. |
| 5. Scalar decay | [linquant/reference.py, L155–L158](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L155-L158). Both traced configurations put the entire terminal decay on values. |
| 6. Diagonal decay | [linquant/reference.py, L159–L163](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L159-L163). Only a token’s maximum decay magnitude can move to the other operand under this parameterization. Its relative channel pattern remains on the key. Zero envelopes are explicitly handled. |
| 7. Write factor | [linquant/harness.py, L161–L180](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L161-L180) · [linquant/reference.py, L202–L229](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/reference.py#L202-L229). For a linear write the controlled-model wrapper can move part of a previously absorbed gate back onto the key. For delta writes `rho` is the paper’s Gram exponent $\sigma$ and `tau` divides the complementary gate factor. The reference leaves the Gram product and triangular solve outside operand quantization. |

[linquant/kernels/zoo/gated_delta_rule.py, L214–L216](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/kernels/zoo/gated_delta_rule.py#L214-L216) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    b = beta.float().contiguous()
    power = lambda p: None if p == 0 else b if p == 1 else b.clamp_min(1e-30) ** p  # noqa: E731
    return power(sigma - 1), power((1 - sigma) * (1 - tau)), power((1 - sigma) * tau)
```

For the delta kernel the three gate factors have exponents summing to zero. The code represents a unit multiplier by `None` and clamps tiny gates for powers. The Qwen adapter passes `sigma=arm.rho` and `tau=arm.tau` directly ([linquant/hybrids/qwen35.py, L127–L134](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/hybrids/qwen35.py#L127-L134)). With both at one, that compensating redistribution vanishes.

## 7. Separate the W4A8 production comparison from the hybrid prefill example

**Main body.** Section 4.2 ([p. 8](https://openreview.net/pdf?id=6egpMpGwZE#page=8)) and Table 2 ([p. 9](https://openreview.net/pdf?id=6egpMpGwZE#page=9)) add key-side rotation and balancing to the SSDi8 W4A8 pipeline. This changes both the model integration and the quantities being calibrated.

**Released code.** [README.md, L73–L84](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/README.md#L73-L84) · [scripts/mamba2_w4a8.py, L378–L388](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L378-L388) · [scripts/mamba2_w4a8.py, L240–L273](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L240-L273)

[scripts/mamba2_w4a8.py, L269–L273](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L269-L273) · commit `d40076e2bfd5e2a315a5edd0742fe79261cb3df7`

```python
    for li in range(len(model.backbone.layers)):
        b, c = stats[li]
        D = (b.clamp_min(1e-6) / c.clamp_min(1e-6)).pow(alpha).clamp(1e-2, 1e2)
        out.append((1.0 / D, D))
    return out
```

The Mamba-2 script recomputes depthwise convolution and SiLU from the full-precision input projection because the fused convolution has no hook there. It measures post-activation $B,C$ maxima per group and state coordinate. With `--dqk_alpha 0.5` the ratio gives square-root balancing, with floors of $10^{-6}$ and a final clamp to $[0.01,100]$. $B$ receives the reciprocal and $C$ the direct factor.

[scripts/mamba2_w4a8.py, L458–L471](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L458-L471) · [scripts/mamba2_w4a8.py, L494–L507](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L494-L507) · [scripts/mamba2_w4a8.py, L514–L535](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/scripts/mamba2_w4a8.py#L514-L535) · [linquant/quantized_mamba2.py, L262–L307](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/quantized_mamba2.py#L262-L307) · [linquant/quantized_mamba2.py, L317–L350](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/quantized_mamba2.py#L317-L350)

The script supplies those factors before calling external SSDi8 quantization with GPTQ enabled, then swaps in the local quantized mixers and registers the factors for inference. The transformed key-side path also prepares the floating $B$ needed by its state write. The README’s final Mamba-2 command changes two settings together. It passes `--keyside` and enables the output compensation branch with decay 0.15, whereas the preceding value-side command supplies `--no_comp_out`. The external SSDi8 implementation and its runtime integration remain unverified.

**What the hybrid driver saves.** [linquant/run.py, L96–L118](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/run.py#L96-L118) · [linquant/harness.py, L227–L253](https://github.com/ntumm120/LinQuant/blob/d40076e2bfd5e2a315a5edd0742fe79261cb3df7/linquant/harness.py#L227-L253). It evaluates every named configuration, checks that the patched recurrence was called, and writes selection cross-entropy and WikiText-2 perplexity with settings to JSONL. It does not automatically implement the controlled-suite selection threshold or export a compressed model. **Appendix B.1** ([p. 14](https://openreview.net/pdf?id=6egpMpGwZE#page=14)) describes that separate selection procedure and canonical storage convention. The two README variants alone are insufficient to reconstruct that sweep.

**Verification limits.** The comparison follows the release, including the reference arithmetic and the active integer kernels. No downloaded code, calibration, model evaluation, timing or cache-generation test was executed. The [review record](../../reviews/readings/batch-019/6egpMpGwZE.md) is maintained separately.
