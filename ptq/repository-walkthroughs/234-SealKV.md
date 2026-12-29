# 234 · SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

[ICLR 2027 manuscript](https://openreview.net/pdf?id=6ge2NdeE7W) · [Local manuscript text](https://openreview.net/pdf?id=6ge2NdeE7W) · [Dao-AILab/sealkv-kv-quant-inference at `b14f5c5a4f69509e5a3bbfba4e23798498c2fac1`](https://github.com/Dao-AILab/sealkv-kv-quant-inference/tree/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1)

## Which positions are encoded and which are read?

[Algorithm 1, p. 5](https://openreview.net/pdf?id=6ge2NdeE7W#page=5) splits the attention history into an early prefix, a compressed middle and a dense recent window. The window also buys time. A per-channel mean over a block of tokens cannot be finalized as soon as the first token arrives. Keeping the completed block in dense memory for a while allows its codes to be prepared before attention needs them.

The serving example at [README.md L81–88](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/README.md#L81-L88) starts Qwen3-8B on an H100. The wrapper installs the custom attention backend, requests the SealKV cache type and turns off prefix caching and chunked prefill ([sealkv_vllm/serve.py L102–113](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/serve.py#L102-L113)). The two payload widths are separate environment choices.

[sealkv_vllm/backend.py L49–56](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L49-L56)

```python
VBITS = int(os.environ.get("SEALKV_VBITS", "4"))
KBITS = int(os.environ.get("SEALKV_KBITS", "4"))
assert VBITS in (2, 4), f"SEALKV_VBITS must be 2 or 4, got {VBITS}"
assert KBITS in (2, 4), f"SEALKV_KBITS must be 2 or 4, got {KBITS}"
assert not (KBITS == 2 and VBITS == 4), "K2V4 has no fused kernel; use KBITS=2 VBITS=2"
VWORD = 128 * VBITS // 32                     # int32 V code words per token: 16 or 8
KWORD = 128 * KBITS // 32                     # int32 K code words per token: 16 or 8
SLOT_B = _SLOT_B_TABLE[(KBITS, VBITS)]        # 141 (K4V4) | 109 (K4V2) | 77 (K2V2)
```

The bare command selects four bits for both tensors. The two-bit path below assumes **both** `SEALKV_KBITS=2` and `SEALKV_VBITS=2`. Setting the key width alone violates the supported pair check. The dispatch at [sealkv_vllm/backend.py L62–67](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L62-L67) chooses the K2V2 decoder. The default mode enables fast prefill and its two-bit encoder unless the environment overrides them ([sealkv_vllm/modes.py L19–27](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/modes.py#L19-L27), [sealkv_vllm/modes.py L43–51](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/modes.py#L43-L51)). The remainder of the trace concerns the NVIDIA path. The wrapper delegates HIP to a separate implementation at [sealkv/kernels/k2v2.py L110–113](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/kernels/k2v2.py#L110-L113).

## Rotate once and retain the dense boundary regions

[Section 3.2, Eq. 4, p. 5](https://openreview.net/pdf?id=6ge2NdeE7W#page=5) applies the same orthogonal transform to queries, keys and values after positional rotation of the queries and keys. With row vectors this preserves $qK^\top$ since $RR^\top=I$. The attention-weighted value is still in the rotated basis, so the output needs the transpose. The reference constructs the two orientations as follows.

[sealkv/rotation.py L31–36](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/rotation.py#L31-L36)

```python
def _cpu_matrices(head_dim: int, seed: int):
    Hw = walsh_hadamard(head_dim)
    s = balanced_signs(head_dim, seed)
    H = (Hw * s[None, :]).contiguous()          # x @ H  == (x @ Hw) * s  ==  Hw @ diag(s)
    H_inv = (s[:, None] * Hw).contiguous()      # H_inv @ H == I
    return H, H_inv
```

A common rotation cannot remove a shared offset. The mean transforms to $\mu R$ and retains its length. The release consequently keeps a separate mean per block and role. Prefill computes ordinary prompt attention, rotates the keys and values for storage and hands them to the pool ([sealkv_vllm/backend.py L848–874](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L848-L874)). The pool holds 128 prefix positions, a ring of 256 positions and 16-token mean records ([sealkv_vllm/backend.py L44–44](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L44-L44), [sealkv_vllm/seal_kernels.py L20–27](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L20-L27)).

[sealkv_vllm/backend.py L414–418](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L414-L418)

```python
        # Seal whole blocks up to the one containing s_target. The decode sealer later
        # re-seals rows [s_target, s_full) with the same values.
        s_target = max(0, L - (HEAD_TOK + TAIL_TOK - AHEAD))            # = max(0, L - 353)
        s_full = min(((s_target + BLOCK - 1) // BLOCK) * BLOCK, self.SM)
        if FAST_SEAL and s_full > 0:
```

The 31-position lookahead is defined at [sealkv_vllm/backend.py L57–58](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L57-L58). At prompt length $L$ the prefill target is $\max(0,L-353)$ middle rows, rounded **up** to whole blocks subject to capacity. At length 354 this asks for one row and encodes a full block. Some already prepared rows can therefore be encoded again by the subsequent row-wise procedure. This qualifies the main text's once-per-block description.

The fast two-bit branch at [sealkv_vllm/backend.py L430–440](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L430-L440) computes the block-mean prologue, obtains a population standard deviation per residual row and writes into the chosen key or value layout.

[sealkv_vllm/backend.py L503–508](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L503-L508)

```python
        base, u, mus = self._prologue(enc, x, s_full // BLOCK)
        base = base.view(-1, x.shape[-1])
        std = base.std(dim=-1, unbiased=False).clamp_min(1e-12)
        kc, ks, layout = ("mid_kc", "mid_ks", 0) if side == "k" else ("mid_vc", "mid_vs", 1)
        enc.seal2_encode_into(base, std, cb, self.b[kc][li, j], self.b[ks][li, j], s_full, self.SM, layout)
        return u, mus
```

The independent whole-block packer at [sealkv/kernels/k2v2.py L85–101](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/kernels/k2v2.py#L85-L101) gives a convenient reference for the byte layout. It requires complete 16-token groups with 128 channels. It is distinct from the serving loop that incrementally fills those buffers.

## How decoding schedules work

[Section 3.1, pp. 4–5](https://openreview.net/pdf?id=6ge2NdeE7W#page=4) describes sealing one complete block at a boundary. The implementation instead batches one position for every live sequence across layers and heads. The decoder first rotates the incoming query and writes the new key and value. Only layer zero invokes the cross-layer step.

[sealkv_vllm/backend.py L950–955](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L950-L955)

```python
        # 1) ONE launch: rotate q -> qbuf, rotate k/v -> ring row (L-1-128) % 256 [+ sink]
        qr = st.rot_write(slots, N, q.view(N, Hq, D), k.view(N, nkh, D), v.view(N, nkh, D),
                          st.qbuf[:N])
        # 2) ONE fused cross-layer seal per STEP (first layer only)
        if st.li == 0:
            st.seal_all(slots, N, cb)
```

The function takes the length from the slot's device state. The `N` passed to this Python method counts batch rows. The per-sequence length in the paper corresponds to the device value `Lv` below.

[sealkv_vllm/seal_kernels.py L105–113](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L105-L113)

```python
    slot = tl.load(slot_ptr + n)
    Lv = tl.load(L_ptr + slot)
    r = Lv - (HEAD + TAIL - 31 + 1) + 0        # L - 354
    trash = (r < 0) | (r >= SM)
    rc = tl.where(trash, SM - 1, r)            # clamped row for the residual/codes
    rb = tl.where(trash, NBLK - 1, r // BLOCK) # clamped block for the record
    r0 = tl.maximum(r, 0)
    tok = r0 & (BLOCK - 1)
    blk0 = r0 - tok                            # first middle row of the block; token 128 + blk0
```

The middle row index is $L-354$. Adding the 128-position prefix places the source at absolute position $L-226$. At lengths 354 through 369 the encoder fills rows 0 through 15 of the first middle block. It reads the same complete block to compute the shared mean, selects one residual row and writes the record for that block. Invalid indices are redirected to reserved storage ([sealkv_vllm/seal_kernels.py L157–161](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L157-L161)). This avoids changing launch shape for short contexts.

The *reader* uses a second boundary. The frame rounds the length up to a multiple of 32 ([sealkv/frame.py L13–24](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/frame.py#L13-L24), [sealkv/frame.py L31–43](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/frame.py#L31-L43)). The CUDA implementation derives both middle length and tail start from that aligned frame.

[sealkv/csrc/k2v2_decode.cu L758–763](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/k2v2_decode.cu#L758-L763)

```cuda
  // The quantized tensors cover only the middle SM = S - 384 tokens; the dense head and tail rows are 128 head dims of
  // bf16, 256 B per token. Frame: S = ceil32(SV); the middle holds max(0, S-384) sealed rows; the dense tail starts at
  // tail0 = max(S-256, 128) and its rows are addressed circularly (frame token n -> ring row (n-128) & 255). Frame
  // tokens past the true length are masked by cut below. Contexts with S < 384 are all dense.
  const int SM = max(S - HEAD_TOK - TAIL_TOK, 0);  // VALID middle length
  const int tail0 = max(S - TAIL_TOK, HEAD_TOK);   // first tail token, frame space
```

For length 384 there are still no compressed positions in attention. At 385 the frame length becomes 416, the middle covers positions 128 through 159 and the dense tail starts at 160. The encoder has just written middle row 31 at that step. The last required row is therefore available as the reader switches. The actual dense tail contains 225 live tokens. The idealized split at $L-256$ would put its boundary at 129. The stepwise change in the served frame is material to both memory accounting and numerical comparisons.

## The encoder subtracts the decoder's mean

The mean reduction takes paired sums across the 16 rows in FP32 ([sealkv/codec.py L36–43](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec.py#L36-L43), [sealkv_vllm/seal_kernels.py L31–65](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L31-L65)). A shared mean scale is derived from the peak channel magnitude and seven positive levels ([sealkv/codec.py L27–27](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec.py#L27-L27)). The order of the following operations matters.

[sealkv_vllm/seal_kernels.py L72–78](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L72-L78)

```python
    amax = tl.max(tl.abs(mu), axis=0)
    mus = (amax * inv_levels).to(tl.bfloat16)
    musf = mus.to(tl.float32)
    q = tl.div_rn(mu, tl.maximum(musf, 1e-30))
    u = tl.minimum(tl.maximum(libdevice.rint(q) + 8.0, 0.0), 15.0).to(tl.int32)
    mu_hat = musf * (u.to(tl.float32) - 8.0)
    return u, mus, mu_hat
```

The scale is already rounded to BF16 before the channels are divided by it. The integer has an offset of eight. Both keys and values subtract the reconstructed mean and store their nibble records ([sealkv_vllm/seal_kernels.py L123–139](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L123-L139)). The same invariant appears in the separate reference encoders at [sealkv/codec3.py L85–91](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec3.py#L85-L91) and [sealkv/codec2.py L118–124](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec2.py#L118-L124). Subtracting the original unrounded mean would leave an uncompensated common shift after decoding. Here the residual itself can carry the difference.

[sealkv_vllm/backend.py L563–568](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L563-L568)

```python
        elif KBITS == 2:
            # K2V2: both roles are 2-bit, so one encoder launch covers both.
            sym, scl = codec3.encode_symbols_2bit(res, cb)
            kco, vco = codec3.pack_k2(sym[0]), codec2.pack_v2(sym[1])
            scl = scl.to(torch.bfloat16)
            kscl, vscl = scl[0], scl[1]
```

The joint two-bit call flattens roles, sequences, layers and heads into independent rows. It computes a population deviation over the 128 coordinates with a floor of $10^{-12}$, scales to the codebook's target standard deviation of two and stores the inverse multiplier as BF16.

[sealkv/codec3.py L110–118](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec3.py#L110-L118)

```python
    orig = x.shape
    xf = x.reshape(-1, D).to(torch.float32)
    std = xf.std(dim=-1, unbiased=False).clamp_min(1e-12)
    xn = (xf * (2.0 / std).unsqueeze(-1)).to(torch.float16).contiguous()
    # Use the cached fp16 codebook. A new tensor per call would miss the encoder's build cache,
    # which is not safe inside CUDA-graph capture.
    cb = trellis._fp16_codebook(codebook_bf16.to(xn.device))
    sym = trellis.quantize(xn, cb, K=KBITS, T=D)
    return sym.reshape(*orig[:-1], D), (std / 2.0).to(torch.bfloat16).reshape(orig[:-1])
```

This rescales the residual without subtracting a second per-row mean. The shared channel offset and each token's standard deviation have distinct roles.

## A two-bit symbol selects part of a ten-bit address

[Equation 1, p. 3](https://openreview.net/pdf?id=6ge2NdeE7W#page=3) uses overlapping circular windows. The reference decoder exposes the address directly.

[sealkv/codec2.py L95–101](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec2.py#L95-L101)

```python
def state_from_symbols(sym: torch.Tensor) -> torch.Tensor:
    """10-bit trellis state per dim from ``[..., 128]`` 2-bit symbols (5-symbol sliding ring)."""
    s = sym.to(torch.int64)
    st = torch.zeros_like(s)
    for i in range(5):
        st |= (torch.roll(s, -i, dims=-1) & 0x3) << (2 * i)
    return st & 0x3FF
```

Five adjacent two-bit symbols specify a ten-bit lookup. Advancing one coordinate retains eight bits of information from the previous window. Choosing each address independently could give contradictory assignments to the shared symbols. The encoder must search a sequence of compatible transitions.

Automatic dispatch checks the native backend before the alternatives ([sealkv/trellis.py L88–122](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/trellis.py#L88-L122)). The CUDA two-bit encoder's default context is 64 ([sealkv/kernels/encoders.py L53–56](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/kernels/encoders.py#L53-L56), [sealkv/kernels/encoders.py L140–153](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/kernels/encoders.py#L140-L153)), selecting the two-pass variant at [sealkv/csrc/encode_2bit.cu L358–364](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/encode_2bit.cu#L358-L364). The first pass starts with zero metrics, traverses two half-rows and keeps decisions for the second part ([sealkv/csrc/encode_2bit.cu L117–139](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/encode_2bit.cu#L117-L139)).

[sealkv/csrc/encode_2bit.cu L140–144](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/encode_2bit.cu#L140-L144)

```cuda
        int state = static_cast<int>(__reduce_min_sync(ROW_MASK, best) & 0xFFFFu);
        for (int t = 127; t >= 64; --t) state = back2(DEC + (t - 64) * DECB, state);
        const int mid = state;
        __syncwarp();
        // forward2 from a = inf except mid; t = 0..127 column 127 - t, decisions at t
```

The next pass constrains the starting state using that recovered midpoint and traverses the row again. The final traceback starts at the same chosen state.

[sealkv/csrc/encode_2bit.cu L162–169](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/encode_2bit.cu#L162-L169)

```cuda
        // full backtrace from mid: S1[t] = state after step t (its low 2 bits = symbol of column 127 - t)
        state = mid;
        for (int t = 127; t >= 0; --t) {
            if (lane == 0) S1[t] = static_cast<unsigned char>(state);
            state = back2(DEC + t * DECB, state);
        }
        __syncwarp();
        // pack: symbol of column d = S1[127 - d] & 3
```

This is a concrete boundary-selection procedure for a circular path. It does not demonstrate exhaustive minimization over all possible initial states. The keys pack 16 successive symbols per word ([sealkv/codec3.py L42–50](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec3.py#L42-L50)). The value path permutes the byte order for consumption by the kernel, undone at [sealkv/codec2.py L75–83](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec2.py#L75-L83). The selected addresses have the same logical interpretation.

## One attention normalization across both representations

The worker passes prefix, compressed arrays, ring, means, sequence lengths and a slot map to one decoder ([sealkv_vllm/backend.py L579–590](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L579-L590)). It requests balanced work distribution. The K2V2 wrapper defaults to $1/\sqrt D$ when no explicit scale is supplied and checks the query-head grouping at [sealkv/kernels/k2v2.py L114–134](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/kernels/k2v2.py#L114-L134).

[Section 3.3, pp. 6–7](https://openreview.net/pdf?id=6ge2NdeE7W#page=6) distributes the mean terms through the contractions. For a key reconstructed as $a_t c_t+\widehat\mu_j$, every score in block $j$ receives the same $q^\top\widehat\mu_j$ term.

[sealkv/csrc/k2v2_decode.cu L1084–1089](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/k2v2_decode.cu#L1084-L1089)

```cuda
      for (int t = 0; t < NT; ++t) {
        const float2 s = __bfloat1622float2(s_ks[(8 * t + 2 * wsel) >> 1]);
        const float md = mdot[NB == 2 ? (t >> 1) : 0];
        qk[t][0] = fmaf(qk[t][0], s.x, md);
        qk[t][1] = fmaf(qk[t][1], s.y, md);
      }
```

For values, the shared term is multiplied by the sum of attention mass in the block. The code forms that operand at [sealkv/csrc/k2v2_decode.cu L1229–1245](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/k2v2_decode.cu#L1229-L1245) and accumulates the corresponding mean contribution at [sealkv/csrc/k2v2_decode.cu L1266–1281](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/k2v2_decode.cu#L1266-L1281). Dense boundary fragments bypass code reconstruction. Partial outputs combine with exponential weights based on the piece log normalizers ([sealkv/csrc/k2v2_decode.cu L1420–1436](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/csrc/k2v2_decode.cu#L1420-L1436)). This retains a common normalization across the history. The serving wrapper then applies the inverse transform to the result ([sealkv_vllm/backend.py L967–976](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/backend.py#L967-L976)).

## The denominator of the storage claim

Each compressed role uses eight 32-bit words plus one two-byte token scale. Together these cost 68 bytes per token per KV head. Each block has 128 bytes for two vectors of 128 nibbles, four bytes of mean scales and twelve bytes of padding ([sealkv/codec.py L195–208](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv/codec.py#L195-L208), [sealkv_vllm/seal_kernels.py L128–139](https://github.com/Dao-AILab/sealkv-kv-quant-inference/blob/b14f5c5a4f69509e5a3bbfba4e23798498c2fac1/sealkv_vllm/seal_kernels.py#L128-L139)). Its 144 bytes contribute nine per token. Thus the sealed cost is $77\times8/256=2.40625$ bits per scalar across keys and values. An uncompressed pair of 128-channel BF16 vectors needs 512 bytes. The sealed rate excludes the prefix, dense ring, reserved capacity and kernel workspace. At the length-385 boundary just 32 positions contribute to the compressed part of the attention calculation.
