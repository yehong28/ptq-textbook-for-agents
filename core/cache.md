# KV-cache quantization

Keys affect the weights assigned to tokens. Values affect what those weights retrieve. In a cache shaped `[time,feature]`, a per-channel key group spans positions. A per-token value group spans features. Buffer length and group size are separate choices.

**First check.** Replay identical queries before, at and after the first group closes. Record which bytes are actually read. If all queried tokens are still in the high-precision tail, the run says nothing about compressed-cache quality.

**In the code.** Compare the read and write schedules at the same token. In the [255-token prompt example](../implementations/cache.md#a-255-token-prompt-exposes-three-schedules), KIVI and QJL finish position 256 with the same count of compressed keys but use different counts to score it.

## Evidence

- [KIVI, §§3.2–3.3](https://arxiv.org/abs/2402.02750v2) — Keys share quantization parameters across positions within a channel, while values share them across features within a token.
- [KIVI, §3.3, Key Cache and Value Cache](https://arxiv.org/abs/2402.02750v2) — A full residual key group converts together, whereas the value queue converts its oldest token individually.
- [KVQuant, §§3.1–3.2](https://arxiv.org/abs/2401.18079v6) — Quantizing keys per channel before RoPE preserves channel structure and requires applying the position rotation after decoding.
- [GEAR, §3, Eqs. 3–6](https://arxiv.org/abs/2403.05527v4) — The cache approximation combines a quantized matrix, sparse extreme entries and a per-head low-rank fit to the residual.
- [QJL, §3, Lemma 3.2](https://arxiv.org/abs/2406.03482v2) — A key’s norm and projected signs paired with the unrounded query projection give an unbiased inner-product estimator over the Gaussian projection draw.

[Implementation](../details/cache.md) · [Numerical test](../checks/cache.py) · [More papers](../papers/cache.md)

Related · [isolating QK from PV](attention.md)
