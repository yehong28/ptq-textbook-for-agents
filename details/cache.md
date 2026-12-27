# KV-cache quantization | writes, groups and replay

Use when the same prefix diverges under cached decoding, context length changes quality, or changing KV precision alters answers. Hold attention arithmetic, weights and token IDs fixed. First establish that an unquantized cache reproduces a no-cache reference at matching positions.

## Record the actual representation

- Per layer store logical `K[B,Hkv,T,Dk]`, `V[B,Hkv,T,Dv]`, positions, valid lengths, query-to-KV head mapping, dtype before conversion, bit width, codebook, scale, offset, group size, rounding rule and exception positions. Inspect one batch item and one KV head as matrices `[T,D]`. Expand grouped-query heads only for comparison. Quantizing duplicated heads independently can change the experiment.
- For keys grouped **per channel**, hold a feature fixed and reduce over a group of positions. With groups of G, reshape a complete prefix as `[T/G,G,Dk]` and keep scales `[T/G,1,Dk]`. For values grouped **per token**, reduce over channels. With width F, scales are `[T,Dv/F,1]`. Declare remainder handling and constant-group behavior. Exclude padding from extrema.
- Record each write's coordinate system, group ID, scale version, precision before and after the write, and whether attention reads the old or newly converted group. Keep timestamps for movement out of any high-precision tail. A bit-width label cannot specify this state.

**Source choices.** [KIVI §§3.2–3.3](https://arxiv.org/abs/2402.02750v2) motivates per-channel K and per-token V. Its key residual fills and converts in a batch. Its value residual behaves as a queue in which older values are converted individually. Distinguish quantizer group size from residual capacity. [KVQuant §§3.1–3.4](https://arxiv.org/abs/2401.18079v6) additionally studies keys before rotary position embedding (RoPE), nonuniform levels and separate outliers. These are independent choices in a diagnostic. Compare equal precision and tail policies before adding exceptions.

## Locate the first wrong read

1. Trace one prefix with exact cache writes. Assert that appending a token produces the intended causal mask, absolute position and KV head. Exercise batch reordering, padding and prefix reuse if enabled. Test a resumed sequence at a nonzero offset.
2. Compare decoded cache entries with an independent quantize/dequantize oracle for the same groups. Check lengths one below, at and one beyond both group closure and residual rollover. Under immutable closed groups, hashes of earlier codes **and scales** should remain fixed. A query may attend differently after an append even if the stored keys did not change.
3. For pre-RoPE K, quantize in the original basis, decode and rotate using the **stored key position**. For post-RoPE K, rotate once at write time. With conversion disabled both paths should agree. With conversion enabled rotation and coordinatewise rounding generally do not commute. Check partial rotary dimensions and channel pairing.
4. Replay identical queries and masks on four cache pairs. Compare full K/V, rounded K only, rounded V only and both rounded. Use float attention for all four. Record centered score error, attention redistribution, output norm error and error projected onto the reference output. The joint change minus the two isolated changes captures the probability-value interaction. Replaying fixed queries isolates the local effect. A second pass through the whole model captures feedback.

**Derived controls.** Change only future tokens. Earlier outputs must agree for a causal write policy with fixed scales or scales fitted from observed prefixes. A triangular mask cannot undo future information leaked into a scale. For a batch policy deliberately fitting groups over an entire known prompt, report that policy separately from incremental quality. Compare against identical prompt chunking.

## Interpret and stop

Run [cache.py](../checks/cache.py) with Python and NumPy. A toy four-write key group isolates an axis swap, premature scaling with future extrema and a pre/post-RoPE mismatch. The toy leaves V exact during streaming. Its favorable axis choice is constructed, with no claim of general optimality.

- A jump exactly at closure suggests stale offsets, conversion order or recalculation of a frozen scale. Compare pre- and post-conversion reads on the same query.
- A jump only after resumption suggests position or history mismatch. Broad K-only loss with correct timing motivates different K grouping or coordinate placement. V-only loss on a few important tokens motivates exceptions or higher V precision.
- Exit only after cache parity with conversion off, correct group transitions, and held-out quality checks across short, long and boundary-crossing sequences. Report how many evaluated tokens ever read compressed entries. A test that never leaves the exact tail provides no evidence about the compressed prefix.

[Core ideas](../core/cache.md) · [Probe](../checks/cache.py) · [Paper index](../papers/cache.md)
