# FlashLoop | Which token states, attention columns and KV residuals survive a loop?

*FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates*. [ICLR 2027 submission](https://openreview.net/pdf?id=4Feb9juVnH#page=1) · [Local manuscript text](https://openreview.net/pdf?id=4Feb9juVnH) · [Pinned source tree](https://github.com/Superone77/FlashLoop/tree/35bb41f754fbc102485db648a124daba678bb210). The manuscript is anonymous. The separate release credits Wanqi Yang and Shiwei Liu ([README.md, L153–L162](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/README.md#L153-L162)). Its checkout is `ptq/codebases/git-clones/Superone77/FlashLoop/HEAD`.

[§3, Eq. (1), p. 3](https://openreview.net/pdf?id=4Feb9juVnH#page=3) applies the same transformer stack to its previous output repeatedly. Even with shared weights, each pass would normally recompute every prompt row and keep a separate set of keys and values. [§4, pp. 5–6](https://openreview.net/pdf?id=4Feb9juVnH#page=5) exploits three different kinds of reuse. The **prompt mask** chooses rows to update, the **decode selection** chooses columns to revisit for the current query, and the **cache representation** stores changes relative to reconstructed earlier states. A prompt row can be frozen and still supply an important key.

## 1. Identify the backend and the request

The release supplies a physical cache in `flashloop` and a PyTorch hook implementation with materialized tensors and simulated quantization in `flashloop_torch` ([README.md, L129–L134](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/README.md#L129-L134)). The following path starts from the optimized example.

[README.md, L89–L90](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/README.md#L89-L90)

```bash
python examples/generate.py --backend engine --model /path/to/Ouro-1.4B \
  --prompt "What is the capital of France?" --max-new-tokens 64
```

The example loads an Ouro checkpoint in BF16 on CUDA, constructs the engine, resets it per prompt and takes the first logits from prefill. Each subsequent step decodes the preceding argmax token until EOS or the length bound ([examples/generate.py, L22–L36](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/examples/generate.py#L22-L36), [examples/generate.py, L43–L65](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/examples/generate.py#L43-L65)). The engine validates four loops, 24 or 48 physical layers, equal query and KV head counts, 128 channels per head and full attention. It accepts one unpadded prompt ([flashloop/engine.py, L115–L132](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L115-L132), [flashloop/config.py, L92–L126](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/config.py#L92-L126), [flashloop/engine.py, L173–L187](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L173-L187)). This specialization covers a narrower range than the models discussed in [§5.1, p. 6](https://openreview.net/pdf?id=4Feb9juVnH#page=6).

[flashloop/config.py, L18–L26](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/config.py#L18-L26)

```python
    prefill_fraction_loop3: float = 0.25
    prefill_fraction_loop4: float = 0.10
    decode_key_fraction: float = 0.10
    kv_bits: int = 4
    group_size: int = 64
    residual_length: int = 64
    enable_token_sparse_prefill: bool = True
    enable_sparse_decode: bool = True
    quantize_cross_loop_kv: bool = True
```

The remaining defaults select additive residuals, the KIVI outer-product reader and fresh sparse logits ([flashloop/config.py, L27–L43](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/config.py#L27-L43)). Packing Q/K/V and gate/up projection weights together changes storage and removes the original parameter references. It concatenates existing values without learning new weights or reducing their precision ([flashloop/weights.py, L20–L37](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/weights.py#L20-L37), [flashloop/weights.py, L39–L71](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/weights.py#L39-L71)). The four-bit representation below applies to cached K/V.

## 2. Refine selected prompt rows and keep their original positions

[§4.1, p. 5](https://openreview.net/pdf?id=4Feb9juVnH#page=5) ranks previously active rows by normalized hidden-state change. Both early loops execute densely, with all-true masks. Between them the engine begins packing loop 1, then records the loop-2 residual. The ordinary loop-2 composite cache remains available for subsequent prefill attention ([flashloop/engine.py, L194–L247](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L194-L247), [flashloop/prefill.py, L275–L304](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L275-L304)).

[flashloop/engine.py, L78–L81](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L78-L81)

```python
def _hidden_delta_score(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    numerator = torch.linalg.vector_norm(current.float() - previous.float(), dim=-1)
    denominator = torch.linalg.vector_norm(current.float(), dim=-1).clamp_min(1e-12)
    return numerator / denominator
```

The numerator compares consecutive post-normalization states. The denominator uses the **current** state. Loop 3 compares loop 2 with loop 1 and requests `ceil(0.25T)` rows. Loop 4 requests `ceil(0.10T)` from within the loop-3 set. Both budgets use the original prompt length `T`. The selector reserves the final prompt row inside the budget and fills remaining slots by top scores among eligible candidates ([flashloop/engine.py, L248–L265](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L248-L265), [flashloop/engine.py, L271–L280](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L271-L280), [flashloop/selection.py, L26–L46](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/selection.py#L26-L46), [flashloop/selection.py, L48–L69](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/selection.py#L48-L69)). For 100 tokens the masks therefore contain 25 and 10 rows, including the last token.

Each layer gathers hidden states and rotary coefficients at the selected positions, projects Q/K/V and applies RoPE before saving K ([flashloop/prefill.py, L144–L176](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L144-L176)). The previous full cache still contains every position.

[flashloop/prefill.py, L191–L196](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L191-L196)

```python
            full_key = previous_key if consume_inputs else previous_key.clone()
            full_value = previous_value if consume_inputs else previous_value.clone()
            full_key.index_copy_(2, positions, key)
            full_value.index_copy_(2, positions, value)
            keys[layer_index] = full_key
            values[layer_index] = full_value
```

Sparse prefill computes attention for compact queries against **all** causally available composite keys. For a query originally at position `i`, it masks positions `j > i`, even when the compact query has a smaller row index ([flashloop/prefill.py, L198–L223](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L198-L223)). Only active rows pass through the output projection, MLP and final normalization ([flashloop/prefill.py, L224–L254](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L224-L254)). The 10% decode-column fraction does not enter this step.

### A difference in the loop-4 score

The intended second selection explicitly compares loop 3 and loop 2.

[flashloop/engine.py, L271–L275](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L271-L275)

```python
        mask4 = select_prefill_tokens(
            _hidden_delta_score(hidden3, hidden2),
            fraction=fraction4,
            eligible=mask3,
        )
```

The optimized caller passes `hidden2` directly to loop 3 with `consume_inputs=True`, then assigns `hidden3 = loop3.hidden_states` ([flashloop/engine.py, L254–L268](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L254-L268)). The wrapper passes that tensor and flag through unchanged ([flashloop/prefill.py, L330–L342](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L330-L342)). Inside the loop, `hidden = hidden_states` ([flashloop/prefill.py, L150–L155](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L150-L155)), and the active rows are overwritten in place.

[flashloop/prefill.py, L235–L241](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L235-L241)

```python
        active_hidden = residual + layer.post_attention_layernorm_2(mlp_output)
        if consume_inputs:
            hidden.index_copy_(1, positions, active_hidden)
        else:
            next_hidden = hidden.clone()
            next_hidden.index_copy_(1, positions, active_hidden)
            hidden = next_hidden
```

[flashloop/prefill.py, L252–L258](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/prefill.py#L252-L258)

```python
    normalized_active = final_norm(hidden.index_select(1, positions))
    output_hidden = hidden if consume_inputs else hidden.clone()
    output_hidden.index_copy_(1, positions, normalized_active)
    active_rows = int(positions.numel())
    layer_count = len(layers)
    return PrefillLoopOutput(
        hidden_states=output_hidden,
```

Consequently both operands of the loop-4 score refer to the same updated data. For finite states the numerator is zero everywhere. Eligibility and the forced last token still apply, but the other choices follow top-k tie handling. This is a source-level prediction specific to the optimized route. The PyTorch intervention keeps outputs by loop index and explicitly retrieves the earlier output for the next comparison ([flashloop_torch/integration.py, L21–L31](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop_torch/integration.py#L21-L31), [flashloop_torch/integration.py, L203–L219](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop_torch/integration.py#L203-L219), [flashloop_torch/token_updates.py, L270–L282](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop_torch/token_updates.py#L270-L282), [flashloop_torch/token_updates.py, L292–L306](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop_torch/token_updates.py#L292-L306)).

The engine separately protects the **KV** values needed to build the residuals. It snapshots loop-3 K/V at the positions selected for loop 4, updates the composite cache in place, then uses the saved rows to recover the original loop-3 targets at those overlaps ([flashloop/engine.py, L276–L299](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L276-L299), [flashloop/engine.py, L306–L328](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L306-L328)). It installs the physical cache, records the masks and produces logits from the final prompt position ([flashloop/engine.py, L334–L344](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L334-L344)).

## 3. Encode each new state against the reconstructed predecessor

For either K or V, [§4.3, Eq. (4), p. 6](https://openreview.net/pdf?id=4Feb9juVnH#page=6) defines `X̂₁ = D(Q(X₁))` and `X̂ᵣ = X̂ᵣ₋₁ + D(Q(Xᵣ − X̂ᵣ₋₁))` on updated rows. The residual includes the previous quantization error. The difference between two untouched floating-point states would omit that correction.

The builder first splits each `[1, heads, tokens, channels]` tensor into a packed prefix and a cloned full-precision suffix in the model dtype ([flashloop/cache.py, L343–L361](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L343-L361), [flashloop/cache.py, L388–L397](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L388-L397)).

[flashloop/cache.py, L384–L387](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L384-L387)

```python
        tokens = shape[2]
        result.packed_tokens = max(
            0, ((tokens - residual_length) // group_size) * group_size
        )
```

With groups and reserved suffix both set to 64, the first 128 tokens permit one group of 64 to be packed. A shorter prompt leaves the entire cache in BF16. At 191 tokens the packed prefix is still 64 and the tail has 127 rows. A short example can therefore exercise sparse attention without touching an INT4 payload.

[flashloop/cache.py, L423–L428](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L423-L428)

```python
            reconstructed_key = _decode_packed(anchor_key)
            self._packed_keys[1] = _pack_key(
                loop2_key[:, :, : self.packed_tokens, :] - reconstructed_key,
                self.group_size,
                self.reader_backend,
            )
```

Values use the same subtraction ([flashloop/cache.py, L430–L438](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L430-L438)). For loops 3 and 4 the builder verifies nesting and splits the selected logical positions at the prefix boundary. Separate callbacks process keys and values ([flashloop/cache.py, L522–L566](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L522-L566)). The starting prediction is the decoded base plus the decoded loop-2 residual ([flashloop/cache.py, L489–L500](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L489-L500)).

[flashloop/cache.py, L501–L508](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L501-L508)

```python
            if stream_index == 3:
                assert decoded3 is not None
                ranks_in_loop3 = torch.searchsorted(prefix_positions[0], logical).long()
                base = base + decoded3.index_select(2, ranks_in_loop3)
            packed[stream_index] = pack(target - base, self.group_size)
            if stream_index == 2:
                assert packed[2] is not None
                decoded3 = _decode_packed(packed[2])
```

Loop 4 includes the **decoded loop-3 delta** at the matching compact rank. The resulting late streams include only active prefix rows. Rank maps assign an inactive position `−1`, allowing a reader to omit that stream ([flashloop/cache.py, L281–L289](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L281-L289), [flashloop/cache.py, L578–L586](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L578-L586)). The suffix instead clones the preceding dense tail, replaces active entries and preserves both masks for later conversion ([flashloop/cache.py, L588–L625](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L588-L625)).

## 4. Fit the four-bit grids and place the codes

Eq. (4) leaves `Q` and `D` abstract. The configured reader directs keys to per-channel packing and values to per-token packing ([flashloop/cache.py, L68–L74](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L68-L74), [flashloop/cache.py, L106–L112](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L106-L112)). CUDA tensors with Triton available enter the specialized packing routine ([flashloop/kivi_backend.py, L404–L417](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L404-L417), [flashloop/kivi_backend.py, L441–L454](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L441-L454)). It fits the key range across 64 rows for each channel. For a sparse stream those rows are consecutive **stored updates**, potentially separated by gaps in prompt position. Values use groups of 64 channels within a single row ([flashloop/kernels/quantization.py, L157–L171](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kernels/quantization.py#L157-L171), [flashloop/kernels/quantization.py, L196–L218](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kernels/quantization.py#L196-L218)).

[flashloop/kernels/quantization.py, L172–L179](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kernels/quantization.py#L172-L179)

```python
        minimum = tl.min(tl.where(valid, values_block, float("inf")), axis=1)
        maximum = tl.max(tl.where(valid, values_block, -float("inf")), axis=1)
        span = maximum - minimum
        scale = tl.where(span > 0.0, span / 15.0, 1.0)
        tl.store(work_minimum + rows, minimum, mask=valid_rows)
        tl.store(work_scale + rows, scale, mask=valid_rows)
        tl.store(stored_minimum + rows, minimum, mask=valid_rows)
        tl.store(stored_scale + rows, scale, mask=valid_rows)
```

Invalid elements cannot set an extremum. A constant group uses step one and code zero. The working minima and steps are FP32, while the saved metadata is FP16 ([flashloop/kivi_backend.py, L180–L194](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L180-L194)). The packer clamps `(value − minimum)/scale` to [0, 15] and rounds to the nearest integer with ties to even ([flashloop/kivi_backend.py, L59–L79](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L59-L79), [flashloop/kivi_backend.py, L107–L128](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L107-L128), [flashloop/kivi_backend.py, L137–L159](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L137-L159)).

[flashloop/kivi_backend.py, L153–L159](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L153-L159)

```python
                        15.0,
                        _subtract_divide_round_nearest(value, minimum, scale),
                    ),
                )
                code = _round_nearest_even_int32(quantized)
                packed |= code << (4 * nibble)
        tl.store(payload + word, packed, mask=valid_word)
```

Eight nibbles share one 32-bit word. K packs along the token dimension, V along channels, with corresponding metadata layouts ([flashloop/kivi_backend.py, L33–L34](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L33-L34), [flashloop/kivi_backend.py, L195–L227](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L195-L227), [flashloop/kivi_backend.py, L245–L256](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L245-L256)). For residual construction, decoding applies `code × stored_scale + stored_minimum` then casts to the original dtype ([flashloop/kivi_backend.py, L381–L401](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L381-L401)). The metadata rounding thus participates in the next residual. Accounting for storage also requires the tails, override indices, maps and masks ([flashloop/cache.py, L1085–L1101](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1085-L1101)).

## 5. Replace selected attention contributions during decode

[§3.2, Eqs. (2)–(3), p. 4](https://openreview.net/pdf?id=4Feb9juVnH#page=4) and [§4.2, pp. 5–6](https://openreview.net/pdf?id=4Feb9juVnH#page=5) preserve the probability mass that selected columns had in a full attention distribution. During single-token decode, the engine indexes loops from zero. It projects the new token and rotates Q and K on every pass. The value-only shortcut is disabled ([flashloop/engine.py, L374–L420](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L374-L420)). The first two passes use dense attention over the history and current token. Only the second requests logits for selection ([flashloop/engine.py, L422–L442](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L422-L442), [flashloop/cache.py, L1666–L1687](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1666-L1687), [flashloop/cache.py, L1719–L1756](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1719-L1756)).

For each layer and head, the engine chooses the top `ceil(0.1 × (past_tokens + 1))` global probabilities, sorts their positions, and pads indices to a multiple of 64 with a validity mask. A spare block is allocated at an exact boundary ([flashloop/engine.py, L443–L472](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L443-L472), [flashloop/engine.py, L84–L109](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L84-L109)). Padding adds no mass.

[flashloop/engine.py, L478–L482](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L478-L482)

```python
                        padded_global[..., :budget] = selected_global
                        selected_global = padded_global
                        mass = selected_global.sum(dim=-1, keepdim=True)
                        selected_weights = selected_global / mass
                        selected_output = self._selected_value_aggregate(
```

If `m = ∑_{j∈S} p₂,j`, the selected source average is `a₂ = ∑_{j∈S} (p₂,j/m) V₂,j`. The current token contributes separately from the history because it has yet to enter the physical cache ([flashloop/engine.py, L346–L371](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L346-L371)). The layer retains `m`, `a₂`, the selected positions, their validity mask and the projected full output ([flashloop/engine.py, L482–L498](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L482-L498)).

In both later passes the engine reads that same loop-2 record. It computes a fresh restricted softmax for the current query and uses the current K/V values to form `aᵣ` ([flashloop/engine.py, L499–L528](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L499-L528)). The result adds a projected correction to the saved full output.

[flashloop/engine.py, L529–L531](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L529-L531)

```python
                    projected = source.projected_output + attention.o_proj(
                        delta.to(value.dtype).transpose(1, 2).reshape(1, 1, -1)
                    )
```

The correction before projection is `m(aᵣ − a₂)`. Thus omitted contributions retain their loop-2 values, and selected columns retain their **total** source mass while redistributing it internally. With an unchanged support and mass, two successive difference updates telescope to this same expression in exact arithmetic. The manuscript also describes pruning a previous sparse set when budgets shrink. Here both late loops share a single selection budget and source.

## 6. Resolve packed reads and retire old tail rows

[§4.4, p. 6](https://openreview.net/pdf?id=4Feb9juVnH#page=6) describes compact gathers and kernel fusion. The optimized sparse reader requires CUDA, a nonempty prefix and all four packed streams for both K and V. Otherwise the cache can compute the selected logits and value reduction through separate calls, handling the current token and invalid padding explicitly ([flashloop/cache.py, L1593–L1617](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1593-L1617), [flashloop/cache.py, L1619–L1642](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1619-L1642)). Empty late prefix streams are possible when selected rows fall inside the tail.

The KIVI wrapper sends the payloads, minima, steps, maps, tail, source average and mass to a compiled extension ([flashloop/kivi_backend.py, L838–L892](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/kivi_backend.py#L838-L892)). Its active CUDA entry launches separate tiled logits, softmax and value kernels ([flashloop/csrc/kivi_outer_gemv_cuda.cu, L1840–L1848](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1840-L1848), [flashloop/csrc/kivi_outer_gemv_cuda.cu, L1870–L1882](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1870-L1882)). The logits kernel distinguishes the current token, a BF16 suffix row and a packed prefix row ([flashloop/csrc/kivi_outer_gemv_cuda.cu, L1065–L1088](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1065-L1088)). For each eligible stream through the requested loop, it maps logical positions to stored rows, skipping negative ranks ([flashloop/csrc/kivi_outer_gemv_cuda.cu, L1090–L1105](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1090-L1105)).

[flashloop/csrc/kivi_outer_gemv_cuda.cu, L1120–L1126](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1120-L1126)

```cpp
        const float code = static_cast<float>((word >> shift) & 0x0F);
        const float scale = __half2float(
            scales[(kv_batch_head * token_groups + group) * channels + channel]);
        const float zero = __half2float(
            zeros[(kv_batch_head * token_groups + group) * channels + channel]);
        partial += __half2float(query[batch_head * channels + channel]) *
                   (scale * code + zero);
```

The value kernel adds the analogous contributions across streams. Thus reconstruction occurs inside dot products and value sums without first materializing every historical KV tensor. Per-stream reductions pass through FP16 rounding, so this rearrangement need not exactly match summing decoded tensors first ([flashloop/csrc/kivi_outer_gemv_cuda.cu, L1128–L1133](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1128-L1133), [flashloop/csrc/kivi_outer_gemv_cuda.cu, L1197–L1226](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1197-L1226), [flashloop/csrc/kivi_outer_gemv_cuda.cu, L1251–L1296](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1251-L1296), [flashloop/csrc/kivi_outer_gemv_cuda.cu, L1305–L1318](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1305-L1318)).

[flashloop/csrc/kivi_outer_gemv_cuda.cu, L1326–L1327](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/csrc/kivi_outer_gemv_cuda.cu#L1326-L1327)

```cpp
        outputs[batch_head * channels + channel] = global_mass[batch_head] *
            (target[packed_index] - source_output[batch_head * channels + channel]);
```

After all four passes, the engine appends the new K/V states per layer and increments the logical position ([flashloop/engine.py, L533–L555](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/engine.py#L533-L555)). Appended rows count as active in both late loops.

[flashloop/cache.py, L1772–L1776](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1772-L1776)

```python
        for active in self._tail_active:
            active[:, target] = True
        self._tail_length += 1
        while self.tail_tokens >= self.residual_length + self.group_size:
            self._roll_one_group()
```

At 128 tail rows the oldest 64 become a new group. The rollover preserves the masks, encodes against reconstructed predecessors, extends the packed streams, adjusts positions, rebuilds maps and shifts the surviving tail ([flashloop/cache.py, L1778–L1838](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1778-L1838), [flashloop/cache.py, L798–L804](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L798-L804), [flashloop/cache.py, L1015–L1039](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1015-L1039), [flashloop/cache.py, L1061–L1074](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L1061-L1074)). A partially filled compact key group can require decoding and repacking on concatenation, introducing another rounding step ([flashloop/cache.py, L165–L201](https://github.com/Superone77/FlashLoop/blob/35bb41f754fbc102485db648a124daba678bb210/flashloop/cache.py#L165-L201)). The pin therefore combines dequantization with attention reads while performing packing and cache maintenance separately. This walkthrough traces the submitted method and pinned source. No GPU extension, checkpoint or generated sequence was executed.
