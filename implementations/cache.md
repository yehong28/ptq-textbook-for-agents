# When two cache compression results disagree

**Which representation supplied the score and the retrieved value for the first query that disagreed?** Start there. A model can write a compressed prompt, use its original projections for prompt attention, then read compressed history only after a generated token is fed back. The first generated token can therefore agree even with substantial storage error.

Use the [cache principles](../core/cache.md) for the two quantization axes and the [replay protocol](../details/cache.md) for a general test. The release-specific predictions below come from source inspection. The arithmetic is a worked control. It establishes neither successful kernel execution nor task quality.

## Match the intervention

| If the reported gain comes from | Hold fixed first | Inspect |
|---|---|---|
| [IntactKV](traces/IntactKV.md) | Exact prefix IDs, positions, template and student weights | Was the prefix produced by the full-precision teacher, trained separately, or merely stored at high precision? Compare with the same prefix produced by the student. |
| [KVQuant](traces/KVQuant.md) | Calibration windows in order, codebooks and sparse decisions | Reconstruct the key **before** RoPE and rotate at the stored position. Compare the floating simulator separately with the deployment fork. |
| [QuaRot](traces/QuaRot.md) | Rotated checkpoint, actual clipping and grouping settings | Check the shared Q/K transform **after** RoPE with rounding off. The fake-quantized evaluator and packed checkpoint have different execution paths. |
| [KIVI](traces/KIVI.md) | Group size, residual capacity and append order | A full group of keys closes together. One oldest value moves out of the live queue at a time. |
| [QJL](traces/QJL.md) | Projection matrices, channel selection and exact query | Recompute signed sums with the unrounded projected query and both norms. Compare scores directly because attention can bypass explicit key reconstruction. |
| [GEAR](traces/GEAR.md) | Exact decoded backbone, sparse indices, rank and fit seed | Verify the packed words before adding the factored residual. A sparse simulation and the low-rank-only CUDA branch implement different interventions. |
| [KVTuner](traces/KVTuner.md) | Expanded per-layer pairs, cache backend and prefill flag | Recount bits from unique assignments. Check whether closing a group requantizes earlier history and whether the search scored rounded prompt states. |
| [omniserve](traces/omniserve.md) | Loaded weights, admitted requests, cache pages and batch composition | Capture floating QKV before scratch reuse. Separate paged decode from prompt attention and from weight/activation quantization. |

The most informative first comparison uses one unpadded sequence and one captured layer. Save Q, K, V, token IDs, positions, the query-to-KV head map and the mask. Force the same next tokens on both sides. Start each variant from a fresh cache. A reference computed from different generated text cannot identify a faulty read.

## A 255-token prompt exposes three schedules

Take one head of width 128. Prefill 255 tokens, then feed positions 256 and 257 one at a time, counting positions from one. Use the KIVI and QJL configurations with group 32 and residual 128, and the packed GEAR-L example with group and residual 64. Count how many token positions supply a compressed contribution to each read. For QJL a key contribution is a sketch. For GEAR it includes the correction.

| Path | At 256, compressed K / V read | After 256, compressed K / V stored | At 257, compressed K / V read |
|---|---:|---:|---:|
| KIVI | 128 / 127 | 256 / 128 | 256 / 128 |
| QJL | 256 / 127 | 256 / 128 | 256 / 128 |
| GEAR-L, intended schedule | 192 / 192 | 256 / 256 | 256 / 256 |

KIVI computes the current score before closing its key buffer. QJL closes the buffer first. Both read 129 full values on the closing step and evict one afterward. GEAR-L reads its 64 live positions on each side before converting them. Its trace identifies a potential packing-grid failure, so verify the stored codes before relying on the planned counts.

**Control.** Save a copy immediately before closure. For the same query, run the score calculation once with the closing keys still exact and once with them compressed. Keep the value read unchanged. If only the second reproduces the gap, the schedule is sufficient to explain it locally. Replaying a single 256-token prefill would hide that distinction. The returned counts alone also hide it.

## An output can agree for the wrong reason

For a two-position diagnostic take scaled scores `[0, ln 3]` and perturbed scores `[0, 0]`. Their softmax weights are `[1/4, 3/4]` and `[1/2, 1/2]`. Use reference values `[0, 4]` and perturbed values `[2, 4]`. These are chosen intermediate tensors, independent of the quantizer.

| Score source | Value source | Output | Change |
|---|---|---:|---:|
| Reference | Reference | 3 | 0 |
| Perturbed | Reference | 2 | −1 |
| Reference | Perturbed | 3.5 | +0.5 |
| Perturbed | Perturbed | 3 | 0 |

The missing +0.5 is the cross term `(p′−p)(V′−V)`. Reporting only the joint output misses the altered retrieval entirely. For real tensors log probabilities, centered score differences over unmasked positions, each isolated output and their joint result. Keep these as vectors until after subtraction. Subtracting four norms does not recover the interaction.

To isolate a cache from the rest of a quantized model, first feed that model's **own** captured projections through an exact cache. Compare the approximate cache against this control. Then compare the exact-cache student against the teacher. A mismatch already present in the second comparison can arise upstream in the projections. When the score is estimated directly, use the estimated score wherever this control calls for perturbed keys.

## Reconcile the memory claim in the same example

At T=256 one FP16 K or V row costs 256 bytes. KIVI with two-bit codes and two FP16 numbers per group of 32 costs 48 bytes per packed row. After the read it therefore stores `(256 + 128) × 48 + 128 × 256 = 51,200` bytes per head per layer. Divide by `2 × 256 × 128` original scalars and convert to bits. The answer is **6.25 bits** at this length, despite two-bit codes and three bits for each closed scalar including metadata.

For a later QJL layer use 68.25 bytes per closed key including two sign streams, norms and shared channel indices. Keep the same values. The total becomes `256 × 68.25 + 128 × 48 + 128 × 256 = 56,384` bytes. This comparison covers logical cache payload only. It excludes projection matrices, temporary copies, allocator rounding and storage retained by views. It says nothing about quality or relative latency.

For a memory discrepancy, request four separate numbers.

1. **Nominal bits** from the chosen pairs or sketch widths. Weight by stored elements when head counts or widths differ.
2. **Live bytes** including exact tails, scales, offsets, indices, sparse entries and factors. Count shared KV heads once. Inspect the actual storage type. Vanilla KVTuner can use int8 for two-bit codes.
3. **Reserved capacity** including pages, unused slots and per-request padding. A fixed page pool can stay the same size when fewer requests arrive.
4. **Peak device usage** including temporary reconstruction, projections, workspace and model weights. Report the measurement interval, baseline and device. Compare prompt and steady decode separately.

## Decide the next run

- **Fails with rounding disabled.** Resolve prefix identity, rotary coordinates, masks, head mapping and page offsets before tuning precision.
- **Fails only at closure.** Compare independent unpacking with the read kernel, including metadata and the current token's membership. Check 63/64/65 for a 64-position page and 127/128/129 for a 128-position buffer. Vary one boundary at a time.
- **Fails only in a batch.** Permute unrelated requests while keeping the target sequence fixed. Inspect shared factors, page ownership and padding-dependent extrema.
- **Matches the local reference but diverges in generation.** Replay the complete model on fixed tokens and find the first changed logit margin. Only then measure free generation with matched stopping rules, prompt caps and held-out examples.
- **Quality matches but speed differs.** Establish that the same checkpoint was loaded. Compare equal active requests and lengths before sweeping capacity. Report prefill time, inter-token latency and total throughput separately.

One layer on a single GPU can expose a schedule, layout or arithmetic discrepancy. Establishing a serving advantage additionally requires matched traffic, memory limits, hardware and a tuned baseline. Keep that distinction in the conclusion.
