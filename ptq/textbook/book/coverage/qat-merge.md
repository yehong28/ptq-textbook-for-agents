# Merging updates into low-bit weights

## Core

- [QA-LoRA (2023)](https://arxiv.org/abs/2309.14717) — Changes the degrees of freedom of the adapter and group quantizer together so the trained correction can be incorporated into the quantized representation. A conventional unconstrained low-rank update need not admit such a merge.
- [L4Q (2024)](https://arxiv.org/abs/2402.04902) — Combines LoRA and quantization-aware fine-tuning within the same training objective. The optimizer can respond to the error that applying the quantizer to the updated weights creates.
- [LR-QAT (2024)](https://arxiv.org/abs/2406.06385) — Places a low-rank auxiliary update relative to the quantization grid. This turns the rank of a continuous update into a constraint on the discrete matrix that training can produce.

## Methods

### Which quantity absorbs the update?

- [PEQA (2023)](https://arxiv.org/abs/2305.14152) — Learns scales with fixed quantized values. Every weight in a group can change proportionally, and the resulting representation retains the original form.
- [LoTA-QAF (2025)](https://arxiv.org/abs/2505.18724) — Constrains the update to a ternary representation aligned with the weight grid. Its mergeability argument motivates checking exact representability of both interior and endpoint changes.
- [Scale-QLoRA (2026)](https://arxiv.org/abs/2609.04526) — Constrains updated scales to the allowed scale alphabet during training. A mathematically valid change to a real-valued scale can disappear entirely once the stored scale is rounded.
- [SALTQ (2026)](https://arxiv.org/abs/2612.24385) — Updates selected high-saliency columns within the target bit width and uses shared zero-point updates elsewhere. It offers a different compromise between independent code movement and group-wide changes.

### When does quantization enter the update?

- [QLoRA (2023)](https://arxiv.org/abs/2305.14314) — Provides the separate-branch reference. The output of a frozen quantized matrix plus a wider correction defines the function that a later merge is trying to match.
- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — Jointly initializes the quantized matrix and low-rank correction. It lets us ask whether a decomposition that produces a good starting function also leaves room for a later merge.
- [FALQON (2025)](https://arxiv.org/abs/2510.24061) — Merges low-rank updates into a low-precision backbone during fine-tuning and uses a row-wise proxy update. It provides a contrast with ordinary separate-branch training and a single final projection.
- [Bit-by-Bit (2026)](https://arxiv.org/abs/2604.07888) — Uses nested precision grids in progressive training. Its representation gives a comparison for experiments where one merged update must remain useful at several widths.

### Which information is available when the update is merged?

- [QuAILoRA (2024)](https://arxiv.org/abs/2410.14713) — Incorporates knowledge of the original quantization error into the initial correction. An update carrying that repair may behave differently when merged into the original matrix and when merged into the decoded quantized base.
- [QATFactory (2026)](https://arxiv.org/abs/2609.39223) — Evaluates exported checkpoints after full-parameter and LoRA training across different numerical formats. It supplies a check on results reported only for a training-time simulation.

## Future work

### Which task updates can a given decoder absorb exactly?

For a fixed group of codes, changes in scale and offset can produce only a restricted family of decoded updates. Derive a feasibility test that includes the permitted offset type, representable scales and the option to change a limited number of codes. Apply it to real QA-LoRA updates. Distinguish failure of the representation from failure of a particular merge algorithm by enumerating small groups.

### Can a merge preserve the action of an update without preserving its entries?

An adapter is trained for the outputs it produces on inputs, while many export procedures approximate the matrix entrywise. Search legal low-bit groups to match the separate branch on a calibration set. Compare with direct nearest rounding and an exact small-group solution. Evaluate on shifted inputs and rare tokens. Loss concentrated in unseen input directions would reveal precisely where a data-dependent merge is fragile.

### Does a low-rank update survive repeated task additions?

Merge several adapters one at a time and compare with a single projection of their summed updates. Permute the order without changing the individual adapters. Quantify the spread across permutations and isolate the contribution from refitting scales after every merge. A large order effect even at fixed scales suggests that discarded sub-step updates should be accumulated separately before any irreversible code change.

### How much rank is consumed by lack of headroom?

A weight on an extreme code cannot move farther outward at a fixed scale. Compare ordinary quantization with an initialization deliberately reserving one extreme level in groups predicted to receive outward updates. Match the original task loss as closely as possible. Measure whether unused levels prevent clipping during later adaptation, and whether lost initial resolution costs more than the added freedom is worth.

### Which notion of a lossless merge survives a second adaptation?

LoTA-QAF studies the relationship between one learned update and the available grid. Compose two independently mergeable updates on the same groups. Determine when their sum is still admissible and when an endpoint or a scale change breaks the guarantee. Compare independent training with joint training under an explicit composition constraint. A useful result would identify a sufficient condition that can be checked from the two updates alone.

### Can useful gradients be recovered for a scale that almost never moves?

Scale-QLoRA exposes the quantization of the scale plane. Estimate the loss difference between the neighboring legal scales on both sides of each trainable scale. Compare ordinary surrogate gradients with a rule that predicts the better discrete neighbor. Record groups where neither neighbor helps alone but paired changes do. This would distinguish a poor local estimator from a genuinely coupled optimization problem.

### Is the original matrix always the right merge target?

Train an adapter on decoded weights and export it against the original checkpoint, the decoded checkpoint and a fitted interpolation. Evaluate the projection of the adapter onto the original residual to predict when merging into the original matrix counts a repair twice. Hold the final quantizer fixed. Test whether that predictor still works for a task far from the corpus used to fit the base.

### Can a learned update preserve several nested widths?

Using the nested grids in Bit-by-Bit, train one correction at the highest precision and evaluate its coarser projections. Compare with alternating-width training and with separate corrections whose total storage matches the shared solution. Measure which task decisions change first as low bits disappear. A correction concentrated in the discarded bits may be excellent at the top width and effectively absent everywhere else.

### When does changing a zero point affect unrelated features?

SALTQ can move a group through a shared offset. Find groups where a few channels dominate the task gradient and the rest are important to unrelated capabilities. Compare zero-point changes, multiplicative scale changes and selected code edits under equal numbers of trainable scalars. Test whether regrouping by gradient sign reduces unintended output movement more than regrouping by similar weight magnitude.

### What is the smallest certificate of a successful merge?

Evaluate the separate adapter and the merged model on a large development pool. Build a small probe set selected to excite directions that the legal projection changed most. Compare it with ordinary task prompts at the same size. On unseen adapters, estimate the probability of falsely accepting a merge with a material task regression. A probe set selected after seeing the failing merges would give an optimistic answer.
