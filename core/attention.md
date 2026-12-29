# Quantized attention

One head computes `P=softmax(QKᵀ/√d + mask)` and `Y=PV`. A constant shift of every valid logit in a row leaves P unchanged. Perturbations that transfer probability between tokens with different values can move Y even if row sums stay exactly one.

**First check.** Freeze Q, K, V and masks. Replace the scores, probabilities and values one at a time. Compare PV on valid rows. Then change only future tokens and check earlier outputs for leakage through group statistics.

**In the code.** A correct attention output can hide a score error canceled by a value error. The [two-position replay](../implementations/cache.md#an-output-can-agree-for-the-wrong-reason) separates the two changes and their interaction. For [QJL](../implementations/traces/QJL.md), retain the query magnitude when checking sketches.

## Evidence

- [SageAttention, §4.2, Eq. 6](https://arxiv.org/abs/2410.02367v9) — Subtracting one common key mean across tokens shifts each query’s logits by a constant and preserves its softmax before rounding.
- [Softmax bias correction, §§3.1–3.2, Eq. 4](https://arxiv.org/abs/2309.01729v1) — At fixed width n the per-entry offset is (1 − mean quantized row mass)/n. Preserve masked zeros when adapting this correction to causal attention.
- [PTQ4ViT, §3.2, Fig. 4](https://arxiv.org/abs/2111.12293v3) — Twin uniform quantization uses two ranges with different steps for post-softmax values in vision transformers.
- [FQ-ViT, §3.3.1, Fig. 4](https://arxiv.org/abs/2111.13824v4) — Log-Int-Softmax represents vision-transformer attention probabilities on a base-two logarithmic grid to retain small values.
- [SageAttention2, §3.1, Eq. 2 and following derivation](https://arxiv.org/abs/2411.10958v7) — Centering a query block also requires adding the removed query mean times the centered keys’ transpose to the score matrix.

[Implementation](../details/attention.md) · [Numerical test](../checks/attention.py) · [More papers](../papers/attention.md)

Related · [stored K and V or write timing](cache.md)
