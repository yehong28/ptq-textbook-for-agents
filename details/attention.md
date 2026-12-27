# Attention arithmetic | QK, softmax and PV

Use when attention outputs drift at fixed hidden states. For an error appearing only after cache appends or conversion of old entries, isolate stored keys and values first. A low-precision cache read and a low-precision attention product are separate interventions.

## Reproduce one failing head

Capture layer, batch item, query head, mapped KV head, absolute query and key positions, applied rotary transform, scaling, additive bias, valid mask and any score clipping. Use identical dequantized inputs in all arithmetic replays. Inspect before dropout, output projection and residual addition. Disable dropout. Repeat with the original inputs to price upstream drift.

- Per head use `Q[Tq,d]`, `K[Tk,d]`, `V[Tk,dv]`. Compute reference scores in float64 on a small slice. Use the model's scale and operation order. For ordinary attention, `S = Q @ K.T / sqrt(d) + bias`. Preserve the entire set of visible keys for each sampled query.
- Mask excluded entries to negative infinity, subtract the maximum valid score per row, exponentiate and divide by the row sum. Compute `Y = P @ V`. Test a one-key row, left padding and `Tq=1` at a nonzero position. An all-masked row needs the model's explicit policy. Do not silently count resulting NaNs as zeros.
- Record which object was rounded. Rounding normalized probabilities differs from rounding exponentials with a running maximum and an unrounded denominator. Reconstruct the effective coefficients multiplying V, including later rescalings. Never infer their sum from the softmax normalizer alone.

## Separate score error from lost probability mass

**Diagnostic derived here.** Change one operation per pass. Save full-precision probabilities `P`, float softmax of rounded-product scores `Ps` and the actual decoded coefficients `Pc`. Compare `Ps @ V` against `P @ V` for QK error, then `Pc @ V` against `Ps @ V` for probability representation error. Split Q and K rounding if the first comparison dominates. For V rounding alone compare `P @ Vq` against `P @ V`. For the reconstructed product `Pc @ Vq`, the signed remaining interaction is `(Pc-P) @ (Vq-V)`. Record `Y_actual - Pc @ Vq` separately to expose accumulation, rescaling or output-offset error. Adding isolated squared errors loses direction and can misattribute cancellation.

| Signal | Discriminating test | Decision |
| --- | --- | --- |
| Large score MSE, unchanged output | Remove the mean score error on visible keys in each row | Ignore row constants only if no nonlinear score transform intervenes |
| Biased output on constant V | Set every value to one and measure actual output | Inspect row mass, invalid codes, scaling and denominators |
| Row mass restored, answer still wrong | Put nonzero V only on entries rounded to zero | Protect the tail or retain higher probability precision |
| Failures near ties | Compare centered score errors to reference winner margins and resulting PV error | Test smaller Q/K groups or smoothing before changing V |

**Paper mechanisms.** [SageAttention §4.2, Eq. 6](https://arxiv.org/abs/2410.02367v9) subtracts one common key mean across positions. This adds a query-dependent constant to each score row. Independent means across key groups instead require offset restoration across groups. [SageAttention2 §3.1, Eq. 2](https://arxiv.org/abs/2411.10958v7) also centers queries. For centered keys `Kc` and removed query mean `q0`, restore `q0 @ Kc.T` before score scaling and softmax. This term varies across keys. Test exact equivalence with rounding disabled before assessing accuracy. For a measured systematic bias, [Softmax Bias Correction §§3.1–3.2](https://arxiv.org/abs/2309.01729v1) adds `(1 − mean quantized row mass)/n` per coefficient at fixed width n. Adding it to masked zeros leaks probability to excluded keys. Preserve exact mask zeros and reassess the estimate across visible lengths. Correcting a mean cannot reconstruct the locations of discarded values.

## Control and exit criteria

Run [attention.py](../checks/attention.py) with Python and NumPy. It detects a missing query correction, then shows that normalizing a rounded row restores its mass from 0.75 to 1 while leaving the mixed value at 0 instead of 2.2. A zero-mass row cannot be normalized. Count such rows explicitly and evaluate a higher-precision fallback.

Require passing mask and no-rounding parity, then report output drift by head and visible length, zero-mass frequency, tail percentiles and paired held-out task change. A lower score norm alone cannot establish recovery. If the arithmetic replay agrees but the original model diverges, move upstream to projections, positional transforms or cache state.

[Core ideas](../core/attention.md) · [Probe](../checks/attention.py) · [Paper index](../papers/attention.md)
