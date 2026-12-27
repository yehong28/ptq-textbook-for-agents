# Post-training quantization

For weights `W[m,d]`, decoded `U` and token columns `X[d,n]`, set `E=W−U`, `H=XXᵀ/n`. Output loss `‖EX‖²_F/n = tr(EHEᵀ)` allows cancellation. If inputs also change to Z, compare WX with UZ. Check task quality separately.

Open **one** topic. Stop when answered.

| Problem | First read |
|---|---|
| W4A16, rounding order, GPTQ, AWQ | [Weights](core/weights.md) |
| W8A8, clipping, outlier channels | [Activations](core/activations.md) |
| Which tokens to fit on | [Calibration](core/calibration.md) |
| Inherited error, teacher choice | [Reconstruction](core/reconstruction.md) |
| Low-rank residual, SVD | [Compensation](core/compensation.md) |
| Equivalent basis, RoPE, folding | [Rotations](core/rotations.md) |
| Codebooks, additive codes | [Vectors](core/vectors.md) |
| Bit allocation, exceptions | [Mixed precision](core/mixed-precision.md) |
| Signs, ternary zeros | [Binary and ternary](core/binary.md) |
| QK logits, softmax, PV | [Attention](core/attention.md) |
| Stored K/V, decode drift | [Cache](core/cache.md) |
| MoE, routing and coverage | [Experts](core/experts.md) |
| Long solutions, stopping, caps | [Reasoning](core/reasoning.md) |
| Reliability, paired comparisons | [Evaluation](core/evaluation.md) |

Method or paper ID → `python lookup.py KIVI`. Tests use synthetic inputs.
