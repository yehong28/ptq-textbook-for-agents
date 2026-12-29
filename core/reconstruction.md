# Block reconstruction

With original weights `W`, decoded weights `U`, teacher inputs `X` and deployed inputs `Z`, write `WX−UZ = W(X−Z) + (W−U)Z`. These errors can cancel. Preserving the layer on Z and matching the original outputs are different objectives.

**First check.** Pair token IDs and positions. For a linear preactivation with unchanged bias, the minimum per-token squared error over all real weights is `‖WX(I−Z⁺Z)‖²_F / n`. Recompute the bound if the target changes. If the measured loss is already near this floor, improving the code search alone has little room to help on these tokens.

**In the code.** [BRECQ’s single-GPU example](../implementations/traces/BRECQ.md) uses unweighted reconstruction despite the paper’s Fisher objective. [QEP](../implementations/traces/qep.md) uses separate damping for the correction and rounding, and skips correction on the down projection. Log the resolved settings for each stage.

## Evidence

- [AdaRound, Eq. 25](https://arxiv.org/abs/2004.10568v2) — AdaRound compares the original post-activation output with a candidate evaluated on inputs from already quantized preceding layers.
- [BRECQ, Alg. 1 and Eq. 10](https://arxiv.org/abs/2102.05426v2) — BRECQ jointly updates rounding decisions inside a block and weights squared output deviations by squared downstream loss derivatives.
- [ZeroQuant, §4.2, Eq. 1](https://arxiv.org/abs/2206.01861v1) — ZeroQuant’s layerwise distillation compares original and quantized transformer layers on the same preceding-layer output.
- [QEP, Eqs. 3–5 and §5.3](https://arxiv.org/abs/2504.09629v3) — QEP shifts the weight matrix by a least-squares correction for inherited input mismatch and scales that correction before quantizing on the deployed inputs.
- [Qronos, §3.1, Eqs. 3–6](https://arxiv.org/abs/2505.11695v3) — Qronos picks the current code with other weights fixed, then refits the remaining continuous weights to the original output on mismatched inputs.

[Implementation](../details/reconstruction.md) · [Numerical test](../checks/reconstruction.py) · [More papers](../papers/reconstruction.md)

Related · [a separate low-rank correction](compensation.md)
