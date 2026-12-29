# Weight-only PTQ

Choose codes in output space. For a row error `e` the loss `e H eᵀ` includes `2 Hᵢⱼ eᵢ eⱼ`. With a diagonal second moment and independent fixed grids, nearest rounding minimizes this loss. Correlated inputs can reward opposite rounding directions.

**First check.** Compare with nearest rounding on the **same grid**. If GPTQ loses, freeze its chosen prefix and independently solve for the remaining continuous weights. If the two disagree before the next rounding decision, check the update, permutation and damping.

**In the code.** In [GPTQ](../implementations/traces/gptq.md) evaluation can precede packing. Compare a grouped projection after reload as well as before saving it. The [worked order reversal](../implementations/rounding.md) isolates feedback with fixed grids.

## Evidence

- [AdaRound, Eqs. 21–24](https://arxiv.org/abs/2004.10568v2) — AdaRound learns a continuous choice between adjacent levels and anneals a penalty favoring binary rounding decisions.
- [OBQ / OBC, §5, Eq. 7](https://arxiv.org/abs/2208.11580v2) — OBQ ranks candidate commitments by squared rounding displacement divided by the corresponding inverse-Hessian diagonal and compensates using the same inverse column.
- [GPTQ, Alg. 1](https://arxiv.org/abs/2210.17323v2) — GPTQ processes each column across output rows, using upper-triangular inverse-Hessian factors for within-block feedback and deferring updates to later blocks.
- [AWQ, Eqs. 4–5](https://arxiv.org/abs/2306.00978v6) — AWQ searches powers of mean absolute input-channel activations as weight scalings, scoring quantized outputs with the reciprocal input transformation.

[Implementation](../details/weights.md) · [Numerical test](../checks/weights.py) · [More papers](../papers/weights.md)

Related · [different inputs to the two layers](reconstruction.md)
