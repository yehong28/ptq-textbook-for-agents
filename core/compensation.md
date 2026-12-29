# Low-rank compensation

Fix the decoded base `U`. To minimize `‖(W−U−AB)X‖²_F` with rank r, factor `XXᵀ=LLᵀ`. For invertible L, truncate `(W−U)L` to rank r, then right-solve by L. Truncating the raw residual instead assigns equal importance to every input direction.

**First check.** Compare equal-rank corrections on identical inputs. If L is singular, solve on the observed span and test unseen directions separately. Check the correction’s sign and any adapter multiplier after decoding.

**In the code.** Fit the residual against what the consumer actually decodes. For [GEAR](../implementations/traces/GEAR.md), verify the packed backbone first, then compare the recovered low-rank terms for two different members of the same batch.

## Evidence

- [ZeroQuant-V2, PDF p. 8, LoRC steps I–II](https://arxiv.org/abs/2303.08302v3) — LoRC adds a truncated SVD approximation of the original weight minus its decoded quantization.
- [QERA, Theorem 1, Eqs. 10–12 and Remark 1](https://arxiv.org/abs/2410.06040v2) — QERA-exact truncates the residual after scaling its input axis by the square root of the input second moment and then undoes that scaling.
- [LoftQ, Alg. 1, lines 1–6](https://arxiv.org/abs/2310.08659v4) — LoftQ alternates quantizing the original weights minus the current low-rank correction and refitting that correction to the new quantization residual.

[Implementation](../details/compensation.md) · [Numerical test](../checks/compensation.py) · [More papers](../papers/compensation.md)

Related · [changes to the prefix](reconstruction.md)
