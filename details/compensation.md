# Low-rank error compensation

Use for PTQ residual SVD, LoRC, QERA, LoftQ initialization, activation weighting, rank selection or a correction that makes reconstruction worse. Run `python -B checks/compensation.py` with NumPy. The script is an independent fixed-base reference.

## Establish the target

Let `W[m,d]` be the original linear map and `U[m,d]` the decoded base after all scale and zero-point casts. Inputs `X[d,n]` hold valid tokens in columns. A correction `A[m,r] @ B[r,d]` adds to U. Define E = W − U. Compare the actual corrected output to WX. A library using token rows applies `X.T @ B.T @ A.T` for the correction.

Capture the exact base, transformation order, rank, bias convention, input sample and factor dtypes before comparing methods. If an adapter applies a multiplier, include it in its effective product. A fixed-base test must keep U identical. Confirm rank zero reproduces the exported base.

- [ZeroQuant-V2, LoRC, PDF p. 8](https://arxiv.org/pdf/2303.08302#page=8) truncates the SVD of the **weight residual** E. Its squared Frobenius error is the sum of squared discarded singular values.
- [QERA, Theorem 1, Eq. 10](https://arxiv.org/html/2410.06040v2#S3.SS2) targets **expected output error**. The paper writes activations in rows. Transpose the scaling operation when using column inputs.
- [LoftQ, Algorithm 1](https://arxiv.org/pdf/2310.08659#page=7) alternates quantization and residual fitting. Compare its initialized pair before any task adaptation. At iteration t, quantize W minus the preceding correction, then refit against W minus the new decoded base. The original W remains fixed.

## Implement an output-weighted reference

Measure `||(E − A@B) @ X||²_F / n`. Form an uncentered moment H = XXᵀ/n. Center only if a free bias compensates the mean. A diagonal approximation drops correlations. A ridge term H + λI penalizes weight error on every input coordinate. Report these as different objectives.

The following thin-SVD construction is a diagnostic derivation. It also handles singular H without a dense inverse.

1. Compute X = Q diag(s) Vᵀ. Keep positive singular directions above a declared relative cutoff. Put dᵢ = sᵢ/√n on that support.
2. Truncate F = E Q diag(d) to rank r, giving L diag(t) Rᵀ. Split the singular values as A = L diag(√t), B = diag(√t) Rᵀ diag(1/d) Qᵀ.
3. Check the squared tail of F against direct output error. If the cutoff discards nonzero singular directions, the tail describes the retained objective. Measure the dropped contribution separately. Zero action on the missing span is one choice among many minimizers for an exactly singular sample.

A second independent bound uses the singular values of EX. The sum of their discarded squares divided by n is achievable because the truncated output residual stays in the row space of X. This check avoids reproducing the candidate’s whitening code.

## Discriminating fixture

Import `fixture()` for E = diag(3, 2), H = diag(0.01, 4). Call `loss(W, U, candidate_A @ candidate_B, X)`. At rank one the expected losses are 16.09 without repair, 16 with ordinary SVD and 0.09 with output weighting. Forgetting the inverse scale also gives 16.09. Reversing the residual sign gives 64.09. Inspect the reconstructed correction to distinguish an unchanged output score from a missing correction.

Compare products and losses before individual factors. SVD signs, tied subspaces and rescaling the two factors can all change A and B without changing the optimum. Verify the factor orientation again on a rectangular random case. Check both dense product and actual two-step forward in the intended dtype.

## Interpret failures

With exact truncated SVD of E, the correction is `P E` for an orthogonal projector P. Thus `‖(I−P)Ex‖ ≤ ‖Ex‖` on every unchanged input x. The same argument holds for truncating `E L` and right-solving by an invertible L. If this increases output error over the uncorrected base, check sign, orientation, casts and input parity. If one repair merely loses to another, compare which directions each projector preserves. If calibration is exact on a singular sample, hold out a direction outside its span. The fixture fits one direction perfectly while retaining error 4 on the other. A tail bound makes no claim about unseen tokens.

An upstream quantized prefix can change the arriving inputs to Z. Matching WX from Z fits the target WX − UZ against Z. Substituting (W − U)Z changes that target. Freeze and record the prefix when comparing ranks. Report held-out block loss and bytes for both factors against spending the same budget on a finer base. Stop calling a result optimal once the factors are rounded, the base changes, or training begins.

[Core ideas](../core/compensation.md) · [Probe](../checks/compensation.py) · [Paper index](../papers/compensation.md)
