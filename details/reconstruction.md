# Block reconstruction | inherited error and token alignment

Use this when a projection matches its own inputs but disagrees with the teacher in the model. Diagnose inherited error separately from the cost of rounding this layer. Verify the target and pairing before adding optimization steps or increasing rank.

## Choose the comparison boundary

Use original weights `W[m,d]`, decoded weights `U[m,d]`, teacher inputs `X[d,n]` and deployed inputs `Z[d,n]`. Each column pair must represent the same token in the same context. Include any input activation quantization in `Z`.

| Teacher minus candidate | Question |
| --- | --- |
| `(W-U) @ X` | Does the new layer preserve the map on original states? |
| `(W-U) @ Z` | Does it preserve the map on deployed states? |
| `W @ X - U @ Z` | Can the new layer also undo damage from the prefix? |

[ZeroQuant, Eq. 1](https://arxiv.org/abs/2206.01861v1) gives both teacher and candidate layer the same input. [AdaRound, Eq. 25](https://arxiv.org/abs/2004.10568v2) uses separate paths and compares after the activation. [BRECQ, Algorithm 1 and Eq. 10](https://arxiv.org/abs/2102.05426v2) jointly adjusts layers within a block and weights errors by squared derivatives. Keep boundary and weighting separate in ablations. A residual branch matched before the skip addition ignores the skip's inherited discrepancy.

## Collect paired evidence

Teacher-force identical token IDs, masks, positions and document boundaries. Disable stochastic layers. Join captures by request, position and invocation, then apply the same valid-token mask. For conditional routing, log missing pairs and route disagreements. Compare after mixture recombination if expert assignments differ. Matching independently flattened expert batches can silently compare unrelated tokens.

Let `R = W @ (X-Z)` and `L = (W-U) @ Z`. For an unchanged bias, total squared error equals

    sum(R**2) + sum(L**2) + 2 * sum(R * L)

Divide all terms by `n` for mean loss per token. A negative interaction indicates cancellation. Restoring the exact weights can destroy that cancellation. Include any changed bias explicitly in the local discrepancy.

## Reference fit and failure ceiling

[QEP, Eqs. 3–5 and section 5.3](https://arxiv.org/abs/2504.09629v3) shifts the center of the linear rounding problem to compensate for input mismatch and controls correction strength. For a small diagnostic, solve `Z.T @ A.T ≈ R.T` by least squares and set `center = W + A`. Use a minimum-norm update for singular inputs and record numerical rank. For the full unregularized solve the residual is orthogonal to the rows of `Z`. This yields an independent check

    total(U) = total(center) + sum(((center - U) @ Z)**2)

Here `total` is unnormalized squared error against `W @ X`. The first term is irreducible for a linear weight change on these inputs. The second includes grid constraints and search error. With rank truncation this identity applies in the retained input subspace. Damping changes the objective. A nonlinear block or trainable bias can change the floor.

## Discriminating check

Run [reconstruction.py](../checks/reconstruction.py). Call `diagnostics(W,X,Z,U)` with a candidate or `fit(W,X,Z)` for the continuous baseline. The fixture gives squared error 6 with exact weights. The paired correction gives 4, including local error 2 and interaction −4. Permuting just the teacher columns preserves both marginal Grams and even the fitted floor, yet raises the true paired error to 8. Permuting both streams together preserves the fit.

Return the three terms, continuous floor, numerical rank and final code loss. Freeze the candidate before repeating the decomposition on independent documents. If the continuous correction fails there, stop attributing the gap to rounding. If only hard codes fail, check whether they can represent the corrected map. If reconstruction survives but predictions degrade, move the comparison beyond the block to task loss or logit margins.

[Core ideas](../core/reconstruction.md) · [Probe](../checks/reconstruction.py) · [Paper index](../papers/reconstruction.md)
