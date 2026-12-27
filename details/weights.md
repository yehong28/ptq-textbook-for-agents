# Weight-only PTQ | verify a GPTQ update

Use this when a quantized projection is worse than nearest rounding, results change with processing order, or the accumulated solver loss disagrees with replay. Isolate one projection with unchanged floating-point inputs. If the teacher and candidate receive different inputs, use [paired reconstruction](reconstruction.md).

## Freeze the quantizer contract

- Use `W[m,d]`, valid token columns `X[d,n]` and **decoded** candidate `U[m,d]`. For row-major token storage `R[n,d]`, form `H = R.T @ R / n`. Keep the uncentered second moment. Centering changes the objective unless a bias is being refitted.
- Record signed levels, bounds, tie policy, scale precision, zero point, group axis, membership, column permutation and damping. Use the scales that decoding actually sees. A group spanning input channels within a row shares a scale along that row. Reordering the solve must preserve each column's metadata for this test.
- Establish nearest rounding on the very same grids. Compare mean squared output error per token `sum(((W-U) @ X)**2) / n` with `sum(((W-U) @ H) * (W-U))`. Resolve disagreement here before investigating compensation. Dividing by output width as well changes the reporting unit.

## Reference behavior from the papers

[Optimal Brain Compression, section 5, Eq. 7](https://arxiv.org/abs/2208.11580v2) prices a commitment by the squared rounding displacement divided by the corresponding diagonal of the **current free-coordinate inverse**. [GPTQ, Algorithm 1](https://arxiv.org/abs/2210.17323v2) shares a column order across rows and batches feedback with an inverse Cholesky factor.

For this check use `K = H + λI`, positive definite, and permute both axes of `K` into solve order. Choose the upper triangle `T` satisfying `T.T @ T = inv(K)`. On working weights `V` initialized to permuted `W`, decode the current column, compute `r = (V[:,j] - U[:,j]) / T[j,j]` and subtract `outer(r, T[j,j:])` from `V[:,j:]`. Add `r @ r` to cumulative cost. This normalization charges `λ * sum((W-U)**2)` in addition to measured error. The paper's factor of two and token sum require corresponding rescaling of damping before comparing costs.

## Independent diagnostic

Run [weights.py](../checks/weights.py) with Python and NumPy. Import `fixture()` and replace `triangular` with a trace from the implementation under test. Supply `audit` with one pair of working matrix and cumulative cost per committed column, in original coordinates, after applying any delayed updates to a snapshot.

The independent check solves the conditional least-squares problem from scratch. With committed indices `C` and remaining indices `F`, the free columns must satisfy

    (V_F - W_F) K_FF = (W_C - V_C) K_CF.

The check reports discrepancy from this solve, disagreement between the cost ledger and the full quadratic, and drift of already committed entries. A deliberately transposed factor on the fixture gives a first-step discrepancy of 0.095076 and a final cost discrepancy of 0.092745. Multiplying all of `K` by seven should preserve the codes away from ties and multiply the ledger by seven.

## Interpret the first divergence

- Wrong before commitment → check permutation, grouped scales and tie handling against the exact incoming column.
- Correct committed value, wrong free columns → check the sign of feedback, triangle orientation and whether the inverse was restricted before inversion.
- Correct trace until a group boundary → disable scale refitting and compare again. Processing blocks and quantizer groups have different roles.
- All checks pass but nearest rounding wins → compare a second order on frozen grids and fresh tokens. The conditional optimum allows real-valued future coordinates. It gives no guarantee that subsequent discrete choices improve the final loss.

Stop at the first mismatched snapshot. Return its original column ID, row, step, incoming value, chosen level and the three discrepancies. A consistent trace verifies the updates conditional on the selected codes. It cannot certify the best codes or downstream accuracy.

[Core ideas](../core/weights.md) · [Probe](../checks/weights.py) · [Paper index](../papers/weights.md)
