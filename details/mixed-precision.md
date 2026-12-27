# Mixed precision, sensitive columns and sparse exceptions

Use for OWQ, SpQR, SqueezeLLM, per-layer bit allocation or disappointing gains from promoting “important” weights. Run `python -B checks/mixed_precision.py`. The script separates three causes of failure. A high local score need not imply a useful restoration, isolated gains can overlap, and exception indices can consume the budget.

## Identify what the score predicts

Take decoded weights `U[m,d]`, target W, E = W − U, token columns `X[d,n]` and H = XXᵀ/n. The output loss is `tr(E H Eᵀ)`. Column j in isolation contributes `H[j,j] ‖E[:,j]‖²`. Summing these scores loses cross-column terms. They do not estimate task curvature. Capture a common trial quantizer, group ranges, input ordering, activation sample and normalization before ranking.

- [OWQ, Eq. 6 and following paragraphs](https://arxiv.org/pdf/2306.02272v4#page=4) ranks input columns using diagonal curvature times squared column quantization error. Move selected columns to the end of elimination, apply the same permutation to the input metric and retain the **updated** high-precision columns. A common Hessian scaling leaves within-layer rankings unchanged.
- [SpQR, Algorithm 1](https://arxiv.org/pdf/2306.03078v1#page=7) tests individual exclusions by comparing group error with and without an entry, masks selected outliers for statistics, and quantizes those statistics too. Trace the threshold, mask, reconstructed scales and zero points, error updates and final sparse values separately. Zeroing an excluded slot during min–max fitting differs from dropping it in a one-sided group.
- [SqueezeLLM, Eqs. 5–6 and §4.2](https://arxiv.org/pdf/2306.07629v4#page=5) fits nonuniform scalar centroids using diagonal Fisher weights and isolates outliers and sensitive entries. Record how gradients are sampled and squared. Squaring a mean gradient can erase large opposing contributions.

Check replacement versus residual semantics. To represent a protected value v over dense reconstruction u, either replace u by v or add v − u. Adding v directly requires u = 0 in decoded units. Integer code zero may fail this test.

## Verify compensation on a free column

**Independent fixture.** W = (1.5,0.5), U = (1,1). Nine tokens are (1,1), one is (1,−1). H has unit diagonal and off-diagonal 0.8. Both column scores are 0.25. Their errors partially cancel, giving joint loss 0.10. Restoring the original second weight alone raises loss to 0.25.

With the first weight fixed at 1, free the second. Minimizing over its error gives `e₂ = −H₂₁ e₁/H₂₂ = −0.4`, so store 0.9 and obtain 0.09. The script’s `refit(W,U,X,[1])` solves this independently by least squares. Check that the remaining output error is orthogonal to the free input rows. This optimum assumes unrestricted real replacements, a frozen dense remainder and this calibration set. Remeasure after casting. If promoting a column also changes neighboring scales, test that change separately.

## Solve a budget and challenge the result

[Q-Palette, Eq. 1](https://arxiv.org/pdf/2509.20214v2#page=3) formulates quantizer choice as multiple-choice knapsack under an additive surrogate. Make one row per unit with one option per legal precision or exception policy. Include the baseline. Record total bytes per option or incremental bytes against a common base. Charge shared metadata once. Jointly encode coupled options when independently selecting them would double-count savings.

For an **illustrative** unchanged dense body with 1,024 output rows, 32,768 sparse FP16 entries with uint16 column IDs and 1,025 uint32 row offsets cost 135,172 extra bytes. Retaining 64 whole FP16 columns and one uint16 ID each costs 131,200. The columns hold twice as many entries but may miss scattered sensitive values. Compare reconstructed quality under the same cap.

Use `profiles(costs,budget,score)` as a tiny exhaustive oracle for a production allocator. The synthetic three upgrades A, B, C each cost one unit and repair 5, 4, 3 cases respectively. Budget two selects AB under addition, predicting 9. All B repairs overlap A, so AB repairs only 5. AC repairs 8. Optimality for the table does not transfer to the model.

Remeasure jointly selected profiles and feasible single swaps against a uniform baseline. Rescore promotions after large changes. Keep selection data separate from final evaluation. If the ranking reverses, inspect pair interactions before increasing solver precision.

[Core ideas](../core/mixed-precision.md) · [Probe](../checks/mixed_precision.py) · [Paper index](../papers/mixed-precision.md)
