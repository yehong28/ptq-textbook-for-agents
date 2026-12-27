# Binary and ternary projection of pretrained weights

Use for sign-only PTQ, partially binary weights, ternary thresholding, affine ternary grids or trit planes. Run `python -B checks/binary.py`. The exact baseline takes one group, one nonnegative real scale and a diagonal error metric. It diagnoses projection quality before any compensation or fine-tuning.

## Identify the actual alphabet

For `W[m,d]` and `X[d,n]`, record the scale axis, group boundaries, offset, code convention at zero, salient mask, residual planes and their coefficients. Trace a single group through the real decoder. These methods require different comparisons.

- [PB-LLM, §3.2.1](https://arxiv.org/pdf/2310.00034v2#page=5) assigns higher precision to a salient subset. Separate the PTQ score from recovery after training. Check the budget including retained values and how membership is encoded.
- [BiLLM, Binary Residual Approximation, p. 4](https://arxiv.org/pdf/2402.04291v2#page=4) applies another binary approximation to the residual of salient weights. Verify the second sign plane against the residual after the first scaled plane. Compare masks and scales separately from signs.
- [PT²-LLM, §3.2, Eqs. 4–5](https://arxiv.org/pdf/2510.03267v2#page=4) initializes an asymmetric ternary grid with a row offset μ, then refines the fit. Code zero decodes to μ. In column-token notation, a row-constant offset contributes `μ[:,None] * X.sum(axis=0)` to the projection. A fixed output bias cannot generally replace that term. Test two tokens with different sums.
- [PTQTP, Sections 2.1–2.2](https://arxiv.org/html/2509.16989v3#S2.SS2) sums two scaled ternary planes. For fixed planes it fits the two coefficients together with regularization. Inspect the conditioning of the two-column fit when the planes are nearly identical.

## Check one symmetric scale exactly

**Independent oracle.** Let w be one row segment and h its nonnegative importance weights. Minimize `Σ hᵢ(wᵢ − s cᵢ)²`. Unit h gives weight error. For horizontal groups, using `h = diag(XXᵀ/n)` on their input coordinates gives the diagonal approximation to output error. It discards correlations and interactions with other groups.

Binary c takes values ±1. Choose the sign of w with sign(0) = +1 and set s to the h-weighted mean absolute value. Zero weights still contribute to the denominator. Check that a library sign function does not introduce a third symbol.

Ternary c also permits zero. At fixed positive s, any positive-importance coordinate prefers its sign over zero exactly when |wᵢ| > s/2, with equality allowing either. Thus some optimum uses a prefix sorted by decreasing magnitude. Importance affects the scale, but sorting by hᵢ|wᵢ| can miss the best prefix.

1. Ignore zero importance and zero magnitude. If nothing remains, return zero scale and zero trits.
2. Accumulate `a = Σ hᵢ|wᵢ|` and `b = Σ hᵢ` over each prefix. Its best scale is a/b. Completing the square gives a loss reduction a²/b over the all-zero candidate.
3. Pick the largest reduction, assign signs on that prefix and zero elsewhere. Compare the decoded loss against `brute_loss` on tiny groups. Ties may permit different optimal codes.

## Distinguish a poor threshold from a different objective

For w = (0.1, −0.2, 1, 4), uniform binary loss is 10.0275. Thresholding once at half the binary scale then refitting the kept values yields 4.55. The exact ternary fit retains only 4 and scores 1.05. Increase the importance of the third entry to 16. The best support now includes 1 and 4, with scale 20/17. Compare supports before declaring a search bug.

For two planes, enumerate all nine pairs with `decode_planes`. Scales (3,1) give nine decoded levels, while (1,1) gives five. An illustrative 128-weight group using two bits per trit per plane and two FP16 scales costs 68 bytes, or 4.25 bits per weight. Measure the actual representation. The alphabet size alone cannot establish its stored rate.

Stop applying the single-scale bound once offsets, multiple planes, correlations or updated inputs enter the fit. Evaluate the decoded candidate on held-out tokens beside a matched-budget scalar baseline and report any added recovery separately.

[Core ideas](../core/binary.md) · [Probe](../checks/binary.py) · [Paper index](../papers/binary.md)
