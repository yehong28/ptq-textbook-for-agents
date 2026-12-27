# Vector, residual and additive codebooks

Use for centroid lookup, AQLM code search, VPTQ compensation, QuIP# or codebook refits. Run `python -B checks/vectors.py`. Establish the decoded matrix first, then isolate the encoder and finally replay any refit.

## Decode a known matrix

Use `W[m,d]` and token columns `X[d,n]`. The script’s `decode` uses books `[M,K,g]` and integer codes `[outer,groups,M]`. For each vector add one length-g entry from each of M tables. With horizontal groups, outer = m and groups = d/g. With vertical groups, outer = d and groups = m/g, then transpose the assembled matrix. The fixture is square so a wrong orientation silently passes a shape test. Compare actual entries and run a forward on the identity. Reject negative IDs before lookup. NumPy would wrap them.

Trace a real vector through shifts, masks, group permutation, per-table offsets, normalization, residual gains, padding removal and inverse transforms in the declared order. Check which layers or groups share a table. With B-bit indices, K = 2ᴮ and a single set of dense FP16 tables per matrix, account for `MB/g + 16MKg/(md)` bits per weight before scales and padding. Count only what is actually stored. [QuIP#, §4.2](https://arxiv.org/html/2402.04396v2#S4.SS2) uses a structured E8P code for eight-dimensional vectors. Comparing a raw index with the row number of a learned dense table is inappropriate there. Compare the decoded vector including signs and shifts.

## Isolate the search criterion

- [AQLM, §§3.1–3.3 and Algorithm 1](https://arxiv.org/pdf/2401.06118v4#page=6) sums learned vectors across a row group. Residual clustering initializes the tables. Beam search updates discrete indices and continuous updates fit table values. To isolate search, freeze all scales and books and enumerate the Cartesian product on a tiny group. For target 4 and tables {0,5}, {0,4}, greedy residual lookup returns 5. Joint search can return 4. A narrow beam need not reach the optimum.
- [VPTQ, Algorithm 1, §§3.1 and 3.2.1](https://arxiv.org/pdf/2409.17066v2#page=5) groups vertically, quantizes a column and compensates later columns. A shared positive scalar cost multiplier for one column cannot change its nearest centroid in a fixed table. It can change a centroid fitted across columns. Compare the input at lookup time, after compensation, to locate assignment drift.

**Independent loss oracle.** For one row error e = w − u, H = XXᵀ/n and a proposed change δ to e, the output loss change is `2 δ H eᵀ + δ H δᵀ`. Compute it against the whole current row. The fixture’s isolated change −0.25 becomes +0.15 with correlations restored. Even diagonal H can reverse a horizontal assignment. For target (1,2.5) and candidates (1,1), (3,3), Euclidean losses are 2.25 and 4.25. H = diag(1,4) gives 9 and 5. Check which criterion the encoder claims before flagging either result.

## Replay from the original weights

[Two-pass Trajectory Calibration, Proposition 1 and §4.2](https://arxiv.org/pdf/2612.37417v1#page=4) distinguishes fitting the saved lookup inputs from rerunning the compensation path. Instrument three scores with the same normalization. The following independent counterexample uses scalar vectors to expose the distinction.

For w = (0.90, −0.41), H has unit diagonal and off-diagonal 0.5. Completing the square gives loss `0.75 e₁² + (e₂ + 0.5 e₁)²`. Restrict the codebook to ±s. Round the first entry to s and pass `−0.41 + 0.5(0.90 − s)` to lookup two.

1. A weighted initial magnitude 0.62 yields lookup two at −0.27 and loss 0.1813.
2. Refit s to the two saved magnitudes with weights (0.75,1). This yields 0.54 and frozen score 0.1701.
3. Restore w and rerun with s = 0.54. Lookup two moves to −0.23. Both signs stay fixed, yet actual loss rises to 0.1933.

Reject this update under the stated output objective. In a full run, keep the best decoded candidate by a declared selection score and verify on untouched tokens. Hold table budget, search width, ordering and recovery steps fixed. Report any advantage from subsequent tuning separately.

[Core ideas](../core/vectors.md) · [Probe](../checks/vectors.py) · [Paper index](../papers/vectors.md)
