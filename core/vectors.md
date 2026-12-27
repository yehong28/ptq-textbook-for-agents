# Vector and additive codes

Decode an index into a vector. With additive codes, sum one selected vector from each table. A change to a shared entry moves every block using it. Nearest-code distance ignores those other uses and can ignore input correlations.

**First check.** After refitting a table, rerun the assignment and feedback path. An improvement on cached intermediate targets can disappear when an early code changes later targets. Charge the table, indices and scales to the same storage budget.

## Evidence

- [AQLM, §§3.1–3.3, Alg. 1](https://arxiv.org/abs/2401.06118v4) — AQLM sums one learned vector per codebook for each row segment and alternates discrete beam search with continuous codebook updates.
- [QuIP#, §4.2, E8P codebook construction](https://arxiv.org/abs/2402.04396v2) — An E8P code represents eight weights with eight table-index bits, seven sign bits and one shift bit.
- [GPTVQ, §4, GPTVQ paragraph on PDF p. 6, Eqs. 3–4 and Alg. 1](https://arxiv.org/abs/2402.15319v2) — GPTVQ quantizes d columns at a time by assigning each row segment a centroid under a data-aware loss, then combines the d error updates before compensating remaining weights.
- [VPTQ, Alg. 1 and §3.1, PDF pp. 4–5](https://arxiv.org/abs/2409.17066v2) — VPTQ assigns vectors within a single weight column before propagating the resulting error to later columns.
- [Two-pass Trajectory Calibration, §4.1, Proposition 1 and following paragraph](https://arxiv.org/abs/2612.37417v1) — Refitting a grid can guarantee a nonincreasing weighted error on frozen first-pass inputs while a rerun changes those inputs through compensation.

[Implementation](../details/vectors.md) · [Numerical test](../checks/vectors.py) · [More papers](../papers/vectors.md)

Related · [comparing actual storage](mixed-precision.md)
