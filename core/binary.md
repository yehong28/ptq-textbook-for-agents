# Binary and ternary PTQ

A sign selects one of two levels. A ternary code adds a third choice, often zero. For fixed nonzero code vector `q`, the unconstrained least-squares scale is `(w·q)/(q·q)`. Changing the zero set changes the scale that fits the remaining weights.

**First check.** Enumerate the decoded values and charge all planes, masks and scales. Two independently scaled ternary planes can represent more than three values. A count of nonzeros alone cannot establish storage.

**In the code.** [BiLLM](../implementations/traces/BiLLM.md) selects masks on a salience proxy, then fits signs on the current weights. Check how a centered zero is represented, and account for the flags identifying each group.

## Evidence

- [PB-LLM, §§3.2–3.2.1, PDF p. 5](https://arxiv.org/abs/2310.00034v2) — PB-LLM binarizes most weights and retains a selected salient subset at higher precision.
- [BiLLM, PDF p. 4, Binary Residual Approximation, Fig. 4](https://arxiv.org/abs/2402.04291v2) — BiLLM approximates selected salient weights with a binary term plus a second binary approximation of the first term’s residual.
- [PT²-LLM, §3.2, Eqs. 4–5](https://arxiv.org/abs/2510.03267v2) — PT²-LLM initializes its asymmetric ternary grid by subtracting each row mean before ternarizing and restoring that offset at decode.
- [PTQTP, §§2.1–2.2, Eqs. 1–7](https://arxiv.org/abs/2509.16989v3) — PTQTP sums two ternary planes with per-row coefficients and fits the coefficient pair by regularized regression for fixed plane assignments.

[Implementation](../details/binary.md) · [Numerical test](../checks/binary.py) · [More papers](../papers/binary.md)

Related · [several tables or planes per block](vectors.md)
