# Mathematical audit of the PTQ textbook

**Scope.** I checked selected claims in all ten existing long drafts, focusing on statements that affect a loss function, a quantization decision, memory accounting or the interpretation of an evaluation. The original drafts (workspace file `ptq/research_notes/textbook_originals`) are unchanged copies made before editing. The revised drafts preserve the original line numbers. The five short planning notes are outside this audit.

**What passed.** The constrained update in Chapter 4, the basic asymmetric loss expansion in Chapters 10–11, the reported AQLM example in Chapter 12 and the paired sign-flip resolution in Chapter 24 are consistent with the conventions stated below. The fixes concern normalization, conditions for equivalence, and the difference between a mathematical idealization and a concrete evaluator. This was a targeted review. It does not validate every result table, historical claim, proof or reference.

## Reproduce the examples

Run from the directory containing `ptq/` with Python 3 and NumPy. The [test file](check_ptq_math.py) has fixed inputs, uses no model files and imports no cloned repository.

```
python ptq/research_notes/check_ptq_math.py
```

Tests 01–28 passed with NumPy 1.26.4. All numerical examples in this audit are synthetic unless a table is explicitly identified. They demonstrate what can happen under the stated assumptions. Empirical frequency and practical effect sizes need separate experiments.

## Change log

The locators below refer to the current drafts and their corresponding backup files. Paper page numbers count PDF pages, including the first. Source links go to page-marked local text. File aliases follow the [source index](../inbox/source-index.csv).

### [Chapter 4](../textbook/ch04-obs-second-order.md) · stationarity and evidence

- **102, 680.** Repaired the SqueezeLLM source trail. The file named `SqueezeLLM` is QLoRA. [The SqueezeLLM paper](https://arxiv.org/pdf/2306.07629v4) p.5, Eq. 5, lines 523–531 confirms the diagonal Fisher approximation.
- **161, 541.** With inputs $X$ and residual $r=y-wX$, the gradient at $w$ is $-2rX^\top$. A nonzero residual alone is insufficient to infer a nonzero gradient. Put $X=[I_2\ 0]$ and $r=(0,0,2)$. The target changes and the gradient remains zero. See [OBC](https://arxiv.org/pdf/2208.11580v2) p.18, A.8, lines 1429–1440, and [GPTAQ](https://arxiv.org/pdf/2504.02692v3) p.3, Eqs. 5–9, lines 341–396. Test 04 verifies the boundary case.

### [Chapter 5](../textbook/ch05-gptq-lineage.md) · objective versus optimizer

- **13, 39.** Proportional losses require $H\propto I$ when equality up to scale is required for every error. A common minimizer needs less. A positive diagonal $H$ preserves independent nearest rounding on fixed scalar grids. Different output curvature factors can matter whenever rows share a constraint. See [AdaRound](https://arxiv.org/pdf/2004.10568v2) pp.2, 4, lines 198–209 and Eqs. 16–20. Test 02 enumerates two rows under the same correlated inputs.
- **101.** The unnormalized second moment gives a sum of squared linear regression residuals. Calling that a conditional variance would require a normalization and further distributional assumptions.
- **103.** The [local QuIP note](../papers/2307.13304-quip.md) lines 17–18 attributes an identical trace substitution to both average and worst-case rounding losses. For a single row with independent uniform fractional parts, unit-step nearest rounding has expected loss $\operatorname{tr}(H)/12$. Its pointwise worst case can exceed $\operatorname{tr}(H)/4$. Test 02 gives $0.66568>0.5$ with no ties. The counterexample concerns the wording in the note. The underlying QuIP paper was unavailable in the local text collection.
- **143, 151, 153.** The inverse remaining after deleting coordinate $q$ must be embedded into the original coordinates for the displayed product. Orthogonal projection gives an exact change of center with the same feasible set. Relearning a grid can alter that set. The subsequent greedy decisions carry no general guarantee of discrete optimality. See [GPTAQ](https://arxiv.org/pdf/2504.02692v3) pp.3–5, especially Eq. 9 and Lemma 4.1, and [OBC](https://arxiv.org/pdf/2208.11580v2) A.8. Tests 05–06 check the projection and its regularized form.

### [Chapters 7–8](../textbook/ch07-08-outliers-and-equivalent-transforms.md) · ranges and factors of two

- **141.** For positive channel maxima and the exact [SmoothQuant](https://arxiv.org/pdf/2211.10438v7) p.4, Eq. 4, lines 389–407, every $\alpha\in[0,1]$ gives the same product of tensor maxima. On $a=(2,8)$ and $w=(3,1)$, the range pairs at $\alpha=0,1/2,1$ are $(8,1)$, $(\sqrt8,\sqrt8)$ and $(1,8)$. Only the middle choice equalizes the two ranges here. Test 07.
- **183, 185, 187, 189.** Restored the full squared Frobenius objective with $H=XX^\top$. The minimizer of the half-loss is unchanged but its value is halved. With $H_{11}=H_{22}=1$, $H_{12}=0.8$ and a forced move of $-0.44$, the optimal second move is $0.352$. The full error is $0.069696$ and the half-error $0.034848$. [SpQR](https://arxiv.org/pdf/2306.03078v1) p.4, Eqs. 1–2, lines 231–252 has a flattened denominator in the text extraction. The adjustment follows directly from the chapter's definition. Test 03.
- **198.** With the six default OPT modules and a 3.01-bit target, the [OWQ allocation](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py) lines 70–86 gives six protected columns in each attention projection, two in fc1 and six in fc2. The number of selected weights differs from a uniform six-column allocation. See [OWQ](https://arxiv.org/pdf/2306.02272v4) pp.12–13, lines 1920–1950. Test 17.

### [Chapter 9](../textbook/ch09-rotations.md) · attention and rotation updates

- **101.** Restored the per-head attention matrix in the expression involving the value and output weights. Token mixing acts on a different axis from the rotation. [QuaRot](https://arxiv.org/pdf/2404.00456v2) pp.5–6, Eqs. 5–8, lines 303–344.
- **113.** Separated exact orthogonality from the direction of optimization. At $R=I$ with skew $G$, the positive-sign Cayley map in [SpinQuant](https://arxiv.org/pdf/2405.16406v4) pp.5–6, Eqs. 3–4, lines 351–382 has derivative $G$. A linear loss $\langle G,R\rangle$ increases at rate $\|G\|_F^2$. The [optimizer](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py) lines 33–39, 158–171 uses a negative gradient and a transposed parameter. Test 08 gives changes $+0.199501$ and $-0.199501$ at step 0.1. The test's five inner iterations have orthogonality defect about $2.2\times10^{-10}$ in float64.

### [Chapters 10–11](../textbook/ch10-11-learned-rounding-and-blockwise.md) · scalar decisions

- **59, 69.** Fixed the domain of the two-choice representation at saturation. Distinguished a sufficient diagonal condition from a necessary condition for one row. With $H_{12}=0.8$ and unit diagonal, $(0.44,0.42)$ prefers $(1,0)$ on the binary grid, whereas $(0.10,0.08)$ prefers nearest rounding $(0,0)$. A raw second moment can have off-diagonal entries even when centered covariance is diagonal. [AdaRound](https://arxiv.org/pdf/2004.10568v2) pp.2–4, Eqs. 7–10, 13, 19–20. Test 02.
- **94.** The derivative of the annealed penalty is zero at $h=1/2$ for $\beta>1$. Its composition with a clipped sigmoid also has flat regions after saturation. [AdaRound](https://arxiv.org/pdf/2004.10568v2) p.5, Eqs. 23–24. Checked by differentiation of the printed formulas.

### [Chapter 12](../textbook/ch12-vector-quantization.md) · storage and commutation

- **71, 78.** Labeled the input and output dimensions explicitly. [AQLM](https://arxiv.org/pdf/2401.06118v4) p.18, Eq. 10, lines 2590–2606 yields 2.00223214 bits per parameter. Two codebooks with entries $\{0,1\}$ yield four tuples and three distinct sums. Test 09.
- **181, 183.** Replaced the ambiguous commutation of an entire rectangular dictionary with separate $2\times2$ blocks and row-selection masks. [CommVQ](https://arxiv.org/pdf/2506.18879v1) p.5, Eqs. 17–19, lines 504–535 and 559–599. Test 10 obtains the same unscaled score, 2.62, using direct decoding and per-entry caching.

### [Chapters 15–16](../textbook/ch15-16-mixed-precision-and-sensitivity.md) · relative bit allocation

- **153.** For two interior units, the relevant ratio is $(c_u/n_u)/(c_v/n_v)$. Doubling total sensitivity while doubling size leaves the ratio unchanged. With equal sizes, a twofold sensitivity ratio and six bits shared equally in cost give the continuous solution $(2.75,3.25)$. The half-bit statement describes the difference between allocations. [Q-Palette](https://arxiv.org/pdf/2509.20214v2) p.4, Theorem 3.1, lines 334–354. Test 11.

### [Chapter 17](../textbook/ch17-calibration-data.md) · sampling and damping

- **52, 66, 70.** Independence and an unbiased estimate of the deployment second moment suffice for a zero expected gap. Small eigenvalues receive weights proportional to $u_{iq}^2/\lambda_i$. Damping changes the update. Substituting damped eigenvalues throughout the original ratio also changes the denominator. For $H=\mathrm{diag}(1,9)$, $\Sigma=\mathrm{diag}(3,2)$, coordinate $(1,1)/\sqrt2$ in this basis and damping 3, the ratio of deployment to raw calibration loss is 1.611111. The ratio to penalized calibration loss is 0.604167. Test 12.
- **92.** The derivative $-L e^{-L}$ has its most negative value at $L=1$. Its magnitude peaks there. This is a property of the chosen link function.
- **76, verified unchanged.** [FragCal](https://arxiv.org/pdf/2611.11079v1) p.9, Table 8, lines 705–722 gives +3.90% fixed-reference MSE and +0.23 percentage points for GPTQ. Its p.26, Table 28, lines 2967–2981 gives −75.13% for GPTQ's own W3G128 objective. The inputs differ and the latter percentage cannot substitute for the former.

### [Chapters 19–20](../textbook/ch19-20-activation-and-kv-cache.md) · noise and persistent storage

- **106, 114–116.** Specified conditional noise moments and the role of $\|\hat W\|_F$. With $w=0.6$, $\hat w=1$, $x=1.4$ and $\hat x=1$, squared output error is 0.0256. Dropping the cross term gives 0.4736. Test 13. Rechecked the separate ablations in [Atom](https://arxiv.org/pdf/2310.19102v3) p.10, Table 3, lines 1474–1493 and [QUIK](https://arxiv.org/pdf/2310.09259v2) p.13, Table 11, lines 1690–1741.
- **164, 168, 171, 174.** Named the grouping axes explicitly, qualified the finite-context RoPE claim and applied per-entry commutation consistently with Chapter 12. [KIVI](https://arxiv.org/pdf/2402.02750v2) p.12, Algorithm 1 and [CommVQ](https://arxiv.org/pdf/2506.18879v1) p.5, Eq. 19. Test 10.
- **203.** Three bits counts a compressed KIVI-2 scalar with two 16-bit metadata values per group of 32. The live residuals raise the effective rate. With 1,024 tokens, residual length 32, equally sized keys and values and no allocator overhead, the estimate is 3.203125 bits. Test 14 also checks a flush boundary in the [implementation comparison](paper_code_discrepancies.md).
- **322, 330, 582.** The key buffer empties in blocks and the value buffer slides one token at a time. Split the reassembled probabilities by value-buffer length. See [KIVI](https://arxiv.org/pdf/2402.02750v2) p.12, Algorithm 1, lines 1594–1630, and [llama_kivi.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py) lines 121–187 and 193–220.

### [Chapter 24](../textbook/ch24-evaluation.md) · evaluation and uncertainty

- **32, 34, 42, 44.** Distinguished [GPTQ](https://arxiv.org/pdf/2210.17323v2) p.13, A.2.1, lines 1108–1113 from the [released OPT evaluator](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py) lines 127–128 and 217–225. It scores $c-1$ predictions per complete segment. Under a toy loss curve $(4,3,2,1)$ the mean is 2 for the shifted predictions versus 2.5 for all four positions. Protocol differences are plausible explanations for table differences. Matching model names alone cannot establish causation.
- **94, 96, 98.** The displayed variance uses empirical frequencies. For unbiased estimation divide the sum of squared deviations by $n-1$ before dividing by $n$. With ten items and both accuracies 50%, the unpaired variance estimate is 0.05. One discordance each way gives 0.02 paired. Five each way give 0.10. The sign of the covariance matters. Test 15.

## Additional checks and limits

Test 01 supports the new [Chapter 1](../textbook/ch01-quantization-foundations.md). Tests 04–06 support the new [Chapter 6](../textbook/ch06-cross-layer-error.md). Test 16 isolates one mechanism in GPTQ grid refresh. Tests 18–19 check the two-target loss in OmniQuant and strict ranking cutoff in SqueezeLLM. Test 20 gives an example of calibration shift in Chapter 6. Tests 21–22 check its separate fixed-error and discrete counterexamples. Test 23 checks the storage and dot-product examples in Chapter 1. Tests 24–26 cover KVQuant, GuidedQuant and QoQ. Test 27 verifies projection energy and paired-token ordering, and test 28 checks the arithmetic for the GPTAQ order ablation in Chapter 6. All repository observations in the [comparison](paper_code_discrepancies.md) are static readings of local snapshots. No checkpoints, GPU kernels or training jobs were run. To quantify practical impact, prioritize a paired GPTQ group-refresh ablation and a KIVI cache-boundary trace.
