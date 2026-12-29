# Chapter 4. Second-order optimization and Optimal Brain Surgeon

**Notation used throughout.** Weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$ (rows are output channels, columns are input features), calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$, proxy Hessian $H=XX^\top\in\mathbb{R}^{d_{in}\times d_{in}}$, quantizer $Q$, step $\Delta$, bits $b$, quantized weights $\hat W$, error $E=W-\hat W$, layer objective

$$\mathcal{L}(\hat W)=\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top).$$

A single row of $W$ is written $w\in\mathbb{R}^{1\times d_{in}}$, its perturbation $\delta=\hat w-w$. $F$ is the set of still-free (unquantized) coordinates, $H_F$ the corresponding principal submatrix, $e_p$ the $p$-th unit vector.

**Conventions the sources disagree on.** OBC, GPTQ, OWQ, BiLLM and SpQR's Algorithm 1 set $H=2XX^\top$; QuIP uses $H=\mathbb{E}[xx^\top]$; GuidedQuant and the Babai paper store weights transposed ($d_{in}\times d_{out}$, $X\in\mathbb{R}^{n\times d_{in}}$, $H=X^\top X$) [OBC, p.5; GPTQ, p.4; OWQ, Eq. 4 p.3; BiLLM, Alg. 1 p.6; SpQR, Alg. 1 p.7; 2307.13304-quip, §3; GuidedQuant, Sec. 2 p.3; 2507.18553-gptq-babai, Setup]. Everything below is translated into $H=XX^\top$ and the loss $\mathrm{tr}(EHE^\top)$ with no factor $\tfrac12$. The factor of two changes no update and no argmin. It does change printed loss values: OBC prints $w_p^2/[H^{-1}]_{pp}$ with $H=2XX^\top$ [OBC, Eq. 3 p.4], SpQR prints $(w-\mathrm{quant}(w))^2/(2[(XX^\top)^{-1}]_{jj})$ [SpQR, Eq. 2 p.4], and these differ by a factor of four for the same quantity.

**Provenance warning.** The original Optimal Brain Damage and Optimal Brain Surgeon papers are not among the notes. Everything said about them here is as restated by the papers that were read (chiefly OBC and FOEM), or is marked [FROM MEMORY].

---

## 1. Motivation and the fundamental problem

Round-to-nearest (RTN) solves $\min_{\hat W}\|W-\hat W\|_F^2$ on a fixed grid. It is optimal for the wrong objective: it treats each weight's error as if it cost the same and as if errors did not interact. Two facts break that.

First, errors interact. AdaRound's two-weight example makes the point with $H=\begin{bmatrix}1&0.5\\0.5&1\end{bmatrix}$: the cost is $\Delta w_1^2+\Delta w_2^2+\Delta w_1\Delta w_2$, so perturbations of opposite sign are cheaper than RTN's independent choices [AdaRound, Eqs. 7-8 p.2]. Empirically, on the first layer of ResNet18 at 4 bits, 48 of 100 stochastic roundings beat RTN, and the best of 100 reaches 63.06% against RTN's 52.29% [AdaRound, Table 1 p.3 and text p.2].

Second, the right objective is the task loss, and the only cheap handle on it is its local curvature. The whole chapter is about one move, made in 1990 for pruning and reused for quantization: replace the task loss by a quadratic, then solve the constrained quadratic problem exactly for one weight at a time, letting all the other weights move to compensate.

The fundamental problem has three layers of difficulty, and the literature has only fully solved the innermost.

1. **Which quadratic?** The true Hessian of the task loss over all parameters is unobtainable. Every method in this chapter substitutes a proxy. The dominant proxy, $H=XX^\top$ per layer, is not a curvature of the task loss at all unless two strong assumptions hold (§2.4).
2. **Given the quadratic, which discrete point?** Minimizing $\mathrm{tr}(EHE^\top)$ over a grid is an integer least-squares problem. OBC states it is NP-hard for sparsity or quantization constraints [OBC, p.2]; the Babai paper identifies the per-row problem as a closest vector problem with lattice basis $X^\top\mathrm{diag}(s)$ in our orientation [2507.18553-gptq-babai, Thm 1]; GuidedQuant notes that the assignment step is NP-hard to approximate within any constant factor for codebooks of size at least two, citing Arora et al. 1997 [GuidedQuant, p.6].
3. **Given a heuristic for (2), how to run it at scale?** The exact greedy solver costs $O(d_{out}d_{in}^3)$ per layer [OBC, p.4]. Chapter 5 is about removing the factor $\min\{d_{out},d_{in}\}$.

A useful way to hold the chapter together: OBS-style methods are *exact* about (2)-greedy and (3), and *silent* about (1). Most of the contradictory evidence in §9 comes from (1).

---

## 2. Mathematics from first principles

### 2.1 The Taylor expansion and what OBD and OBS do with it

For a loss $L$ over parameters $\theta$ and a perturbation $\delta\theta$,

$$L(\theta+\delta\theta)-L(\theta)=g^\top\delta\theta+\tfrac12\delta\theta^\top\mathcal{H}\,\delta\theta+O(\|\delta\theta\|^3),\qquad g=\nabla L,\ \mathcal{H}=\nabla^2L.$$

This is the expansion FOEM attributes to OBD [FirstOrderError, Eq. 1 p.2] and AdaRound and BRECQ restate with expectations over data [AdaRound, Eqs. 2-6 p.2; BRECQ, Eq. 4 p.2]. Three approximations follow in every descendant:

- **(A1) zero gradient**: the network is at a converged minimum, so $g^\top\delta\theta$ is dropped [AdaRound, pp.2-3; BRECQ, p.2; FirstOrderError, Sec. 3.1].
- **(A2) small perturbation**: cubic terms are dropped. AdaRound states this holds "as long as $\Delta w$ is not too large" [AdaRound, p.2].
- **(A3) a tractable $\mathcal{H}$**.

OBD takes $\mathcal{H}$ diagonal, which gives a per-weight saliency $\tfrac12\mathcal{H}_{kk}\theta_k^2$ and no compensation [FROM MEMORY; the OBD paper is not in the notes]. OBS keeps the full $\mathcal{H}$ and asks: if coordinate $p$ is forced to zero, what is the best simultaneous move of all other coordinates? [FirstOrderError, Eqs. 2-4 pp.2-3; OBC, Eq. 3 p.4.]

### 2.2 The OBS step, derived

Work with a general quadratic $f(\delta)=\delta^\top A\,\delta$ with $A\succ0$ (we will set $A=H$ per row). Force coordinate $p$ of the perturbation to a prescribed value $c$:

$$\min_\delta\ \delta^\top A\,\delta\quad\text{s.t.}\quad e_p^\top\delta=c.$$

Lagrangian $\delta^\top A\delta+\lambda(e_p^\top\delta-c)$. Stationarity gives $2A\delta+\lambda e_p=0$, so $\delta=-\tfrac{\lambda}{2}A^{-1}e_p$. The constraint gives $-\tfrac\lambda2[A^{-1}]_{pp}=c$. Hence

$$\boxed{\ \delta^\star=\frac{c}{[A^{-1}]_{pp}}A^{-1}e_p,\qquad f(\delta^\star)=\frac{c^2}{[A^{-1}]_{pp}}\ }$$

This is the derivation OBC gives for its Eqs. 6-7 [OBC, p.7], and SpQR and GPTQ notes reproduce it with a $\tfrac12$ convention [SpQR, derivation of Eq. 2; GPTQ, Eq. 2 p.4, derivation flagged [FROM MEMORY] in that note].

- **Pruning**: $c=-w_p$. Update $\delta^\star=-\frac{w_p}{[A^{-1}]_{pp}}A^{-1}e_p$, cost $w_p^2/[A^{-1}]_{pp}$.
- **Quantization**: $c=Q(w_p)-w_p$. Update $\delta^\star=-\frac{w_p-Q(w_p)}{[A^{-1}]_{pp}}A^{-1}e_p$, cost $(w_p-Q(w_p))^2/[A^{-1}]_{pp}$.

Pruning is the special case $Q\equiv0$ [OBC, p.7]. That single substitution is the entire content of "OBQ".

**What $1/[A^{-1}]_{pp}$ means.** By the block-inverse formula, $1/[A^{-1}]_{pp}=A_{pp}-A_{p,F'}A_{F'F'}^{-1}A_{F'p}$ with $F'$ the other coordinates: the Schur complement of the rest. With $A=XX^\top$ this is the squared norm of the residual of input feature $p$ (row $p$ of $X$) after linear regression on all other input features. So the cost of a forced error $c$ on weight $p$ is $c^2$ times the energy of $x_p$ that the other inputs *cannot* reproduce. The compensation $\delta^\star$ is the regression itself: the other weights move so that their inputs synthesize $-c\,x_p$ as well as they can. This reading is standard linear algebra and my own gloss, not a statement from a note; the same geometry appears in the Babai paper as projection onto the nearest hyperplane, with $\|\Delta y\|=|\Delta\zeta_j|/\|n_j\|$ for dual basis vector $n_j$ [2507.18553-gptq-babai, Thm 2 and Cor. 3].

Two consequences follow immediately. A weight on a nearly redundant input feature is nearly free to quantize. And compensation is only as good as the collinearity of the calibration activations, which is a property of the data, not of the model.

### 2.3 Group constraints

For an index set $P$ and prescribed $\delta_P=c_P$, the same Lagrangian with a vector multiplier gives

$$\delta^\star=A^{-1}_{:,P}\big([A^{-1}]_{PP}\big)^{-1}c_P,\qquad f(\delta^\star)=c_P^\top\big([A^{-1}]_{PP}\big)^{-1}c_P.$$

With $c_P=-w_P$ this is OBC's block/group OBS formula [OBC, Eq. 5 p.6], and with $c_P=Q(w_P)-w_P$ it is GPTQ's lazy-batch update [GPTQ, Eq. 4 p.5]. OBC's reconstruction formula for a known mask is the same expression; the note records that it is printed without the minus sign on p.6 whereas Eq. 5 has one [OBC, §2.5].

### 2.4 Where the layer quadratic comes from, and what is assumed

For a linear layer $z=Wx$, AdaRound shows

$$\frac{\partial^2L}{\partial W_{ij}\partial W_{mo}}=\frac{\partial^2L}{\partial z_i\partial z_m}x_jx_o,\qquad \mathcal{H}^{(W)}=\mathbb{E}\big[xx^\top\otimes\nabla_z^2L\big]$$

[AdaRound, Eqs. 14-16 p.4]. Reaching $H=XX^\top$ from here takes a ladder of assumptions. Each rung is a separate paper's contribution or target.

| Rung | Curvature model | Assumption added | Source |
|---|---|---|---|
| 0 | full $\mathcal{H}(\theta)$ | A1, A2 only | [AdaRound, Eqs. 2-6] |
| 1 | Gauss-Newton $J^\top\mathcal{H}(z^{(n)})J$ | drop the term with $\nabla_zL$ | [BRECQ, Eqs. 5-6 p.3] |
| 2 | block-diagonal over layers (or CNN blocks) | cross-layer terms vanish | [AdaRound, Eqs. 11-13 p.3; BRECQ, §2.3 p.4] |
| 3 | $\mathbb{E}[xx^\top\otimes\nabla_z^2L]$ | linear layer | [AdaRound, Eq. 16] |
| 4 | per-output-channel blocks $H_j=X\,\mathrm{Diag}\big((\partial\ell/\partial z_j)^2\big)X^\top$ | empirical Fisher for $\nabla^2$; output features independent | [GuidedQuant, Eqs. 4-6 p.4, App. A p.14] |
| 5 | $c_i\,\mathbb{E}[xx^\top]$ per row $i$ | $\nabla_z^2L$ diagonal and constant across samples | [AdaRound, Eqs. 17-20 p.4] |
| 6 | $H=XX^\top$, same for all rows | $c_i$ irrelevant within a row | [OBC, p.5; GPTQ, Eq. 1 p.3] |
| 7 | $\mathrm{diag}(F)$, per-weight | drop all cross-weight terms | SqueezeLLM as described in [GuidedQuant, Eq. 3 p.3] |

Notes on the ladder.

- Rung 5 to 6 is free for per-row solvers: a positive constant $c_i$ does not change the argmin within row $i$ [AdaRound, Eqs. 19-20]. It is *not* free for anything that compares rows (global masks, bit allocation across output channels). This last sentence is my inference.
- Rung 4 specializes to rung 6 when $\partial\ell/\partial Z\propto\mathbf{1}$, and to rung 7 when off-diagonals inside each block are dropped [GuidedQuant, p.4].
- BRECQ's Theorem 3.1 says the rung-1 quadratic equals the output-space quadratic, $\Delta\theta^\top\bar{\mathcal{H}}\Delta\theta\approx\mathbb{E}[\Delta z^{(n)\top}\mathcal{H}(z^{(n)})\Delta z^{(n)}]$, using a first-order linearization $\Delta z^{(n)}\approx J\Delta\theta$ [BRECQ, Eq. 7 p.3, App. A p.12]. That linearization is a second small-perturbation assumption stacked on A2, in the regime (2 bits) where BRECQ argues A2-style reasoning fails for layer-wise methods; the BRECQ note records that the paper does not discuss this [BRECQ, §2.2].
- SqueezeLLM uses a diagonal Fisher approximation [SqueezeLLM, Eq. 5 p.5]. The local [SqueezeLLM paper](https://arxiv.org/pdf/2306.07629v4) and [its note](../papers/OutlierSuppressionPlus.md) are stored under the alias `OutlierSuppressionPlus`. The file named `SqueezeLLM.md` covers QLoRA.

**The layer objective is exactly quadratic.** Independently of the ladder, once one *decides* to minimize $\|WX-\hat WX\|_F^2$, the OBS assumptions hold with no approximation: the objective is $\sum_i e_iHe_i^\top$ over rows $e_i$ of $E$, it is quadratic, its minimum is $0$ at $\hat W=W$, and its gradient there vanishes. Rows share the same $H$ and do not interact [OBC, p.4-5; OWQ, Eqs. 8-10 p.10]. So iterated OBS on the layer objective is an exact greedy solver of the proxy, not an approximate solver [OBC, p.4]. The approximation has been moved entirely into the choice of proxy. The OWQ note makes the same remark: the "trained to a local minimum" argument that OWQ invokes is unnecessary for a layer-wise reconstruction loss [OWQ, reader's remark after Eq. 10].

### 2.5 Removing a coordinate from the inverse

After coordinate $p$ is fixed, the remaining problem has Hessian $H_F$ with $F$ the free set. One needs $(H_F)^{-1}$, and $(H_F)^{-1}\neq(H^{-1})_F$ [OBC, p.5]. Let $G=H^{-1}$ and order coordinates as $(F,p)$. The block-inverse identity applied to $G$ gives $(G^{-1})_{FF}=\big(G_{FF}-G_{Fp}G_{pp}^{-1}G_{pF}\big)^{-1}$, and $(G^{-1})_{FF}=H_F$. Therefore

$$(H_F)^{-1}=\Big(H^{-1}-\frac{1}{[H^{-1}]_{pp}}H^{-1}_{:,p}H^{-1}_{p,:}\Big)_{F}.$$

This is OBC's Lemma 1 [OBC, Eq. 4 p.5; proof A.1 p.14, by a different route through row/column transformations of $H^{-1}H=I$]. It is one step of Gaussian elimination on $H^{-1}$ and costs $\Theta(d_{in}^2)$. In an implementation the eliminated row and column become zero and are never read again, so nothing is resized [OBC, §2.3].

### 2.6 The whole trajectory in closed form

Iterating §2.2 with §2.5 has a closed form that explains almost everything about fixed-order solvers. The following derivation is mine; its conclusion is QuIP's Theorem 6 and the Babai paper's Theorem 4.

Fix a row and let $e=\hat w-w$ at any stage, with coordinates partitioned into fixed ($Q$) and free ($F$). The free part that minimizes $eHe^\top$ given $e_Q$ is

$$e_F=-e_QH_{QF}H_{FF}^{-1}.\tag{2.1}$$

By induction every OBS step lands exactly on (2.1): the minimizer under constraints on $Q\cup\{q\}$ is reached from the minimizer under constraints on $Q$ by the single-constraint step in the reduced problem with Hessian $H_{FF}$. Two corollaries.

- *The residual output error is what the free inputs cannot express.* $e X=e_Q\big(X_Q-H_{QF}H_{FF}^{-1}X_F\big)$: the quantized columns' error, applied to the component of their inputs orthogonal to the span of the free inputs.
- *Step costs add.* At (2.1) the gradient with respect to free coordinates is zero, so fixing the next coordinate $k$ with rounding error $\eta_k$ (the difference between the *current, compensated* weight and its rounded value) raises the loss by exactly $\eta_k^2/[H_F^{-1}]_{kk}$. For a fixed left-to-right order, $F=\{k,\dots,d_{in}\}$ and $1/[H_F^{-1}]_{kk}=D_{kk}$, the pivots of the factorization $H=(U+I)D(U+I)^\top$ with $U$ strictly upper triangular. Summing over steps and rows,

$$\mathcal{L}=\mathrm{tr}(\eta D\eta^\top),\qquad \eta\in\mathbb{R}^{d_{out}\times d_{in}}\ \text{the matrix of rounding errors actually committed.}\tag{2.2}$$

QuIP derives (2.2) from the linear-feedback form $\hat W=Q(W+(W-\hat W)U)$, proves the feedback choice is optimal among $H$-only feedback matrices, and shows GPTQ's output coincides with it [2307.13304-quip, §3, Thm 1, Thm 6, C.2]. For comparison, plain rounding gives $\mathrm{tr}(\eta H\eta^\top)$.

Equation (2.2) quantifies what compensation buys on the proxy, *if rounding errors stay bounded by $\Delta/2$*:

$$\frac{\mathcal{L}_{\text{feedback}}}{\mathcal{L}_{\text{RTN}}}=\frac{\mathrm{tr}(D)}{\mathrm{tr}(H)}\quad\text{(worst case and average case alike)}$$

with worst case $\frac{d_{out}}4\mathrm{tr}(D)$ and average $\frac{d_{out}}{12}\mathrm{tr}(D)$ for nearest rounding to the integers [2307.13304-quip, Thm 1, Lemma 3]. The Babai paper gives the per-coordinate-scale version, $\le\frac14(T^{-1}s)^\top D(T^{-1}s)$, tight, with expected error exactly one third of the worst case under a uniform prior [2507.18553-gptq-babai, Thm 5, App. D.2].

**The clamp caveat.** Both bounds assume an unbounded grid. On a finite $b$-bit grid the compensated weight can leave the range, $\eta_k$ is then unbounded, and neither bound applies [2307.13304-quip, note on Thm 1; 2507.18553-gptq-babai, "Bound says nothing once clipping occurs"]. QuIP exhibits explicit $(W,H)$ where clamped feedback is asymptotically worse than nearest rounding [2307.13304-quip, §5.2/C.3]. This is the mathematical root of several empirical failures in §5.

**The order caveat.** $\mathrm{tr}(D)$ depends on the pivot order; $\mathrm{tr}(H)$ does not. Finding the best order is NP-hard (the Babai paper cites Rose-Tarjan-Lueker 1976) [2507.18553-gptq-babai, §4.5]. The greedy OBQ rule, $\arg\min_k\eta_k^2/[H_F^{-1}]_{kk}$, picks the coordinate whose nearest hyperplane is closest to the current residual [2507.18553-gptq-babai, Cor. 3]; it is a weight-dependent order and therefore outside the class covered by QuIP's optimality theorem, which requires $U$ to depend on $H$ only [2307.13304-quip, Thm 1].

### 2.7 Damping

All implementations invert $H+\lambda I$. Since $\mathrm{tr}(E(H+\lambda I)E^\top)=\mathrm{tr}(EHE^\top)+\lambda\|E\|_F^2$, damping is exactly a ridge penalty on weight-space error (my observation; trivial algebra). It interpolates between the Hessian-aware solver ($\lambda\to0$) and RTN ($\lambda\to\infty$, where $H^{-1}\to I/\lambda$ has no off-diagonals and the compensation vanishes). Three distinct jobs are being done by one knob:

1. *Invertibility.* $H$ is singular when $n<d_{in}$ or when inputs are dead or linearly dependent [OBC, p.6 and A.9 p.18].
2. *Numerical stability of the downdates* (§5.4).
3. *Regularization toward weight-space fidelity*, which matters when the calibration $H$ is not the deployment $H$. GPTAQ uses 10% damping on ViTs "for improved generalization" against 1% on LLMs [GPTQv2, p.6].

The notes contain no ablation that separates these roles (§12).

### 2.8 First-order terms: three different things with one name

The phrase "the first-order term" is used for three unrelated quantities.

**(i) The task-loss gradient at the pretrained weights.** A1 drops it. None of the notes reports a measurement of its size on calibration data for an LLM.

**(ii) The gradient of a layer proxy whose target has moved.** If the layer is asked to match a target $Y\neq WX$, the dense weights are no longer the minimizer. Write $R=Y-WX$. Then per row, with $r$ the corresponding row of $R$,

$$\|(w+\delta)X-y\|^2=\delta H\delta^\top-2\,\delta Xr^\top+rr^\top,$$

whose gradient at $\delta=0$ is $-2rX^\top$. It vanishes exactly when the residual is orthogonal to the rows of $X$. For invertible $H$, the unconstrained minimizer is $\delta^\star=rX^\top H^{-1}$, i.e. $w+\delta^\star=yX^\top H^{-1}$, ordinary least squares.

- OBC's sequential variant computes $X$ from the compressed prefix, notes that this breaks the zero-gradient assumption, and fixes it by first refitting $W\leftarrow YX^\top(XX^\top)^{-1}$ before running OBQ [OBC, A.8 p.18].
- GPTAQ sets $Y=W\tilde X$ with $\tilde X$ the full-precision model's input, keeps the linear term inside the OBS Lagrangian, and obtains

$$\delta=\frac{\hat w_q-w_q}{[H^{-1}]_{qq}}H^{-1}_{q,:}+rX^\top H^{-1}_{-q}$$

where $H^{-1}_{-q}$ is the downdated inverse [GPTQv2, Eqs. 7-9 p.3, App. A.1 pp.13-14]. The first term is the plain OBS step; the second is the least-squares correction restricted to the remaining free coordinates.

Comparing the two: GPTAQ's second term with the full $H^{-1}$ in place of $H^{-1}_{-q}$ is exactly OBC's refit, applied incrementally. This identification is my inference from the two formulas; neither note states it.

**(iii) The gradient of the layer proxy at the drifted latent weights.** FOEM argues that after earlier columns are compensated the remaining columns are no longer at the optimum, keeps $g\,\delta^\top$ in the Lagrangian, and obtains

$$\delta=-\frac{w_q-\hat w_q-gH^{-1}e_q^\top}{[H^{-1}]_{qq}}H^{-1}_{q,:}-gH^{-1}$$

[FirstOrderError, Eqs. 9-13 pp.3-4]. With $g=\beta(\mathbf{W}-\mathbb{W})H$ ($\mathbf W$ latent, $\mathbb W$ full precision) this collapses to the GPTQ step with the propagated error reduced by $\beta$ times the column's drift, plus a pull of the latent weights back toward full precision by a fraction $\beta$ [FirstOrderError, Eqs. 15-19 p.4].

*An objection, labelled as my own inference and not checked against the FOEM paper or code.* By (2.1), the exactly compensated latent weights are the minimizer of the layer quadratic over the free coordinates, so the gradient of that quadratic with respect to every free coordinate, including the next one to be quantized, is zero. The quantity $(\mathbf W-\mathbb W)H$ is nonzero only on already-fixed coordinates, along which no further move is possible. In exact arithmetic with the reduced inverse the "first-order term" of the layer proxy therefore vanishes identically during OBS/GPTQ. What FOEM adds must act through something else: the use of the full rather than downdated $H^{-1}$ in $gH^{-1}$ (a point the FOEM note already flags as undiscussed [FirstOrderError, reader observations]), the mismatch between the damped inverse and the undamped loss, or simple shrinkage of the compensation. The FOEM note reaches a compatible conclusion from the paper's own data: the derived solution corresponds to $\beta=1$, which resets the latent weights to full precision and is worse than GPTQ, so $\beta$ is acting as an interpolation coefficient [FirstOrderError, reader observations and Table 6 p.7].

---

## 3. Historical development: what each paper added

The ordering is logical; dates are as printed in the notes.

**OBD and OBS (1990s).** Second-order Taylor saliency; OBS adds the compensating update of §2.2. Known here only through later restatements [OBC, Eq. 3 p.4; FirstOrderError, Eqs. 1-4]. OBC's abstract attributes the OBS framework to LeCun et al. 1990 alongside Hassibi and Stork, which the OBC note flags as a loose attribution [OBC, §11 inconsistencies].

**Layer-wise OBS (L-OBS).** Applies OBS per layer but prunes all weights from a single Hessian computation. Known here only as a baseline in OBC, where it is the approximate method that exact recomputation beats [OBC, Table 1 p.9, Fig. 2 p.9].

**AdaRound (ICML 2020).** Contribution to this chapter: the derivation of the layer-wise MSE objective from the task-loss Taylor expansion (§2.4, rungs 2-5), i.e. the first explicit statement of *what must be assumed* for $\mathbb{E}[xx^\top]$ to be a curvature. Solves the resulting QUBO by a continuous relaxation, not by OBS. Also introduces asymmetric reconstruction: match the full-precision output $f_a(Wx)$ from the quantized-path input $\hat x$ [AdaRound, Eqs. 11-25 pp.3-5].

**BRECQ (ICLR 2021).** Argues the layer-diagonal Hessian fails at 2 bits; moves to rung 1/2 with CNN blocks as the unit and replaces $\nabla_z^2L=cI$ by a diagonal Fisher of pre-activations, $\mathrm{diag}((\partial L/\partial z)^2)$ [BRECQ, Eqs. 5-10 pp.3-5]. Explicitly disclaims that theory selects the block: "The choice of block-wise optimization comes from our experiments" [BRECQ, p.5].

**OBC (NeurIPS 2022).** The pivot of this chapter. Four ideas: (a) the layer quadratic is exactly quadratic so OBS is exact on it; (b) rows decouple, so the Hessian is $d_{in}\times d_{in}$, not $d_{out}d_{in}\times d_{out}d_{in}$; (c) Lemma 1 turns each step into $\Theta(d_{in}^2)$; (d) replacing the constraint target gives OBQ, unifying pruning and quantization [OBC, pp.4-7]. No LLM experiments; the largest language model is BERT-base [OBC, relevance note].

**GPTQ (ICLR 2023).** One shared column order for all rows, lazy batched updates, Cholesky precomputation of the needed rows of the inverse sequence [GPTQ, pp.4-5]. This removes the per-row inverse and is the subject of Chapter 5. For this chapter the relevant claim is negative: greedy order is "not needed" [GPTQ, p.4].

**OBS as a saliency score (2023-2025).** A line of papers reuses $\eta^2/[H_F^{-1}]_{kk}$ not to compensate but to decide *what to protect*: SpQR keeps unstructured high-sensitivity weights in 16 bits using the dynamic (already-compensated) sensitivity [SpQR, Eqs. 1-2 p.4, Sec. 4.1 p.6]; OWQ keeps whole columns ranked by $H_{jj}\|\Delta W_{:,j}\|^2$ [OWQ, Eq. 6 p.4]; BiLLM ranks by $w^2/[H^{-1}]_{ii}^2$ [BiLLM, Eq. 3 p.4]; BAQ allocates bits per column by reverse water-filling on $c_{ij}\propto1/[H_F^{-1}]$ [BAQ, Eqs. 2-6 pp.3-4].

**QuIP (NeurIPS 2023).** Proves the fixed-order OBS/GPTQ recursion is LDL-based linear feedback, optimal among $H$-only feedbacks, with loss $\mathrm{tr}(\eta D\eta^\top)$; shows no spectral bound separates it from RTN without incoherence [2307.13304-quip, Thms 1, 4, 6]. Note read coverage: main text and most of the supplement, but not the proofs supplement.

**GuidedQuant (ICML 2025).** Rung 4: replace $H$ by $X\,\mathrm{Diag}(s)X^\top$ with $s$ the squared end-loss gradients of the layer outputs, averaged over groups of output channels to make storage feasible; plug-in for any layer-wise solver [GuidedQuant, Eqs. 4-7 pp.4-5].

**GPTAQ (ICML 2025; the PDF titled GPTQv2 on disk).** Type-(ii) first-order term: asymmetric target $W\tilde X$ inside OBS [GPTQv2, Sec. 4].

**FOEM (arXiv 2025, AAAI 2026 formatting).** Type-(iii) first-order term with empirical $\beta$ [FirstOrderError].

**GPTQ as Babai (arXiv 2025).** The fixed-order recursion run back-to-front is Babai's nearest-plane algorithm without basis reduction; OBS propagation is the projection step; an extra GPTQ-style correction after a Babai step changes nothing [2507.18553-gptq-babai, Thms 2, 4, App. C.4]. Read coverage excludes parts of App. E.

---

## 4. Algorithms in consistent pseudocode

All routines act on one layer. `Hinv` denotes the current inverse of the free-set Hessian, stored full-size with eliminated rows/columns zeroed. `q(.)` is the fixed quantizer for that row.

### 4.1 ExactOBS pruning, one row [OBC, Alg. 1 p.5]

```
input: row w (1 x d_in), Hinv = (X X^T + lam I)^-1, number to prune k
F = {1..d_in};  trace = []
for t = 1..k:
    p    = argmin_{p in F}  w[p]^2 / Hinv[p,p]
    loss = w[p]^2 / Hinv[p,p];  trace.append((p, loss))
    w    = w - (w[p] / Hinv[p,p]) * Hinv[p,:]          # sets w[p] = 0, compensates the rest
    Hinv = Hinv - Hinv[:,p] Hinv[p,:] / Hinv[p,p]       # Lemma 1; row/col p become zero
    F    = F \ {p}
return w, trace
```

### 4.2 OBQ, one row [OBC, Alg. 3 p.15]

```
F = {1..d_in}
while F nonempty:
    if exists p in F with |q(w[p]) - w[p]| > Delta/2:   # outlier heuristic, OBC p.7
        take that p
    else:
        p = argmin_{p in F} (q(w[p]) - w[p])^2 / Hinv[p,p]
    c    = w[p] - q(w[p])
    w    = w - (c / Hinv[p,p]) * Hinv[p,:]              # sets w[p] = q(w[p])
    Hinv = Hinv - Hinv[:,p] Hinv[p,:] / Hinv[p,p]
    F    = F \ {p}
```

Each row carries its own `Hinv`, because the elimination order differs per row. This is the origin of the $d_{out}\cdot d_{in}^3$ cost [OBC, §9].

### 4.3 Global mask across rows [OBC, Alg. 2 p.14]

```
for each row i: (order_i, loss_i) = trace of 4.1 run to completion
heap = {(loss_i[1], i, 1) for all i}
repeat K times: pop smallest (l, i, j); count_i = j; push (loss_i[j+1], i, j+1)
for each row i: prune the first count_i entries of order_i, then reconstruct
    either by the group formula  delta = -Hinv0[:,M] (Hinv0[M,M])^-1 w[M]     ("less memory")
    or by reloading the stored trajectory                                      ("less compute")
```

Valid because rows do not interact, so a row's final weights depend only on how many of its weights were pruned [OBC, p.6]. Taking the $K$ smallest losses overall gives essentially the same result because per-row losses generally increase monotonically [OBC, §3].

### 4.4 Sequential OBQ with refit [OBC, A.8 p.18]

```
X  = inputs to this layer from the already-compressed prefix
Y  = W X_dense-or-target outputs to be matched
W  = Y X^T (X X^T + lam I)^-1        # closed-form regression; restores zero gradient
run 4.2 on every row of W with H = X X^T
```

### 4.5 Fixed-order solver (pointer to Chapter 5) [GPTQ, Alg. 1 p.5]

```
T = Cholesky((X X^T + lam I)^-1)^T          # upper triangular
for j = 1..d_in (in blocks of B):            # same order for every row
    Qcol   = q(W[:, j])
    Err    = (W[:, j] - Qcol) / T[j, j]
    W[:, j:] -= Err * T[j, j:]               # lazily batched in practice
```

The loop body is §2.2 applied to all rows at once; $T_{j,j:}/T_{jj}$ is row $j$ of the downdated inverse, normalized.

### 4.6 Changing the Hessian: GuidedQuant [GuidedQuant, Alg. 1 p.5]

```
one backward pass of the end loss over the calibration set:
    s_k[token] = mean_{j in J_k} (d loss / d z_j[token])^2    for each group J_k of output channels
for each group k:
    H_k = X Diag(s_k) X^T
    W_hat[J_k, :] = LayerSolver(H_k, W[J_k, :])               # any of 4.2, 4.5, ...
```

### 4.7 Changing the target: GPTAQ correction [GPTQv2, Alg. 1 p.5]

```
dXXT = (X_fp - X) X^T
L    = InverseCholesky(X X^T + lam I)
P    = ((dXXT @ L) * StrictUpperMask) @ L^T                   # Theorem 4.2
in the loop of 4.5, after the usual update for column j:
    W[:, j+1:] += W[:, j] * P[j, j+1:]                        # residual correction
```

### 4.8 Shrinking the compensation: FOEM [FirstOrderError, Alg. 1 p.3]

```
in the loop of 4.5:
    Err      = ((W[:, j] - Qcol) - beta * (W[:, j] - W_fp[:, j])) / T[j, j]
    W[:, j:] = W[:, j:] - Err * T[j, j:] - beta * (W[:, j:] - W_fp[:, j:])
```

The FOEM note warns that the extracted Algorithm 1 indexes the pull-back term by column $j$ only, while Eq. 19 applies it to the remaining columns; the slice above follows Eq. 19 and is that note's reconstruction, to be checked against the released code [FirstOrderError, Algorithm caveat].

---

## 5. Why each approach works or fails

### 5.1 Why compensation works at all

By (2.2) the gain over RTN on the proxy is $\mathrm{tr}(D)/\mathrm{tr}(H)$, which is small exactly when input features are mutually predictable. QuIP measures $\mathrm{tr}(D)/\mathrm{tr}(H)$ of 0.540, 0.445, 0.399, 0.384 on OPT-125m to OPT-2.7b, with the approximate fractional rank of $H$ (eigenvalues above 1% of the maximum) falling from 0.112 to 0.019 [2307.13304-quip, Table 6]. So even with strongly low-rank activations, the idealized proxy gain is a factor of roughly two to three, not orders of magnitude. QuIP's Lemma 2 bounds the gain by $\mu^2k/n$ for rank-$k$, $\mu$-incoherent $H$, and Theorem 4 shows that without incoherence no bound in terms of the spectrum alone can separate feedback from RTN (the worst case is diagonal $H$) [2307.13304-quip, Lemma 2, Thm 4].

The far larger end-to-end gaps in §6 (RTN collapsing to perplexities of $10^3$ while compensated methods stay near baseline) cannot come from a factor-of-two proxy gain alone. My reading: at those operating points RTN is in a regime where the model's response is far from locally quadratic, so a modest reduction in layer error moves the model back across a cliff. The notes contain no direct test of this.

### 5.2 Why exact greedy order helps for pruning and little for quantization

For pruning, $c=-w_p$ ranges over the whole weight distribution, so the order (the mask) is the decision. For quantization on an unclipped grid, $|c|\le\Delta/2$ for every coordinate, so order only modulates $D$. OBC says as much: the selection metric changes only the order, and the gain comes from the updates changing what later weights round to [OBC, p.7]. GPTQ's stated reason greedy order may even hurt: weights with large individual error are quantized late, when few free weights remain to absorb them [GPTQ, p.4]. This is the same failure OBC patches with its outlier heuristic (any weight whose error exceeds $\Delta/2$ is quantized immediately) [OBC, p.7].

The evidence that order is nearly irrelevant is weaker than the claim. GPTQ gives no table isolating greedy versus fixed order; the only data are OBQ versus GPTQ end results [GPTQ, note on Step 1], where OBQ's vision-tuned heuristics are a confound that GPTQ's authors themselves raise [GPTQ, p.6]. Against it, the Babai paper shows order changes $\mathrm{tr}(D)$ by up to about 37% on some layers and almost not at all on others (§6.4).

### 5.3 Why single-shot and gradient-based alternatives lose

- *One Hessian, many removals (L-OBS).* The inverse is not downdated, so every removal after the first uses stale curvature; exact recomputation is much better [OBC, Table 1, Fig. 2].
- *Prune then re-fit once (AdaPrune).* A single mask-then-regress step is far from the one-at-a-time limit; iterating it 16 times approaches but does not reach ExactOBS at comparable runtime [OBC, Table 8 p.17].
- *Generic QUBO solver.* qbsolv on the rung-2 QUBO is worse than RTN (41.98 vs 52.29) on ResNet18's first layer; good solutions live near RTN and a solver not initialized there does not find them [AdaRound, Table 10 p.11, App. A].
- *Stochastic rounding inside feedback.* Worse than nearest everywhere, catastrophically at 2 bits [2307.13304-quip, Table 15]. Consistent with theory: same worst case, average constant 6 instead of 12 [2307.13304-quip, Thm 1].

### 5.4 Numerical failure

Repeated rank-one downdates accumulate error; $H_F^{-1}$ can become indefinite and produce arbitrarily bad layers. GPTQ reports this happens almost certainly for at least a few layers in models above a few billion parameters, that damping at 1% of the mean diagonal suffices only for small models, and that precomputing the needed rows by Cholesky fixes it [GPTQ, p.5]. It remains a live failure mode under distribution shift: FragCal reports GPTQ on Mistral-7B at W3 falling back to RTN on 11-91% of layer-modules per seed with Pile calibration and 71-91% with its task-mixed calibration, with damping 0.05 raised in 0.01 increments, and Cholesky offloaded to CPU on one backend because of NaNs [FragCal, Table 30 footnote p.27; App. F.2 p.22; p.22 XPU workarounds]. Dead input units are a second source: OBC lists them as a cause of singular $H$ [OBC, p.6], and GPTQ's footnote attributes the OPT-66B anomaly to a significant fraction of dead units in early layers, a hypothesis offered without supporting data [GPTQ, footnote 2 p.7 and note].

### 5.5 Clamping

Compensation pushes later weights around; on a finite grid some leave the range. Then (2.2) holds with large $\eta$ and the method can be worse than RTN. Evidence: QuIP's counterexample [2307.13304-quip, C.3]; BiLLM's observation that GPTQ on a plain 1-bit grid is as bad as or worse than RTN on LLaMA-7B (267001.72 vs 168388.00 perplexity) [BiLLM, Table 3]; the Babai paper's result that an unclipped entropy-coded RTN (HRTN) beats clipped GPTQ at 3-4 bits, and that enlarging scales to avoid clipping is itself counterproductive because the bound scales with $s^2$ [2507.18553-gptq-babai, Table 3, §5]. QuIP's ablations point the same way: the large 3-bit improvement comes from the range rule rather than from the rounding algorithm [2307.13304-quip, Table 3 and "Things to carry"].

### 5.6 Proxy mismatch

When the proxy is wrong, solving it better can hurt. §9 collects the evidence. The cleanest single datum: QuIP's normalized proxy loss ranks LDLQ about equal to greedy coordinate descent at 2 bits, yet end-to-end greedy collapses (4817 perplexity on OPT-30b) while OPTQ gives 71.7 [2307.13304-quip, Table 14 and "Things to carry"].

---

## 6. Empirical evidence compared across papers

Cross-paper numbers are not like-for-like. Models, calibration sets, grids (per-channel vs group-128, symmetric vs asymmetric, MSE vs min-max range), context lengths and even which layers are quantized differ. Each table states its setting; comparisons are valid within a table only unless noted.

### 6.1 Exact greedy OBQ against learned-rounding methods (CNNs)

ImageNet top-1, asymmetric per-channel weights, all layers; baselines rerun by the OBC authors [OBC, Table 4 p.9; Table 10 p.18].

| Method | Sequential? | RN18 4b | RN18 3b | RN18 2b | RN50 4b | RN50 3b | RN50 2b |
|---|---|---|---|---|---|---|---|
| Dense | | 69.76 | | | 76.13 | | |
| AdaRound | yes | 69.34 | 68.37 | 63.37 | 75.84 | 75.14 | 71.58 |
| AdaQuant | yes | 68.12 | 59.21 | 00.10 | 74.68 | 64.98 | 00.10 |
| BRECQ | yes (block) | 69.37 | 68.47 | 64.70 | 75.88 | 75.32 | 72.41 |
| OBQ + BN tuning | no | 69.56 | 68.69 | 64.04 | 75.72 | 75.24 | 70.71 |
| OBQ sequential | yes | 69.56 | 68.68 | 64.93 | n/a | n/a | n/a |

Reading: an exact solver of the *independent* layer proxy matches block-wise learned rounding at 4 and 3 bits and loses at 2 bits; making it sequential recovers the 2-bit gap on ResNet18 and changes nothing at 3-4 bits. No sequential ResNet50 number exists [OBC, §6].

Raw independent quantization without statistics correction, symmetric per-channel [OBC, Table 9 p.18]:

| Method | RN18 4b / 3b / 2b | RN34 4b / 3b / 2b | RN50 4b / 3b / 2b |
|---|---|---|---|
| BitSplit | 67.58 / 59.25 / 07.36 | 71.63 / 64.91 / 26.62 | 74.94 / 71.76 / 07.31 |
| AdaQuant | 65.45 / 49.29 / 00.87 | 69.49 / 56.10 / 00.84 | 72.79 / 53.06 / 00.13 |
| OBQ | 69.18 / 67.14 / 48.34 | 72.85 / 71.01 / 51.62 | 75.50 / 73.61 / 46.33 |

Tables 4 and 9 differ in both grid and correction, so the 2-bit jump from 48.34 to 64.04 (RN18) cannot be attributed to statistics correction alone [OBC, §6].

### 6.2 What the proxy costs: the approximation ladder measured

AdaRound, ResNet18, 4-bit weights [AdaRound, Table 2 p.6; Table 4 p.7]:

| Objective | First layer only | All layers |
|---|---|---|
| Nearest | 52.29 | 23.99 |
| Rung-2 task-loss Hessian QUBO | 68.62 ± 0.17 | N/A (infeasible) |
| Local MSE (rung 5) | 69.39 ± 0.04 | 65.83 ± 0.14 |
| Continuous relaxation | 69.58 ± 0.03 | 66.56 ± 0.12 |
| + asymmetric reconstruction | | 68.37 ± 0.07 |
| + through ReLU | | 68.60 ± 0.09 |

The cheaper proxy scores *higher* than the task-loss Hessian objective on the first layer. Both QUBOs were solved by the cross-entropy method, so solver quality is confounded with objective quality [AdaRound, note under Table 2].

BRECQ, reconstruction unit at 2-bit weights [BRECQ, Table 1 p.6]:

| Model | Layer | Block | Stage | Net |
|---|---|---|---|---|
| ResNet-18 | 65.19 | 66.39 | 66.01 | 54.15 |
| MobileNetV2 | 52.13 | 59.67 | 54.23 | 40.76 |

The theoretically most complete curvature model (network output) is the worst, by a wide margin. BRECQ's explanation is overfitting to about 1024 calibration samples; no calibration-versus-held-out loss curves are shown [BRECQ, p.4 and §5].

### 6.3 Exact OBS against cheaper pruning heuristics

Unstructured pruning at 2x / 3x / 4x FLOP reduction [OBC, Table 1 p.9]:

| Method | RN50 (76.13) | YOLOv5l (66.97) | BERT (88.53 F1) |
|---|---|---|---|
| GMP | 74.86 / 71.44 / 64.84 | 65.83 / 62.30 / 55.09 | 65.64 / 12.52 / 09.23 |
| L-OBS | 75.48 / 73.73 / 71.24 | 66.21 / 64.47 / 61.15 | 77.67 / 3.62 / 6.63 |
| AdaPrune | 75.53 / 74.47 / 72.39 | 66.00 / 64.88 / 62.71 | 87.12 / 70.32 / 18.75 |
| ExactOBS | 75.64 / 75.01 / 74.05 | 66.14 / 65.35 / 64.05 | 87.81 / 85.87 / 82.10 |

BERT at uniform 75% sparsity, F1 drop: ExactOBS -7.69; AdaPrune iterated 1x / 2x / 4x / 8x / 16x: -61.54 / -31.67 / -19.73 / -18.16 / -14.89 [OBC, Table 8 p.17].

### 6.4 Greedy order versus fixed order

OBQ against the fixed-order solver on small language models [GPTQ, Table 8 p.13]:

| Method | BERT-base F1 4b | 3b | OPT-125M PPL 4b | 3b |
|---|---|---|---|---|
| baseline | 88.53 | | 27.66 | |
| OBQ | 88.23 | 85.29 | 32.52 | 69.32 |
| GPTQ | 88.18 | 86.02 | 31.12 | 53.85 |

On ImageNet the direction reverses: OBQ 69.56 / 68.69 and 75.72 / 75.24 against GPTQ 69.37 / 67.88 and 75.71 / 74.87 (RN18 and RN50 at 4 / 3 bits) [GPTQ, Table 1 p.7].

Effect of fixed order on $\mathrm{tr}(D)$, Qwen3-8B block 18 [2507.18553-gptq-babai, App. D.3 Table 2]:

| Layer group | back-to-front | act-order (descending $\mathrm{diag}H$) | min-pivot |
|---|---|---|---|
| Q, K, V | 1.169e8 | 7.400e7 | 7.323e7 |
| Gate, Up | 1.181e8 | 6.052e7 | 5.990e7 |
| O | 1.824e8 | 1.786e8 | 1.772e8 |
| Down | 1.323e9 | 1.222e9 | 1.221e9 |

Random order is about equal to natural order; downstream gains of min-pivot over act-order are described by the authors as modest [2507.18553-gptq-babai, App. D.3]. End-to-end, SpQR's ablation on LLaMA-65B at 3.63 bits finds removing act-order moves WikiText2 / C4 / PTB from 3.74 / 5.73 / 7.02 to 3.74 / 5.76 / 7.05 [SpQR, Table 3 p.10]. These are different models and metrics; the consistent message is that a diagonal-based fixed order captures most of what a pivot-aware order offers on the proxy, and little of that shows up in perplexity at 3-4 bits.

### 6.5 Compensation against RTN on the same grid (LLMs)

Each row is a different paper, model, grid and calibration set. Not comparable across rows.

| Source | Model, metric | Setting | RTN | OBS-type | Full precision |
|---|---|---|---|---|---|
| [GPTQ, Table 3 p.7] | OPT-175B, Wiki2 PPL | 4b per-row min-max | 10.54 | 8.37 | 8.34 |
| [GPTQ, Table 3 p.7] | OPT-175B, Wiki2 PPL | 3b | 7.3e3 | 8.68 | 8.34 |
| [GPTQ, Table 4 p.7] | BLOOM-176B, Wiki2 PPL | 4b | 8.37 | 8.21 | 8.11 |
| [2307.13304-quip, Table 2] | OPT-30b, Wiki PPL | 4b / 3b / 2b, no incoherence | 10.77 / 1564.9 / 41547.8 | 9.59 / 10.32 / 71.70 | 9.56 |
| [2307.13304-quip, Table 2] | OPT-30b, Wiki PPL | 4b / 3b / 2b, with incoherence | 9.77 / 9.89 / 12.04 | 9.60 / 9.79 / 11.48 | 9.56 |
| [FirstOrderError, Table 1 p.4] | Llama2-7B, Wiki2 PPL | 4b / 3b, group 128 | 5.72 / 6.92 | 5.61 / 6.38 | 5.48 |
| [2507.18553-gptq-babai, Table 3] | Qwen3-8B, Wiki2 PPL | 4.125 / 3.125 / 2.125 b, group 128, MSE scales, act-order | 10.30 / 16.30 / 2e10 | 10.10 / 12.77 / 57.51 | 9.73 |
| [2507.18553-gptq-babai, Table 3] | Qwen3-8B, Wiki2 PPL | same rates, unclipped + Huffman (HRTN vs HPTQ) | 9.90 / 10.75 / 593 | 9.81 / 10.34 / 13.97 | 9.73 |
| [BiLLM, Table 3] | LLaMA-7B, PPL | plain 1-bit | 168388.00 | 267001.72 | n/a here |

Three patterns survive the heterogeneity. The advantage of compensation grows as bits fall, until the grid itself fails (1 bit). Once weights are preconditioned (incoherence) or unclipped (HRTN), plain rounding recovers most of the gap at 3-4 bits. And an unclipped RTN can beat a clipped OBS-type solver at equal average rate (10.75 vs 12.77 at 3.125 bits), although the Huffman-coded formats are variable-length and not a like-for-like deployment comparison [2507.18553-gptq-babai, observations].

### 6.6 Changing the Hessian

GuidedQuant, Llama-2, WikiText2 / C4 perplexity, context 4096, RedPajama calibration 1024 x 4096 [GuidedQuant, Table 3 p.8; Table 13 p.22]:

| Setting | LNQ with $H=XX^\top$ | + GuidedQuant |
|---|---|---|
| 7B, 2.01 b | 23.31 / 26.71 | 8.83 / 11.15 |
| 7B, 3.03 b | 5.89 / 7.74 | 5.57 / 7.22 |
| 7B, 4.05 b | 5.26 / 6.82 | 5.21 / 6.75 |
| 70B, 2.01 b | 5.23 / 7.31 | 5.04 / 7.04 |
| 70B, 4.03 b | 3.20 / 5.04 | 3.20 / 5.03 |

Number of output-channel groups, 7B at 2 bits, WikiText2: 23.31 (none), 9.00 ($g=1$), 8.82 ($g=2$), 8.83 ($g=4$); at 3-4 bits $g$ changes results by 0.01-0.02 [GuidedQuant, Table 13 p.22]. With $g=1$ the method is a per-token reweighting $X\,\mathrm{Diag}(s)X^\top$ of the ordinary Hessian, so nearly all the gain comes from that reweighting and almost none from per-channel block structure [GuidedQuant, buried findings].

Diagonal Fisher against layer-wise $H$ with a better solver: LNQ alone is worse than SqueezeLLM on Llama-2-7B at 3 bits (5.89 vs 5.74) and 4 bits (5.26 vs 5.23), and on Llama-3-70B at 3 bits (4.57 vs 4.12) and 4 bits (3.05 vs 2.91), while far better at 2 bits (23.31 vs 39.58 on Llama-2-7B) [GuidedQuant, Tables 3 and 10]. So rung 7 can beat rung 6 at moderate bit-widths even when rung 6 has the stronger solver.

After end-to-end fine-tuning (PV-Tuning) the advantage shrinks to 6.78 vs 6.53 at 2 bits and 5.53 vs 5.50 at 3 bits (SqueezeLLM vs LNQ+GuidedQuant, WikiText2, Llama-2-7B) [GuidedQuant, Table 15 p.23].

### 6.7 Changing the target and the first-order term

GPTAQ ablation, LLaMA3-8B, W4A4 on QuaRot, WikiText-2 calibration 128 x 2048 [GPTQv2, Table 5 p.8]:

| Update | Wiki2 PPL | 6-task avg |
|---|---|---|
| none (RTN) | 9.91 | 65.5 |
| OBS term only (GPTQ) | 7.80 | 67.1 |
| residual term only | 7.97 | 69.0 |
| both (GPTAQ) | 7.36 | 69.6 |

Weight-only on QuaRot, GPTQ to GPTAQ, WikiText2 perplexity [GPTQv2, Table 7 p.16]:

| Model | 4-bit | 3-bit | 2-bit |
|---|---|---|---|
| L3-8B | 6.54 to 6.46 | 7.59 to 7.25 | 23.2 to 13.4 |
| L2-7B | 5.60 to 5.54 | 6.08 to 5.86 | 20.7 to 9.02 |
| L2-70B | 3.41 to 3.40 | 3.72 to 3.66 | 5.60 to 5.18 |

Perplexity is evaluated on the corpus family used for calibration in these tables [GPTQv2, limitations]. Part of GPTAQ's headline W4A4 gain is the activation/weight quantization order rather than the residual term (L3-8B: 7.68 under the baseline's order versus 7.36) [GPTQv2, Table 6 p.9].

FOEM, Llama3-8B, 3-bit weight-only (bit-width inferred by the note from matching rows; the caption does not state it), C4 calibration 128 x 2048, three-seed means with no spreads [FirstOrderError, Table 6 p.7]:

| $\beta$ | GPTQ | 0.1 | 0.2 | 0.3 | 0.5 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| Wiki2 PPL | 9.86 | 8.32 | 8.87 | 8.43 | 8.52 | 10.09 | 10.37 |
| 0-shot avg | 64.4 | 65.5 | 65.7 | 65.8 | 64.9 | 61.5 | 61.5 |

The curve is non-monotone at the 0.5 PPL level, which the note reads as a rough noise floor comparable to several headline gaps. Gains over GPTQ are large on Llama3-8B and Llama3.2-3B at 3 bits and nil on Llama2-13B, Mistral-7B and Llama3-70B (5.42 vs 5.42; 6.04 vs 6.03; 5.37 vs 5.36) [FirstOrderError, Tables 1, 3, 5]. In FOEM's reproduction GPTAQ is often no better than GPTQ (Llama3-8B 4-bit 6.61 vs 6.54), with GPTAQ's coefficient taken from its code repository; that is a competitor's reproduction [FirstOrderError, Table 2 and cross-layer section]. GPTAQ and FOEM are never combined.

### 6.8 OBS sensitivity as a selection rule

LLaMA-65B, WikiText2 / C4 / PTB [SpQR, Table 3 p.10; Table 1 p.9]: GPTQ 4-bit 3.83 / 5.80 / 7.07; SpQR 3-bit bilevel statistics with no outliers at 3.63 bits 3.74 / 5.73 / 7.02; SpQR with outliers at 3.90 bits 3.68 / 5.70 / 6.99 (full precision 3.53 / 5.62 / 6.91). Baselines exist only at 4 bits, and it is unclear from the PDF whether they shared SpQR's calibration data [SpQR, calibration section]. SpQR reports that in some cases 1% of weights account for over 75% of total quantization error [SpQR, Sec. 4.1 p.6].

---

## 7. Computational and memory cost

**Complexities** (per layer).

| Method | Time | Memory | Source |
|---|---|---|---|
| Naive OBS on the whole layer | $O(d^4)$, $d=d_{out}d_{in}$ | $d\times d$ Hessian | [OBC, p.4] |
| ExactOBS / OBQ | $O(d_{out}\,d_{in}^3)$ | $\Theta(d_{in}^2)$ per row in flight; $O(d_{out}d_{in}^2)$ CPU if traces are stored | [OBC, pp.4-6] |
| Group OBS, block size $c$ | extra $O(c^2d_{in}^2)$ | | [OBC, Eq. 5 p.6] |
| Fixed-order (Chapter 5) | $O(\max\{d_{out}d_{in}^2,\,d_{in}^3\})$ | one $d_{in}\times d_{in}$ factor | [GPTQ, p.4] |
| GuidedQuant, exact per-channel | $\Theta(n\,d_{in}^2d_{out})$ | $\Theta(d_{in}^2d_{out})$ | [GuidedQuant, Sec. 3.2 pp.4-5] |
| GuidedQuant, $g$ groups | $\Theta(n\,d_{in}^2g)$ + solver | $\Theta(d_{in}^2g)$ | [GuidedQuant, p.5] |
| GPTAQ correction | $O(d_{out}d_{in})$ per step after precomputing $P$ | extra $d_{in}\times d_{in}$ | [GPTQv2, Sec. 4.2, App. C] |
| FOEM correction | a weight difference per column | a second copy of $W$ | [FirstOrderError, Sec. 3.3 and note on memory] |

The ratio of ExactOBS to the fixed-order solver is $\min\{d_{out},d_{in}\}$ [GPTQ, p.4]. For a square $4096\times4096$ projection that is a factor of 4096 (my arithmetic).

**Measured.**

- OBQ on ResNet50 to 4 bits: 65 minutes on one RTX 3090, against AdaRound 55, BRECQ 53, AdaQuant 17, BitSplit 124 [OBC, Table 6]. BERT quantization with ExactOBS: 111 minutes [OBC, Table 7]. About 75% of ResNet50 runtime is in the three 3x3 convolutions of the last block, $d_{in}\approx4500$ after unfolding [OBC, Fig. 4 p.17].
- The fixed-order solver: OPT-175B in 4.2 h and BLOOM-176B in 3.8 h on one A100 80GB; ResNet-scale models in under a minute versus about an hour for OBQ [GPTQ, Table 2 p.7, p.6].
- Learned rounding: AdaRound about 10 minutes for ResNet18 on a GTX 1080 Ti; BRECQ about 20 minutes, 0.4 GPU hours at 4/4 [AdaRound, p.6; BRECQ, p.6 and Table 4]. BRECQ runs 20,000 Adam steps per block.
- GuidedQuant: exact per-channel blocks for Llama-2-7B would need over 110 TB and more than 13,000 GPU hours; with grouping, Hessian caches are 27 GiB ($g=1$) to 106 GiB ($g=4$) for 7B and up to 731 GiB for 70B at $g=2$; gradient caching takes 0.3 h (7B) to 2.7 h (70B, six A100) [GuidedQuant, D.11 p.24; Table 9 p.19].
- GPTAQ: 0.2 to 0.3 h on 7B/8B, 1.8 to 2.7 h on 70B, one A100; storing the full-precision stream for one block costs about 12 GB on LLaMA2-7B [GPTQv2, Table 2 p.7, App. C].
- FOEM: 828.90 s against 825.50 s (GPTQ) and 1112.20 s (GPTAQ) on Llama3-8B [FirstOrderError, Table 8 p.7].

**A structural point about cost.** Because $H$ depends only on inputs, anything accumulated into $H$ is paid once: augmentation is nearly free for OBC, unlike methods that store activations [OBC, A.9]; GuidedQuant caches Hessians once and reuses them across bit-widths [GuidedQuant, pp.5, 19]; OBC builds an entire database of compression levels for about the price of one run with stored traces [OBC, §8]. The price is that such pipelines quantize every layer against full-precision inputs (§8).

---

## 8. Hidden assumptions and implementation tricks

1. **Check stationarity of the dense weights.** The zero-gradient OBS update requires $(Y-WX)X^\top=0$. The choice $Y=WX$ suffices. With a quantized prefix and a full-precision target, check the projected residual. A nonzero projection requires a refit or an explicit linear term (§2.8-ii) [OBC, A.8; GPTQv2, Sec. 4].
2. **Which $X$?** Three conventions coexist. Independent: full-precision inputs, target $WX$ [OBC, p.3; GuidedQuant by inference in the note; VPTQ, p.6 per grep of the note]. Sequential-symmetric: quantized-prefix inputs on both sides, so the layer reproduces its own full-precision weights on a drifted signal [GPTQ, p.6 and note]. Asymmetric: quantized-prefix inputs, full-precision target [AdaRound, Eq. 25; GPTQv2]. Results from the three are not comparable, and the GPTQ note records that the paper does not discuss the distinction.
3. **The grid is fixed before compensation.** Scale and zero point are chosen from the uncompensated weights; compensation then moves weights relative to that grid [GPTQ, p.3 and "hidden assumptions"; AdaRound, p.6-7]. Exceptions: with grouping, GPTQ determines group parameters during the sweep from the current updated weights [GPTQ, p.8]; SpQR fits (and quantizes) the statistics inside the loop so later compensation absorbs their error [SpQR, Sec. 4.1].
4. **Outlier heuristic in OBQ.** Needed with clipping grids; without it, outliers are quantized last with few weights left to compensate [OBC, p.7]. GPTQ's authors suspect it is mistuned for language models [GPTQ, p.6].
5. **Statistics correction.** OBC's independent results rely on batchnorm reset or mean/variance correction after stitching, applied progressively [OBC, p.8, A.4]. The 2-bit numbers depend heavily on it (§6.1).
6. **Calibration augmentation as a rank fix.** Used mainly so that ResNet50's $2048\times2048$ FC Hessian is full rank, which 1024 images cannot provide; its accuracy effect is 0.1-0.2 points [OBC, A.9, Table 11].
7. **Damping values.** 1% of mean diagonal in GPTQ and GPTAQ-LLM, 10% in GPTAQ-ViT, 0.05 with increments in one GPTQModel configuration, unstated in SpQR and BAQ [GPTQ, p.5; GPTQv2, p.6; FragCal, App. F.2; SpQR, hidden assumptions; BAQ, §5 note]. MagR's absolute penalty couples to the unstated normalization of $H$ and hence to calibration size [MagR, hidden assumptions].
8. **Scaling and precision of $H$.** GuidedQuant multiplies gradients by $10^3$ before forming Hessians to avoid underflow, and adds $10^{-7}$ to a diagonal for a least-squares solve [GuidedQuant, pp.5-6]. GPTQ says nothing about normalization or accumulation precision [GPTQ, hidden assumptions].
9. **Labels.** Rungs 1 and 4 need a task loss and a backward pass: BRECQ's Fisher weights and GuidedQuant's $s$ are not label-free in the sense that $XX^\top$ is, and both are computed once at the full-precision point and are stale with respect to upstream quantization [BRECQ, §9 and §12; GuidedQuant, limitations].
10. **Sensitivity scores are order-dependent.** SpQR finds unstructured outliers concentrate in the rightmost columns because of left-to-right compensation, an artefact that disappears under shuffled order [SpQR, App. A p.17, Fig. 6]. BAQ's allocation uses $H_F$ and therefore depends on column order [BAQ, §8 note]. SpQR also points out that a weight can be selected as an outlier not because it is badly quantized but because it is useful as a compensation sink [SpQR, Sec. 4.1 p.6].
11. **Sensitivity definitions are not consistent.** $\eta^2/[H^{-1}]_{jj}$ (OBC, SpQR), $w^2/[H^{-1}]_{ii}^2$ (BiLLM), the Cholesky-factor diagonal in place of $[H^{-1}]_{jj}$ (BiLLM Alg. 2, SliM-LLM), $H_{jj}\|\Delta W_{:,j}\|^2$ (OWQ, off-diagonals ignored) [BiLLM, Eq. 3 and Alg. 2; SliMLLM, hidden assumptions; OWQ, Eq. 6 and limitations].
12. **Baselines are frequently re-implementations.** All 2-bit and most 3-bit baselines in BRECQ, and all baselines in OBC, were rerun by the respective authors [BRECQ, §9; OBC, p.9].

---

## 9. Competing explanations and contradictory evidence

**9.1 Is a lower layer proxy a better model?** Evidence against treating it as monotone:

- Local MSE beats the task-loss Hessian objective on the one layer where both were run [AdaRound, Table 2], with the solver confound noted.
- Network-output reconstruction, the objective Theorem 3.1 identifies with the second-order task loss, is worst in practice [BRECQ, Table 1].
- Greedy coordinate descent matches LDLQ on proxy loss at 2 bits and collapses end-to-end [2307.13304-quip, Table 14].
- GPTQ's own Hessian-weighted loss drops 64-74% when calibrated on a different mixture while accuracy barely moves; a second pass with $10^4$ times lower loss loses accuracy in 15 of 20 cells [FragCal, Tables 28-30 p.26-27; Table 35 p.29]. The first of these compares losses under different $H$ and is therefore not a controlled test of the proxy, as the FragCal note says.
- Fisher-weighted centroids have higher raw reconstruction error and lower perplexity in KV-cache quantization [CoupledQuantization, p.8]. This is activation, not weight, quantization.
- One rejected ICLR 2026 submission was credited by reviewers for showing that lower layer-wise error does not imply lower block-wise error in 1-bit PTQ (reviews only; paper and rebuttal not read) [rejected_papers/00, item 5].

Evidence for: within the OBS family and at fixed proxy, better solvers do generally give better models (§6.3, §6.5), and GPTAQ's and GuidedQuant's gains come from changing the proxy toward the end loss, not from abandoning it.

A reconciliation, offered as my inference: the layer proxy is reliable as a *ranking within a neighbourhood* (same $X$, same grid, comparable perturbation size) and unreliable as a *cardinal quantity across* calibration sets, grids or solvers that move weights very differently.

**9.2 Is greedy order unnecessary?** GPTQ says yes, with the late-outlier argument and Table 8 [GPTQ, p.4, Table 8]. The same table set shows OBQ ahead on ImageNet at 3 bits [GPTQ, Table 1]. The Babai analysis says order matters through $D$ and that the greedy rule has a clean geometric meaning [2507.18553-gptq-babai, §4.5, Cor. 3]. Unresolved, because no experiment holds everything fixed except the order rule at LLM scale.

**9.3 Independent versus sequential.** Prior work held sequential quantization significantly better; OBC finds independent OBQ with statistics correction on par at 4 and 3 bits and calls this surprising [OBC, pp.3, 9]. At 2 bits sequential helps (64.04 to 64.93) [OBC, Table 10], BRECQ remains best on ResNet50 [OBC, Table 4], and GPTAQ's gains grow sharply as bits fall [GPTQv2, Table 7]. These agree on a bit-width-dependent picture; they disagree with any claim that one protocol dominates.

**9.4 Why does compensation help most at 2 bits?** Explanation A (proxy): larger $\eta$ makes the $\mathrm{tr}(D)/\mathrm{tr}(H)$ gain worth more in absolute terms. Explanation B (range): at 2 bits the dominant error is clamping, and methods that help are those that avoid it. QuIP's data favour B: incoherence processing leaves $\mathrm{tr}(D)/\mathrm{tr}(H)$ essentially unchanged (0.534, 0.440, 0.393, 0.375 after processing) yet makes nearest rounding (12.04) nearly as good as LDLQ (11.48) on OPT-30b at 2 bits, where unprocessed OPTQ is 71.70 [2307.13304-quip, Tables 2 and 6]. The Babai paper's HPTQ-versus-GPTQ gap at 2.125 bits (13.97 vs 57.51) is also a no-clipping effect [2507.18553-gptq-babai, Table 3].

**9.5 What is FOEM correcting?** The paper: accumulated first-order deviation [FirstOrderError, Sec. 3.2]. The note: $\beta$ interpolates between GPTQ and undoing compensation, and gains appear where GPTQ's compensation is large, which is equally consistent with a regularizer against over-compensation [FirstOrderError, 2/3/4 bits section]. §2.8 adds an algebraic reason to prefer the second reading. The paper shows no gradient-norm or drift measurement, and no comparison with stronger damping, which by §2.7 is the obvious competing shrinkage.

**9.6 Is the Hessian "predominantly diagonal"?** VPTQ assumes so at initialization, without measurement [VPTQ, p.6 and limitations per note grep]. GuidedQuant asserts strong off-diagonals from Fisher heatmaps of two output channels in block 0 of Llama-2-7B [GuidedQuant, Figs. 3-4 pp.26-27]. Yet the diagonal-Fisher method beats the full layer-wise $H$ at 3-4 bits in GuidedQuant's own tables (§6.6). The $\mathrm{tr}(D)/\mathrm{tr}(H)$ values of 0.38-0.54 [2307.13304-quip, Table 6] are a direct measure that off-diagonal structure is substantial but not overwhelming for $XX^\top$ on OPT.

**9.7 How sensitive is $H$ to calibration data?** FragCal's spot check finds a mean relative Frobenius change of 26.8% (7.0-52.4%) between calibration mixtures, top-eigenvector cosine 0.977 on average but third-eigenvector cosine 0.632 [FragCal, Table 52 p.38]. So the dominant direction of $H$ is stable and the directions OBS compensation relies on for its fine structure are not. A separate note records, in prose only with no numeric values available, that even random punctuation works as GPTQ calibration data at 4 bits [CalibrationOutliers, reader observation; only this line of the note was consulted].

---

## 10. Findings buried in appendices

- **The refit that restores exactness** for sequential OBQ is in an appendix, with the remark that its benefit appears only at 2 bits and that the authors leave a deeper investigation to future work [OBC, A.8 p.18].
- **Augmentation is a rank fix**, not an accuracy lever; at 4 bits the no-augmentation run is marginally higher on both ResNets [OBC, Table 11 p.19].
- **Seed variance is reported only at 4 bits** (69.28 ± 0.07) [OBC, Table 12 p.19]. BRECQ's appendix shows calibration size matters at 2 bits (61.11 to 66.39 from 64 to 1024 images, unsaturated) and not at 4 (70.4 to 70.7) [BRECQ, Fig. 3 p.14].
- **Runtime concentrates in three layers** of ResNet50 [OBC, Fig. 4 p.17].
- **The only OBQ-on-language-model numbers** are in GPTQ's appendix [GPTQ, Table 8 p.13].
- **GPTQ assignments beat coordinate descent at 70B, 2 bits** (4.92 / 6.93 vs 5.04 / 7.04), against the main-text claim that CD "consistently outperforms or matches GPTQ" [GuidedQuant, Table 14 p.22].
- **$g=1$ captures nearly all of GuidedQuant's gain** [GuidedQuant, Table 13 p.22].
- **An off-the-shelf QUBO solver loses to RTN** [AdaRound, App. A, Table 10].
- **For convolutions, AdaRound's curvature constant is per output channel and shared across spatial positions**, a stronger assumption than the fully connected case states [AdaRound, App. B, Eq. 30].
- **Applying a GPTQ-style correction after a Babai step changes nothing** [2507.18553-gptq-babai, App. C.4]; **random order is about as good as natural order** on $\mathrm{tr}(D)$ [2507.18553-gptq-babai, App. D.3].
- **Incoherence processing does not reduce $\mathrm{tr}(D)/\mathrm{tr}(H)$** [2307.13304-quip, Table 6, C.1]; **the random permutation alone** changes mean perplexity by -0.22 / -9.96 / -74.2 at 4 / 3 / 2 bits on OPT-125m, with no theory offered [2307.13304-quip, Table 5].
- **Rightmost-column sensitivity is an ordering artefact** [SpQR, App. A].
- **GPTAQ's only complete 2/3/4-bit sweep** is in its appendix [GPTQv2, Table 7 p.16].
- **OBC's database sparsity grid** is printed with $\delta=0.9$ alongside text implying $\delta=0.1$ [OBC, Eq. 10 p.15 and note].

---

## 11. Failed approaches and rejected submissions

**Within the papers read.**

| Approach | Failure | Source |
|---|---|---|
| Single-Hessian layer OBS (L-OBS) | far behind exact recomputation; BERT F1 3.62 at 3x | [OBC, Table 1] |
| Mask then one-shot refit (AdaPrune) | -61.54 F1 at 75% sparsity; 16 iterations still -14.89 vs -7.69 | [OBC, Table 8] |
| AdaQuant-style free weight optimization at 2 bits | collapses even sequentially (00.10) | [OBC, Table 4]; [BRECQ, Table 2] |
| Generic QUBO solver on the Hessian objective | worse than RTN | [AdaRound, Table 10] |
| Network-wise reconstruction | worst granularity | [BRECQ, Table 1] |
| Bias correction as a substitute for rounding optimization | 38.87 vs 68.60 | [AdaRound, Table 8] |
| Stochastic rounding inside feedback | worse everywhere | [2307.13304-quip, Table 15] |
| Greedy coordinate descent alone at 2 bits | collapses end-to-end despite good proxy loss | [2307.13304-quip, Table 14 and note] |
| Feedback on a clamped grid with adversarial $(W,H)$ | asymptotically worse than RTN | [2307.13304-quip, C.3] |
| Constrained feedback via ADMM (QuIP Thm 7) | guarantees no overflow; not used in practice | [2307.13304-quip, Thm 7] |
| OBS compensation on a plain 1-bit grid | worse than RTN | [BiLLM, Table 3] |
| Enlarging scales to avoid clipping | counterproductive, bound grows as $s^2$ | [2507.18553-gptq-babai, §5] |
| LLL basis reduction before Babai rounding | needs per-channel reduction ($O(c^4)$) and is incompatible with a finite grid | [2507.18553-gptq-babai, App. B] |
| Exact first-order-inclusive update ($\beta=1$) | worse than GPTQ (10.37 vs 9.86) | [FirstOrderError, Table 6] |
| Exact per-channel Fisher blocks | over 110 TB for a 7B model | [GuidedQuant, D.11] |
| Distilled calibration data at 2 bits | 60.94 vs 66.39 with real data | [BRECQ, Fig. 3] |

**Rejected or withdrawn submissions.** For all of these only reviews, meta-reviews and decisions were read; the papers and rebuttals were not, so nothing here judges whether reviewers were right [rejected_papers/00, header; rejected_papers/01, header].

- *CDQuant* (ICLR 2025, reject; scores 5, 5, 6): greedy coordinate descent for the layer proxy. Reviewers' main reasons: 5-10x slower than GPTQ on Gemma-2 27B FFN layers, marginal gains at W4A16, advantage mostly on smaller models [rejected_papers/01, row 1]. The summary's reading is that runtime against GPTQ is the bar for GPTQ-lineage work.
- *QuantEase* (ICLR 2024, reject; 3, 3, 5): coordinate-descent layer-wise PTQ. Faulted on evaluation scope: perplexity only, per-channel only while baselines normally use group 128 [rejected_papers/01, row 3]. Later publication status in that summary is from memory and unverified.
- *DiscQuant* (ICLR 2025, reject; 6, 3, 6, 3): discrepancy-theory rounding. Reasons given: relies on a low-rank gradient covariance assumption, needs full-model optimization, baselines only RTN and GPTQ [rejected_papers/01, row 2].
- *Boost PTQ via Null Space Optimization* (ICLR 2026, reject; 4, 6, 4, 6): push $E$ toward the null space of the input activations via a per-output-channel vector. Reviewers: a per-channel scalar cannot represent a projection, so it does not enforce $EX\approx0$; small gains; heavy dependence on calibration data; several mathematical slips [rejected_papers/00, item 3]. Relevant here because §2.6 shows exact compensation already places the residual in the complement of the free inputs' span; a per-row scalar has far fewer degrees of freedom than that (my comment).
- *OSAQ* (ICLR 2026, reject; 4, 6, 6, 4): reviewers said the "stable Hessian null space" assumption was not quantified [rejected_papers/01, row 10]. Compare §9.7, where FragCal finds non-leading eigenvectors of $H$ unstable across calibration mixtures; I have not read OSAQ, so whether this bears on its assumption is conjecture.
- *Rethinking Output Alignment for 1-bit PTQ* (ICLR 2026, withdrawn; 2, 2, 4, 2): analysis that layer-wise error does not track block-wise error was liked; the method helped only on the last FC layer of each block [rejected_papers/00, item 5].
- *DLLMQuant* (ICLR 2026, reject): a confidence-weighted Hessian for masked-diffusion LLMs; reviewers found it unclear how the Hessian is used when combined with methods that do not use one [rejected_papers/00, item 7].

A recurring reviewer complaint across both batches is broken GPTQ baselines (GPTQ below RTN, or near 0% accuracy at 3 bits) [rejected_papers/00, patterns]. Given §5.4 and §5.5 these are not necessarily bugs: numerical fallback and clamping are both ways a correct implementation can underperform RTN. That is my comment, not the reviewers'.

---

## 12. Open problems

1. **A usable bound for the clamped grid.** Both available guarantees stop where 2-3 bit practice begins [2307.13304-quip, open questions; 2507.18553-gptq-babai, open questions].
2. **Separating proxy reduction from clamp avoidance** in every reported 2-bit gain [2307.13304-quip, open questions].
3. **Order.** A controlled comparison of greedy, act-order, min-pivot and natural order at LLM scale, with identical grids; and whether pivot-aware order matters where act-order does nothing (O and Down layers) [2507.18553-gptq-babai, open questions; GPTQ, open items].
4. **Damping as a hyperparameter with three roles.** No note contains a damping sweep. Whether FOEM is distinguishable from stronger damping or from a partial update is untested [FirstOrderError, limitations].
5. **Is the first-order term of the task loss negligible on calibration data?** Never measured in the notes. GuidedQuant and BRECQ use squared first-order gradients as a curvature proxy, which presupposes they are not zero [GuidedQuant, Eq. 4; BRECQ, Eq. 10]; A1 presupposes they are. Both cannot be exactly right, and the notes do not confront this.
6. **Stale curvature.** Fisher weights and end-loss gradients are computed once at the full-precision point; at 2 bits the perturbation is largest exactly where these methods claim their largest gains [GuidedQuant, limitations; BRECQ, §12]. Recomputing after quantizing earlier layers is untried in the notes.
7. **Combining corrections.** GuidedQuant with sequential propagation, GPTAQ with GuidedQuant, FOEM with GPTAQ: none is reported [GuidedQuant, limitations; FirstOrderError, limitations; GPTQv2, limitations].
8. **Overfitting of compensation.** OBS uses $d_{in}$ free weights per row to cancel error on $n$ calibration tokens; GPTAQ additionally fits a residual. No note reports calibration-versus-held-out layer loss for an OBS-type method. FragCal's eigenvector instability suggests the fine structure being exploited is partly sample-specific (my inference from [FragCal, Table 52]).
9. **Why does sequential help only at low bits?** Raised and left open by OBC [OBC, p.18].
10. **Does the block argument transfer?** BRECQ's claim that off-diagonal curvature mass concentrates within blocks is asserted, never measured, and established only for CNNs [BRECQ, §7 and §12].
11. **Rows are not independent in the true loss.** Rung 5 to 6 discards $c_i$; GuidedQuant restores a sample-dependent version and finds group count nearly irrelevant [GuidedQuant, Table 13]. Whether cross-row terms matter for LLM layers is unmeasured beyond two output channels of one block [GuidedQuant, Figs. 3-4].
12. **Scale-aware basis reduction shared across output channels**, which would make the lattice view constructive rather than descriptive [2507.18553-gptq-babai, open questions].

---

## 13. Sources

Notes used, with read coverage as stated in each note.

| Note | Used for | Read coverage stated in the note |
|---|---|---|
| `OBC.md` | OBS/OBQ derivation, Lemma 1, algorithms, cost, pruning, sequential refit | All 20 pages (main text, references, appendix A.1-A.11); figures via captions only; tables 1-12 clean |
| `GPTQ.md` | fixed-order pointer, OBQ vs GPTQ, numerics, cost | All 16 pages; figures via captions only; Eqs. 2, 3, 5 reconstructed from flattened text; one derivation flagged [FROM MEMORY] |
| `AdaRound.md` | task-loss to layer-MSE derivation, approximation ladder, QUBO solvers | 12/12 pages; figures via captions; Table 6 row labels garbled; equations reconstructed |
| `BRECQ.md` | Gauss-Newton and Fisher, Theorem 3.1, granularity, calibration size | All 16 pages; figures via captions and surviving data labels; Table 6 row labels inferred; some items flagged [FROM MEMORY] |
| `FirstOrderError.md` | FOEM derivation and tables | All 9 pages (no appendix in this version); latent/FP glyphs reconstructed from prose; Algorithm 1 slice is the note's reconstruction |
| `GuidedQuant.md` | Fisher block Hessian, grouping, LNQ, cost | All 27 pages from extracted text; figures via captions; long Tables 8-9 to be treated with some care |
| `SpQR.md` | OBS sensitivity as selection, order artefacts, ablations | All 26 pages from pypdf extraction; figures not viewed; Eqs. 2-4 and parts of Alg. 1 reconstructed; several cells flagged |
| `2307.13304-quip.md` | linear-feedback theory, $\mathrm{tr}(D)$ bounds, incoherence, proxy-loss tables | Full main text; Supplement A, B, C.1-C.8 and start of C.9; **not read**: rest of C.9, Algorithm 5 listing, proofs supplement (read via ar5iv) |
| `2507.18553-gptq-babai.md` | CVP/Babai equivalence, error bound, ordering, HRTN/HPTQ | Full main text plus App. B, C, D, E.1-E.3 and start of E.4; **not read**: rest of E.4, E.5, E.6 |
| `GPTQv2.md` (paper titled GPTAQ) | asymmetric target, residual correction, ablations | All 17 pages from pypdf extraction; figure graphics not read; equations reconstructed |
| `OWQ.md` | column sensitivity, exactness remark | All 13 pages; first 75 lines of the note read for this chapter |
| `BAQ.md` | OBS sensitivity for bit allocation | All 17 pages; first 70 lines of the note read for this chapter |
| `BiLLM.md` | Hessian saliency definition, 1-bit GPTQ vs RTN | Pages 1-20 of 20; plotted figure content not readable; header and grep hits read for this chapter |
| `FragCal.md` | Hessian stability across calibration, GPTQ numerical fallback, local-loss decoupling | All 47 pages from pypdf extraction; figures via captions; header and lines 210-240 plus grep hits read for this chapter |
| `CoupledQuantization.md` | Fisher weighting raising raw error, one sentence | Grep hits only; KV-cache activation quantization, not weight PTQ |
| `SliMLLM.md`, `VPTQ.md`, `MagR.md`, `CalibrationOutliers.md` | single remarks in §8 and §9 | Grep hits only for this chapter; see each note for its own coverage |
| [OutlierSuppressionPlus.md](../papers/OutlierSuppressionPlus.md) | SqueezeLLM diagonal Fisher approximation, also described by GuidedQuant | Eq. 5, p.5 checked in the local paper text |
| `rejected_papers/00-quick-review-summaries.md` | §9.1, §11 | Reviews, meta-reviews and decisions only; papers and rebuttals not read |
| `rejected_papers/01-quick-review-summaries-batch2.md` | §11 | Ratings, first ~450 characters of each review's weaknesses, first ~650 characters of meta-reviews, decisions; papers and rebuttals not read; "later published" claims there are from memory |

Not in the notes and therefore not read: the original OBD and OBS papers, L-OBS, AdaPrune, AdaQuant, BitSplit, SPDY, CDQuant, QuantEase, GPTVQ, QTIP, PV-Tuning. Statements about them are second-hand from the notes above.

Derivations marked as my own (the Schur-complement reading in §2.2, the trajectory closed form in §2.6, the ridge reading of damping in §2.7, the OBC-refit/GPTAQ identification and the objection to FOEM in §2.8, and the reconciliations in §5.1 and §9.1) are not supported by a note and should be checked before being relied on.
