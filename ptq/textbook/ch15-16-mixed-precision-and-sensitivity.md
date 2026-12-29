# Chapters 15-16. Mixed-precision allocation and sensitivity metrics

**Notation.** Weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$ (rows are output channels, columns are input features), calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$, proxy Hessian $H=XX^\top$, quantizer $Q$, step $\Delta$, bits $b$, $\hat W=Q(W)$, error $E=W-\hat W$, layer objective $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. Papers that write $H=2XX^\top$, $H=\tfrac1P\sum x^\top x$, or store $W$ as $d_{in}\times d_{out}$ have been translated; constant factors are noted where they matter.

**Citation convention.** `[Note, locator]` refers to a note file in `ptq/papers/`. Two notes are filed under the wrong name and are cited by content: `[SqueezeLLM†]` is the note `OutlierSuppressionPlus.md` (its PDF was SqueezeLLM), and `[QLoRA†]` is the note `SqueezeLLM.md` (its PDF was QLoRA). `[QUIK]` is the note `LLM-Mixed.md`. `[Rejected-b2]` is `ptq/rejected_papers/01-quick-review-summaries-batch2.md` (reviews only; papers and rebuttals were not read). Statements marked **[inference]** are mine and are not made in any note. Flags `[FROM MEMORY]` are carried over from the notes.

---

## 1. Motivation and the fundamental problem

Every PTQ method in the earlier chapters answers the question "given $b$ bits per weight, how should $W$ be rounded?". This chapter asks the prior question: *who gets the bits?* The budget can be distributed at four granularities, and the literature on LLMs has tried all of them:

| Granularity | Unit that carries its own precision | Representative notes |
|---|---|---|
| element | single weight kept in 16 bit (sparse) | SpQR, SqueezeLLM† |
| column | input-feature column of $W$ kept in FP16 / INT8, or given its own bit-width | OWQ, QUIK, Atom, BAQ |
| group | 128 contiguous columns at $b-1$, $b$ or $b+1$ bits | SliMLLM |
| subspace | rank-$r$ PCA subspace at 8 bit, complement at 4 bit | ResQ |
| layer | one bit-width (or one quantizer from a palette) per linear layer | AMQ, Q-Palette, QUIK (Down-Proj at 8 bit) |

Two facts make the question non-trivial.

First, uniform precision fails abruptly, and it fails in a small part of the model. W4A4 on OPT without any protected columns gives perplexity of order $10^4$ at every size, while protecting 64 columns per layer recovers a usable model [QUIK, Table 10]. On Falcon-40B, removing the protected columns from 8 linear layers moves WikiText-2 perplexity from 5.46 to 10.56 [QUIK, Table 5/13]. Setting only the V and Down projections of the first few blocks to 2 bits is what separates 2-bit collapse from an 11.49-perplexity model on Llama-2-7B [AMQ, Table 3, Table 5]. SpQR reports that "in some cases, 1% of the weights account for over 75% of the total quantization error" [SpQR, Sec. 4.1 p.6].

Second, the three things one needs to solve the allocation problem are each only approximately available:

1. a **sensitivity metric** $s_u$ for each unit $u$ that predicts the end-task damage of quantizing $u$ at $b$ bits;
2. a **composition rule** saying how damage from different units combines (additively, in almost every method);
3. a **cost model** saying what a bit-width assignment costs, in bits and in latency.

The fundamental problem is then

$$\min_{\{b_u\}}\ \mathcal{D}\big(\{b_u\}\big)\quad\text{s.t.}\quad \mathrm{cost}\big(\{b_u\}\big)\le C ,\tag{1.1}$$

and every method in this chapter is a choice of surrogate for $\mathcal D$, of composition rule, and of cost model. The argument of the chapter is that (a) the sensitivity metrics in use are all specialisations of one quadratic form, differing in which interactions they drop; (b) the additive composition rule is the weakest link and is tested only indirectly; and (c) the cost model is where most methods are optimistic, to the point that reviewers have rejected mixed-precision papers on it [Rejected-b2, rows 5 and 14].

---

## 2. Mathematics from first principles

### 2.1 The layer error as a quadratic form over columns

Write $E=[e_{:,1},\dots,e_{:,d_{in}}]$ by columns. Then

$$\mathrm{tr}(EHE^\top)=\sum_{j,k}H_{jk}\,\langle e_{:,j},e_{:,k}\rangle=\underbrace{\sum_j H_{jj}\|e_{:,j}\|^2}_{\text{diagonal}}+\underbrace{\sum_{j\ne k}H_{jk}\langle e_{:,j},e_{:,k}\rangle}_{\text{cross-column}} .\tag{2.1}$$

The objective separates over rows (every output channel shares the same $H$) but not over columns [OWQ, Eq. 4, Eq. 8]. OWQ's "weak column" score is exactly the diagonal part of (2.1),

$$s_j^{\text{OWQ}}=H_{jj}\,\|e_{:,j}\|_2^2 ,\tag{2.2}$$

with the cross-column term discarded [OWQ, Eq. 6 and the note's remark on the off-diagonal terms]. Because $H_{jj}=\sum_t X_{jt}^2$ is the energy of input feature $j$, (2.2) says: a column is sensitive if its input feature is loud *and* its rounding error is large. The second factor matters less than the first: ranking by $H_{jj}$ alone gives 11.25 / 6.76 WikiText-2 perplexity on OPT-6.7B / LLaMA-7B against 11.23 / 6.64 for the full score, while ranking by $\|e_{:,j}\|^2$ alone gives 13.08 / 11.57 [OWQ, Table 7].

### 2.2 Three within-layer sensitivities and how they are ordered

The diagonal score assumes nothing else in the row moves. The OBS family asks instead what the error is if the other weights are allowed to compensate. For row $i$ let $\delta=\hat w_{i,:}-w_{i,:}$ and constrain only entry $j$:

$$\min_{\delta}\ \tfrac12\,\delta^\top H\delta\quad\text{s.t.}\quad e_j^\top\delta=c,\qquad c=Q(w_{ij})-w_{ij}.$$

The Lagrangian $\tfrac12\delta^\top H\delta+\lambda(e_j^\top\delta-c)$ gives $\delta=-\lambda H^{-1}e_j$, the constraint gives $\lambda=-c/[H^{-1}]_{jj}$, so

$$\delta^\star=\frac{c}{[H^{-1}]_{jj}}H^{-1}e_j,\qquad s_{ij}^{\text{OBS}}=\tfrac12\delta^{\star\top}H\delta^\star=\frac{\big(w_{ij}-Q(w_{ij})\big)^2}{2\,[H^{-1}]_{jj}} .\tag{2.3}$$

This is SpQR's sensitivity (its Eq. 2; the derivation above is the reconstruction recorded in the note, not printed in the paper, and the $jj$ subscript in the note is flagged [FROM MEMORY]) [SpQR, Sec. 3.1]. The factor 2 is the $\tfrac12$ convention; SpQR's Algorithm 1 instead sets $H:=2XX^\top$ [SpQR, Alg. 1].

GPTQ does not compensate with all other weights, only with the not-yet-quantized set $F$. The per-weight loss is then $(w_{ij}-Q(w_{ij}))^2/[H_F^{-1}]_{jj}$, where $H_F$ is the Hessian restricted to $F$; this is the quantity BAQ and SpQR's "dynamic sensitivity" use [BAQ, Eq. 1; SpQR, Sec. 3.1], and it equals $(w-Q(w))^2/U_{jj}^2$ with $U$ the Cholesky factor of $H^{-1}$ [ScaleSensitivity, B.1.3 p.44; BAQ, p.8].

**How the three are ordered [inference; standard linear algebra, not stated in the notes].** For any index set $S\ni j$, the block-inverse identity gives

$$\frac{1}{[H_S^{-1}]_{jj}}=H_{jj}-H_{j,S\setminus j}\,H_{S\setminus j,S\setminus j}^{-1}\,H_{S\setminus j,j},$$

the residual energy of feature $j$ after regressing it on the other features in $S$. Enlarging $S$ can only reduce the residual, hence

$$\underbrace{H_{jj}}_{\text{no compensation (OWQ)}}\ \ge\ \underbrace{\frac{1}{[H_F^{-1}]_{jj}}}_{\text{compensation by remaining columns (GPTQ, BAQ)}}\ \ge\ \underbrace{\frac{1}{[H^{-1}]_{jj}}}_{\text{compensation by all columns (OBS, SpQR)}} .\tag{2.4}$$

So the three metrics differ by how much of feature $j$ is linearly predictable from the features allowed to compensate. They coincide when $H$ is diagonal. Two consequences follow. (i) The middle quantity depends on the quantization order, so BAQ's and SpQR's sensitivities are order-dependent, which both notes record [BAQ, Sec. 9; SpQR, Appendix A on rightmost-column outliers disappearing under shuffled order]. (ii) A feature with large $H_{jj}$ can still be cheap if it is nearly a linear combination of other features; the diagonal score over-protects it.

SliM-LLM uses a fourth quantity, the SparseGPT *pruning* salience $\delta_{ij}=w_{ij}^2/[H^{-1}]_{jj}^2$ [SliMLLM, Definition 3.1], which replaces the rounding error by the weight itself and squares the inverse-Hessian diagonal. Its "Theorem 1" reduces this, after dropping damping and all off-diagonals, to $\delta_{ij}\approx(w_{ij}\|x_j\|_2^2)^2$, i.e. again an $H_{jj}$-driven score; the note judges the argument heuristic, since it assumes a diagonal Hessian and that $w_{:,j}$ is not correspondingly small [SliMLLM, Theorem 1 and App. G.1]. The implementation uses the Cholesky diagonal rather than $[H^{-1}]_{jj}$ [SliMLLM, Algorithms 1-2].

### 2.3 Why an unquantized column is worth more than its own error: the error sink

OWQ and QUIK permute the protected columns to the *end* of the GPTQ order so that compensation updates from every quantized column land on columns that are never rounded [OWQ, p.4; QUIK, Sec. 3.2]. The gain can be written in closed form **[inference; my derivation]**. Partition columns into quantized $Q$ and free $F$, fix $E_Q$ and minimise over $E_F$:

$$\min_{E_F}\ \mathrm{tr}\!\left(\begin{bmatrix}E_Q&E_F\end{bmatrix}\begin{bmatrix}H_{QQ}&H_{QF}\\H_{FQ}&H_{FF}\end{bmatrix}\begin{bmatrix}E_Q^\top\\E_F^\top\end{bmatrix}\right)\ \Rightarrow\ E_F^\star=-E_QH_{QF}H_{FF}^{-1},$$

$$\text{residual}=\mathrm{tr}\!\Big(E_Q\big(H_{QQ}-H_{QF}H_{FF}^{-1}H_{FQ}\big)E_Q^\top\Big)=\mathrm{tr}\!\Big(E_Q\big([H^{-1}]_{QQ}\big)^{-1}E_Q^\top\Big).\tag{2.5}$$

Protecting a set $F$ therefore does two things: it removes $F$'s own rounding error, and it replaces $H_{QQ}$ by its Schur complement, shrinking the cost of every remaining error in proportion to how well the quantized features are predicted by the protected ones. This is why the notes observe that a weight "can be chosen as an outlier not because it is itself badly quantized but because GPTQ can use it to compensate for many others" [SpQR, Sec. 4.1], and it is a candidate explanation for W4A4 with 256 FP16 columns matching or beating weight-only W4A16 GPTQ on OPT (11.184 vs 11.43 on 6.7B; 9.662 vs 9.65 on 66B) [QUIK, Table 10]. Neither paper isolates the sink effect from the "remove the loud feature" effect; QUIK has no RTN-plus-outliers ablation [QUIK, Limitations].

### 2.4 End-loss sensitivities: the same quadratic form with a different weight

The layer objective weights every output coordinate equally. Expanding the end loss $\ell$ instead,

$$\ell(\hat W)-\ell(W)\approx -\langle g, E\rangle+\tfrac12\,\mathrm{vec}(E)^\top\nabla^2\ell\ \mathrm{vec}(E),\tag{2.6}$$

and the standard move is to drop the first-order term by "the model is at a minimum" and replace $\nabla^2\ell$ by the empirical Fisher $F=\frac{1}{|D|}\sum_d g_dg_d^\top$ [SqueezeLLM†, Eq. 2-4; GuidedQuant, Eq. 2]. From here the methods differ only in how much of $F$ they keep.

Let $Z=WX\in\mathbb{R}^{d_{out}\times n}$ and $G=\partial\ell/\partial Z$. The chain rule gives $\partial\ell_t/\partial W_{ij}=G_{it}X_{jt}$ for calibration token $t$, so for output row $i$

$$\sum_t\Big(G_{it}\,(e_{i,:}X_{:,t})\Big)^2=e_{i,:}\,H_i\,e_{i,:}^\top,\qquad H_i:=X\,\mathrm{Diag}(G_{i,:})^2X^\top .\tag{2.7}$$

Summing over rows, $\|G\odot(EX)\|_F^2=\sum_i e_{i,:}H_ie_{i,:}^\top$, which is $n$ times a block-diagonal empirical Fisher with one $d_{in}\times d_{in}$ block per output channel [GuidedQuant, Eq. 4-6 and Remark 3.1, translated]. This yields a two-by-two classification:

| | keeps cross-column terms | diagonal only |
|---|---|---|
| **uniform output weight** ($G\equiv1$) | $\mathrm{tr}(EHE^\top)$: GPTQ, SpQR, BAQ | $\sum_jH_{jj}\|e_{:,j}\|^2$: OWQ |
| **loss-gradient output weight** | $\sum_ie_{i,:}H_ie_{i,:}^\top$: GuidedQuant | $\sum_{ij}F_{(ij),(ij)}e_{ij}^2$: SqueezeLLM† |

GuidedQuant states both reductions explicitly: the layer-wise objective is the case $\partial\ell/\partial Z\propto\mathbf 1$, and SqueezeLLM's weighted k-means is the case that drops the off-diagonals inside each block [GuidedQuant, p.4]. Exact $H_i$ for every row is infeasible (over 110 TB for Llama-2-7B [GuidedQuant, D.11]), so rows are averaged in $g$ consecutive groups, $\bar H_k=X\,\mathrm{Diag}\big(\tfrac{1}{|J_k|}\sum_{i\in J_k}G_{i,:}^2\big)X^\top$ [GuidedQuant, Eq. 7]. With $g=1$ this is a per-token reweighting of the ordinary Hessian, $X\,\mathrm{Diag}(s)X^\top$ with $s_t$ the mean squared output gradient at token $t$ [GuidedQuant, note's reading of Eq. 7].

Three caveats are attached to (2.6)-(2.7) in the notes and should travel with every use of them.

- *The first-order term.* SqueezeLLM assumes $g\approx0$ and then builds $F$ from those same gradients [SqueezeLLM†, Hidden assumptions]. GuidedQuant's derivation is first-order per output feature, then squared, "assuming independence of output features" [GuidedQuant, Sec. 3.1]. FOEM argues that even for the layer-wise proxy the gradient is not zero once earlier columns have been compensated, and keeps it: $g(\mathbf W)\approx\beta(\mathbf W-\mathbb W)H$ at the drifted latent weights [FirstOrderError, Eq. 15-19]. The note observes that the exact first-order solution ($\beta=1$) is worse than GPTQ and that $\beta$ acts as an interpolation, so "first-order term" here is the gradient of the layer proxy at a drifted point, not a task-loss gradient [FirstOrderError, reader observations; Table 6].
- *Staleness.* Gradients are computed once at the full-precision point and are not refreshed after upstream layers are quantized [GuidedQuant, Limitations; BRECQ, note on stale Fisher weights; SqueezeLLM†, Cross-layer section].
- *Interactions dropped.* Cross-layer and cross-output-channel terms are ignored by construction [GuidedQuant, p.2].

At layer granularity the same expansion is collapsed to one scalar per layer. Q-Palette adopts the HIGGS linearity surrogate

$$\ell(\{Q(W_l)\})-\ell(\{W_l\})\approx\sum_{l}a_l\,\mathrm{err}_l,\qquad \mathrm{err}_l=\frac{\|Q(W_l)-W_l\|_F^2}{\|W_l\|_F^2},\tag{2.8}$$

with $a_l$ fitted by injecting isotropic Gaussian noise of 16 relative norms into layer $l$ alone and regressing the loss change on the squared norm [Q-Palette, Sec. 2.1, App. E.1]. Note what (2.8) assumes beyond additivity: the damage depends on the error only through its *norm*, which is plausible only if the error is isotropic, i.e. after incoherence processing. A Hessian-trace metric is the classical instance of the same idea; no note in this collection reports a Hessian-trace (HAWQ-style) allocation on an LLM except as SliM-LLM's ILP baseline, whose sensitivity metric and cost model are unspecified [SliMLLM, Table 4 and Hidden assumptions].

### 2.5 The additivity assumption

Let $\delta_l=\mathrm{vec}(E_l)$. The second-order term of (2.6) is

$$\tfrac12\sum_l\delta_l^\top\mathcal H_{ll}\delta_l+\sum_{l<m}\delta_l^\top\mathcal H_{lm}\delta_m .\tag{2.9}$$

Layer-additive sensitivity keeps the first sum. BRECQ criticised exactly this for CNNs, arguing that the cross-layer Hessian "can no longer be ignored" when $\Delta w$ is large, and stored pairwise intra-block sensitivities for 2-bit assignments only, because "4-bit and 8-bit quantization nearly do not drop the final accuracy" [BRECQ, Sec. 2.6, p.6; this is a CNN paper, not LLM evidence].

**When additivity is exact in expectation [inference].** If the errors of different layers are zero-mean and independent, $\mathbb E[\delta_l^\top\mathcal H_{lm}\delta_m]=0$ and (2.9) is additive in expectation whatever $\mathcal H_{lm}$ is. Random-rotation pipelines with RTN-like rounding are close to this regime, which is the setting in which (2.8) is used [Q-Palette, core problem]. Three things break it: (i) at low bits the second-order expansion itself is inaccurate; (ii) sequential pipelines calibrate layer $m$ on the output of quantized layer $l$, so $\delta_m$ is a function of $\delta_l$; (iii) error-compensating quantizers produce errors that are deliberately correlated with $H$. AMQ names (ii) as the reason black-box search is expensive: with AWQ or GPTQ every bit configuration needs its own end-to-end conversion [AMQ, Sec. 3.3].

AMQ's formal statement about replacing the true quantizer by a proxy is a rank-preservation theorem: if $Q_1(x)<Q_1(y)\Rightarrow Q_2(x)<Q_2(y)$ for injective scores, then the Pareto fronts of $(Q_1,S)$ and $(Q_2,S)$ coincide. The proof is two lines (injectivity upgrades the implication to an equivalence; a point dominated under one order is dominated under the other), and the note calls it close to tautological: the empirical burden is whether HQQ rank-preserves AWQ/GPTQ, supported only by a figure on frontier samples of Llama-2-7B with no rank-correlation statistic [AMQ, Sec. 3.3, App. A, Fig. 6].

### 2.6 The rate model and reverse water-filling

To turn a sensitivity into a bit-width one needs distortion as a function of rate. Two models give the same functional form:

- *High-resolution uniform quantizer:* step $\Delta=(w^{\max}-w^{\min})/2^{b}$, error variance $\Delta^2/12$, so the expected loss of a unit is $c\,2^{-2b}$ with $c=(w^{\max}-w^{\min})^2/(12\,[H_F^{-1}]_{jj})$ [BAQ, Eq. 2].
- *Gaussian rate-distortion bound:* $\mathbb E[\mathrm{err}]\ge2^{-2b}$ for a Gaussian source, assumed achieved [Q-Palette, Eq. 2].

With unit $u$ holding $n_u$ weights, sensitivity coefficient $c_u$, and a floor $\eta$:

$$\min_{b_u\ge\eta}\ \sum_uc_u2^{-2b_u}\quad\text{s.t.}\quad\sum_un_ub_u\le B .\tag{2.10}$$

The problem is convex. With multipliers $\lambda\ge0$, $\mu_u\ge0$, stationarity reads $-2\ln2\;c_u2^{-2b_u}+\lambda n_u-\mu_u=0$, and complementary slackness gives

$$b_u^\star=\max\!\Big(\eta,\ \tfrac12\log_2\frac{c_u}{n_u}+C\Big),\qquad C\ \text{chosen so that}\ \sum_un_ub_u^\star=B .\tag{2.11}$$

This is Q-Palette's Theorem 3.1 (units = layers, $c_u=a_l$, $n_u=d_{in}d_{out}$) and BAQ's Eq. 5-6 (units = weights or columns, $n_u=1$, $\eta=0$) [Q-Palette, Theorem 3.1 and App. A; BAQ, Eq. 5-6 and App. A]. The "reverse water-filling" label is the Q-Palette note's own, flagged there as [FROM MEMORY] [Q-Palette, note on Theorem 3.1]. Three properties follow directly.

*Equal marginal loss.* For every unit above the floor, $c_u2^{-2b_u^\star}/n_u$ is the same constant: bits are moved until one more bit buys the same loss reduction per stored bit everywhere [BAQ, Eq. 7].

*Double the sensitivity per parameter and gain half a bit relative to an interior peer.* Above the floor, $b_u^\star-b_v^\star=\tfrac12\log_2[(c_u/n_u)/(c_v/n_v)]$. A 100-fold spread in sensitivity per parameter justifies a spread of about 3.3 bits **[my arithmetic]**. This is why layer-level methods need palettes that extend well above 4 bits for sensitive layers: Q-Palette had to add 7- and 8-bit scalar and 5.5/6-bit vector quantizers for Llama-3.1-70B because of a "broader sensitivity range" [Q-Palette, Fig. 5 caption], and AMQ's $\{2,3,4\}$ palette "cannot give sensitive layers more than 4 bits" [AMQ, Hidden assumptions].

*The gain is the GM/AM ratio.* In the interior case with $n_u=1$ and $N$ units, $\text{Loss}_{opt}=N\,G\,2^{-2\bar b}$ and $\text{Loss}_{uni}=N\,A\,2^{-2\bar b}$ with $G,A$ the geometric and arithmetic means of $\{c_u\}$, so

$$\frac{\text{Loss}_{opt}}{\text{Loss}_{uni}}=\frac{G}{A}\le1 ,\tag{2.12}$$

independent of the average rate [BAQ, Eq. 8-9]. Mixed precision helps exactly as much as the sensitivities are spread out on a log scale. Incoherence processing equalises the within-layer $c_j$, and (2.12) then predicts no within-layer gain, which is what BAQ measures (Section 6.4). It does not equalise *across* layers, since the $a_l$ of (2.8) are properties of the network, not of a basis inside one layer **[inference]**; this is consistent with Q-Palette obtaining gains from layer-wise allocation on rotated weights [Q-Palette, Table 3].

### 2.7 The discrete problem and the cost side

Real palettes are discrete. With binary $P_{uq}$ selecting quantizer $q$ for unit $u$, measured loss $\ell_{uq}$ and cost $c_{uq}$,

$$\min_{P}\sum_{u,q}P_{uq}\ell_{uq}\quad\text{s.t.}\quad\sum_qP_{uq}=1\ \forall u,\qquad\sum_{u,q}P_{uq}c_{uq}\le C ,\tag{2.13}$$

a multiple-choice knapsack [Q-Palette, Eq. 1, Eq. 3]. Additivity of both $\ell$ and $c$ is built in. Q-Palette's fusion-aware variant enlarges units to fusible groups ($\{q,k,v\}$, $\{u,g\}$, ...) so that latency, which is not additive over layers once kernels are fused, becomes additive over groups [Q-Palette, Eq. 4]. Its optimality-gap identity separates what is lost to imperfect quantizers from what is lost to a coarse palette:

$$\sum_la_l\big(\mathrm{err}(Q_l^\star)-2^{-2b_l^\star}\big)=\underbrace{\sum_la_l\big(\mathrm{err}(Q_l^\star)-2^{-2\,\mathrm{bit}(Q_l^\star)}\big)}_{\text{distortion gap}}+\underbrace{\sum_la_l\big(2^{-2\,\mathrm{bit}(Q_l^\star)}-2^{-2b_l^\star}\big)}_{\text{bit-allocation gap}}\tag{2.14}$$

[Q-Palette, App. B Eq. 5; the note adds that the second term is non-negative only as a sum].

The cost $c_{uq}$ must include side information, and each format has its own formula:

| Format | Average bits | Source |
|---|---|---|
| small groups, quantized statistics, sparse outliers | $\bar b\simeq b_w+\dfrac{b_s+b_z}{\beta_1}+\dfrac{64}{\beta_1\beta_2}+32\,r_o$ | [SpQR, App. D Eq. 4] |
| $k$ FP16 columns out of $d$ at base $w$ bits (OPT block, $12d^2$ weights, $rd^2$ in FP16) | $t=w+\dfrac{16-w}{12}r$ | [OWQ, App. D.2] |
| 128 INT8 channels of 4096 plus a 16-bit scale per 128 | $\dfrac{3968\cdot4+128\cdot8}{4096}+\dfrac{16}{128}=4.25$ | [Atom, footnote 1 p.6] |
| per-column bit-width header, about 1000 weights per column | $+0.004$ | [BAQ, Sec. 4.5] |
| per-layer bit-width with group-128 parameters | $+0.25$ per weight, range $[2.25,4.25]$ | [AMQ, Sec. 3.1] |
| double-quantized block constants (block 64, FP8 constants, block 256) | $+0.127$ | [QLoRA†, p.5] |

Each sparse outlier costs about 32 bits (16-bit value plus 16-bit column index) [SpQR, Sec. 4.2], so 0.4% outliers cost about 0.13 bits per weight. A consequence worth stating: once $32r_o$ exceeds the gain from one extra dense bit, more outliers are the wrong purchase. Both papers that tested it agree. SpQR: beyond roughly 0.1-0.5 extra bits per parameter it is "better to store weights in higher precision" [SpQR, App. E]. SqueezeLLM: 4-bit dense-only at 4.04 bits (7.12 / 5.62 C4 / Wiki2 on LLaMA2-7B) beats 3-bit plus 1.5% sparsity at 3.98 bits (7.35 / 5.81) and 3-bit plus 2.5% at 4.22 bits (7.32 / 5.80) [SqueezeLLM†, Table D.4].

### 2.8 Where the $c\,2^{-2b}$ model stops being true

The exponential rate model is a high-resolution statement applied at 2-3 bits. The notes give three independent measurements of its failure.

- For a Gaussian $4096\times4096$ matrix at 2 bits, measured relative distortion is 0.11747 for the Lloyd-type scalar quantizer and 0.10857 for 2-D VQ against $2^{-4}=0.0625$; only trellis coding (0.07101) approaches the bound [Q-Palette, Table 5; bound arithmetic by the note]. A scalar quantizer at 2 bits is off the model by a factor of about 1.9 **[my arithmetic]**.
- The optimal step is not range$/2^b$. For a symmetric $(2^b-1)$-level grid on Gaussian weights the MSE-optimal scale is $s^\star/\sigma=1.2240,\ 0.6508,\ 0.3534$ at 2, 3, 4 bits, and the relative-scale curvature $\kappa=s^2\partial_s^2E^\infty$ at the optimum is $1.01,\ 0.456,\ 0.182$ [ScaleSensitivity, B.1.3 p.44, Fig. 4]. A given relative scale error therefore costs about 5.5 times more normalised loss at 2 bits than at 4 [ScaleSensitivity, Sec. 7, note's ratio]. For mixed precision this means a unit demoted to $b-1$ bits is not just noisier by the factor $4$ of the rate model; it is also less forgiving of the scale rule **[inference]**.
- BAQ applies $\Delta^2/12$ at 0-2 bits with clipping to zero bits and integer rounding active, and offers no plot of proxy against measured loss; the note points out that the only regime it evaluates is the one where its theory is least justified [BAQ, Sec. 6, Sec. 9].

---

## 3. Historical development: what each paper added

The order below is logical rather than strictly chronological; dates are those printed in the notes.

**Layer-additive sensitivity and its first critique (CNN era).** OBC compresses each layer independently against dense inputs precisely so that layers at different precisions can be stitched from a database for mixed-precision search, and concedes that sequential methods which let later layers compensate "significantly improve performance" at the cost of that flexibility [OBC, p.3]. BRECQ (ICLR 2021) adds pairwise intra-block sensitivities for 2-bit choices and a genetic search over $\{2,4,8\}^n$ under a hardware cost, criticising layer-additive integer programs (HAWQ, ZeroQ, AdaQuant) for ignoring off-diagonal loss [BRECQ, Sec. 2.6, Alg. 2]. These set the template; neither contains a language model.

**Dynamic column decomposition at 8 bit.** LLM.int8() (covered in the outlier chapter) splits out feature dimensions with magnitude above $\alpha=6$ and runs them in FP16 [LLM-int8 note, Sec. 3.2, as indexed in the notes]. Later papers describe this as slow because the mixed precision is inside a tensor and detected at run time [QUIK, p.3].

**June 2023: three static sub-4-bit schemes, three different shapes of "outlier".**
- *OWQ* adds the column-structured answer: keep the top-$k$ columns by $H_{jj}\|e_{:,j}\|^2$ in FP16, move them last so GPTQ compensation flows into them, and search the clipping range on the rest. It contributes the budget formula $t=w+\frac{16-w}{12}r$, the finding that truncation is catastrophic for plain GPTQ but beneficial once weak columns are excluded, and Weak Column Tuning [OWQ, Sec. 3, App. D.2, p.5].
- *SpQR* adds the unstructured answer: the OBS sensitivity (2.3) evaluated on the fly inside GPTQ, a leave-one-out outlier test with threshold $\tau$, and bilevel quantization of group statistics that makes groups of 8-32 weights affordable. It also contributes the most detailed taxonomy of sensitivity structure (rows, columns, attention-head stripes, rotary-period patterns, unstructured) [SpQR, Sec. 3-4].
- *SqueezeLLM* adds the end-loss answer: diagonal-Fisher-weighted k-means per output channel plus a sparse FP16 component holding both magnitude outliers and top-Fisher weights [SqueezeLLM†, Sec. 4].

**October 2023: mixed precision moves to weights-and-activations for throughput.** QUIK takes OWQ's column trick to W4A4 with real INT4/INT8 kernels, adds layer-type mixed precision (Down-Proj / FC2 at W8A8 with 3.5 times more protected columns) and the idea of *zero-outlier layers* chosen by an input-scale threshold [QUIK, Sec. 3.2, Table 5]. Atom makes the same decomposition hardware-regular by a static channel permutation, sends the 128 loudest channels to INT8 rather than FP16, and adds group-128 dynamic activation scales [Atom, Sec. 4.1-4.2].

**2024: staying structured below 3 bits.** SliM-LLM (arXiv May 2024; ICML 2025 per the note) allocates $\{N-1,N,N+1\}$ bits to the existing 128-column groups with equal numbers of promoted and demoted groups, chosen by a 1-D search on output KL; it claims the group structure keeps the format deployable where element-wise schemes need bitmaps [SliMLLM, Sec. 3]. ResQ (arXiv Dec 2024) replaces "channels" by a PCA subspace: rank $d/8$ at 8 bits, complement at 4, random rotations inside each part so that cross-precision products vanish and only same-precision GEMMs are needed [ResQ, Eq. 2-5].

**2025: allocation as an optimisation problem.**
- *GuidedQuant* (ICML 2025) contributes the block-diagonal Fisher objective (2.7) with the averaging approximation that makes it feasible; it is a sensitivity metric that plugs into any layer-wise solver, not an allocator [GuidedQuant, Sec. 3].
- *BAQ* (preprint, June 2025) states the reverse water-filling solution for columns inside a GPTQ layer, the GM/AM gain, and, in its appendix, the observation that incoherence removes the gain [BAQ, Sec. 3-4, App. C].
- *Q-Palette* (NeurIPS 2025) contributes fractional-bit quantizers (trellis-coded at 1.5 to 5.0 bits in 0.5 steps, half-TCQ at quarter steps), the layer-level water-filling theorem, the distortion/bit-allocation gap decomposition, and fusion-aware latency-constrained allocation [Q-Palette, Table 1, Theorem 3.1, Eq. 4-5].
- *AMQ* (arXiv Sept 2025) contributes black-box bi-objective search (NSGA-II with an RBF surrogate) over per-layer $\{2,3,4\}$, made affordable by an activation-independent proxy quantizer (HQQ) whose per-layer outputs are composable, and a median-based pruning rule for the search space [AMQ, Sec. 3, Alg. 1].
- *FOEM* (arXiv July 2025) is not an allocation paper, but it supplies the missing discussion of the first-order term that every sensitivity metric above drops [FirstOrderError, Sec. 3.2].

**2026: sensitivity of the quantizer's own hyperparameter.** The scale-sensitivity paper proves that for Gaussian weights and high-effective-rank activations the normalised RTN loss converges uniformly in the scale to a scalar Gaussian problem with a unique minimiser, and shows numerically that curvature in relative scale decays roughly exponentially with bits [ScaleSensitivity, Theorem 1, Prop. 1, Fig. 4]. Its relevance here is that "sensitivity" is not only a property of a weight or a layer but of a (unit, bit-width, scale rule) triple.

**A diagnostic that does not fit the quadratic picture.** The perturbation study replaces quantization by norm-matched artificial perturbations and finds that the *shape* of the perturbation, not its norm, decides the damage: perturbations proportional to $|x|$ are tolerated far better than any other at equal norm, inverse-proportional ones destroy the model, and clipping fewer than 0.1% of values is severely harmful [PerturbationStudy, Fig. 4, Fig. 5 captions and p.5-6]. This bears directly on Section 9.

---

## 4. Algorithms in consistent pseudocode

All algorithms use the chapter notation. `Hinv = (H + λI)^{-1}`, `U = upper Cholesky factor with Hinv = UᵀU`, so `U[j,j]^2 = [H_F^{-1}]_{jj}` for the GPTQ order.

### 4.1 Sensitivity estimators

```
# (a) diagonal, no compensation                         [OWQ Eq. 6]
s_col[j]   = H[j,j] * || W[:,j] - Q(W[:,j]) ||^2

# (b) sequential-compensation, per weight                [BAQ Eq. 1; SpQR dynamic sensitivity]
s_w[i,j]   = (W[i,j] - Q(W[i,j]))^2 / U[j,j]^2          # W = current compensated weights

# (c) pruning-style salience                             [SliMLLM Def. 3.1, Alg. 2]
s_grp[k]   = mean over group k of  W[i,j]^2 / U[j,j]^2   # paper's definition uses [Hinv]_jj^2

# (d) diagonal Fisher                                    [SqueezeLLM† Eq. 5-6]
F[i,j]     = (1/|D|) * sum_d (dℓ_d/dW[i,j])^2

# (e) block-diagonal Fisher, g row-groups J_1..J_g       [GuidedQuant Alg. 1]
s[k,t]     = mean_{i in J_k} (dℓ/dZ[i,t])^2              # one backward pass, store O(n g)
Hbar[k]    = X Diag(s[k,:]) Xᵀ

# (f) layer scalar by noise injection                    [Q-Palette App. E.1]
for i in 1..16:  ΔL[l,i] = ℓ(W_l + n_i ||W_l|| ε/||ε||) - ℓ(W)
a[l]       = least-squares slope of ΔL[l,i] against n_i^2

# (g) layer scalar by direct swap                        [AMQ Sec. 3.2; Q-Palette "actual"]
s[l]       = quality(model with layer l at low bits, rest at default) - quality(default model)
```

### 4.2 Column mixed precision with an error sink (OWQ, QUIK)

```
ColumnSink(W, X, b, k):
    H     = X Xᵀ
    score = H[j,j] * ||W[:,j]-Q_b(W[:,j])||^2            # OWQ
          | max_t |X[j,t]|  on a separate sample          # QUIK: l_inf of the input feature
    P     = top-k columns by score
    perm  = [columns not in P ..., columns in P]          # protected columns LAST
    W, H  = W[:,perm], H[perm][:,perm]
    range = search clipping threshold on W[:, :-k]        # weight-space error (OWQ: 2-D grid)
    for j in 0 .. d_in-k-1:                               # GPTQ over unprotected columns only
        q        = Q_b(W[:,j]; range)
        e        = (W[:,j] - q) / U[j,j]
        W[:,j:] -= e ⊗ U[j,j:]                            # update reaches the protected block
        What[:,j] = q
    What[:, -k:] = W[:, -k:]                              # stored in FP16 (OWQ, QUIK) or INT8 (Atom)
    return What, perm
```

Sources: [OWQ, pseudocode and p.3-5]; [QUIK, Sec. 3.2 and offline pseudocode]; [Atom, Sec. 4.1, 5.1]. Atom selects by $\sum_tX_{jt}^2=H_{jj}$, not $\ell_\infty$, and its note does not say whether GPTQ also treats the INT8 columns [Atom, Sec. 5.1 and "Not specified"].

### 4.3 Unstructured outliers inside GPTQ (SpQR)

```
SpQR(W, X, b, β1, β2, τ):
    for block B of β1 columns:
        O      += { (i,j) in B : Err_block(all) - Err_block(without (i,j)) > τ }   # leave-one-out
        s, z    = min-max statistics of W[:,B] excluding O, per group
        s, z    = dequant(quant_3bit(s, z; groups of β2))                          # bilevel
        for j in B:
            q        = Q_b(W[:,j]; s, z)
            e        = (W[:,j] - q) / U[j,j] * [ (i,j) not in O ]                  # zero error at outliers
            W[:,j:] -= e ⊗ U[j,j:]
    return codes, quantized statistics, sparse{ W[i,j] : (i,j) in O }              # CSR, 16-bit
```

Source: [SpQR, Alg. 1]. The stored 16-bit value is the *compensated* weight, not the original [SpQR, Sec. 4.1]. Several lines of the printed algorithm were garbled in extraction and the trailing-update indices are flagged [FROM MEMORY] in the note.

### 4.4 Continuous allocation with rounding (BAQ)

```
WaterFill(c[1..N], target mean bits Rref, initial level L0):
    R[j]  = max(0, round(0.5*log2(c[j]/L0)))             # Eq. 5 with rounding and clipping
    L     = L0 * 2^(2*(mean(R) - Rref))                  # single correction, uses loss ∝ 2^{-2R}
    R[j]  = max(0, round(0.5*log2(c[j]/L)))
    return R                                             # realised mean ≠ Rref in general

BAQ(W, X, Rref):
    c[j]  = sum_i (wmax_i - wmin_i)^2 / (12 * U[j,j]^2)  # column sensitivity
    R     = WaterFill(c, Rref, L0)                       # per layer, same Rref in every layer
    GPTQ over columns with column j quantized at R[j] bits (R[j]=0 prunes the column)
```

Source: [BAQ, Alg. 1-3]. There is no iteration on the level, so realised averages range from 1.92 to 2.08 [BAQ, Table 1].

### 4.5 Paired group allocation (SliM-LLM SBA)

```
SBA(W, X, N, group size 128):
    S      = groupwise mean salience (4.1c);  K = d_in/128 groups
    best   = +inf;  p* = 0
    for p in 1 .. K/2:
        bits = N everywhere; N-1 on the p lowest-S groups; N+1 on the p highest-S groups
        What = fakequant(W, bits)                        # no error compensation in the search
        e    = KL( softmax(W X) || softmax(What X) )
        if e < best: best, p* = e, p
    return bits for p*
then: GPTQ with per-group bit-width, per-row scale searched over τ in [0.9, 1.1]
```

Source: [SliMLLM, Alg. 1-2, Eq. 4]. At $N=2$ the demoted groups are 1-bit and use a sign-plus-scale binariser, a different quantizer [SliMLLM, Eq. 2]. The allocation is chosen under RTN-style error and executed under GPTQ [SliMLLM, Cross-layer section].

### 4.6 Layer-level knapsack (Q-Palette)

```
MSQ(model, palette {Q_q}, budget C, mode):
    a[l]       = layer sensitivity (4.1f)                 # once per model, reusable across budgets
    err[q]     = distortion of Q_q on a standard Gaussian matrix          # cached, data-free
    loss[l,q]  = a[l]*err[q]                              # "linearity"
               | PPL(default model with layer l → Q_q) - PPL(default)     # "actual" (4.1g)
    cost[u,q]  = bits(Q_q)*d_in*d_out                     # memory
               | profiled kernel latency of unit u        # latency; units = fusible groups
    solve (2.13) / fusion-aware ILP with SCIP, 60 s limit
    quantize each layer with its quantizer (rotation on the input side; RTN or block LDLQ)
```

Source: [Q-Palette, assembled pseudocode, Eq. 1-4, App. E].

### 4.7 Black-box search with a composable proxy (AMQ)

```
AMQ(model, bits {2,3,4}, calib D, target):
    precompute proxy layers P[l,b] = HQQ(W_l, b) for all l, b            # activation-independent
    s[l]   = JSD(model with layer l at 2 bit, rest 4 bit) on D
    fix b_l = 4 for all l with s[l] > 2*median(s)                        # space pruning
    A      = { (x, JSD(assemble(P, x))) : x random, N samples }
    repeat I times:
        fit RBF surrogate on A
        C  = NSGA-II on (surrogate(x), avgbits(x)) seeded from Pareto(A)
        A += { (x, JSD(assemble(P, x))) : x in C }                       # true evaluations
    x*     = argmin score in A within ±0.005 bits of target
    final: quantize with AWQ (asymmetric clipping) using x*
```

Source: [AMQ, Alg. 1, App. C]. For Llama-2-7B this is 10,250 true evaluations and 800,000 surrogate calls [AMQ, Sec. 5.1 and the note's consistency check].

---

## 5. Why each approach works or fails

**Column protection works because the loss is dominated by a few diagonal entries of $H$, and it keeps working at W4A4 because the same columns are the activation outliers.** The selection metric barely matters as long as it tracks input energy: $H_{jj}$ alone is within 0.02-0.12 perplexity of the full OWQ score, whereas weight-magnitude metrics are much worse (14.77 / 10.12 for $\sum|W_{:,j}|$) [OWQ, Table 7]; ResQ's PCA subspace beats $\ell_\infty$ channel selection plus rotation by only 0.1-0.2 perplexity at 4 bits [ResQ, Table 4]. The gain saturates almost immediately: on OPT-6.7B nearly all of it is obtained at 3.005-3.01 bits (11.38, 11.22) and 3.3 bits reaches only 11.13 [OWQ, Table 8]; on Llama2-70B going from 128 to 1024 protected columns gains about 0.2 perplexity [QUIK, Table 8]; on OPT the count is not even monotone (128 worse than 64 on 6.7B and 30B, no noise estimate) [QUIK, Table 10].

It fails in two documented ways. Protection must be placed consistently across coupled layers: with a fixed budget on OPT-6.7B, weak columns in key and query give 11.26, but query plus value without key gives 111.57 [OWQ, Table 13]. And at a 0.01-bit budget it can simply not help: OPT-13B at 3.01 bits is barely better than GPTQ on WikiText-2 (11.48 vs 11.58) and worse on PTB and C4, fixed only at 3.1 bits, with no explanation in the paper [OWQ, Tables 1, 9, 10].

**Clipping and protection are complements.** Range search lowers OWQ from 12.14 to 11.21 on OPT-6.7B, while the same truncation applied to plain GPTQ raises perplexity from 12.88 to 48.26 [OWQ, p.5]. SpQR fits statistics with outliers excluded for the same reason [SpQR, Sec. 4.1]. Read through Section 2.8: demoting the range lowers $\Delta$ for every ordinary weight, and the only weights that pay are the ones that have been taken out of the format.

**Unstructured outliers work better per stored bit than rows or columns in SpQR's setting, but the optimum is small.** Unstructured selection reduces perplexity "significantly faster" than row or column criteria after accounting for memory [SpQR, Fig. 4 prose; curve values not readable], with an optimal fraction of 0.2-0.5% [SpQR, App. E]. The reason offered is that sensitivity structure is only partially column-aligned: input-feature outliers of a layer correlate with row outliers of the previous layer but "there is not a strict correspondence" [SpQR, Sec. 2]. The format fails on hardware unless a custom kernel is written (Section 7).

**End-loss weighting works when the rounding problem is otherwise unconstrained, and matters less once the worst weights are removed.** Fisher-weighted versus unweighted k-means on LLaMA-7B at 3 bits is 7.75 versus 18.08 C4 perplexity dense-only, but 7.56 versus 7.61 once 0.45% of weights are sparse [SqueezeLLM†, Table D.2]. Diagonal Fisher fails at 2 bits dense-only (35.49 / 41.02 / 9.44 on LLaMA2-7B/13B/70B, non-monotone in size), where a 0.1% sparse component rescues it (13.64 / 8.56 / 5.38) [SqueezeLLM†, Table F.10]; the paper's explanation is that with four values per channel outliers dominate and weighting alone cannot handle them. The block-diagonal version works for the same structural reason as the diagonal one: most of its gain is already present with a single row-group ($g=1$: 9.00, against 8.83 at $g=4$ and 23.31 without, Llama-2-7B 2-bit), i.e. from per-token loss reweighting of $XX^\top$ rather than from per-channel structure [GuidedQuant, Table 13].

**Reverse water-filling works when sensitivities are spread and the quantizer follows the rate model; it fails across layers when the per-layer proxies are not commensurable.** BAQ reports that using a single global level (the cross-layer equal-marginal-loss solution) produces very different per-layer average bit-widths and "notable degradation", with no numbers; it therefore imposes the same average in every layer by hand [BAQ, p.5]. The note reads this as an admission that layer-wise proxy losses do not rank layers by end-to-end sensitivity [BAQ, Sec. 7]. Q-Palette's allocation across layers does work, and the difference is the coefficient: $a_l$ in (2.8) is measured on the end loss, whereas BAQ's $c_j$ is a layer-reconstruction quantity **[inference]**.

**Group-level $\pm1$ allocation works at 2 bits and is nearly inert at 4.** At 4 bits SliM-LLM is within 0.02-0.08 perplexity of GPTQ and loses to AWQ on LLaMA-7B (5.83 vs 5.81) [SliMLLM, Table 12]. Its preference for KL over MSE as the search objective is supported on LLaMA-7B (14.58 vs 21.94) but hardly on LLaMA2-7B (16.01 vs 16.86) [SliMLLM, Table 6; the note flags several cells of this table as inconsistent with Table 8]. The companion "salience-weighted" calibration is, as printed, an unweighted squared error over a disjoint partition, i.e. a $\pm10\%$ range search; the 3-sigma mask selects by magnitude rather than by the Hessian salience [SliMLLM, reader's observation on Eq. 5].

**Black-box search works because it does not need additivity, and pays for it in evaluations.** The one-shot and greedy heuristics built from the same single-layer JSD sensitivities lose to the search at every budget (Section 6.5), which the note takes as indirect evidence that layer sensitivities are not additive, with the confound that both heuristics use only $\{2,4\}$ bits [AMQ, Tables 11-12]. Search is effectively converged by 100 iterations, and the search-to-search noise (about 0.05 perplexity) is the same size as several of AMQ's wins over uniform AWQ at 3.25 and 4.0 bits [AMQ, Table 10].

**Layer-type mixed precision works because one layer type has a structurally different input.** Down-Proj input is the product of Up-Proj output and SiLU(Gate-Proj output), which inflates its variance [QUIK, p.4, Fig. 10]. With W4 fixed, Down-Proj activations at A4 give 6.91 on Llama2-70B and A8 gives 4.0, the same as A16 (3.98); weights W4 to W8 at A8 add about 0.13 [QUIK, Table 11]. The damage is in activations, not weights. ResQ reaches the same layer from the other side: removing the Hadamard on the Down-Proj input is worse than removing the whole residual-stream projection on Llama-3-8B (1607 vs 37.4) [ResQ, Table 5]. An independent survey of weight and activation statistics finds kurtosis differs sharply by linear type, with O-proj the heavy-tailed weight and Down-Proj / FC2 input the heavy-tailed activation [EvaluatingQuantizedLLMs, Tables 4, 10, 11 as summarised at p.5, p.21 in the note].

---

## 6. Empirical evidence compared across papers

**Read this before any table.** Numbers from different papers are not like-for-like. They differ in model family, calibration set (C4, WikiText-2, RedPajama, Pile), evaluation context (2048 vs 4096 vs 8192 tokens), grouping, whether side information is counted in "bits", and whether baselines were re-run or copied. Each table states the main mismatches. Where the same baseline appears in two papers with different values, both are shown; the spread between them is a lower bound on cross-paper noise.

### 6.1 Which units are sensitive

| Finding | Evidence | Source |
|---|---|---|
| Zero protected columns at W4A4 collapses every OPT size; 64 columns recover | 0 outliers: $\sim10^4$; 64: 11.473 (6.7B), 9.851 (66B); 256: 11.184, 9.662 | [QUIK, Table 10] |
| A few layers carry most of it | Falcon-40B 5.46 → 10.56 when 8 layers lose outliers; Falcon-180B tolerates 115 zero-outlier layers at 3.73 vs 3.61 | [QUIK, Table 5/13] |
| No universal threshold | L2-70B: 30 zero-outlier layers 3.85, 58 layers 5.15; L2-13B: 66 layers 21.85 | [QUIK, Table 5/13] |
| Sensitive layers at 2 bit are early V and early/late Down | Llama-2-13B at 2x median: V:[0], Down:[0,3]; Mistral-7B: Down:[1] (WikiText-2 calib), Down:[1,31] (C4 calib) | [AMQ, Table 5; merged cells partly ambiguous per the note] |
| Share of layers excluded from 2 bit | 4 / 3 / 5 layers = 1.8% / 1.1% / 0.9% for Llama-2 7B / 13B / 70B | [AMQ, Sec. 3.2] |
| Order in which layers lose bits as budget falls | Q and K first, then Gate; V keeps high bits | [AMQ, Sec. 5.4, Fig. 12 prose] |
| Key and query must be protected together | Wk,Wq 11.26; Wk,Wv 19.87; Wq,Wv 111.57 (OPT-6.7B) | [OWQ, Table 13] |
| Down-Proj activations, not weights | L2-70B: Down-Proj W4A4 6.91; W4A8 4.0; W4A16 3.98; W8A8 3.87 | [QUIK, Table 11] |
| Depth trend of weight outliers | more sensitive outliers in deeper layers; first and last few layers qualitatively different | [SpQR, Sec. 3.2, App. A; figure-only] |

The QUIK and AMQ rows are different experiments (W4A4 with protected columns vs weight-only 2-bit), and agree only at the level of "few layers, specific types".

### 6.2 Within-layer mixed precision near 3 bits, LLaMA-1 7B, WikiText-2 perplexity

FP16 is 5.68 in every source below.

| Method | Avg bits (as reported) | Wiki2 PPL | Calibration | Source |
|---|---|---|---|---|
| GPTQ, per-channel (TS+AO) | 3 | 8.13 | C4, 128×2048 | [OWQ, Table 2] |
| GPTQ, per-channel | 3 | 7.55 | C4, 100 samples (SqueezeLLM setup; baseline provenance per its paper) | [SqueezeLLM†, Table 1] |
| GPTQ, g128 | 3 (overhead not counted) | 6.55 | WikiText-2, 128×2048 | [SliMLLM, Table 1] |
| GPTQ, g128 | 3.24 | 6.27 | as SqueezeLLM row | [SqueezeLLM†, Table 1] |
| AWQ, g128 | 3 / 3.24 | 6.46 / 6.44 | as respective rows | [SliMLLM, Table 1] / [SqueezeLLM†, Table 1] |
| OWQ (FP16 columns) | 3.01 | 6.66 | C4 | [OWQ, Table 2] |
| OWQ | 3.1 | 6.41 | C4 | [OWQ, Table 2] |
| OWQ + g128 | 3.01 + group overhead | 6.40 | C4 | [OWQ, Table 6] |
| SliM-LLM (group ±1) | 3 (per-row scales not counted) | 6.40 | WikiText-2 (in-distribution) | [SliMLLM, Table 1] |
| SqueezeLLM dense-only | 3.02 | 6.32 | C4 | [SqueezeLLM†, Table 1] |
| SqueezeLLM + 0.45% sparse | 3.24 | 6.13 | C4 | [SqueezeLLM†, Table 1] |
| SpQR (3-bit base, sparse) | 3.94 | 5.87 | RedPajama (count not stated) | [SpQR, Table 1] |
| GPTQ | 4 | 6.13 / 6.10 | RedPajama? (unclear) / C4 | [SpQR, Table 1] / [OWQ, Table 2] |

What the table supports: the three GPTQ per-channel 3-bit values (8.13, 7.55, and 8.08 in OWQ's own Table 6) and the gap between per-channel and g128 GPTQ are as large as the differences between the mixed-precision methods. Grouping is itself a form of finer-grained precision, and at equal *counted* bits it is competitive: GPTQ g128 at 3.24 bits (6.27) sits between SqueezeLLM dense-only and SqueezeLLM with sparsity, and beats OWQ at 3.01 (6.66) [SqueezeLLM†, Table 1; OWQ, Table 2; OWQ's note records g128 slightly ahead of OWQ 3.01 on LLaMA-7B in its own Table 6: 6.56 vs 6.65]. The SliM-LLM row is calibrated and evaluated on WikiText-2 and excludes per-row scale storage (the note estimates 0.125 bit/weight for a 16-bit scale per 128 weights), so it is not iso-bit with the others [SliMLLM, Hidden assumptions].

### 6.3 Around 2 bits, Llama-2-7B, WikiText-2 perplexity

Two evaluation protocols coexist: context 2048 (FP16 5.47) and context 4096 (FP16 5.12). They must not be compared across the line.

| Method | Avg bits | Wiki2 PPL | Protocol | Source |
|---|---|---|---|---|
| GPTQ w2g128 | 2.25 | 61.77 | ctx 2048 | [AMQ, Table 3] |
| GPTQ 2-bit | 2 | 60.45 | ctx 2048, WikiText-2 calib | [SliMLLM, Table 1] |
| AWQ w2g128 | 2.25 | 2.22e5 | ctx 2048 | [AMQ, Table 3] |
| SliM-LLM | 2 (side info not counted) | 16.01 | ctx 2048, WikiText-2 calib | [SliMLLM, Table 1] |
| SliM-LLM+ (OmniQuant base) | 2 | 10.87 | ctx 2048 | [SliMLLM, Table 2] |
| OmniQuant | 2 / 2.24 (g128) | 37.37 / 11.06 | as reported in SqueezeLLM appendix | [SqueezeLLM†, Table F.10] |
| SqueezeLLM dense-only | 2.01 | 35.49 | — | [SqueezeLLM†, Table F.10] |
| SqueezeLLM + 0.1% | 2.05 | 13.64 | — | [SqueezeLLM†, Table F.10] |
| SqueezeLLM + 0.45% | 2.22 | 10.79 | — | [SqueezeLLM†, Table F.10] |
| AMQ (per-layer 2/3/4) | 2.35 | 11.49 | ctx 2048, search on WikiText-2 train | [AMQ, Table 3] |
| AMQ | 2.5 | 9.24 | ctx 2048 | [AMQ, Table 1] |
| — | | | | |
| SqueezeLLM | 2.01 | 39.58 | ctx 4096, RedPajama 1024×4096 | [GuidedQuant, Table 3] |
| LNQ + GuidedQuant | 2.01 | 8.83 | ctx 4096 | [GuidedQuant, Table 3] |
| LNQ + GuidedQuant + 0.45% sparse | 2.22 | 8.00 | ctx 4096 | [GuidedQuant, Table 17] |
| QTIP (no fine-tuning) | 2.00 | 6.84 / 6.82 | ctx 4096 | [Q-Palette, Table 4] / [GuidedQuant, Table 4] |
| QTIP + GuidedQuant | 2.00 | 6.11 | ctx 4096 | [GuidedQuant, Table 4] |
| Q-Palette MSQ-Mem (data-aware) | 2.00 | 6.47 | ctx 4096 | [Q-Palette, Table 4] |

Three readings, each limited by the protocol differences above. (i) Roughly 0.05-0.35 extra bits spent on the right units takes a scalar quantizer from collapse to a perplexity near 10-16; whether those bits go to sparse weights, groups, or whole layers matters less than that they are spent [SqueezeLLM†, Table F.10; AMQ, Table 3; SliMLLM, Table 1]. (ii) A better sensitivity metric with no mixed precision at all (LNQ + GuidedQuant, 8.83 at 2.01 bits) beats those mixed-precision scalar results, though under a different protocol and a far larger calibration set (1024×4096 RedPajama) [GuidedQuant, Table 3, calibration section]. (iii) Changing the quantizer family (trellis/vector) moves the 2-bit result more than any allocation among scalar quantizers: 6.47-6.84 for QTIP-class methods against 8-16 for scalar ones [Q-Palette, Table 4; GuidedQuant, Tables 3-4]. AMQ's 2.35-bit rows are not iso-memory with the 2.25-bit baselines, and the note warns that AMQ's final quantizer (AWQ with asymmetric clipping) differs from the AWQ baseline rows, so part of the gap may be clipping rather than allocation [AMQ, Table 3 caption, Hidden assumptions].

### 6.4 Does mixed precision survive incoherence processing?

| Setting | Uniform | With allocation | Source |
|---|---|---|---|
| OPT-125M, 2-bit, weak transform ($\sigma=10^{-2}$), C4 / Wiki2 / PTB | 1760.70 / 3032.47 / 3067.05 | 253.49 / 647.92 / 590.97 | [BAQ, Table 4] |
| same, moderate ($\sigma=10^{-1}$) | 348.15 / 638.39 / 1686.45 | 326.76 / 530.00 / 644.29 | [BAQ, Table 4] |
| same, Haar-random | 48.79 / 81.09 / 214.09 | 47.91 / 79.14 / 223.14 | [BAQ, Table 4] |
| Llama-3.1-8B, data-free, rotated, 3.00 bits: single TCQ-3 vs layer-wise MSQ | 6.78 | 6.28 | [Q-Palette, Table 3] |
| Llama-3.1-8B, data-free, 3.25 bits: TCQ-3.25 vs MSQ | 6.48 | 6.10 | [Q-Palette, Table 3] |
| Llama-3.1-8B, **no rotation**, per-group NUQ g64, 3.25 bits | 8063.91 | 7.34 (Gaussian-assumed error) / 7.33 (true error) | [Q-Palette, Table 10] |
| same, 4.25 bits | 6.10 | 5.89 / 5.90 | [Q-Palette, Table 10] |

Within a layer, the gain of column allocation vanishes under full incoherence and is negative on PTB, in line with the GM/AM prediction that an equalised $c_j$ leaves nothing to allocate [BAQ, Table 4, Fig. 4]. Across layers the gain persists after rotation. And without rotation, allocation alone turns a collapsed 3.25-bit model into a usable one. The BAQ rows use a home-made block-diagonal transform on a 125M model, not published QuIP [BAQ, Sec. 9]; the Q-Palette rows are a different model, different quantizers, and a different granularity. The combined statement "rotation and within-layer allocation are substitutes; rotation and across-layer allocation are complements" is therefore **[inference]** supported by one small experiment on each side.

### 6.5 Comparisons between allocation rules on the same model

| Comparison | Numbers | Source |
|---|---|---|
| 1-D paired search vs ILP (HAWQ-V2 style), 2-bit, LLaMA-1 7B / 13B / 30B / 65B | ILP 17.55 / 9.51 / 9.27 / 7.46; SBA 14.58 / 8.87 / 7.33 / 5.90 | [SliMLLM, Table 4] |
| One-shot vs greedy vs search, Llama-2-7B, Wiki2 / C4 / zero-shot avg | 2.5 bit: 10.22/13.46/58.96; 9.98/13.16/59.78; 9.24/12.37/60.56. 3.0: 8.04/10.75/61.35; 7.72/10.33/62.57; 6.83/9.03/65.59. 3.5: 6.77/8.96/65.16; 6.75/8.92/65.43; 5.95/7.90/68.41 | [AMQ, Table 12] |
| Linear surrogate vs measured swap loss, Llama-2-7B data-aware | 2.00 bit: 6.69 vs 6.47 (acc 60.3 vs 60.3); 3.00 bit: 5.38 vs 5.34 (acc 64.3 vs 63.9) | [Q-Palette, Table 9] |
| Integer vs fractional palette, surrogate gaps, Llama-3.1-8B at 3.25 bits | bit-allocation gap: VQ-2,3,4 0.0130; TCQ-2,3,4 0.0129; TCQ-ALL 0.0023. distortion gap: 0.0586; 0.0198; 0.0145 | [Q-Palette, Table 6] |
| same at 2.50 bits | bit-allocation gap 0.0178; 0.0178; 0.0034. distortion gap 0.1282; 0.0306; 0.0260 | [Q-Palette, Table 6] |
| Global vs per-layer level in column water-filling | global level: "notable degradation" (no numbers) | [BAQ, p.5] |
| HIGGS allocation vs Q-Palette allocation, Llama-3.1-8B, 3.25 bits | HIGGS-MSQ 6.39; Ours-MSQ-Mem 6.10 (HIGGS numbers copied from its paper) | [Q-Palette, Table 3] |

The ILP baseline's sensitivity metric and cost model are unspecified, so the first row shows that a constrained search on output KL beats *that* ILP, not that ILP allocation is inferior [SliMLLM, Hidden assumptions]. The AMQ heuristics lack a 3-bit option. The Q-Palette surrogate comparison is the cleanest test of additivity in the collection and says: at 3 bits the linear surrogate is as good as measured losses; at 2 bits it costs 0.22 perplexity. Even the "actual" loss is additive across layers, measured against a quantized background [Q-Palette, Sec. on cross-layer error].

### 6.6 Where the benefit lives as a function of bit-width

| Bits | Evidence that allocation matters | Source |
|---|---|---|
| ~2 | uniform w2g128 AWQ diverges on every model tested ($3.7\times10^4$ to $3.7\times10^7$); 2.35-bit AMQ is 11.49 / 7.60 / 5.17 on Llama-2 7B / 13B / 70B | [AMQ, Tables 3, 15, 17, 19] |
| 3 | AMQ 3.0 (g128, mixed) beats per-channel w3 clearly (7B: 6.83 vs 9.27 GPTQ / 15.45 AWQ) but ties w3g128 at 3.25 bits (6.20 vs 6.25 AWQ; 13B: 5.36 vs 5.32, AWQ ahead) | [AMQ, Table 3] |
| 3 | OWQ 3.01 vs GPTQ 3: LLaMA-7B 6.66 vs 8.13; LLaMA-65B 4.25 vs 5.41 | [OWQ, Table 2] |
| 4 | OWQ 4.01 vs GPTQ 4: 5.94 vs 6.10 (7B); AMQ 4.0 vs AWQ w4: 5.68 vs 5.83; SliM-LLM vs GPTQ: 5.83 vs 5.85 | [OWQ, Table 2; AMQ, Table 3; SliMLLM, Table 12] |
| 4 | all grouped/sparse methods within about 0.05 PPL of each other | [SqueezeLLM†, pattern paragraph] |
| W4A4 | here the picture reverses: mixed precision is necessary at 4 bits because activations are quantized | [QUIK, Table 10; Atom, Table 3: RTN 2315.52 → 11.34 with 128 FP16 channels] |

The weight-only rows say allocation is a sub-3.5-bit tool; the W4A4 rows say that statement is about weights only.

---

## 7. Computational and memory cost

### 7.1 Cost of computing sensitivities and choosing the allocation

| Method | What is paid | Reported cost | Source |
|---|---|---|---|
| OWQ | reuses GPTQ's $H$; adds column ranking and 2-D range search | OPT-66B under 3 h on one A100; no GPTQ comparison | [OWQ, Compute cost] |
| SpQR | reuses GPTQ's Cholesky; leave-one-out test unquantified | LLaMA-65B about 4.5 h (A100), about 6 h (A6000) | [SpQR, Sec. 5] |
| QUIK | GPTQ over non-outlier columns | 70B in under 2 h on one A100 | [QUIK, p.5] |
| Atom | GPTQ + reorder | LLaMA-65B about 4 h on one RTX Ada 6000 | [Atom, p.7] |
| BAQ | "layer-wise bit allocation", no breakdown | 1.32-1.54x GPTQ wall time (OPT-2.7B to 30B) | [BAQ, Table 2; ratios by the note] |
| SliM-LLM | up to $d_{in}/256$ fake-quant + forward + KL evaluations per layer; 100 range candidates per group | no wall-clock reported | [SliMLLM, Compute cost] |
| SqueezeLLM | full-model backward pass | Fisher 0.3-2.5 min (7B-65B, A100); k-means 11-80 min CPU; peak memory 33 / 61 / 149 / 292 GB | [SqueezeLLM†, Tables E.5-E.6] |
| GuidedQuant | one backward pass + $g$ Hessians per layer | gradient caching 0.3 / 0.6 / 2.7 h (7B / 13B / 70B); Hessian cache up to 731 GiB (70B, $g=2$) | [GuidedQuant, Table 9] |
| Q-Palette | $16\times L$ end-loss evaluations; optional one evaluation per (layer, quantizer); ILP 60 s | no wall-clock reported; sensitivity called a bottleneck for large models | [Q-Palette, Compute cost] |
| AMQ | 10,250 true evaluations (7B) | search 5 / 8 / 44 GPU-hours on A100 (7B / 13B / 70B, 70B on 2 GPUs); compression equals AWQ (0.15 / 0.28 / 1.5 h) | [AMQ, Table 4] |
| AMQ baselines | one-shot 0.1 / 0.3 h; greedy 10 / 43 h; AMQ 7 / 16 h (7B / 13B, RTX6000-Ada) | [AMQ, Table 11] |
| BRECQ (CNN) | lookup table + genetic search | search about 3 s once the table exists | [BRECQ, p.16] |
| FOEM | per-column weight difference | 828.90 s vs GPTQ 825.50 s (Llama3-8B) | [FirstOrderError, Table 8] |

These are different GPUs and models; the table shows orders of magnitude only. The qualitative split is: Hessian-reusing column methods are essentially free; gradient-based metrics cost one backward pass and substantial memory; layer-level search costs hours but is paid once per model and yields a whole frontier [AMQ, Compute cost; Q-Palette, App. E.1].

### 7.2 Inference cost of the mixed-precision format

| Format | Measured overhead or speed | Setting | Source |
|---|---|---|---|
| FP16 columns via second GeMV | latency +2.0% to +3.5% at 3.01 bits; +8.69% latency and +10.95% memory at 3.3 bits | vs 3-bit GPTQ kernel | [OWQ, Tables 5, 8] |
| Sparse CSR outliers, generic kernel | slower than FP16: 30 vs 47 tok/s (7B), 8.8 vs 19 (30B) | PyTorch sparse, A100, batch 1 | [SpQR, Table 4] |
| Sparse CSR outliers, custom kernel | 57 vs 47 tok/s (7B), 22 vs 19 (30B) | optimized, A100 | [SpQR, Table 4] |
| Sparse 0.45%, standard vs balanced CSR | 3.9 / 6.2 / 12.5 / 14.4 s vs 1.7 / 2.6 / 4.4 / 8.8 s (dense-only 1.5 / 2.4 / 4.0 / 7.6) | 128 tokens, A6000 | [SqueezeLLM†, Table C.1] |
| Group-wise ±1 bits | slower than uniform GPTQ in every cell: 79.1 vs 83.4 and 61.2 vs 83.9 tok/s (7B, 3 / 2 bit); 13B 3-bit 48.5, below FP16 52.5 | modified AutoGPTQ kernel | [SliMLLM, Table 5] |
| Per-layer 2/3/4 | up to 2.67x (7B) and 3.16x (13B) over FP16; tokens/s figure-only | L40S, batch 1; TensorRT-LLM-based 4-bit, AutoGPTQ 2/3-bit kernels | [AMQ, Sec. 4.2, App. C] |
| INT4 + INT8 outlier channels, reordered | pure INT4 GEMM about 980 TOPS; with mixed precision 900 (8% overhead); with group dequantization 770 | batch 4096 kernel ablation | [Atom, Sec. 5.4.2] |
| INT4 + FP16 columns | MatMul time flat across non-zero outlier counts (32-1024); only zero-outlier is faster; within 15% of an ideal all-INT4 kernel on L2-70B | RTX 3090 | [QUIK, App. I, Fig. 8 prose] |
| INT4/INT8 subspace split | 1.61x-3.03x over 16 bit; 14% slower on average than pure INT4 | single decoder block, batch 1, RTX 3090 | [ResQ, Sec. 5.3] |
| Fractional-bit palette | TCQ kernels 2.37x-3.57x over FP16 at batch 1 and 2.27x-3.16x at batch 8; QTIP 0.47x-0.74x at batch 8 (simulated) | Llama-3.1-8B, RTX 4090 | [Q-Palette, Table 2] |
| Fusion-aware latency allocation | at about 223 tok/s: single TCQ-2 37.95 PPL; latency-MSQ without fusion 20.33; fusion-aware 7.79 | Llama-3.1-8B data-free, batch 1 | [Q-Palette, Table 8] |
| Per-column 0-15 bits | no kernel or latency reported; storage only | — | [BAQ, Sec. 8] |

Three lessons can be read off without cross-comparing rows. Layer-level mixed precision is the only granularity that needs no new kernel, only a different existing kernel per layer. Column-structured mixed precision costs a few percent when the columns are permuted into a contiguous block. Element- and group-level schemes are either slower than the uniform baseline or require a bespoke kernel, and three of the notes record the paper's own table contradicting its "no overhead" claim [SliMLLM, anomaly 6; BAQ, Table 2 vs Sec. 4.5; SpQR, Table 4 PyTorch-sparse rows]. The regime also matters: weight-only mixed precision helps the memory-bound single-token case, whereas compute-bound prefill and batched serving need integer weights *and* activations [QUIK, Sec. 2; Atom, Sec. 3]. QUIK is noticeably slower than FP16 at small input sizes for small layers [QUIK, App. H].

---

## 8. Hidden assumptions and implementation tricks

**Bit accounting.** OWQ computes effective bits with the storage-favoured layout while the kernel uses the latency-favoured zero-filled layout (3.01 becomes 3.012), and uses 0.05 rather than 0.01 extra bits on OPT-125M/350M in rows labelled 3.01/4.01 [OWQ, App. B.2, Table 1 caption]. SliM-LLM's per-row, per-group floating-point scales and zero points are not counted in "2-bit"/"3-bit", so its gains at group sizes 64 and 32 come with a higher true rate [SliMLLM, Hidden assumptions]. SpQR's accounting covers only linear projections, and its zero-shot tables use 3.45-3.52-bit configurations while its perplexity tables use 3.89-3.96 [SpQR, Hidden assumptions, Table 7 note]. Atom's "W4A4" is 4.25 effective bits on 7B and the paper declines to use that metric [Atom, footnote 1]. ResQ never reports average bits; the note computes 4.5 for the 4/8 split at $r=d/8$ [ResQ, 2/3/4 bits]. QUIK's "4-bit" LLaMA-2 and Falcon rows include W8A8 Down-Proj/FC2 (about 27% of linear FLOPs on 70B) and 3.125% FP16 columns [QUIK, Fig. 11, Hidden assumptions]. AMQ compares at 2.35 bits against 2.25-bit baselines [AMQ, Table 3 caption].

**Selection and objective mismatches.** SliM-LLM searches the allocation with uncompensated fake-quantisation and executes with GPTQ [SliMLLM, Alg. 2]. BAQ computes ranges once from pre-quantization weights although GPTQ feedback changes later columns [BAQ, Sec. 7]. OWQ's range search minimises weight-space RTN error, not output error [OWQ, Hidden assumptions]. AMQ searches with HQQ and deploys with AWQ [AMQ, core problem]. Q-Palette's data-free error term comes from a Gaussian matrix and is never measured on the real weights [Q-Palette, Hidden assumptions].

**Evaluation leakage into the allocation.** AMQ scores candidates on 128 WikiText-2 train samples and reports WikiText-2 test perplexity [AMQ, Calibration]. SliM-LLM calibrates and evaluates on WikiText-2; with that calibration its OmniQuant-based variant is worse than OmniQuant on C4 at 2 bits for LLaMA-1-7B (14.99 vs 12.97) and LLaMA-2-7B (18.18 vs 15.02) while slightly better on WikiText-2 [SliMLLM, Tables 2, 10]. BAQ's LLaMA2-13B result calibrates on WikiText-2 and shows 54.44 on WikiText-2 against 253 on C4 and 1806.89 on PTB [BAQ, Table 3]. An allocation is one more set of parameters fitted to the calibration set, and none of these papers tests its stability across calibration sets. The only direct evidence is AMQ's pruning ablation: switching WikiText-2 to C4 changes which one or two extra layers are excluded and moves C4 perplexity by at most about 0.2 at 2.5 bits and not at all at 3.5-4 bits [AMQ, Table 5].

**Two calibration sources.** QUIK takes outlier indices from 512 Pile sentences and Hessians from 128 C4 samples, relying on a borrowed, untested assumption that outlier features are fixed per layer across datasets [QUIK, Calibration]. Atom's footnote that one reorder index shared across all Mixtral experts gives "similar" accuracy points the same way, without numbers [Atom, footnote 4].

**Uniform budgets imposed by hand.** OWQ spreads the extra-bit budget evenly over the linear layers of a block and calls per-layer tuning "prohibitively expensive" [OWQ, p.5, p.12]. BAQ and SliM-LLM give every layer the same average [BAQ, Sec. 4.3; SliMLLM, Cross-layer section]. QUIK uses 256 columns per layer regardless of width, which is 12.5% of OPT-1.3B's hidden size and 2.77% of OPT-66B's [QUIK, p.13].

**Baseline asymmetries.** OWQ's GPTQ baselines use true-sequential and act-order; OWQ itself does not [OWQ, p.5]. SqueezeLLM's grouped GPTQ baselines use activation ordering, which makes their inference 0.2-0.4x of FP16 speed [SqueezeLLM†, Hidden assumptions]. AMQ's Llama-3.1 GPTQ baselines are broken in places (8B w4 worse than w3; 70B w3 and w4 at $10^4$) and its Qwen2.5-7B w3 baseline rows duplicate the Llama-3.1-8B rows digit for digit [AMQ, App. H notes]. BAQ's Table 1 has identical GPTQ accuracy cells for OPT-13B and OPT-30B [BAQ, Table 1 note].

**Tricks that carry real weight.** Fitting quantizer statistics without the outliers [SpQR, Sec. 4.1]; not forcing the min-max range to include zero for small groups [SpQR, p.6]; storing the compensated rather than the original value at outlier positions [SpQR, Sec. 4.1]; a balanced CSR kernel with a fixed number of nonzeros per thread [SqueezeLLM†, p.6]; scaling gradients by $10^3$ to avoid underflow when forming averaged Hessians [GuidedQuant, p.5]; the $\pm0.005$-bit selection tolerance on the archive [AMQ, App. C]; rotating on the input side only and sharing the rotation among layers with the same input so online rotations per block drop from 14 to 4 [Q-Palette, p.5]; per-token dynamic activation scales, which make every layer re-fit its quantizer to whatever input arrives [QUIK, Sec. 3.3; Atom, Sec. 4.3].

---

## 9. Competing explanations and contradictory evidence

**9.1 Is the sensitive structure column-shaped?** OWQ, QUIK, Atom and SliM-LLM assume yes: sensitivity follows input-feature energy, and SliM-LLM further assumes salient columns are spatially clustered [OWQ, p.3; SliMLLM, p.5]. SpQR says only partly: on LLaMA-65B it finds row outliers, attention-head stripes, rotary-period patterns and unstructured outliers, and reports unstructured selection as more efficient than row or column criteria [SpQR, Sec. 3.2, Fig. 4]. The two camps are not measuring the same thing: OWQ ranks by the no-compensation score (2.2), SpQR by the compensated score inside a running GPTQ, at different base precisions and with different grouping. By (2.4) the compensated score discounts columns that are predictable from others, which would make it less column-dominated **[inference]**. No note reports a head-to-head at equal counted bits on the same model; SqueezeLLM's comparison places SpQR at 3.94 bits (5.87) against SqueezeLLM at 4.05 (5.79) on LLaMA-7B [SqueezeLLM†, Table 1].

**9.2 Layer-wise or end-loss sensitivity?** SqueezeLLM reports the final-loss objective ahead of the layer-wise one by up to about 0.3 C4 perplexity (LLaMA-7B, 3 bits) [SqueezeLLM†, Fig. D.4]. GuidedQuant reports large gains from loss guidance at 2 bits and almost none at 4 [GuidedQuant, Table 3]. Against this: LNQ with the pure layer-wise objective loses to diagonal-Fisher SqueezeLLM at 3-4 bits on Llama-2-7B (5.89 vs 5.74; 5.26 vs 5.23) and on Llama-3-70B (4.57 vs 4.12) despite a stronger solver [GuidedQuant, Tables 3, 10], while layer-wise GPTQ with grouping matches dense-only SqueezeLLM at equal counted bits on LLaMA-7B [SqueezeLLM†, Table 1]. And the advantage of loss guidance mostly disappears after end-to-end fine-tuning at 3 bits (5.53 vs 5.50) [GuidedQuant, Table 15]. A consistent reading is that the choice of weighting matters in proportion to how large the perturbation is, and that format changes (grouping, sparsity, fine-tuning) absorb much of it. BAQ's failed global level (Section 5) is evidence that layer-wise quantities cannot be traded across layers; it comes without numbers.

**9.3 Is damage a function of error norm?** The linear surrogate (2.8) says yes after normalisation, and Q-Palette's Table 10 shows a Gaussian-assumed error term performing as well as the true one even without rotation (7.34 vs 7.33) [Q-Palette, Table 10]. The perturbation study says no: at matched $\ell_2$ norm, magnitude-proportional perturbations are far better than Gaussian, uniform or Rademacher ones and inverse-proportional ones are catastrophic; LLaMA is much more sensitive than BLOOM to artificial perturbations at matched norm [PerturbationStudy, Fig. 4 prose]. These are not directly comparable: the perturbation study perturbs weights *and* activations at W8A8-equivalent intensity without rotation, reports figures without numbers, and uses a non-standard 2000-sample perplexity protocol [PerturbationStudy, coverage and Table 1 caveats]. The reconciliation I would propose is the Hessian: an isotropic error has expected cost $\propto\mathrm{tr}(H)$ regardless of shape, whereas shape matters exactly when error is correlated with the eigenstructure of $H$ or with outlier coordinates; rotation is what makes (2.8) legitimate **[inference]**. The perturbation study's own open question is whether the tolerance of large values is explained by small input second moments [PerturbationStudy, Limitations].

**9.4 Does more effective rank help or hurt?** Raising the effective rank of $H$ (diagonal scaling, whitening) makes the analytic Gaussian scale accurate (median log-gap 0.445 with no preprocessing, 0.187 with Hadamard, 0.0298 with diagonal scaling plus Hadamard, 0.00406 with whitening plus Hadamard) but makes the best achievable loss worse by factors 3.63 and 20.8 relative to Hadamard alone, because it removes the low-eigenvalue directions GPTQ uses for compensation [ScaleSensitivity, Table 9, pp.9-10]. In the language of Section 2.3: equalising $H$ destroys the sink. This is in tension with the BAQ appendix, where full incoherence both removes the allocation gain *and* gives much better absolute perplexity than allocation alone (48.79 vs 207.66 C4 on OPT-125M) [BAQ, Tables 1, 4]. The two are compatible, since Hadamard-type rotation preserves the spectrum of $H$ while whitening does not [ScaleSensitivity, p.50], but no note tests allocation under whitening.

**9.5 Does Fisher weighting track reconstruction error?** In KV-cache quantization, Fisher-weighted centroids have *higher* raw reconstruction error and lower perplexity than unweighted ones [CoupledQuantization, p.8, as indexed in the notes; activation quantization, not weights]. This is the cleanest statement in the collection that the layer MSE and the end loss can disagree in sign.

**9.6 Is 4-bit GPTQ a sound reference for sensitivity studies?** Several notes record baselines that violate monotonicity: 4-bit GPTQ worse than RTN on LLaMA-65B WikiText-2 (4.10 vs 3.92) [OWQ, Table 2]; Llama3.2-3B 4-bit GPTQ worse than RTN (9.32 vs 8.69) [FirstOrderError, Table 2]; "several W4 baselines perform worse than their W3 counterparts" and W4 more perturbation-sensitive than W3 on Llama-3.1-8B [ScaleSensitivity, p.48]; QUIK-4B with A4 beating W4A16 GPTQ on Llama2-7B (5.84 vs 6.24) [QUIK, Table 11]. Sensitivity rankings derived by quantizing one unit at a time with such a quantizer inherit its noise. A reviewer made the same point about a rejected sensitivity study: its conclusions were "tied to one quantizer" [Rejected-b2, row 4].

**9.7 Reported gains versus noise.** Run-to-run variation is rarely reported. Where it is: SpQR's seed spread on LLaMA-65B is tiny (3.75 ± 0.003 on WikiText-2) [SpQR, App. H]; OWQ's is small on WikiText-2/C4 but 9.56 ± 1.86 on LLaMA-65B PTB [OWQ, Table 11]; FOEM's $\beta$ sweep jitters by about 0.5 perplexity between adjacent settings at 3 bits on Llama3-8B [FirstOrderError, Table 6]; AMQ's search noise is about 0.05 [AMQ, Table 10]; non-monotone outlier-count results in QUIK come with no noise estimate [QUIK, Table 10]. Most 4-bit "wins" of mixed precision in Section 6.6 are inside these bands.

---

## 10. Findings buried in appendices

- **Key/query coupling.** Weak columns must be kept in both $W_k$ and $W_q$; this is the strongest inter-layer result in OWQ and exists only in its Table 13 [OWQ, App. C].
- **Incoherence removes within-layer allocation gains,** and combining BAQ with a Haar transform hurts PTB (223.14 vs 214.09). The appendix introduction calls this "further improvements" while the main text says "only marginal gains" [BAQ, App. C, Sec. 10].
- **Allocation rescues the un-rotated model** (8063.91 → 7.34 at 3.25 bits), and a Gaussian-assumed error is as good as the true one [Q-Palette, Table 10, p.26].
- **Fractional bit-widths cut the bit-allocation gap about fivefold**; with integer-only palettes the gap is the same for VQ and TCQ, and after going fractional the remaining gap is dominated by quantizer distortion [Q-Palette, Table 6, p.16].
- **The linear surrogate weakens at 2 bits** (6.69 vs 6.47) and is fine at 3 [Q-Palette, Table 9, p.25].
- **Data-free uniform 2-bit is unusable on Llama-3.1-8B** (TCQ-2 37.95, VQ-2 5905.08); non-fusion latency allocation at equal throughput is still 20.33 / 119.72 [Q-Palette, Table 8, p.25].
- **One row-group is enough.** $g=1$ gives almost all of GuidedQuant's gain; 13B at 2 bits is non-monotone in $g$ (7.32, 7.18, 7.26) [GuidedQuant, Table 13, p.22].
- **Dense-and-sparse still helps on top of loss guidance** at 2 bits (LNQ+GQ 8.83 at 2.01 bits vs 8.00 at 2.22 bits with 0.45% FP16 weights) and not at 4 (5.21 vs 5.20) [GuidedQuant, Tables 3, 17].
- **Raising dense precision beats adding sparsity at equal size** [SqueezeLLM†, Table D.4, p.18], and the optimal outlier fraction is 0.2-0.5%, well under the 1% cap of the main text [SpQR, App. E].
- **$\beta_1$ dominates $\beta_2$** in SpQR's group grid except at $\beta_1=4$, where the 3-bit second-level quantizer breaks (3.581 → 4.23 as $\beta_2$ goes 4 → 128) [SpQR, Table 5].
- **Rightmost-column outliers are an order artefact** that disappears when the quantization order is shuffled [SpQR, App. A].
- **100 search iterations give the same frontier as 400**, and greedy allocation costs more than the search and is worse [AMQ, Tables 10-12].
- **W4A4 with FP16 sink columns matches or beats W4A16 GPTQ on OPT**; outlier count is non-monotone [QUIK, Table 10, App. A].
- **Outlier count is free at run time once non-zero** [QUIK, App. I], and QUIK is slower than FP16 at small sequence sizes for small layers [QUIK, App. H].
- **Group size is a hidden bit-width knob.** SliM-LLM at 2 bits on LLaMA-3-8B: 39.66 (g128), 29.84 (g64), 16.93 (g32), with uncounted scale storage rising accordingly [SliMLLM, Table 7].
- **HIP does not flatten the scale landscape**; the smaller spread after rotation is because the scale rules agree more, not because curvature is lower [ScaleSensitivity, Figs. 13-14 prose, p.45].
- **Table anomalies to avoid.** SliM-LLM Table 9 has 3-bit cells below FP16 and Table 6 has entries equal to 3-bit or FP16 values [SliMLLM, anomalies 1-2]; SqueezeLLM Table E.7 is probably a 3-bit experiment labelled 4-bit [SqueezeLLM†, calibration section]; SpQR's Falcon-7B 3.92-bit PTB cell extracts as "19.114" [SpQR, Table 2 caveat].

---

## 11. Failed approaches and rejected submissions

### 11.1 Negative results reported inside the papers

| Approach | What happened | Source |
|---|---|---|
| Global equal-marginal-loss level across layers (column water-filling) | very different per-layer averages and "notable degradation"; no numbers | [BAQ, p.5] |
| Column allocation after full incoherence | about 2% gain on C4/Wiki2, worse on PTB | [BAQ, Table 4] |
| Truncation applied to plain GPTQ | 12.88 → 48.26 on OPT-6.7B | [OWQ, p.5] |
| Weak columns by weight magnitude | 14.77 (OPT-6.7B), 10.12 (LLaMA-7B) vs 11.23, 6.64 | [OWQ, Table 7] |
| Weak columns in $W_q$ without $W_k$ | 111.57 | [OWQ, Table 13] |
| Row- or column-structured outliers at equal memory (SpQR's setting) | slower perplexity reduction than unstructured; figure-only | [SpQR, Fig. 4] |
| 16-bit group statistics | 3.84 at 3.67 bits vs 3.74 at 3.63 bits with 3-bit statistics (LLaMA-65B) | [SpQR, Table 3] |
| Diagonal-Fisher k-means, dense-only, 2 bits | 35.49 / 41.02 / 9.44 (LLaMA2-7B / 13B / 70B) | [SqueezeLLM†, Table F.10] |
| A LUT per group, with or without 0.05% sparsity | worse than dense-and-sparse; figure-only | [SqueezeLLM†, Fig. D.3] |
| More sparsity instead of one more dense bit | 3-bit + 1.5% (3.98 b) loses to 4-bit dense (4.04 b) | [SqueezeLLM†, Table D.4] |
| Random and head-tail group allocation | "ineffective and even result in performance degradation"; plot only | [SliMLLM, Fig. 5 prose] |
| ILP allocation (as implemented in SliM-LLM) | loses to the 1-D paired search on all four sizes | [SliMLLM, Table 4] |
| One-shot and greedy layer allocation from single-layer sensitivities | lose to search; greedy also costs more | [AMQ, Tables 11-12] |
| RTN as the search proxy; CART and Gaussian-process predictors | rejected; no numbers | [AMQ, App. E] |
| Search without pruning on 70B | never visits configurations near 4.25 bits; figure-only | [AMQ, Figs. 9-10 prose] |
| 4-bit Down-Proj in W4A4 | 8.87 / 7.78 / 6.91 vs 5.84 / 5.28 / 3.74 | [QUIK, Table 7; Table 11 prints 8.78 for 7B] |
| Latency-constrained allocation without fusion | 20.33 vs 7.79 with fusion at matched throughput | [Q-Palette, Table 8] |
| Analytic Gaussian scale without rotation | 930,372.777 WikiText-2 PPL on Llama-3.1-8B W3 | [ScaleSensitivity, Table 1] |
| Exact first-order correction ($\beta=1$) | worse than GPTQ (10.37 vs 9.86) | [FirstOrderError, Table 6] |
| Whitening to equalise sensitivities | best-loss ratio 20.8 vs Hadamard | [ScaleSensitivity, Table 9] |

### 11.2 Rejected submissions (reviews only; papers and rebuttals not read)

The following comes from quick readings of OpenReview threads: ratings, the first few hundred characters of each review's weaknesses and of the meta-review, and the decision [Rejected-b2, header]. Nothing here is a statement about the papers' content beyond what reviewers wrote.

- **CVXQ, "LLM Compression with Convex Optimization, Part 1"** (ICLR 2025; scores 3, 3, 3, 3; reject). Reasons given: per-weight bit depths with no hardware story; no comparison to other mixed-precision methods; perplexity-centric evaluation [Rejected-b2, row 5].
- **SliM-LLM** (ICLR 2025 submission; scores 5, 5, 5, 6, 6; reject). Reasons given: the quantized Llama-2-7B ran slower than FP16 in the authors' own Table 5; equation errors (KL divergence applied to non-distributions) [Rejected-b2, row 14]. The summary states from memory, to be verified, that the paper later appeared at ICML 2025; the paper note independently records ICML 2025 on page 1 of the read PDF [Rejected-b2, "What stands out"; SliMLLM, header]. The reviewers' two objections line up with what the paper note found: slower-than-GPTQ throughput in every cell of Table 5, and KL taken after a softmax on layer outputs [SliMLLM, Table 5, App. D].
- **"From Comprehensive Study to Low-Rank Compensation"** (NeurIPS 2023; scores 7, 5, 4, 6; reject). Reasons given: sensitivity conclusions tied to one quantizer; fine-grained/zero-shift quantization not new [Rejected-b2, row 4].
- **IMPQ** is listed only as "desk-rejected" in the queue of threads found by search but *not yet read*; MixLLM, CMPQ, BAQ, MXSens and "MoE global mixed precision" are in the same unread queue [Rejected-b2, Queue]. No reviews were read for any of these, so nothing can be said about them here. In particular, the BAQ entry is a queue item only; the BAQ paper note above is a reading of the arXiv preprint, marked "Preprint. Under review." [BAQ, header].

The review summary's own synthesis is that "slower-than-FP16 inference is fatal for mixed precision" and that "per-weight bit allocation without a kernel is rejected outright" [Rejected-b2, "What stands out"]. That is the cost-model failure of Section 1 as seen by reviewers.

---

## 12. Open problems

1. **A direct test of additivity.** No note reports the measured end-loss change of quantizing two layers jointly against the sum of the two single-layer changes on an LLM. The evidence is indirect: failure of one-shot/greedy allocation with a confound [AMQ, Table 12], the 2-bit gap between linear and measured loss terms [Q-Palette, Table 9], and BRECQ's CNN-only pairwise terms [BRECQ, Sec. 2.6]. The measurement is cheap relative to any search.
2. **Sensitivity under sequential, error-compensating quantizers.** Every allocator computes sensitivities with a quantizer or background different from the one deployed (HQQ vs AWQ; fake-quant vs GPTQ; FP gradients vs quantized prefix). Whether an allocation chosen for one transfers to another is tested only by a figure on frontier samples [AMQ, Fig. 6]. Whether upstream error changes downstream sensitivity is untested everywhere.
3. **Stability of the allocation across calibration sets, sample counts and seeds.** Untested except for AMQ's pruning step [AMQ, Table 5]. Since allocations can assign zero bits to a column [BAQ, Sec. 5] or exclude a layer from low precision, this is a second route to calibration overfitting.
4. **Cross-layer budget for within-layer schemes.** OWQ, BAQ and SliM-LLM all fix the same budget per layer, and BAQ's attempt at a global level fails without explanation [BAQ, p.5]. Combining an end-loss layer coefficient $a_l$ with a within-layer $c_j$ in one water-filling problem has not been tried in any note **[inference that it is the natural next step]**.
5. **Allocation jointly with transforms.** Stated as future work by BAQ [BAQ, p.10] and by AMQ (rotation not explored) [AMQ, Limitations]. Section 6.4 suggests the gain should move from within layers to across layers, but the evidence is one experiment per side.
6. **A rate model that is valid at 2-3 bits.** The $c\,2^{-2b}$ law is off by about 1.9x for scalar quantizers at 2 bits [Q-Palette, Table 5], ignores clipping, and ignores the bit-dependent scale sensitivity [ScaleSensitivity, Fig. 4]. Using measured per-unit distortion curves in place of the law is what Q-Palette's discrete formulation does at layer level; nobody does it at column or group level.
7. **Which shape of protected set is best at equal counted bits and equal latency?** Columns, groups, sparse elements and subspaces have never been compared under one accounting and one kernel budget. The notes show each paper counting bits differently (Section 8).
8. **Separating the sink effect from the removal effect.** Equation (2.5) predicts a benefit of protected columns that depends on $H_{QF}H_{FF}^{-1}H_{FQ}$, not on $H_{FF}$ alone. Neither OWQ nor QUIK ablates it [QUIK, Limitations].
9. **Is Down-Proj sensitivity a range problem or an accumulated-error problem?** Table 11 of QUIK points to range, but controls with full-precision upstream layers are missing [QUIK, Limitations].
10. **First-order terms in allocation.** All sensitivity metrics here are second-order or squared first-order. FOEM shows the drifted-point gradient matters for compensation inside a layer [FirstOrderError, Tables 2, 6]; whether a signed first-order term would change which units are sensitive is open.
11. **Hardware-true cost in the objective.** Only Q-Palette optimises profiled latency, and its latency model assumes additivity over fusible groups plus a uniformly distributed overhead [Q-Palette, Eq. 4, Hidden assumptions]. Sub-4-bit weights-and-activations with real kernels are absent: QUIK has nothing below 4 bits because INT4/INT8 are the supported types [QUIK, 2 vs 3 vs 4 bits], and Atom's W3A3 has no hardware story [Atom, 2 vs 3 vs 4 bits].
12. **Task dependence of sensitivity.** GSM8K collapses far faster than multiple-choice accuracy under the same allocation (Llama-3.1-8B at 2.5 bits: 2.35 vs FP16 50.57) [AMQ, Table 2]; ResQ sees the same at W4A4 [ResQ, Table 2]. Allocations are chosen on perplexity- or JSD-type objectives and evaluated on tasks whose sensitivity profile may differ.

---

## 13. Sources

Notes actually used, with read coverage as stated in each note.

| Note file | Paper | Read coverage stated in the note |
|---|---|---|
| `BAQ.md` | BAQ: Efficient Bit Allocation Quantization for LLMs (arXiv 2506.05664v1) | all 17 pages (main, references, Appendices A-C); Figs. 1-4 as captions/axis labels only, curve values not readable |
| `AMQ.md` | AMQ: AutoML for Mixed-precision Weight-Only Quantization (arXiv 2509.12019v1) | pages 1-19 of 19 in full incl. Appendices A-H; all figures caption-only; Table 5 partly ambiguous (merged cells) |
| `SliMLLM.md` | SliM-LLM (ICML 2025; arXiv 2405.14917v2) | 21 of 21 pages, text only; plots not read; APTQ/LLM-MQ rows ambiguous; several appendix tables flagged inconsistent |
| `Q-Palette.md` | Q-Palette (NeurIPS 2025; arXiv 2509.20214v2) | pages 1-27 in full incl. Appendices A-H; Figs. 2-5 values not available; one ambiguous cell in Tables 2/7; noise-scale formula ambiguous in extraction |
| `LLM-Mixed.md` | QUIK: Towards End-to-End 4-Bit Inference (arXiv 2310.09259v2); filename is a nickname | all 16 pages incl. Appendices A-I; figures caption-only; Tables 3, 9, 10, 14 reconstructed from run-together rows; GPTQ objective in the note is [FROM MEMORY] |
| `OWQ.md` | OWQ (AAAI 2024; arXiv 2306.02272v4) | all 13 pages incl. Appendices A-D; Figs. 2-3 no data; bar-label pairing in Figs. 4-5 ambiguous |
| `SpQR.md` | SpQR (arXiv 2306.03078v1) | all 26 pages incl. Appendices A-K from pypdf text; figures not viewed; Eq. 2-4 and parts of Alg. 1 reconstructed, some indices [FROM MEMORY]; venue [FROM MEMORY] |
| `OutlierSuppressionPlus.md` | **SqueezeLLM** (misfiled PDF; ICML 2024; arXiv 2306.07629v4). Not Outlier Suppression+ | pages 1-23 of 23 incl. Appendices A-I; figure curve values not readable |
| `SqueezeLLM.md` | **QLoRA** (misfiled PDF; arXiv 2305.14314v1). Used only for the double-quantization overhead; not cited as SqueezeLLM | all 26 pages from pypdf text; figures not numerically readable |
| `GuidedQuant.md` | GuidedQuant (ICML 2025; arXiv 2505.07004v4) | all 27 pages incl. Appendices A-D; figures caption-only; Tables 8-9 long, single cells to be treated with care |
| `FirstOrderError.md` | First-Order Error Matters / FOEM (arXiv 2507.11017v2) | all 9 pages; no appendix in this version; typeface distinction between latent and FP weights lost in extraction, reconstructed by the note |
| `ScaleSensitivity.md` | Scale Sensitivity in Low-Bit PTQ (arXiv stamp 2609.37416v1) | all 56 pages incl. Appendices A-B from pypdf text; curve values in most figures not readable; equations reassembled |
| `PerturbationStudy.md` | What Makes Quantization for LLMs Hard? (AAAI 2024; arXiv 2403.06408v1) | all 8 pages; no appendix; figures via captions only; Table 1 reassembled, several odd cells flagged |
| `BRECQ.md` | BRECQ (ICLR 2021; arXiv 2102.05426v2); CNN paper | all 16 pages incl. Appendices A-B; figures via captions and surviving data labels |
| `Atom-verified.md` | Atom (MLSys 2024; arXiv 2310.19102v3) | all 14 pages; no appendix; Tables 1-2 reconstructed from one-cell-per-line extraction |
| `ResQ.md` | ResQ (arXiv 2412.14363v2) | all 18 pages incl. Appendices A-G; plotted values of Figs. 1(d,e), 3, 5, 6, 7 not readable |
| `OBC.md` | Optimal Brain Compression | all 20 pages incl. appendix A.1-A.11; used for one statement (p.3) |
| `EvaluatingQuantizedLLMs.md` | Evaluating Quantized LLMs | all 45 pages incl. Appendices A-F; used for one statement on per-layer-type kurtosis |
| `CoupledQuantization.md` | Coupled Quantization (KV-cache activations, not weights) | used for one statement (p.8) located by search; note not read in full for this chapter |
| `LLM-int8.md` | LLM.int8() | all 20 pages per the note; used for one statement (Sec. 3.2) located by search; note not read in full for this chapter |
| `rejected_papers/01-quick-review-summaries-batch2.md` | OpenReview review summaries (CVXQ, SliM-LLM, "From Comprehensive Study...", queue incl. IMPQ) | reviews only: ratings, first ~450 characters of weaknesses, first ~650 characters of meta-review, decision; papers and rebuttals not read; "later published" statements from memory |

Not used although named in the brief: there is no separate note for IMPQ or CVXQ papers (only the review-summary rows above), and `rejected_papers/00-quick-review-summaries.md` contains no entry relevant to this chapter beyond a remark that mixed-precision-specific searches were still to do. No page-marked source text under `ptq/inbox/text/` was consulted; all derivations not attributed to a note are marked **[inference]**.
