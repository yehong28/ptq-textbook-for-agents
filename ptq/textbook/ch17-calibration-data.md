# Chapter 17. Calibration Data: Selection, Construction and Sensitivity

**Status of evidence.** This chapter is written only from the reading notes in `ptq/papers/` and the review summaries in `ptq/rejected_papers/`. Citations have the form [Note, Table/Figure/page], where the table, figure and page numbers are those of the underlying paper as recorded in the note. Flags from the notes ([FROM MEMORY], "figure not read", "inferred mapping") are carried over. Statements marked **[Inference]** are this chapter's own reasoning and are not claims of any paper. No number here was re-verified against a PDF in this pass.

Notation: $W\in\mathbb{R}^{d_{out}\times d_{in}}$, calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$ ($n$ = number of calibration *tokens*, $n = N\cdot L$ for $N$ sequences of length $L$), proxy Hessian $H=XX^\top$, quantizer $Q$, step $\Delta$, bits $b$, $\hat W$, $E=W-\hat W$, and layer objective $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. Papers that write $H=2XX^\top$ (GPTQ, OBC), $H=\frac{2}{N}\sum X_nX_n^\top$ (ScaleSensitivity) or $H = X^\top X$ with $X\in\mathbb{R}^{n\times d_{in}}$ (GuidedQuant) differ from this only by a constant or a transpose.

---

## 1. Motivation and the fundamental problem

Every data-dependent PTQ method replaces the question "does the quantized model behave like the original?" by "does it behave like the original *on a few hundred sequences of text that someone picked*?". The pick is almost always inherited: 128 segments of 2048 tokens from C4 for GPTQ [GPTQ, p.6], a small Pile subset for AWQ [AWQ, Sec. 5.1 p.7], 128 WikiText2 segments for OmniQuant [OmniQuant, Sec. 4.1 p.7], RedPajama for SpQR and AQLM [SpQR, Sec. 5 p.8; AQLM, p.7]. The original GPTQ paper has no ablation over sample count, sequence length, dataset or seed, and reports no variance anywhere [GPTQ, "Calibration sensitivity evidence: none"]. The same is true of most of the papers that followed: of the notes consulted for this chapter, GPTQv2, GuidedQuant, FirstOrderError, SpQR (apart from one seed study), QuaRot, Atom, MagR, SliM-LLM, BAQ, VPTQ, BiLLM and ZeroQuant-V2 (apart from one seed study) all record "no calibration-sensitivity experiment" [the corresponding notes, calibration sections].

Three things make the choice matter in principle.

1. **The calibration set is the only channel through which the data distribution reaches the quantizer.** For a layer-wise method, everything it knows about the inputs is the second-moment matrix $H$; for AWQ it is a vector of per-channel mean magnitudes; for block-wise learned methods it is the set of block inputs and full-precision block outputs. Section 2.1 makes this precise.
2. **The quantizer optimises a proxy on that set, and the proxy is not the deployed loss.** The more freedom a method has to lower the proxy, the more it can fit idiosyncrasies of the sample.
3. **The evaluation is frequently drawn from the same corpus as the calibration set.** GPTQ's C4 perplexity is "not fully zero-shot" [GPTQ, Tables 11-12 captions, p.14]; OmniQuant, QuaRot, SpinQuant, DuQuant, Atom, SliM-LLM, ResQ and the weight-activation setting of GuidedQuant calibrate on WikiText2 and report WikiText2 perplexity as the headline [OmniQuant, Sec. 4.1; QuaRot, p.7; SpinQuant, Sec. 4.1; DuQuant, App. C; Atom-verified, Sec. 5.1; SliMLLM, p.6; ResQ, App. C; GuidedQuant, p.9].

Against this, the dominant empirical message of 2023-2024 was that calibration data hardly matter: AWQ and OmniQuant report small cross-source perplexity changes at 3-4 bits [AWQ, Fig. 8; OmniQuant, Table A10], and a dedicated study found that for models newer than OPT even random punctuation works as GPTQ/AWQ calibration data at W4A16 [CalibrationOutliers, Findings 1-3, pp.5-6]. The central question of this chapter is how to reconcile "it hardly matters" with later evidence that at two bits the same change of calibration text moves a ten-task average by almost two points for some quantizers [FragCal, Table 3] and that in the llama.cpp ecosystem the presence or absence of *any* calibration decides whether a 2-3 bit file produces working code at all [BrokenOnArrival, Fig. 3, Table VI].

The answer developed below has four parts: (i) the size of the calibration-dependent term in the loss scales roughly like $4^{-b}$, so it is invisible at 4 bits and large at 2; (ii) the mapping from proxy loss to task accuracy is saturating at both ends, so sensitivity is concentrated in a band of "functional but damaged" models; (iii) methods differ by orders of magnitude in how many degrees of freedom they fit to the calibration set; (iv) most published calibration ablations vary one axis at one bit-width on one model with one seed, and many of the reported effects are inside seed noise.

---

## 2. Mathematics from first principles

### 2.1 Where calibration data enter: sufficient statistics by method

For any method whose per-layer objective is $\mathrm{tr}(EHE^\top)$, the calibration set enters only through $H$. Two calibration sets with the same $H$ at every layer give identical output. In GPTQ the dependence is explicit: the algorithm takes $W$ and $(H+\lambda I)^{-1}$ as its only inputs [GPTQ, Algorithm 1 p.5]. In the sequential pipeline $H$ at layer $\ell$ is computed from activations of the partially quantized prefix [GPTQ, p.6], so the calibration set also enters through the already-quantized layers, but still only via second moments at each layer.

Other families use different, lower- or higher-dimensional statistics.

| Method family | What is read from calibration data | Dimension of the statistic per layer | What is fitted to it |
|---|---|---|---|
| RTN, min-max, HQQ-style | nothing | 0 | nothing |
| llama.cpp imatrix | per-input-column mean squared activation, i.e. $\mathrm{diag}(H)$ [BrokenOnArrival, Sec. II-A p.2; formula is [FROM MEMORY] in the note] | $d_{in}$ | block scales via weighted least squares |
| AWQ | $s_X=$ per-channel mean $|x|$, plus the loss $\|Q(W\mathrm{diag}(s))\mathrm{diag}(s)^{-1}X-WX\|$ evaluated on $X$ [AWQ, Eq. 4-5 p.5] | $d_{in}$ for the search direction | one scalar $\alpha$ per layer, plus a clip threshold |
| GPTQ / OBQ lineage | $H=XX^\top$ | $d_{in}(d_{in}+1)/2$ | all $d_{out}d_{in}$ rounding decisions, through error feedback |
| GuidedQuant | $\bar H_k=X\,\mathrm{Diag}(s_k)X^\top$ with $s_k$ the mean squared end-loss gradient of group $k$ at each token [GuidedQuant, Eq. 7 p.5] | $g\cdot d_{in}(d_{in}+1)/2$ plus $n g$ token weights | whatever the downstream layer-wise solver fits |
| OmniQuant (LWC/LET) | block inputs on the quantized stream and FP block outputs [OmniQuant, Algorithm 1 p.13] | not reducible to moments (block is nonlinear) | clipping strengths $\gamma,\beta$ per channel/group and LET factors, by SGD for 20-40 epochs |
| SignRound-type | block inputs/outputs | not reducible | per-weight rounding offsets and scales by signed gradient steps (200 iterations in [FragCal, Table 1 p.4]) |
| AQLM | block inputs/outputs | not reducible | codebooks and codes, then block fine-tuning [AQLM, App. A p.13] |

The table already predicts the ordering of calibration sensitivity found empirically in Section 6: methods that fit one scalar per layer from first-moment statistics should be nearly indifferent to the sample; methods that iterate a nonlinear objective over the sample for many epochs should be the most responsive, for better (they can extract task-relevant signal) and for worse (they can overfit).

### 2.2 Estimation error and the overfitting ratio

Let $\Sigma=\mathbb{E}[xx^\top]$ be the second moment of the layer input under the deployment distribution, and let $H_n=\frac1n XX^\top$ be its calibration estimate (normalised per token so the two are comparable). The deployed layer loss of an error matrix $E$ is

$$\mathcal{L}_{\text{out}}(E)=\mathrm{tr}(E\Sigma E^\top)=\underbrace{\mathrm{tr}(EH_nE^\top)}_{\text{what is minimised}}+\underbrace{\mathrm{tr}\big(E(\Sigma-H_n)E^\top\big)}_{\text{generalisation gap}} .$$

If $E$ is independent of the sample and $\mathbb E[H_n]=\Sigma$, the gap has mean zero. A domain shift can invalidate the second condition even for a fixed quantizer. Error feedback can violate the first by choosing $E$ using $H_n$. Its objective discounts errors in low-energy directions of that calibration set.

**Derivation [Inference; the OBS step itself is standard, GPTQ Eq. 2].** Take one row $w$ and one coordinate $q$ with rounding residual $e=w_q-Q(w_q)$. The OBS-optimal perturbation of the row, including the forced change of coordinate $q$, is

$$\delta=-\frac{e}{[H_n^{-1}]_{qq}}\,H_n^{-1}e_q ,$$

with in-sample cost $\delta^\top H_n\delta=e^2/[H_n^{-1}]_{qq}$. The cost of the same perturbation under $\Sigma$ is

$$\delta^\top\Sigma\,\delta=\frac{e^2}{[H_n^{-1}]_{qq}^2}\;e_q^\top H_n^{-1}\Sigma H_n^{-1}e_q .$$

Define the overfitting ratio $\rho_q=\delta^\top\Sigma\delta\,/\,\delta^\top H_n\delta$. Suppose for clarity that $\Sigma$ and $H_n$ share eigenvectors $u_i$, with eigenvalues $\sigma_i$ and $\lambda_i$. Then

$$\rho_q=\frac{\sum_i u_{iq}^2\,\sigma_i/\lambda_i^2}{\sum_i u_{iq}^2/\lambda_i}=\sum_i p_i\,\frac{\sigma_i}{\lambda_i},\qquad p_i=\frac{u_{iq}^2/\lambda_i}{\sum_j u_{jq}^2/\lambda_j}.$$

So $\rho_q$ is an average of the ratios (deployment second moment)/(calibration second moment) over eigen-directions, with weights proportional to $u_{iq}^2/\lambda_i$. A small $\lambda_i$ matters only to the extent that coordinate $q$ projects onto that direction. A domain shift that increases the corresponding second moment can then be costly. Compensation is "free" in a direction the calibration set never visits; it is not free if deployment visits it.

Three consequences follow.

- **Damping is a regulariser against calibration overfitting, not only a numerical fix.** Replacing $\lambda_i$ by $\lambda_i+\lambda$ bounds the inverse factors by $1/\lambda$ for $\lambda>0$. This substitution in the ratio also changes its denominator to the penalized training loss. To keep the original training loss, use $\rho_q(\lambda)=\big(\sum_i u_{iq}^2\sigma_i/(\lambda_i+\lambda)^2\big)/\big(\sum_i u_{iq}^2\lambda_i/(\lambda_i+\lambda)^2\big)$ under the same shared-eigenvector assumption. GPTQ introduces $\lambda=1\%$ of the mean diagonal for numerical stability of the Cholesky factorisation [GPTQ, p.5]; GPTQv2 raises it to 10% for ViTs "for improved generalization" [GPTQv2, Sec. 5.2 p.6]. Neither paper ablates it [GPTQ; GPTQv2, calibration sections].
- **The relevant sample size is the effective rank, not the token count.** $128\times2048$ tokens is 64 times $d_{in}=4096$ for LLaMA-2-7B [GPTQv2, p.4], yet the fraction of eigenvalues above 1% of the maximum falls from 0.112 (OPT-125m) to 0.019 (OPT-2.7b) [QuIP, Table 6 (C.1)], and some layers have a "fraction rank" of 0.1-1.42% under a 1% singular-value threshold [MagR, Table 2]. Token count is not the constraint; spectrum is. OBC meets the degenerate case directly: the $2048\times2048$ Hessian of ResNet50's last layer is rank-deficient with 1024 images, and augmentation is used to fix it [OBC, p.6, A.9 p.18].
- **Methods whose freedom *comes from* the near-kernel of $X$ are structurally the most exposed.** MagR moves weights within the near-null space of the calibration inputs before quantization; the note observes that the kernel of a finite sample is larger than that of the true distribution, and that the paper does not test this, the only evidence being a 0.04-0.07 PPL drift from the preprocessing alone [MagR, Table 1 and calibration section]. A rejected submission built on pushing $E$ into the null space of the activations drew the reviewer objection that it "depends heavily on calibration data" [rejected_papers/00, item 3; reviews only, paper and rebuttal not read].

A direct look at how far $H$ moves between calibration sets: across 18 layer comparisons, replacing Pile-128 by a task-supplemented mixture changes $H$ by 26.8% in relative Frobenius norm on average (7.0%-52.4%), keeps the top eigenvector almost fixed (mean cosine 0.977, above 0.93 in 18/18) and rotates the third eigenvector substantially (mean cosine 0.632, below 0.5 in 7/18) [FragCal, Table 52 p.38; seed 42 only]. The change is larger in `gate_proj` than `q_proj` and at mid/late depth (Llama-2: layer 0 `q_proj` 7.0%, layer 15 `gate_proj` 52.4%) [FragCal, Table 52]. This is the pattern the ratio $\rho_q$ says is dangerous: the dominant direction is stable, the sub-dominant ones are not.

It also explains why a method's own objective is useless for comparing calibration sets. GPTQ's Hessian-weighted loss drops by 75.13% on average when calibrated on the task-supplemented set, while its error measured on a fixed reference set rises by 3.90% and accuracy moves by +0.23 pp [FragCal, Tables 8, 28]. The first number is $\mathrm{tr}(EH_nE^\top)$ with a different $H_n$; it says nothing about $\mathrm{tr}(E\Sigma E^\top)$.

### 2.3 Why bit-width modulates sensitivity

**Magnitude of the calibration-dependent term [Inference from standard rounding-noise heuristics].** For a uniform grid with step $\Delta$ and independent rounding errors of variance $\Delta^2/12$, plain rounding gives $\mathbb{E}\,\mathrm{tr}(EHE^\top)=\frac{\Delta^2}{12}d_{out}\,\mathrm{tr}(H)$, and linear-feedback rounding replaces $\mathrm{tr}(H)$ by $\mathrm{tr}(D)$ from the LDL factorisation of $H$ [QuIP, §3]. The measured ratio $\mathrm{tr}(D)/\mathrm{tr}(H)$ is 0.540, 0.445, 0.399, 0.384 for OPT-125m to 2.7b [QuIP, Table 6]. Hence the part of the loss that calibration-driven compensation can remove is roughly

$$\frac{\Delta^2}{12}\,d_{out}\,\big(\mathrm{tr}H-\mathrm{tr}D\big),\qquad \Delta\propto 2^{-b},$$

a bit-independent fraction of a quantity that grows fourfold for each bit removed. Any perturbation of that fraction caused by changing calibration data is multiplied by the same $4^{-b}$. Between 4 and 2 bits this is a factor of 16 before clipping effects, which make it worse.

A data point on this scaling: with an entropy-coded grid, *uncalibrated* rounding beats clipped GPTQ at 4.125 and 3.125 bits on Qwen3-8B (WikiText-2 PPL 9.90 vs 10.10 and 10.75 vs 12.77) and only at 2.125 bits does Hessian-driven propagation become decisive (593 vs 57.51 for GPTQ and 13.97 for the entropy-coded GPTQ variant) [2507.18553-gptq-babai, Table 3; calibration 256×2048 FineWeb-Edu]. What the calibration set buys is small relative to grid design until about two bits.

**Saturating link from proxy loss to accuracy.** The scaling-law fit of TaskStratifiedScaling uses $\mathrm{Acc}_{adj}=\exp(-L)$ with $L=A\,N^{\alpha}(\log_2B)^{\beta}(\log_2C_b)^{\gamma}G^{\delta}$ [TaskStratifiedScaling, Eq. 1 p.4]. Under such a link,

$$\frac{\partial\,\mathrm{Acc}_{adj}}{\partial\ln L}=-L\,e^{-L},$$

which vanishes as $L\to0$ (near-lossless) and as $L\to\infty$ (collapsed), and has largest magnitude at $L=1$ **[Inference; the note makes the same qualitative point]**. A fixed relative change of the loss, which is what a change of calibration data produces, therefore moves accuracy only in a middle band. This yields three regimes:

| Regime | Typical setting | Expected response to calibration changes |
|---|---|---|
| Saturated | 4-bit weights, group 128 | none visible; everything within noise |
| Responsive | functional 2-3 bit models | largest |
| Collapsed | 2-bit single-pass on small models | none; nothing to recover |

The regimes are visible in data. At W4 every method's response to a calibration change is within ±0.08 pp; at W2, GPTQ and AWQ are collapsed on all twelve small-model cells (panel means 0.306 and 0.308, below data-free RTN at 0.314) and do not respond, while SignRound V2, OmniQuant and AQLM are functional and do [FragCal, Tables 2, 4, 18]. When GPTQ at W2 is just functional, on Llama-3.1-70B, it responds *more* than SignRound in absolute terms (+2.33 pp vs +0.86 pp) [FragCal, Table 5]. That single observation is hard to explain by "iterative methods use calibration data better" and easy to explain by position on the $Le^{-L}$ curve.

**The exponent itself changes with bits.** In the same law the elasticity of $L$ to the calibration count is $\partial\ln L/\partial\ln C_b=\gamma/\ln C_b$ (the law is in $\log_2C_b$, so $\gamma$ is not an elasticity in $C_b$; the diminishing return is built in) [TaskStratifiedScaling, derivation notes]. The fitted $\gamma$ is $-0.032$ pooled over 3/4/8 bits, $-0.103$ at 3 bits only, and about $-0.58$ at 2 bits for $N\ge4$B (prose only, no confidence interval, task level unspecified) [TaskStratifiedScaling, Table 1, Fig. 5 caption, Sec. 4.3.2 p.8]. Going from 8 to 1024 samples multiplies $L$ by about 0.96, 0.88 and 0.50 respectively (the note's arithmetic). The pooled $\gamma$ has a 95% CI that includes zero for the general law in both model families; only the knowledge-memorisation tier excludes zero, and barely ([-0.078,-0.002] on Qwen3) [TaskStratifiedScaling, Tables 7-8].

### 2.4 Scale and clipping: the curvature of the scale landscape

The step $\Delta$ (written $s$ in ScaleSensitivity) is itself chosen by a rule, and in calibration-based pipelines that rule looks at the data: AWQ's clip search, OmniQuant's learned clipping, SignRound's scale search, llama.cpp's imatrix-weighted scale search. How precisely must it be chosen?

**Setup [ScaleSensitivity, Sec. 3-4].** Symmetric grid $s\{-M_B,\dots,M_B\}$, $M_B=2^{B-1}-1$ (so $2^B-1$ levels; W2 is ternary). Normalised per-row loss

$$E(s)=\frac{(w-\Pi_s(w))^\top H\,(w-\Pi_s(w))}{\mathrm{tr}(H)},\qquad E^\infty(s)=\mathbb{E}_{Z\sim N(0,1)}\big[(Z-\Pi_s(Z))^2\big].$$

**Theorem (uniform convergence) [ScaleSensitivity, Theorem 1 p.4, proof pp.17-22].** If the weights are i.i.d. $N(0,1)$ and $r_{\mathrm{eff}}(H)=\mathrm{tr}(H)/\|H\|_{op}\ge C\log^8 d$, then

$$\mathbb{P}\Big(\sup_{s>0}|E(s)-E^\infty(s)|>\tfrac{2+12M_B}{\log d}\Big)\le C\,M_B\,d\,e^{-c\log^2 d}.$$

The proof splits $E(s)$ into a diagonal part $\frac{1}{\mathrm{tr}H}\sum_iH_{ii}r_i^2$ whose mean is $E^\infty(s)$ and an off-diagonal part with mean zero (the residuals $r_i$ are odd, independent and sub-Gaussian), and controls both with Hanson-Wright; uniformity in $s$ comes from a Lipschitz net for the diagonal part and from the fact that the off-diagonal part is piecewise quadratic in $s$ with at most $M_Bd$ breakpoints [ScaleSensitivity, pp.18-22]. The message for this chapter is that when the inputs have high effective rank the data drop out of the scale landscape entirely: the optimal scale depends on the weights alone. The note cautions that the bound is vacuous at practical widths (for $d=4096$ the right-hand threshold exceeds 1 already at W2 while $E^\infty\le1$) and that the result is for RTN on Gaussian weights, not for GPTQ [ScaleSensitivity, "Limitations: mine"].

**The limiting landscape.** Write $g(a)=\varphi(a)-a\,(1-\Phi(a))=\int_a^\infty(z-a)\varphi(z)\,dz$. Adding one level per side to a grid with $m$ positive levels only changes how $|z|>(m+\tfrac12)s$ is rounded, from $ms$ to $(m+1)s$, so

$$E^\infty(m,s)-E^\infty(m+1,s)=2\int_{(m+\frac12)s}^{\infty}\big[(z-ms)^2-(z-(m+1)s)^2\big]\varphi(z)\,dz=4s\int_{(m+\frac12)s}^\infty\big(z-(m+\tfrac12)s\big)\varphi(z)\,dz=4s\,g\big((m+\tfrac12)s\big).$$

Telescoping from $E^\infty(0,s)=1$:

$$E^\infty(m,s)=1-4s\sum_{j=0}^{m-1}g\big((j+\tfrac12)s\big)$$

[ScaleSensitivity, Corollary 2 p.29, p.38]. Equivalently it is the rounding loss of the infinite grid plus a clipping tail $4s\sum_{j\ge0}g((M_B+j+\frac12)s)$, the only place where the bit-width enters [ScaleSensitivity, Sec. 4.2 p.5]. The landscape has a unique non-degenerate minimiser $s^*(m)$, strictly decreasing in $m$ [ScaleSensitivity, Proposition 1].

**Scale-invariant curvature.** With $\kappa(m,s)=s^2\,\partial_s^2E^\infty(m,s)$,

$$E^\infty\big(m,s^*(1+\varepsilon)\big)-E^\infty(m,s^*)=\tfrac12\kappa\,\varepsilon^2+o(\varepsilon^2),$$

and $\kappa$ is invariant to rescaling the weights [ScaleSensitivity, Def. 1 p.6, pp.39-40].

| $B$ | 2 | 3 | 4 | 5 | 6 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| $s^*/\sigma$ | 1.2240 | 0.6508 | 0.3534 | - | 0.1055 | 0.0309 | - |
| $\kappa(M_B,s^*)$ | 1.01 | 0.456 | 0.182 | 0.0687 | - | 0.00287 | 0.000934 |

[ScaleSensitivity, B.1.3 p.44; Fig. 4 p.40.] A given relative scale error costs about 5.5 times more normalised loss at W2 than at W4 (the note's ratio). The roughly exponential decay of $\kappa$ is numerical, not proved [ScaleSensitivity, p.6].

**Link to calibration [Inference].** A calibration-dependent scale rule returns $s^*(1+\varepsilon)$ where $\varepsilon$ depends on the sample. The cost is $\frac12\kappa\varepsilon^2$: displacement alone is not a predictor of harm, displacement squared times curvature is. This is the right way to read the observation that calibration moves SignRound's scales far more than GPTQ's, and most at W4 (ratio of scale-CV changes 16.4×/68.1×/164.5× on Llama-2 at W2/W3/W4), exactly where the accuracy effect is nil [FragCal, Table 9 p.9]: the landscape is flattest there. The authors of that table draw the same negative conclusion ("not a predictor"); the curvature argument supplies a reason, but the two papers measure different quantities on different quantizers and the connection is not tested.

### 2.5 Why activation-magnitude scaling is nearly sample-independent

AWQ's per-channel scale is $s=s_X^{\alpha}$ with $s_X$ the mean absolute activation and $\alpha\in[0,1]$ picked on a 20-point grid [AWQ, Eq. 5, Sec. 5.1]. Its error analysis, for one weight scaled by $s$ with group step $\Delta\to\Delta'$, gives $\mathrm{Err}'/\mathrm{Err}=(\Delta'/\Delta)(1/s)$ [AWQ, Eq. 3 p.4]. The calibration set enters twice: through $s_X$, a first moment whose sampling error decays as $n_{\mathrm{eff}}^{-1/2}$ and which is dominated by a few persistent outlier channels, and through the argmin over 20 values of one scalar. Fitting one scalar per layer on hundreds of thousands of tokens cannot overfit in any meaningful sense **[Inference]**. The identity of high-magnitude channels also appears to be a property of the model more than of the data: sharing one reorder index across all Mixtral experts gives "similar" accuracy to per-expert indices [Atom-verified, footnote 4 p.11, no numbers], and DuQuant, which uses calibration only to locate outlier channels through mean activations, gets the same W4A4 perplexity from random token ids as from WikiText2 (LLaMA2-7B 6.25/7.86 vs 6.25/7.87) [DuQuant, Table E18 p.24; the note flags that the "WikiText2" row of E18 does not match the paper's own WikiText2 numbers elsewhere].

### 2.6 Sample count and sequence length

Three different things are called "calibration size".

- **Rank sufficiency.** $H$ must be invertible after damping. In the random-MLP model of ScaleSensitivity, $N_c\ge C\log^8d$ isotropic samples already give $r_{\mathrm{eff}}\gtrsim\frac12\min\{d,N_c\}$ [ScaleSensitivity, Theorem 5, p.28]: calibration sets asymptotically smaller than the width suffice for the effective-rank condition. Real activations are far from isotropic (Section 2.2), so this is a lower bound on what is needed, not an estimate.
- **Variance of fitted parameters.** For methods that train on the sample, more data reduce both bias and run-to-run variance. AQLM at 2.3 bits goes from 6.994 ± 0.127 at 128 sequences to 6.267 ± 0.005 at 4096 [AQLM, Table 8 p.16].
- **Coverage.** A sample of fixed token count can be many short sequences or a few long ones. Tokens within a sequence are correlated and positions differ in their statistics; the two allocations are not equivalent, and the notes contain only fragmentary evidence (Section 6.3).

### 2.7 Measuring a calibration effect

Gap closure, $\mathrm{GC}=100\,(A_{\text{new}}-A_{\text{ctrl}})/(A_{\text{FP}}-A_{\text{ctrl}})$, is the natural normalisation and is singular where it is least needed: as $A_{\text{ctrl}}\to A_{\text{FP}}$ the denominator vanishes. A $-0.18$ pp change at W4 becomes GC $=-155.4\%$ [FragCal, Table 11, pp.14-15]. Averaging per-model GC and applying GC to panel means are different statistics and must not be mixed [FragCal, p.4, p.17]. With $n$ models the smallest attainable two-sided sign-flip $p$-value is $2/2^n$, i.e. 0.03125 for six models [FragCal, p.5]; a six-model panel can never do better than that.

### 2.8 Selection as coverage

ZipCal selects calibration samples greedily by new vocabulary: $s^*=\arg\max_{s}|V(s)\setminus V_{\text{covered}}|$ [ZipCal, Eq. 1 p.3]. This is greedy maximisation of $f(S)=|\bigcup_{s\in S}V(s)|$, a monotone submodular function, for which the classical $(1-1/e)$ guarantee holds ([FROM MEMORY] in the note; the paper does not state it). Cost is $O(nk)$ set differences, really $O(nkw)$ with context $w$ [ZipCal, Lemma 3.1]. The implicit modelling assumption is that token-type coverage is a proxy for diversity of $H$; the paper never measures $H$ [ZipCal, Sec. 10].

GuidedQuant can be read as the opposite, model-dependent, form of selection: $\bar H_k=X\,\mathrm{Diag}(s_k)\,X^\top$ reweights each calibration *token* by the squared end-loss gradient at the layer output, and the unweighted GPTQ Hessian is the special case of equal weights [GuidedQuant, Eq. 6-7; the "$g=1$ is a per-token importance-reweighted Hessian" reading is the note's]. Derivation of the weights: with $Z=WX$ the layer output, a first-order expansion per output feature and squaring gives $\|\frac{\partial\ell}{\partial Z}\odot(WX-\hat WX)\|_F^2$, which by the chain rule $\partial\ell_i/\partial w_j=\frac{\partial\ell_i}{\partial Z_{ij}}x_i$ equals $n\sum_j(w_j-\hat w_j)^\top F_j(w_j-\hat w_j)$ with $F_j$ the empirical Fisher block of output channel $j$ [GuidedQuant, Remark 3.1, App. A p.14].

---

## 3. Historical development

**Vision-era PTQ (2020-2022).** AdaRound reported that 256 images suffice to stay within 2% of FP32 and that out-of-distribution images from a similar domain cost under 0.2% on average, at 4 bits only [AdaRound, Fig. 4 p.8; values in the plot not read]. BRECQ is the first clean bit-width interaction: on ResNet-18, going from 64 to 1024 calibration images is worth 0.3 points at 4 bits and 5.28 points at 2 bits, still rising at 1024, and synthetic (distilled) data lose 5.45 points to real data at 2 bits against about 0.4 at 4 bits [BRECQ, B.2 p.13, Fig. 3 p.14; series assignment by legend order, plot not seen]. BRECQ also argues that network-wise reconstruction fails *because* it overfits the calibration set, which is why it reconstructs block by block [BRECQ, p.4]. OBC documents the rank problem and shows augmentation is nearly irrelevant once damping is on (ResNet50 2-bit 70.71 vs 70.51) [OBC, Table 11 p.19]. All of this is CNN evidence.

**GPTQ (2022-2023)** fixed the convention of 128 × 2048 C4 tokens and gave no ablation [GPTQ, p.6]. Its successors (OWQ, ZeroQuant-V2, FOEM, VPTQ, BAQ) copy the setting [OWQ, p.5; ZeroQuant-V2-verified, App. B; FirstOrderError, Sec. 4; VPTQ, Sec. 5.1; BAQ, p.7].

**AWQ (2023)** made the first explicit robustness claim: GPTQ "may overfit the calibration set", shown on OPT-6.7B at INT3-g128 by swapping PubMed and Enron subsets of the Pile, and by a calibration-size curve in which AWQ with 16 sequences beats GPTQ with 192 [AWQ, Fig. 8, p.10].

**SpQR and the "training-distribution replica" convention (2023).** SpQR moved from C4 to RedPajama/RefinedWeb without ablating the switch, and it is unclear whether its GPTQ baselines used the same data [SpQR, calibration section]. AQLM kept RedPajama and scaled to 8M tokens, reporting that it "benefits more from larger calibration sets ... as opposed to direct methods like GPTQ which saturate accuracy at around 256 input sequences" (no table for the GPTQ claim) [AQLM, Sec. 4.3 p.8, App. C p.13].

**OmniQuant (2023-2024)** introduced gradient-trained quantization parameters on the 128-sample set and, in its appendix, the first source and count ablations at W3A16 and W4A4, concluding that effects are marginal [OmniQuant, Tables A10-A11 p.17].

**LLM-QAT (2023-2024)** showed, in a QAT setting, how strongly the training text determines which metric looks good: training on WikiText halves WikiText2 perplexity relative to the full-precision model while C4 perplexity and zero-shot accuracy get worse [LLM-QAT-verified, Table 3 p.8].

**"Diminishing effect" (2024).** CalibrationOutliers tested quality (RedPajama vs random punctuation), content (the evaluation task's own test data) and language of calibration data for GPTQ and AWQ at W4A16 and SmoothQuant at W8A8 on six models, and found OPT-6.7B sensitive and the newer models not [CalibrationOutliers, Sec. 4.1-4.3]. DuQuant cites it to justify not studying calibration selection [DuQuant, p.24, App. H].

**Deployment studies (2024-2026).** BF16Tradeoffs asserts, without a table, that random tokens suffice for INT8 GPTQ at 8B but degrade INT4, and uses instruction-style data in place of C4 [BF16Tradeoffs, Sec. 3.2 p.4]. EvaluatingQuantizedLLMs does not state calibration settings for its AWQ and SmoothQuant runs at all [EvaluatingQuantizedLLMs, calibration section].

**The sub-4-bit turn (2025-2026).** TaskStratifiedScaling made calibration count a scaling variable for GPTQ and found its exponent grows from 4 to 3 to 2 bits. ScaleSensitivity gave the curvature result of Section 2.4. FragCal held each quantizer's update rule fixed and changed only the calibration mixture across W2/W3/W4, seven quantizers and six models with paired seeds. ZipCal proposed model-agnostic selection, evaluated only at W4A16. BrokenOnArrival and TranslationEvaluation supplied field evidence from GGUF files at nominal 2-4 bits.

---

## 4. Algorithms in consistent pseudocode

### 4.1 The generic calibrated pipeline and its data-dependent steps

```
input : FP model with blocks B_1..B_T, calibration sequences C (N sequences, length L), bits b
A_fp <- embed(C); A_q <- A_fp
for t = 1..T:
    for each linear layer (W, input X) in B_t, X taken from A_q (sequential) or A_fp (parallel):
        # --- everything below is where C enters ---
        stats <- one of:
            none                                   # RTN
            diag(X X^T)                            # imatrix-style
            mean|X| per column                     # AWQ
            H = X X^T                              # GPTQ lineage
            H_k = X Diag(s_k) X^T                  # GuidedQuant; s_k from one backward pass on C
        Delta  <- scale_rule(W, stats)             # min-max | shrink search | weighted LS | learned
        W_hat  <- round_rule(W, Delta, stats)      # nearest | error feedback | learned offsets
    if method is block-wise learned:
        fit quantization parameters of B_t by SGD on || B_t(A_fp) - B_t^q(A_q) ||^2 over C
    A_fp <- B_t(A_fp);  A_q <- B_t^q(A_q)
```

`scale_rule` and `round_rule` are where methods differ in how much they extract from $C$.

### 4.2 GPTQ-aware scale selection (Proxy-static)

Fixing coordinate $q$ with residual $\epsilon_q$ and optimally compensating the remaining ones costs $\epsilon_q^2/U_{qq}^2$, where $U$ is the upper Cholesky factor of $(H+\lambda I)^{-1}$ [ScaleSensitivity, p.44]. Proxy-static keeps these weights but uses static rounding residuals of a frozen snapshot, so no per-candidate compensation pass is needed.

```
P <- argsort(diag H) descending;  W <- W P^T;  H <- P H P^T + lambda * mean(diag H) * I
U <- upper Cholesky factor with H^{-1} = U^T U
eta_k <- linspace(eta_min, eta_max, K), with the value nearest 0 snapped to 0
for each contiguous column group g:
    V <- copy(W[:, g])                              # includes compensation from earlier groups
    for each row r:
        Delta0 <- max_j |V[r, j]| / (2^(b-1) - 1)
        Delta[r, g] <- argmin_k  sum_{j in g} (V[r,j] - Q_{Delta0 * exp(eta_k)}(V[r,j]))^2 / U[j,j]^2
    run the standard GPTQ column loop on g with Delta[:, g]
```
[ScaleSensitivity, Algorithm 2 p.45.]

### 4.3 Weighted scale search with a diagonal statistic (imatrix-style)

The source paper describes the importance matrix only verbally; the formula below is flagged [FROM MEMORY] in the note and must be checked against llama.cpp before being relied on.

```
w_i <- mean over calibration tokens of X[i, :]^2          # diag(H)/n
for each block of weights x (256 weights for k-quants):
    (Delta, codes) <- argmin_{Delta, c}  sum_i w_i (x_i - Delta * c_i)^2
```
Supplying the matrix also switches Q2_K and Q3_K to this weighted search, so "calibrated vs uncalibrated" in that ecosystem changes the scale rule as well as the statistic [BrokenOnArrival, p.6].

### 4.4 Model-agnostic coreset selection (ZipCal)

```
input: corpus D, budget k
for s in D: V_s <- { lower(t) : t in tokens(s), t not special }
S <- {};  V_cov <- {}
for i = 1..k:
    s* <- argmax_{s in D \ S} |V_s \ V_cov|               # ties: most unique tokens
    S <- S + {s*};  V_cov <- V_cov U V_{s*}
return S
# multi-domain: run per corpus D_1..D_m, pool the m*k picks, embed with a small sentence encoder,
# then greedy k-centers: s* <- argmax_{s in P \ S} min_{z in S} dist(s, z)
```
[ZipCal, Algorithms 1-2, pp.3, 14.] The greedy rule favours long samples (median 30 vs 23 tokens on HellaSwag, 171 vs 76 on BoolQ against the baseline) [ZipCal, p.8].

### 4.5 Fragility-directed calibration mixture (FragCal-DC)

```
# A. rank tasks by fragility (exploratory, one seed)
for model in selection_panel:
    q <- quantize(model, iterative method, W2, generic calibration)
    retention[task] <- acc(q, task) / acc(FP, task)
fragile <- the 3 task families with lowest mean retention
# B. dose sweep per supplement in {16, 32, 64} documents; take across-model median of per-model picks
# C. build the set
C <- 128 generic documents + 32 + 32 + 16 documents from the training splits of the fragile families
     # short QA items concatenated to a character target before subsampling
# D. evaluate paired
for (model, method, b, seed):
    delta <- AVG(quantize(.., calib = C[seed])) - AVG(quantize(.., calib = generic_200[seed]))
report mean over seeds within model, then over models; t-interval and sign-flip test over models
keep (model, method, b) only if the generic-calibration AVG exceeds the functional threshold
```
[FragCal, Sec. 3, App. D-F.]

### 4.6 A minimal protocol for a calibration-sensitivity claim

Distilled from what the stronger studies do and the weaker ones omit **[this chapter's recommendation]**:

```
fix quantizer and all hyperparameters; fix the FP starting point
for seed in S (>= 4), for model in M (>= 5):
    draw control set and treatment set with the SAME seed (paired)
    match token budget (N * L after tokenisation and filtering), record the realised counts
    quantize twice, evaluate on tasks disjoint from both calibration sources
    also evaluate reconstruction error on a third, fixed reference set
report: per-model paired differences, interval over models, baseline accuracy of each cell,
        and whether the cell is saturated / responsive / collapsed
```

---

## 5. Why each approach works or fails

**GPTQ-style error feedback.** It works because it uses the off-diagonal structure of $H$ to push rounding error into weakly excited directions. It is sensitive to the calibration distribution for the same reason (Section 2.2). The evidence: a mismatch penalty of +2.33 and +4.89 PPL when PubMed/Enron calibration and evaluation are crossed, against +0.60 and +0.50 for AWQ [AWQ, Fig. 8(b)]; a 2-bit in-domain/out-of-domain spread of WikiText2 54.44 vs C4 253 and PTB 1806.89 in one GPTQ-lineage method [BAQ, Table 3, as read in the note]; and calibration-dependent numerical failure, with RTN fallback on 11-91% of layer-modules per seed for Mistral-7B at W3 under Pile and 71-91% under the task-supplemented set [FragCal, Table 30 footnote p.27]. GPTQ underperforming RTN on MBPP (31.97 vs 37.51) and on OpenFlamingo is read by AWQ as overfitting [AWQ, Tables 6, 8], though no control isolates the cause. At 4 bits the opposite picture holds: a tuned GPTQ recipe with MSE clipping and instruction-style calibration data beats AWQ on open-ended tasks (real-world average 52.3 vs 49.4 at 8B) while AWQ leads slightly on academic benchmarks [BF16Tradeoffs, Table 1]; the authors list calibration data as one of three confounded reasons, with no ablation separating them [BF16Tradeoffs, p.4 and limitations].

**AWQ-style scaling.** It is robust because it fits almost nothing. It fails where robustness is irrelevant because the format itself is insufficient: AWQ alone is not reported at 2 bits in its own paper [AWQ, Table 9], collapses to PPL of order $10^5$ at W2 in OmniQuant's tables [OmniQuant, Table 1], scores 0.00 at W2 on LAMBADA and GSM8K and is below RTN on LLaMA2-70B LAMBADA (0.00 vs 16.96) [EvaluatingQuantizedLLMs, Tables 5, 15], and sits at the collapsed panel mean of 0.308 at W2 [FragCal, Table 2]. A method with one scalar per layer cannot be rescued by better data.

**Learned block-wise methods (OmniQuant LWC, SignRound, AQLM).** These fit thousands to billions of parameters to the block reconstruction loss over many passes and therefore can absorb task-specific structure from the calibration set. That is the stated basis of the largest positive calibration effects on record (Section 6.1). The same capacity produces the clearest overfitting signatures: a second SignRound pass lowers the calibration loss by a factor of 10,000-12,000 and loses accuracy in 15 of 20 cells (median $-0.26$ pp) [FragCal, Table 35]; a stronger optimizer lowers the calibration loss by 6.3-29.7% with accuracy changes between $-0.69$ and $+0.57$ pp [FragCal, Table 34]; OmniQuant at W4A4 is worse with 256 samples than with 128 on both test sets [OmniQuant, Table A11]. AQLM uses large calibration sets explicitly "to avoid overfitting when fine-tuning whole blocks" [AQLM, p.15].

**Calibration-free methods.** RTN, cube-root companding and entropy-coded rounding set the reference level against which calibration is worth anything. A data-free non-uniform quantizer reaches LLaMA-7B W4A16 perplexity 20.92 against 21.09 for GPTQ and 20.77 for AWQ in one study's (non-standard, 2000-sample) protocol [PerturbationStudy, Table 2]; AdpQ is deterministic and data-free and roughly at parity with SpQR and AWQ at 4 bits, though at 4.60-4.81 bits against 4.25 [AdpQ, Tables 4, 6 and the note's caveats]. Below 4 bits, calibration-free uniform quantization does not survive: RTN collapses at W2 everywhere and at W3 on most OPT sizes [GPTQ, Table 3; OmniQuant, Table 1].

**Coreset selection.** Lexical-coverage selection changes which tokens are seen but, at W4A16, the resulting differences against a model-dependent selector are inside the printed standard deviations (GPTQ 61.02 ± 0.67 vs 60.89 ± 0.63; AWQ 60.89 ± 0.98 vs 60.85 ± 0.75 on Llama-3.1-8B-Instruct) [ZipCal, Tables 3, A1]. Selection is being tested in the saturated regime, where Section 2.3 says no selector can show an effect.

**Task-informed mixtures.** They work where the model is functional but damaged and the quantizer has capacity. The gain is concentrated on the task families that supplied the supplement (+3.86 pp on the three fragility-selected tasks against +0.20 pp on strictly non-targeted ones) [FragCal, Table 6], which is what one expects from a method that shifts where block-reconstruction error is spent, and is a warning that the "improvement" may be redistribution.

---

## 6. Empirical evidence compared across papers

**Read this first.** The tables below juxtapose results from different papers. Models, quantizer implementations, grids (symmetric vs asymmetric, group size), calibration budgets, evaluation protocols and seeds all differ. No row is like-for-like with a row from a different note unless stated. Within-paper contrasts are the evidence; cross-paper juxtaposition is only for locating regimes.

### 6.1 Calibration source and domain

| Study | Model(s), quantizer, bits | Contrast | Result | Source |
|---|---|---|---|---|
| AWQ | OPT-6.7B, INT3-g128 | PubMed vs Enron calib, crossed with eval | GPTQ 32.48/50.41 (PubMed calib), 34.81/45.52 (Enron calib); AWQ 32.56/45.07, 33.16/44.57 (PPL on PubMed/Enron) | [AWQ, Fig. 8(b) p.10] |
| OmniQuant | LLaMA-7B, W3A16 | WikiText2 / C4 / Pile calib | Wiki PPL 6.47 / 6.67 / 6.69; C4 PPL 8.19 / 8.13 / 8.17 | [OmniQuant, Table A10 p.17] |
| OmniQuant | LLaMA-7B, W4A4 | same | Wiki PPL 11.23 / 12.17 / 12.04; C4 PPL 14.61 / 14.24 / 14.22 | [OmniQuant, Table A10] |
| DuQuant | LLaMA2-7B, W4A4 | WikiText2 vs C4 calib | 6.28/7.90 vs 6.25/7.87 (Wiki/C4 PPL) | [DuQuant, Table E17 p.24] |
| DuQuant | LLaMA2-7B/13B, W4A4 | random token ids (256) vs WikiText2 | 6.25/7.86 vs 6.25/7.87; 5.45/7.05 vs 5.44/7.05 | [DuQuant, Table E18; internal mismatch flagged in note] |
| SpinQuant | LLaMA-2 7B, 4-4-16 / 4-4-4 | rotation calib Wiki2 vs C4 | 0-shot 64.1/64.0 vs 64.3/64.3; Wiki PPL 5.9/5.9 vs 5.9/6 | [SpinQuant, Table 13 p.18] |
| PrefixQuant | Llama-3-8B, W4A4KV4 | C4 / RedPajama / Pile | Wiki PPL 7.60 / 7.49 / 7.42 | [PrefixQuant, Table 7 p.13] |
| CalibrationOutliers | 6 models, GPTQ and AWQ W4A16, SmoothQuant W8A8 | RedPajama vs random punctuation; task test data; 205 languages | OPT-6.7B degrades; Llama-1/2/3, Mistral, Command-R "not impacted" | [CalibrationOutliers, Figs. 1-7; **no numbers, bar charts not read**] |
| BF16Tradeoffs | Llama-3.1 8B/70B/405B, GPTQ | random tokens vs instruction data | random tokens "suffice" for INT8 at 8B, "degrade accuracy" at INT4 | [BF16Tradeoffs, Sec. 3.2 p.4; **assertion, no table**] |
| ZipCal | Llama-3.1-8B-Inst, GPTQ W4A16 | calibration category (5 domains) | GSM8k ranges 63.99-71.75 (COLA) and 65.13-74.60 (ZipCal) across categories; domain match not reliably best | [ZipCal, Table 3 p.7] |
| LLM-QAT (QAT, not PTQ) | LLaMA-7B, W4A6 | training text: wiki2 / c4 / generated | C4 PPL 10.1 / 7.8 / 7.7; Wiki2 PPL 5.5 / 11.3 / 10.8; zero-shot avg 58.1 / 61.5 / 63.1 (FP: 7.2 / 10.7 / 66.2) | [LLM-QAT-verified, Table 3 p.8] |
| FragCal | 6 models, 7 quantizers, W2/W3/W4 | Pile-200 vs Pile + task supplements | see next table | [FragCal, Tables 3-4] |
| BrokenOnArrival | Qwen2.5-Coder-3B, GGUF k-quants | WikiText vs Python-source imatrix | same verdicts, WikiText PPL within 4%, code matrix solves 6-13 more HumanEval+ tasks per level | [BrokenOnArrival, p.6] |
| TranslationEvaluation | Llama-3.1-8B-Inst, GGUF | English vs Bengali imatrix (10k tokens) | Q4_K_M En→bn 75.1 vs 75.1; Q2_K En→bn 44.9 vs 48.0; Q2_K bn→en 72.3 vs 71.5; Q4_K_M bn→en 63.9 vs 65.8 (COMET) | [TranslationEvaluation, Tables 7-8 p.9] |

Observations.

- At 3-4 bit weight-only settings, source effects on perplexity are a few hundredths to two tenths, and in-distribution calibration is always best on its own test set [OmniQuant, Table A10]. The W4A4 WikiText2 gap in the same table is 0.94 PPL (about 8%); the authors report a "variance" of 0.17 instead of the range, which understates it [OmniQuant note's reading].
- "Random tokens work" is established for outlier-location methods and for W4A16 GPTQ/AWQ on post-OPT models [DuQuant, E18; CalibrationOutliers], and contradicted by an unquantified assertion for INT4 GPTQ on Llama-3.1 [BF16Tradeoffs, p.4]. Neither side has a table that the other could be checked against.
- The TranslationEvaluation text contradicts its own Table 8 in two places (the 2-bit bn→en "gain" is a 0.8-point loss; the 4-bit bn→en gap is 1.9, not "within 0.2"), so the only clean support for language-matched calibration at 2 bits is one cell (+3.1 COMET), one run, with a 10k-token calibration set [TranslationEvaluation, calibration-sensitivity section].

**Calibration response by bit-width and quantizer** (six-model panel, four paired seeds, task-supplemented set minus Pile-200, in pp of ten-task average, with gap closure %):

| Method | W2G128 | W3G128 | W4G128 |
|---|---|---|---|
| RTN-opt | -0.05 / -0.2 | -0.02 / -0.4 | -0.02 / -2.2 |
| AWQ | +0.02 / +0.0 | -0.04 / -1.0 | -0.03 / -4.4 |
| GPTQ | -0.44 / -1.3 | +0.23 / +3.4 | -0.07 / -5.7 |
| OmniQuant (LWC only) | +1.78 / +8.2 (n=5) | -0.05 / -1.4 | -0.08 / -9.7 |
| SignRound V2 | +1.83 / +17.3 | +0.36 / +17.3 | +0.01 / +2.4 |
| AQLM | +0.73 / +14.1 | n/a | n/a |

[FragCal, Table 4 p.6.] Intervals at the designated widths: SignRound W2 [+0.91, +2.75], OmniQuant W2 [+1.28, +2.27] (n=5; including the collapsed Mistral cell it becomes +1.20, [-0.34, +2.73]), AQLM [-0.14, +1.61], GPTQ W3 [-0.91, +1.37], AWQ W3 [-0.36, +0.28] [FragCal, Table 3]. Caveats that travel with these numbers: effective sample counts are not matched (AWQ controls at W4 have 90-104 blocks in 19 runs against 208 for the treatment; OmniQuant 200 vs 208; sequence length is 512 for AWQ and OmniQuant and 2048 for GPTQ and SignRound) [FragCal, App. A p.15, App. F.2 p.22]; "OmniQuant" is LWC without LET and "SignRound V2" is a later AutoRound build [FragCal, p.37]; the W2 values for GPTQ and AWQ are on collapsed baselines; a W3 class contrast (iterative minus single-pass) on common controls is null, +0.06 pp, CI [-0.68, +0.80], $p=0.875$ [FragCal, Table 17]. On a 70B model at W2: GPTQ +2.33 pp, SignRound +0.86 pp, RTN-opt +0.26, AWQ -0.1 (one seed) [FragCal, Table 5].

### 6.2 Calibrated versus uncalibrated at 2-3 bits (GGUF)

Qwen2.5-Coder-3B, HumanEval+ tasks solved out of 164 [BrokenOnArrival, Fig. 3, Table IV, p.5; the 13/25 assignment at Q3_K_S is inferred from figure order]:

| Level | No imatrix | WikiText imatrix | Code imatrix |
|---|---|---|---|
| Q2_K | 0 | 106 | 113 |
| Q3_K_S | 0 | 13 | 25 |
| Q3_K_M | 0 | 76 | 89 |
| Q3_K_L | 0 | 80 | 86 |

WikiText-2 perplexity for the same builds: fp16 11.5; library q2_K 66,391; own imatrix Q2_K 14.4 (WikiText) / 14.9 (code); Q3_K_M 72.7 / 70.8 [BrokenOnArrival, Table VII]. The uncalibrated registry q4_K_M tag solves 132 and an uncalibrated q4_0 passes 15/15 of the screen [BrokenOnArrival, pp.5-6]. The same uncalibrated recipe is functional on the 1.5B sibling (15-task passes 13/13/12 at q2_K for library/plain/imatrix) and dead on the 3B (0/0/15) [BrokenOnArrival, Table VI]. Two caveats: supplying an imatrix also changes the scale-search algorithm [BrokenOnArrival, p.6], and level names denote tensor-type mixes, not bit-widths (the 0.5B model's "q2_K" files run at 5.4-5.9 bpw) [BrokenOnArrival, p.6].

### 6.3 Sample count and sequence length

| Study | Setting | Counts | Result | Source |
|---|---|---|---|---|
| BRECQ (CNN) | ResNet-18, 4-bit | 64 → 1024 images | 70.4 → 70.7 | [BRECQ, Fig. 3] |
| BRECQ (CNN) | ResNet-18, 2-bit | 64 → 1024 images | 61.11 → 66.39 | [BRECQ, Fig. 3] |
| OmniQuant | LLaMA-7B W3A16 | 16/32/64/128/256 | Wiki PPL 6.47/6.47/6.48/6.47/6.46 | [OmniQuant, Table A11] |
| OmniQuant | LLaMA-7B W4A4 | same | 11.56/11.48/11.40/11.23/11.41 | [OmniQuant, Table A11] |
| DuQuant | LLaMA2-7B W4A4 | 16/32/64/128/256 | Wiki PPL 6.29/6.31/6.29/6.28/6.23 | [DuQuant, Table E19] |
| SpinQuant | LLaMA-2 7B 4-4-4 (appears to be RTN, note's inference) | 128 vs 800 | 6.2 ± 0.03 vs 6.2 ± 0.03 | [SpinQuant, Table 11] |
| AQLM | LLaMA-2 7B, 2.3 bits | 128 → 4096 seq. | 6.994 ± 0.127 → 6.267 ± 0.005 (256: 6.584; 512: 6.455; 1024: 6.353; 2048: 6.297) | [AQLM, Table 8] |
| TaskStratified | Qwen3 0.6-14B, GPTQ | 8/32/128/1024 | $\gamma=-0.032$ pooled, $-0.103$ at 3-bit, ≈$-0.58$ at 2-bit ($N\ge4$B) | [TaskStratifiedScaling, Table 1, Fig. 5, p.8] |
| AWQ | OPT-6.7B INT3-g128 | 8-256 × 2048 | AWQ at 16 beats GPTQ at 192 (points not recoverable) | [AWQ, Fig. 8(a)] |
| ScaleSensitivity | Llama-1B, OPT-125M, W2/W3 GPTQ | 16-256 × 2048 | effect "sometimes nonmonotonic"; gaps between scale rules persist (figure only) | [ScaleSensitivity, Fig. 9 p.49] |
| FragCal | SignRound V2, 5 models | Pile-128 → Pile-200 | -0.05 / +0.02 / +0.02 pp at W2/W3/W4; per-model W2 range -0.52 to +0.54 | [FragCal, Table 41] |
| ZipCal | GPTQ/AWQ W4A16 | $k$ 16-2048 at $w=2048$; $w$ 16-2048 at $k=128$ | stable; "flat even at $w=16$" (figures only) | [ZipCal, App. B, Figs. A1-A2] |
| PrefixQuant | Llama-3-8B W4A4KV4 | fixed tokens: 256×2048 / 512×1024 / 1024×512 | Wiki PPL 7.65 / 7.42 / 7.65 | [PrefixQuant, Table 7] |
| PrefixQuant | same | 256/512/1024 × 1024 | 7.46 / 7.42 / 7.41 | [PrefixQuant, Table 7] |
| ResQ | Llama-3-8B, projections | varied | MMLU saturates beyond 128; Llama-3.2-3B "trend is unclear" (figure only) | [ResQ, Fig. 6b] |

The pattern: at 3-4 bits and for methods that fit little, 16 sequences are as good as 256. At about 2 bits and for methods that train, the curve is still falling at thousands of sequences and run-to-run variance at 128 sequences is some 25 times that at 4096 [AQLM, Table 8 and note's arithmetic]. Non-monotone curves (OmniQuant W4A4, DuQuant, PrefixQuant's sequence-length row, ScaleSensitivity Fig. 9) are common and never explained; with a single seed per point they may be noise.

On sequence length there is no controlled sub-4-bit study in the notes. The only fixed-budget comparison is PrefixQuant's three-point row. One Gemma-2-9B probe found OmniQuant-LWC W2 improving from 0.5537 to 0.5698 when context grows from 1024 to 2048 at 20 epochs [FragCal, App. F.5 p.24].

### 6.4 Seed variance

| Study | Setting | Spread | Source |
|---|---|---|---|
| SpQR | LLaMA-65B, 3.625 bits, 5 seeds | Wiki2 3.75 ± 0.003; PTB 7.03 ± 0.01; C4 5.75 ± 0.00086 | [SpQR, App. H p.22] |
| ZeroQuant-V2 | GPTQ W4A16, 3 seeds | PPL std 0.019 / 0.027 / 0.010 (OPT-1.3b/13b/30b) | [ZeroQuant-V2-verified, Table B.1] |
| ZeroQuant-V2 | GPTQ W4A8, 3 seeds | std 0.048 / 0.048 / 1.277 | [ZeroQuant-V2-verified, Table B.1] |
| OWQ | LLaMA-65B, 4.01 bits, 3 seeds | PTB 9.56 ± 1.86 | [OWQ, Table 11] |
| AQLM | LLaMA-2 7B, 2.3 bits, 128 seq. | PPL SD 0.127 | [AQLM, Table 8] |
| FragCal | GPTQ W3, generic Pile | accuracy SD 0.0013-0.0056 (typical 0.0024) | [FragCal, Tables 24, 27] |
| FragCal | OmniQuant W2 / W3 / W4 | typical SD 0.0031 / 0.0023 / 0.0011 | [FragCal, Table 27] |
| FragCal | SignRound V2 W2 | typical SD 0.0030 | [FragCal, Table 27] |

Seed noise in WikiText2/C4 perplexity for GPTQ-type methods at 4 bits on large models is in the third decimal; it grows with activation quantization, with lower bits, with out-of-distribution test sets (PTB) and for trained methods at small calibration budgets. Typical accuracy SDs of 0.2-0.3 pp at W2-W3 mean that single-seed differences of a few tenths of a point, which is the size of most published "calibration effects" at 3-4 bits, are not interpretable; ScaleSensitivity says as much about its own single-draw zero-shot tables [ScaleSensitivity, p.48].

### 6.5 Scale-rule sensitivity by bit-width

Per-channel GPTQ on Llama-3.1-8B, symmetric $2^B-1$-level grid, 128 × 2048 C4 [ScaleSensitivity, Tables 1, 2, 7]:

| Rule | W3 raw Wiki2 PPL | W3 + Hadamard preprocessing | W2 raw | W2 + Hadamard |
|---|---|---|---|---|
| Shrink-2.4 search | 14.050 | 9.095 | 158.59 | 39.16 |
| Proxy-static | 11.756 | 9.229 | 157.51 | 31.38 |
| Min-max | 41.473 | 15.396 | 7.87e5 | 6.82e5 |
| Analytic $s^*\hat\sigma$ | 930,372.777 | 9.214 | 2.18e5 | 119.45 |

(FP16 7.213.) From W6 upward all rules give essentially the same NLL [ScaleSensitivity, Fig. 1, figure only]. The data-free analytic rule becomes competitive at W3 only after incoherence preprocessing raises effective rank and Gaussianity, and is still far from search at W2. The same symmetric grid is not comparable with the asymmetric $2^B$-level grids of most other papers [ScaleSensitivity, Sec. 9]. The note also records that the same nominal configuration (GPTQ W2 + Hadamard, Shrink-2.4, Llama-3.1-8B) is 39.16/53.99 in Table 7 and 60.17/60.98 in Table 8 of that paper, unexplained.

OmniQuant's ablation of clipping rules gives the trained-parameter counterpart: on LLaMA-7B, MinMax / PACT / LSQ / LWC give 25.73 / 6.95 / 6.63 / 6.47 at W3A16 and 14.49 / 18.25 / 15.03 / 11.26 at W4A4 [OmniQuant, Table A14]; learned clipping becomes more aggressive at lower bits (50% of clipping scales above 0.95 at W2A16g128, 70% at W3A16g128) [OmniQuant, Sec. A5 p.18].

### 6.6 Group size versus calibration count

In the GPTQ scaling law, group size explains almost all of the improvement over a (size, bits)-only fit and calibration count almost none: adjusted $R^2$ goes 0.9125 → 0.9466 on adding $G$ and 0.9125 → 0.9131 on adding $C_b$ [TaskStratifiedScaling, Table 1]. At 2 bits, $\delta(G)\approx0.60$ for the memorisation tier, so going from $G=32$ to $G=1024$ multiplies $L$ by about 8 (the note's arithmetic), against a factor of 0.5 from $8\to1024$ samples [TaskStratifiedScaling, Sec. 4.3.2]. The law uses nominal bits and never charges small groups for their scale/zero-point overhead [TaskStratifiedScaling, hidden assumptions]. With that caveat, for GPTQ the grid granularity is a far stronger lever than the calibration count at every bit-width studied.

---

## 7. Computational and memory cost

**Collecting statistics.** Accumulating $H$ costs $O(n\,d_{in}^2)$ time and $d_{in}^2$ memory per layer, independent of the number of sequences once tokens are counted; GPTQ's per-layer solve is $O(\max\{d_{out}d_{in}^2,d_{in}^3\})$ regardless of $n$ [GPTQ, p.4]. So for GPTQ-lineage methods a larger calibration set costs only forward passes and accumulation. End-to-end times: 20.9 min to 4.2 h for OPT-13B to 175B on one A100 at 128 × 2048 [GPTQ, Table 2].

**Methods that train on the set** pay linearly in tokens × epochs. OmniQuant: 1.1-8.9 h weight-only for LLaMA-7B to 65B at 20 epochs, about 5× GPTQ, and W2A16 has not converged at 40 epochs (15.47 → 14.77 at 80) [OmniQuant, Tables A9, A12, p.17]. AQLM uses 8M calibration tokens for LLaMA-2 [AQLM, p.13] and takes roughly 6-24 h on a 7B model in one reproduction [FragCal, App. F.4]. In that reproduction, on a single accelerator tile at W2G128 on 7B models: RTN under 1 min, RTN-opt about 5 min, AWQ about 20 min, GPTQ about 45 min, OmniQuant about 35 min, SignRound V2 about 35 min [FragCal, App. F.4 p.23].

**Gradient-weighted Hessians.** GuidedQuant needs one backward pass over the calibration set and stores $O(ngL)$ token weights plus $g$ Hessians per layer: memory $O(Lg(d_{in}^2+n))$, time $O(Lg(nd_{in}^2+T_Q))$ excluding backprop [GuidedQuant, p.5]. Its weight-only experiments use 1024 × 4096 RedPajama tokens [GuidedQuant, p.8].

**Selecting the set.** Model-dependent selection (COLA) costs 36 s to 5400 s per calibration category on an 8B model (mean 2443 s) and over 3 hours with a 70B model on one corpus; lexical greedy selection costs 2.3-15.2 s (mean 10.7 s) [ZipCal, Tables 1/3, Fig. 2]. These are selection times only; compression time and memory are not reported [ZipCal, Sec. 5.6].

**Studying the effect.** A paired, multi-seed sensitivity study is expensive: about 3,000 accelerator tile-hours for the FragCal grid, and applying a new calibration set means one full re-quantization (about 1 h for SignRound on 7B) [FragCal, App. F.4]. 293 GPTQ runs × 14 benchmarks were needed for the scaling law, with compute unreported [TaskStratifiedScaling, compute section].

**Screening outcomes.** A 15-task functional screen of a quantized file takes 12-105 s of generation (median 30 s) on a consumer GPU [BrokenOnArrival, p.8].

---

## 8. Hidden assumptions and implementation tricks

1. **"128 samples" is not a token count.** GPTQ's 128 samples are 2048-token segments; AWQ's main-table count and length are not stated in the paper ([FROM MEMORY] in the note: code defaults to 128 × 512), and a reproduction uses 512 tokens for AWQ and OmniQuant and 2048 for GPTQ and SignRound [AWQ, calibration section; FragCal, App. F.2]. AMQ uses 32 C4 samples "to approximate the token count of 128 samples from WikiText-2" [AMQ, Table 5 footnote]. After tokenisation and filtering, a nominal 128-document Pile control yields 110-121 valid sequences [FragCal, p.19].
2. **Short items are concatenated or padded.** Task datasets have median lengths of 30 (HellaSwag) or 171 (BoolQ) tokens; how they are brought to $w=2048$ is unstated in ZipCal [ZipCal, Sec. 4] and done by concatenating to a 12,000-character target in FragCal [FragCal, App. E].
3. **Sequential propagation makes the calibration set model-dependent.** With quantized-prefix inputs, $H$ at depth reflects accumulated error as well as text [GPTQ, p.6; MagR, p.7]; OmniQuant matches a quantized-stream student to an FP-stream target [OmniQuant, Algorithm 1]. Upstream quantization can change the effective rank of $H$ even where a rotation cannot [ScaleSensitivity, p.50].
4. **Calibration data used for more than one thing.** SliM-LLM uses it for $H$, the salience ranking and the bit-allocation objective [SliMLLM, calibration section]; BAQ's bit allocation depends on the Cholesky diagonal estimated from 128 samples, a second route for overfitting [BAQ, reader note]; ResQ uses 512 samples for projections and 128 for GPTQ [ResQ, App. C]; SpinQuant 800 for rotations and 128 for GPTQ [SpinQuant, Sec. 4.1].
5. **Hyperparameters tuned on the evaluation distribution.** Atom's clipping factors (0.9, 0.85) were found by grid search with unstated objective and data [Atom-verified, p.7]; QuaRot's clipping ratios were chosen on LLaMA2-7B [QuaRot, Table 5]; BrokenOnArrival's perplexity threshold was picked after seeing the builds [BrokenOnArrival, p.7].
6. **Dynamic quantizers bypass calibration.** Per-token activation scales need no calibration set, and static calibrated scales are far worse at W4A8 (LLaMA2-7B PPL 40.78 vs 12.51), with nearly all of the damage at the FFN down-projection input, whose activation kurtosis is of order $10^5$ [EvaluatingQuantizedLLMs, Tables 4, 12]. Any calibration-fixed activation range is fragile at that one tensor.
7. **Extreme-value statistics.** RPTQ uses per-channel min and max over all samples and tokens, which is inherently sensitive to individual samples; its cluster-count curves fluctuate and the paper is internally inconsistent about whether more data were tried [RPTQ, calibration section].
8. **Baselines copied across calibration budgets.** GuidedQuant compares against numbers from papers that used "the same or larger calibration datasets" [GuidedQuant, pp.8-9]; AQLM compares QuIP at 4M tokens against others at 8M [AQLM, App. C]; a survey's tables pool numbers with no calibration settings stated [QuantizationSurvey, calibration section].
9. **Normalised plots hide collapse.** Results normalised to the default-calibration score read 1.0 even if that score is poor [CalibrationOutliers, hidden assumptions].
10. **Functional thresholds are choices.** The 0.35 average-accuracy cut that defines "functional" changes the answer: at 0.40 only two OmniQuant W2 models remain [FragCal, p.19].
11. **Hardware workarounds enter the comparison.** GPTQ's Cholesky was offloaded to CPU because of NaN failures on one accelerator stack [FragCal, p.22].

---

## 9. Competing explanations and contradictory evidence

**(a) "Calibration data have a diminishing effect on modern LLMs" versus "calibration data matter below 4 bits".** These are not in contradiction once the regime is named. The first is established at W4A16 and W8A8 only, with no 2- or 3-bit experiment and no sample-count or length sweep [CalibrationOutliers, "Differences at 2, 3 and 4 bits"]; its authors expect sensitivity to return at lower bits [CalibrationOutliers, pp.5-6, App. B]. The second finds no effect at W4 either (all means within ±0.08 pp) [FragCal, Table 4]. Where they overlap, they agree.

**(b) Is the old/new model difference real?** CalibrationOutliers attributes OPT's sensitivity to its activation outliers and to training choices, with a bfloat16-vs-FP16 hypothesis that is not tested; OPT-6.7B is the single "old" model in a one-against-five comparison with architecture, tokenizer, data and precision confounded [CalibrationOutliers, hidden assumptions]. Supporting evidence from elsewhere: OPT weight kurtosis in the output projection is 55.69 / 33.80 / 11.87 against 3.3-6.1 for other layer types, and OPT collapses at W3 under RTN where other families collapse at W2 [EvaluatingQuantizedLLMs, Table 10, pp.17-19].

**(c) Williams and Aletras versus CalibrationOutliers.** The earlier study (not among the notes; described only as cited) reports that downstream performance varies with the sampled calibration set; the later one replies that the variations "mostly fall within two standard deviations" [CalibrationOutliers, p.8]. The reply rests on overlapping error bars with an unstated construction, not a test [CalibrationOutliers, hidden assumptions].

**(d) Optimizer class or headroom?** The small-model panel suggests iterative methods respond and single-pass methods do not [FragCal, Table 3]. Against this: the comparison is at different widths for the two classes; the common-control W3 contrast is null; and GPTQ responds more than SignRound at 70B W2 where it is functional [FragCal, Tables 5, 17]. The paper itself says the class is confounded with width, baseline, parameterisation and implementation [FragCal, p.6, p.10]. The headroom account of Section 2.3 fits all three facts; it is this chapter's inference and has not been tested by matching baselines.

**(e) Does matching the calibration domain to the task help?** Yes at 2 bits for iterative quantizers, with the gain concentrated on the supplemented task families [FragCal, Table 6]. No at 4 bits: calibrating GPTQ or AWQ on the evaluation task's own test questions gives no significant gain [CalibrationOutliers, Finding 2], and domain- or language-matched calibration is not reliably best [ZipCal, p.6]. In the GGUF setting code calibration beats WikiText on code tasks at 2-3 bits [BrokenOnArrival, p.6]. AdpQ's claim that mismatched calibration *hurts* rests on SpQR-with-RedPajama trailing RTN on Code-Llama by under one point with no variance [AdpQ, Table 2 and note's assessment].

**(f) Is it the content or the format?** Replacing correct answers by wrong ones in the QA supplements retains 90.0% of the gain, and dropping the answer line retains 54.9% [FragCal, Table 7]. A random QA mixture with no generic anchor gets +1.46 against +1.93 and beats the designed mixture on two of six models [FragCal, Table 57]. An ARC/OpenBookQA supplement raises MMLU more than an MMLU supplement does (+6.87 vs +5.65 pp at one seed; +1.50 pp advantage over four seeds) [FragCal, Tables 21, 58]. The effect looks like exposure to multiple-choice QA *form*, not to facts. Item overlap between the calibration files and evaluation sets exists (1-7 items per task per seed) and was not excluded [FragCal, Table 59].

**(g) Reconstruction error versus accuracy.** Across methods, the sign of the change in fixed-reference reconstruction error does not predict the sign of the change in accuracy (AWQ +7.80% error, -0.04 pp; AQLM +5.76%, +0.73 pp; SignRound -5.12%, +1.83 pp; mismatches in 2/6 to 5/6 models) [FragCal, Table 8; MSE seed coverage uneven]. Independently, OmniQuant's learned clipping lowers last-block output error by 30-60% while lowering weight error by only 5-30% [OmniQuant, Table A13], and a withdrawn 1-bit submission's liked finding was that lower layer-wise error does not imply lower block-wise error [rejected_papers/00, item 5; reviews only]. A local proxy can be driven down on the calibration set without benefit; Section 2.2 is one mechanism, cross-layer interaction (other chapters) another.

**(h) Perplexity versus task metrics.** Multi-domain calibration raises downstream accuracy for GPTQ W4A16 (+0.46, +0.98 on two models) while worsening average perplexity (8.09 → 8.67 and 8.27 → 8.67) [ZipCal, Tables 4, A3]. Code and WikiText imatrices give equal WikiText perplexity and different HumanEval+ scores [BrokenOnArrival, p.6]. A calibrated Q3_K_M build has about 6× fp16 perplexity yet solves 76/164 tasks [BrokenOnArrival, p.7]. Perplexity on a corpus close to the calibration corpus is the metric least able to show a calibration effect.

**(i) Scale curvature versus measured scale movement.** Section 2.4.

**(j) Non-monotonicity in bits.** A calibrated 2-bit GGUF mix outperforms calibrated 3-bit mixes on Qwen2.5-Coder-3B (106-113 vs 76-89 and 13-30 tasks), cause unidentified [BrokenOnArrival, pp.5-6]; GGUF 2-bit beats 4-bit on Llama-3.1-8B bn→en (70.2 vs 68.0 COMET) [TranslationEvaluation, note's anomaly]; several W4 baselines are worse than W3 and Llama-3.1-8B is more sensitive to a 5% scale perturbation at W4 than W3 [ScaleSensitivity, p.48]. None is explained. Each warns against treating bit-width as a monotone axis when recipes, tensor mixes or scale rules change with it.

---

## 10. Findings buried in appendices

- **OmniQuant's calibration ablations appear to use a different epoch count from its main table.** The 128-sample WikiText2 entries (6.47, 11.23) equal the 40-epoch row of Table A9, not the 20-epoch default (6.49, 11.26) [OmniQuant, Tables A9-A11; note's inference].
- **256 samples worse than 128 at W4A4**, not discussed [OmniQuant, Table A11].
- **GPTQ and AWQ at W2G128 are below data-free RTN** on several models, e.g. Mistral RTN .352 vs AWQ .298 and GPTQ .306 [FragCal, Table 12 p.16].
- **A task-informed mixture can hurt.** GSM8K with SignRound W2 falls from 0.058 to 0.048; OmniQuant W2 on Gemma-2-9B loses 5.62 pp on a five-task mean [FragCal, Table 40, App. F.5]. On out-of-suite tasks (GPQA-Diamond, IFEval, BBH) pooled changes are within ±0.008 for the four methods tested [FragCal, Table 45].
- **Dose response is not monotone** for two of three supplements (+1.27/+1.60/+1.19 at +16/+32/+64 documents for ARC/OBQA; +0.77/+0.30/+0.49 for HellaSwag) [FragCal, Table 20].
- **Gains arrive late in optimisation for some models and early for others.** By iteration: Mistral -3.5/+2.6/+2.8/+3.0, Llama-2 +2.2/+1.5/+1.8/+0.9 at 10/50/100/200 iterations (tables labelled "historical", different metric selection) [FragCal, Table 37].
- **Scale flattening is catastrophic.** Equalising within-channel scale magnitudes with codes fixed takes Llama-2 SignRound W3 LAMBADA from 0.7082 to 0.0000 and a 70B W2 average from 0.6683 to 0.2954 [FragCal, Table 54]: learned per-group scales carry real information.
- **Hadamard preprocessing does not flatten the scale landscape**; it makes scale rules agree [ScaleSensitivity, Figs. 13-14, p.45]. Whitening makes the analytic scale accurate (median log-gap 0.00406 vs 0.187) but worsens the best achievable loss 20.8× because it removes the low-eigenvalue directions that GPTQ compensates into [ScaleSensitivity, Table 9]. This is the Section 2.2 trade-off seen from the other side: the directions that make compensation cheap are the ones that make the outcome data-dependent.
- **Significance of the calibration exponent.** $\gamma$ is significant only for the knowledge-memorisation tier in both model families [TaskStratifiedScaling, Tables 7-8, p.15]; six collapsed configurations are dropped before fitting [TaskStratifiedScaling, App. A.4].
- **ZeroQuant-V2's seed study** calls seed effects minimal and omits its own 1.277 std at W4A8 on OPT-30b [ZeroQuant-V2-verified, Table B.1].
- **ZipCal's unfavourable results are in the appendix**: single-domain selection is worse than the baseline under structured pruning; multilingual multi-domain calibration under GPTQ is also reported as a loss (2.64 on average, XQuAD-ZH 29.94 → 14.92) [ZipCal, Tables A2, A9]. **Caution:** Table A9 lies in the A5–A12 range whose printed values the ZipCal note flags as anomalous, so treat the multilingual figures as unconfirmed and do not cite them.
- **Activation statistics are widened by non-English text**, most for OPT-6.7B and Llama-1 [CalibrationOutliers, Sec. 4.5, App. E; figures only].
- **Reproduced absolute numbers differ from published ones by more than the calibration effects being studied**: SignRound V2 on Llama-2-7B W2G128 reproduces at 64.73 against 57.88 published (five-task mean) [FragCal, Table 51].

---

## 11. Failed approaches and rejected submissions

**Calibrating on the test set.** Feeding GPTQ/AWQ the evaluation task's own test questions and answers gives no significant gain at W4A16 [CalibrationOutliers, Finding 2]. Deliberate leakage does not help in the saturated regime.

**More passes over the same data.** A second SignRound pass from the quantized checkpoint reduces loss by four orders of magnitude and loses accuracy [FragCal, Table 35].

**Synthetic calibration data at low bits.** BN-statistics-distilled images trail real images by 5.45 points at 2 bits on ResNet-18 [BRECQ, Fig. 3]. In the LLM setting self-generated text was better than real text for QAT [LLM-QAT-verified, Table 3], and the meta-review of that paper's rejected ICLR submission asked precisely for a solid generated-vs-real ablation [rejected_papers/00, item 6; reviews only, rebuttal not read]. Random tokens are adequate for outlier location and reportedly inadequate for INT4 GPTQ (Section 6.1).

**Data-free analytic scales without preprocessing.** The Gaussian-optimal scale applied to raw LLM weights gives perplexity $9.3\times10^5$ at W3 on Llama-3.1-8B and $3.13\times10^{10}$ on Qwen3-8B [ScaleSensitivity, Tables 1, 6].

**Selection at 4 bits.** ZipCal's quantization gains over the model-dependent baseline are within noise, its only comparison against random sampling is one model without variance, and length is a partially controlled confound with mixed sign once removed (GPTQ -0.43, AWQ +2.56 at $l=64$) [ZipCal, Tables 2, 6]. More seriously, the note documents printed-value anomalies across the appendix tables: rows that differ by a constant offset across independent calibration sources, identical delta columns for GPTQ and AWQ, 70B values identical to 8B values, and quantized scores equal to or above dense scores [ZipCal, Sec. 12]. **Appendix Tables A5-A12 of that paper should not be cited as evidence** until checked against released code or a later version; this chapter uses only main-text Tables 1-7 and A1-A3 and flags them accordingly.

**Null-space projection as a plug-in** (ICLR 2026, rejected): reviewers objected that a per-channel scalar cannot represent a projection, that gains were 1-3 points, and that it depends heavily on calibration data [rejected_papers/00, item 3; reviews only].

**Low-rank parameterisation as an anti-overfitting device** (LRQ, ICLR 2024, rejected; later NAACL 2025 per the OpenReview listing): the paper's own rank ablation shows rank barely matters, undercutting the motivation that fewer learned parameters reduce calibration overfitting [rejected_papers/01, item 6 and "what stands out"; reviews only].

**Heuristic calibration sampling for diffusion LLMs** (DLLMQuant, ICLR 2026, rejected; later listed at ICML 2026): timestep/mask-aware sampling with hand-set constants (0.7 weight; [0.3, 0.2, 0.2, 0.3] sampling) was criticised as unprincipled [rejected_papers/00, item 7; reviews only].

**Sensitivity conclusions tied to one quantizer** was a stated rejection reason for a comprehensive-study submission at NeurIPS 2023 [rejected_papers/01, item 4; reviews only]. The same criticism applies to several accepted results in this chapter: the GPTQ-only scaling law, the single-model AWQ and OmniQuant ablations.

**A directly relevant withdrawn submission**, "When Does the Calibration Source Matter for Low-Bit GPTQ" (ICLR 2027), is listed in the review queue but its thread was not read [rejected_papers/01, queue]; nothing can be said about it here.

**Weak baselines** recur in the rejected set (GPTQ below RTN in one, GPTQ 3-bit near 0% in another) [rejected_papers/00, patterns]. Since GPTQ's failures at low bits can be calibration- and scale-rule-dependent (Mistral W3 fallback; raw min-max collapse), a "broken" baseline may be a calibration or scale artefact, not necessarily a bug **[Inference]**.

---

## 12. Open problems

1. **Matched-budget sub-4-bit comparison.** No study in the notes compares calibration sources at 2-3 bits with equal token counts, equal sequence length and equal effective sample counts across quantizers [FragCal, limitations].
2. **Separating headroom from mechanism.** Does the method-class difference in calibration response survive when baselines are matched (same accuracy, different quantizer)? The 70B GPTQ result suggests not [FragCal, Table 5].
3. **A generalisation bound for error feedback.** Section 2.2 gives a ratio, not a bound. A statement of the form "out-of-sample loss ≤ in-sample loss × $f(\lambda,r_{\mathrm{eff}},n)$" for damped OBS updates would turn damping into a principled hyperparameter. No note contains one.
4. **Sequence length at fixed budget below 4 bits.** One three-point row at W4A4 exists [PrefixQuant, Table 7].
5. **Calibration for LET-enabled OmniQuant, QuIP#-class and SpQR-class methods at 2 bits** is untested [FragCal, p.3 exclusions].
6. **Does tail coverage change $H$?** No selection paper reports Hessian spectra, per-layer reconstruction error or outlier counts as a function of the selected set [ZipCal, Sec. 14].
7. **A GPTQ-aware analytic scale.** Is there a Gaussian limit of the compensated loss $\sum_q\epsilon_q^2/U_{qq}^2$ that would give a data-free scale valid under error feedback [ScaleSensitivity, open questions]? And why does the analytic rule fail at W2 even after preprocessing?
8. **Token weighting versus token selection.** GuidedQuant weights tokens by end-loss gradient with 1024 × 4096 tokens; whether the weights are estimable at 128 × 2048 for weight-only quantization, and whether using labels makes the method overfit the calibration distribution more than plain $H$, is open [GuidedQuant, limitations].
9. **The 1.5B/3B discontinuity and the Q3_K anomaly** in uncalibrated and calibrated k-quants have no mechanism [BrokenOnArrival, limitations].
10. **Transfer.** Task-informed mixtures were selected and evaluated on overlapping models and tasks; the held-out evidence is one model, one 70B case, and out-of-suite tasks that are flat or negative [FragCal, reader's observations].
11. **Mixed-precision and allocation stability.** Bit allocations and saliency rankings computed from 128 samples have never been tested for stability across calibration sets [SliMLLM; BAQ].
12. **Reporting.** Calibration dataset, split, sample count, sequence length, realised token count and seed should be stated; a large share of the notes record at least one of them as "not stated" [AWQ, SpQR, MagR, BiLLM, QServe, EvaluatingQuantizedLLMs, BF16Tradeoffs, ResQ, RPTQ, Atom-verified].

---

## 13. Sources

Notes used, with read coverage as stated in each note.

**Central**

- **FragCal** — 47 pages read in full from text extraction (main text, references, appendices A-S, checklist). Figures read only as extracted text; Figure 1 and 2 label pairings not recoverable.
- **ZipCal** — all 24 pages read from text extraction; figures as captions only. Note documents data-integrity anomalies in the printed tables.
- **ScaleSensitivity** — all 56 pages read from text extraction; curve values in most figures not readable; equations reassembled.
- **CalibrationOutliers** — all 21 pages read; the paper has no tables and the figures were not viewed, so no numeric values are available; appendix D-E are figure-only.
- **BrokenOnArrival** — all 11 pages read; no appendices; figures via captions and surviving numbers; one figure mapping inferred.
- **TaskStratifiedScaling** — all 18 pages read; figures as captions/axis labels only.
- **GPTQ** — all 16 pages read from text extraction; figures as captions only.
- **AWQ** — 15 pages; pp.1-11 read in full, references skimmed; this version has no appendix; figure values not reliably attributable.
- **OmniQuant** — all 25 pages read from text extraction; several figures not readable.
- **EvaluatingQuantizedLLMs** — all 45 pages read; figure curves not recoverable.
- **BF16Tradeoffs** — all 14 pages read from page-marked text; figures not readable; some merged table cells.
- **GuidedQuant** — all 27 pages read from extracted text; figures as captions.
- **FirstOrderError** — all 9 pages read; no appendix in this version (consulted for the absence of calibration ablations and seed reporting; its derivation is not used here).
- **SpQR** — all 26 pages read from text extraction.
- **PerturbationStudy** — all 8 pages read; no appendix; figures via captions only.

**Supporting**

- **AQLM** — 20 pages read in full (own pypdf extraction).
- **BRECQ** — all 16 pages read; CNN paper; Fig. 3 values from extracted labels, series assignment by legend order.
- **AdaRound** — 12/12 pages read; CNN paper; figures as captions.
- **OBC** — all 20 pages read; no LLM experiments.
- **QuIP (2307.13304)** — full main text and Supplement A, B, C.1-C.8 and start of C.9 via ar5iv; rest of C.9, Algorithm 5 and proofs supplement not read.
- **GPTQ-Babai (2507.18553)** — full main text and App. B, C, D, E.1-E.3, start of E.4; E.5-E.6 not read.
- **GPTQv2 (GPTAQ)** — all 17 pages read.
- **DuQuant** — all 29 pages read; references skimmed.
- **SpinQuant** — all 24 pages read.
- **PrefixQuant** — all 23 pages read; two table rows with missing cells.
- **LLM-QAT-verified** — all 15 pages read; tables reassembled by column order.
- **ZeroQuant-V2-verified** — all 24 pages read from page-marked text.
- **TranslationEvaluation** — all 11 pages read.
- **AdpQ** — all 13 pages read.
- **MagR** — all 16 pages read.
- **OWQ** — all 13 pages read.
- **Atom-verified** — all 14 pages read; no appendix.
- **QuaRot** — all 21 pages read.
- **SliMLLM** — 21 of 21 pages read (text only).
- **BAQ** — all 17 pages read; figure curves not readable.
- **ResQ** — all 18 pages read; figure values not readable.
- **RPTQ** — all 18 pages read.
- **AMQ** — all 19 pages read; Table 5 mapping partly ambiguous (used only for its token-count footnote).
- **VPTQ**, **BiLLM**, **QServe** — used only for the statement that calibration settings or sensitivity are not reported, as recorded in their calibration sections.
- **QuantizationSurvey** — main text pp.1-64 read in full; references skimmed; used only for the remark that its comparison tables do not normalise calibration settings.

**Rejected-paper summaries** (reviews, meta-reviews and decisions only; papers and rebuttals not read): `rejected_papers/00-quick-review-summaries.md` (items 3, 5, 6, 7 and the cross-cutting patterns) and `rejected_papers/01-quick-review-summaries-batch2.md` (items 4, 6 and the unread queue). Batch 2 was read at the level of ratings plus the first few hundred characters of each review's weaknesses.

**Not used as evidence for the paper named in the filename:** `SqueezeLLM.md` (the note records that the PDF was QLoRA). Where both a base and a `-verified`/`-Corrected` note exist (Atom, LLM-QAT, ZeroQuant-V2), only the verified one was used.
