# Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization (QEP)

- **PDF**: `ptq/inbox/pdf/QEP.pdf` (29 pages). The title printed on p.1 is the heading of this note without the "(QEP)" suffix; it matches the paper this note was asked for (arXiv 2504.09629).
- **Authors (p.1)**: Yamato Arai, Yuma Ichikawa
- **Affiliations (p.1)**: Arai: Fujitsu Limited; Department of Basic Science, The University of Tokyo. Ichikawa: Fujitsu Limited; RIKEN center for AIP.
- **Venue (p.1, footer)**: 39th Conference on Neural Information Processing Systems (NeurIPS 2025)
- **arXiv stamp (p.1, margin)**: arXiv:2504.09629v3 [cs.LG], 13 Jan 2026
- **Code (p.1)**: https://github.com/FujitsuResearch/qep (not opened for this note)

## Read coverage

- 29 pages. Read in full: pp.1-9 (Sections 1-7, Tables 1-4, Figures 1-2) and pp.14-29 (Appendix A related work; B.1-B.5 proofs; C.1 damping; D.1-D.4 with Tables 5-11 and Figure 3). pp.10-13 are the reference list, read as a list to check what is and is not cited.
- Read from both sources. The page-marked text extraction (`ptq/inbox/text/QEP.txt`) for prose and numbers, and all ten rendered three-page PDF chunks (`ptq/inbox/text/2504.09629/pNNN-NNN.pdf`) for every equation, table and figure. Pages 1-6, 8, 15 and 21-23 were also re-rendered at high resolution from `ptq/inbox/pdf/QEP.pdf`, because the notation depends on typeface (sans-serif, bold and hatted X), which the text extraction loses.
- The numbers in the result tables below were parsed by script from the text extraction and checked against the rendered tables.
- Not recoverable: the values behind Figures 2 and 3 (no table prints them). Figure 1 repeats Table 1. For Figures 2-3 I describe shape and position against the printed axis ticks only, and say so where I do.
- The released code was not read. This note contains no [FROM MEMORY] items; statements about other papers cite the notes in `ptq/papers/`.
- Statements of the paper are paraphrased, with page numbers, not quoted. The one verbatim phrase is the hypothesis of Theorem B.5, where the exact wording matters.

## Core problem

Layer-wise PTQ (RTN, GPTQ, AWQ, QuIP) quantizes each linear layer by solving its own reconstruction problem, Eq. (1), with the same input on both sides of the difference (p.3). The paper's diagnosis: a layer that only reproduces its own FP weights on whatever input reaches it never corrects error that earlier quantized layers have injected. Error therefore accumulates through the quantized layers and keeps growing in later ones, and this is what limits low-bit accuracy (p.2; Sec. 4 and Fig. 2, p.4).

The fix (Sec. 5, pp.4-6): make the target of layer $l$ the full-precision model's pre-activation $W_lX_l$ (FP weights on FP inputs) while the quantized layer acts on the input it will really receive, $\widehat X_l$ (Eq. 3). That problem has a closed-form continuous minimizer $W_l^*$ (Eq. 4), so QEP is a pre-processing step: replace $W_l$ by a partly corrected $W_l^*(\alpha_l)$ (Eq. 6) and run any existing layer-wise quantizer unchanged on it (Eq. 5). The scalar $\alpha_l\in[0,1]$ scales the correction. It is motivated as protection against overfitting the calibration set and as a way to skip the correction on expensive layers (Sec. 5.3, p.6).

In plain terms: before quantizing a layer, refit its FP weights by least squares so that, fed the already-degraded inputs, it reproduces what the FP model would have produced; apply only a fraction $\alpha$ of that refit; then quantize as usual.

## Mathematics

### Notation (p.3; symbol table p.14)

- $W_l\in\mathbb{R}^{n_l\times d_l}$: weight of the $l$-th linear operation. The index counts single linear maps, not whole Transformer blocks (p.3). $\widehat W_l\in\mathbb{Q}^{n_l\times d_l}$ is its quantized version, with $\mathbb{Q}\subset\mathbb{R}$ a finite set of $2^b$ levels (p.3).
- $X\in\mathbb{R}^{d_1\times m}$: calibration data, $m$ samples as columns (p.3).
- $X_l$: input of layer $l$ in the FP model. $\widehat X_l$: input of layer $l$ after forward propagation through the already-quantized $\widehat W_1,\dots,\widehat W_{l-1}$ (pp.3-4). In Appendix B, $X_{l+1}:=\sigma_l(W_lX_l)$ and $\widehat X_{l+1}:=\sigma_l(\widehat W_l\widehat X_l)$ (p.14).
- $\mathsf{X}_l$ (sans-serif in the PDF): the input a base method uses in Eq. (1), which is either $\widehat X_l$ or $X_l$ (p.3). On p.3 the quantized activations are printed as $X_l$ without the hat; p.4 has the intended $\mathsf{X}_l=\widehat X_l$.
- $\delta_l:=X_l-\widehat X_l$, $H_l:=X_lX_l^\top$, $\widehat H_l:=\widehat X_l\widehat X_l^\top$ (p.5, p.14).

### Baseline objective (Eq. 1, p.3)

$$\min_{\widehat W_l\in\mathbb{Q}^{n_l\times d_l}}\big\|W_l\mathsf{X}_l-\widehat W_l\mathsf{X}_l\big\|_F^2,\qquad \mathsf{H}_l:=\mathsf{X}_l\mathsf{X}_l^\top .$$

Solved layer by layer from $l=1$ (p.3). The paper states that GPTQ uses $\mathsf{X}_l=\widehat X_l$ and AWQ uses $\mathsf{X}_l=X_l$ (p.4), and that existing methods have not settled which choice is better (p.3).

### Error-growth diagnostic (Eq. 2, p.4)

$$\Delta_m=\big\|f_m(X)-\hat f_m(X)\big\|_F^2,$$

$$f_m:=\mathrm{TransBlock}_m\circ\cdots\circ\mathrm{TransBlock}_1,\qquad \hat f_m:=\mathrm{TransBlock}_m\circ\cdots\circ\mathrm{TransBlock}_{n+1}\circ\widehat{\mathrm{TransBlock}}_n\circ\cdots\circ\widehat{\mathrm{TransBlock}}_1 .$$

Only the first $n=10$ blocks are quantized (p.4). $\Delta_m$ is an unnormalized squared norm of block outputs, measured on calibration data; which calibration set is not said (p.4).

### QEP objective (Eq. 3, p.5)

$$\min_{\widehat W_l\in\mathbb{Q}^{n_l\times d_l}}\big\|W_lX_l-\widehat W_l\widehat X_l\big\|_F^2 .$$

Paper's remarks (p.5): under Eq. (1) the trivial optimum is $\widehat W_l=W_l$ whenever $W_l\in\mathbb{Q}^{n_l\times d_l}$, while under Eq. (3) the optimum is generally $\ne W_l$. Eq. (3) is no longer a function of the Hessian alone, so Hessian-based solvers do not apply to it directly.

### Proposition 5.1: continuous minimizer (Eq. 4, p.5; proof B.1, p.15)

Assumption: $\widehat H_l$ is invertible. After relaxing $\mathbb{Q}^{n_l\times d_l}$ to $\mathbb{R}^{n_l\times d_l}$,

$$W_l^*:=W_l+W_l\delta_l\widehat X_l^\top\widehat H_l^{-1}=\arg\min_{\widehat W_l\in\mathbb{R}^{n_l\times d_l}}\big\|W_lX_l-\widehat W_l\widehat X_l\big\|_F^2 .$$

Proof as printed (p.15). Write $W_lX_l=W_l\widehat X_l+W_l\delta_l$, so the objective is $\|(W_l-\widehat W_l)\widehat X_l+W_l\delta_l\|_F^2$, strictly convex in $\widehat W_l$ when $\widehat H_l$ is invertible. Setting the gradient to zero:

$$(W_l-\widehat W_l)\widehat X_l\widehat X_l^\top+W_l\delta_l\widehat X_l^\top=0\;\Rightarrow\;(W_l-\widehat W_l)\widehat H_l=-W_l\delta_l\widehat X_l^\top\;\Rightarrow\;\widehat W_l=W_l+W_l\delta_l\widehat X_l^\top\widehat H_l^{-1}.$$

Restatement (my algebra, not in the paper). Since $\widehat H_l+\delta_l\widehat X_l^\top=X_l\widehat X_l^\top$,

$$W_l^*=W_lX_l\widehat X_l^\top\big(\widehat X_l\widehat X_l^\top\big)^{-1},$$

the ordinary least-squares regression of the FP pre-activation $W_lX_l$ on the quantized-stream input $\widehat X_l$.

### Discrete problem on corrected weights (Eq. 5, p.5)

$$\min_{\widehat W_l\in\mathbb{Q}^{n_l\times d_l}}\big\|W_l^*\widehat X_l-\widehat W_l\widehat X_l\big\|_F^2 .$$

The paper presents this as equivalent to Eq. (3) and gives no proof. It has the form of Eq. (1) with $W_l\to W_l^*$ and $\mathsf{H}_l=\widehat H_l$, which is why any solver for Eq. (1) can be reused (p.5).

The missing step (my derivation). Let $P_l:=\widehat X_l^\top\widehat H_l^{-1}\widehat X_l\in\mathbb{R}^{m\times m}$, the orthogonal projector onto the row space of $\widehat X_l$; the paper introduces it only in the appendix ($P_l^2=P_l$, $P_l^\top=P_l$, pp.19-20). With the identity $W_l^*\widehat X_l=W_l\widehat X_l+W_l\delta_lP_l$ (p.19, at $\alpha_l=1$),

$$W_lX_l-\widehat W_l\widehat X_l=\underbrace{W_l\delta_l(I-P_l)}_{\text{independent of }\widehat W_l}+\big(W_l^*-\widehat W_l\big)\widehat X_l .$$

The two terms are Frobenius-orthogonal because $\widehat X_l(I-P_l)=0$. So for every $\widehat W_l$

$$\big\|W_lX_l-\widehat W_l\widehat X_l\big\|_F^2=\big\|W_l\delta_l(I-P_l)\big\|_F^2+\big\|(W_l^*-\widehat W_l)\widehat X_l\big\|_F^2 ,$$

and Eq. (3) and Eq. (5) have the same minimizers over any feasible set. The equivalence is exact, not a relaxation, as long as $\widehat H_l^{-1}$ is the undamped inverse (the damped case is under Damping below). The first term is a floor: the part of the propagated error $W_l\delta_l$ outside the row space of $\widehat X_l$ cannot be removed by any choice of layer-$l$ weights.

### Propagation strength (Eq. 6, p.6)

$$W_l^*(\alpha_l)=W_l+\alpha_lW_l\delta_l\widehat X_l^\top\widehat H_l^{-1},\qquad\alpha_l\in[0,1].$$

$\alpha_l=1$ is Eq. (4). $\alpha_l=0$ is Eq. (1) with $\mathsf{X}_l=\widehat X_l$ (p.6).

What $\alpha$ does (my derivation, not in the paper). The real-valued minimizer of $\|T-\widehat W\widehat X_l\|_F^2$ is $T\widehat X_l^\top\widehat H_l^{-1}$. Putting $T=W_l\big[(1-\alpha)\widehat X_l+\alpha X_l\big]=W_l(\widehat X_l+\alpha\delta_l)$ gives exactly $W_l^*(\alpha)$:

$$W_l^*(\alpha)=\arg\min_{\widehat W\in\mathbb{R}^{n_l\times d_l}}\Big\|W_l\big[(1-\alpha)\widehat X_l+\alpha X_l\big]-\widehat W\widehat X_l\Big\|_F^2 .$$

By the same orthogonality argument, Eq. (5) run on $W_l^*(\alpha)$ is layer-wise reconstruction toward a target computed from the interpolated input $(1-\alpha)\widehat X_l+\alpha X_l$. So $\alpha$ slides the target between the quantized-input convention ($\alpha=0$) and the FP-input convention ($\alpha=1$). The continuous-domain residual left after the correction is

$$\big\|W_lX_l-W_l^*(\alpha)\widehat X_l\big\|_F^2=\big\|W_l\delta_l(I-P_l)\big\|_F^2+(1-\alpha)^2\big\|W_l\delta_lP_l\big\|_F^2 .$$

### Proposition 5.3 / B.7: ridge interpretation (p.6; B.4, pp.21-22)

Ridge problem (the feasible set is printed as $\mathbb{Q}^{n_l\times d_l}$ in Prop. 5.3, p.6, and as $\mathbb{R}^{n_l\times d_l}$ in Prop. B.7, p.21):

$$\min_{\widehat W_l}\;\big\|W_lX_l-\widehat W_l\widehat X_l\big\|_F^2+\lambda_l\big\|W_l-\widehat W_l\big\|_F^2,\qquad\lambda_l\ge0 .$$

Gradient (p.21): $2\big(\widehat W_l\widehat H_l-W_lX_l\widehat X_l^\top\big)+2\lambda(\widehat W_l-W_l)=0$, hence $\widehat W_l(\widehat H_l+\lambda I)=W_l(X_l\widehat X_l^\top+\lambda I)$ and (Eq. 21)

$$\widehat W_l^*(\lambda_l)=W_l\Big(I+\delta_l\widehat X_l^\top\big(\widehat H_l+\lambda I\big)^{-1}\Big).$$

(Step filled in by me: $X_l\widehat X_l^\top+\lambda I=(\widehat H_l+\lambda I)+\delta_l\widehat X_l^\top$.)

The paper then sets $G(\alpha):=\alpha\widehat H_l^{-1}$ and $R(\lambda):=(\widehat H_l+\lambda I)^{-1}$, notes that both are monotone in the Loewner order, and defines the scalar map (p.21; $\gamma_i$ are the eigenvalues of $\widehat H_l$)

$$\alpha(\lambda):=\frac{1}{d_l}\mathrm{Tr}\big(\widehat H_lR(\lambda)\big)=\frac{1}{d_l}\sum_{i=1}^{d_l}\frac{\gamma_i}{\gamma_i+\lambda},$$

which is strictly decreasing with $\alpha(0)=1$ and $\alpha(\lambda)\to0$ as $\lambda\to\infty$. The identity $\mathrm{Tr}\,\widehat H_lG(\alpha(\lambda))=\mathrm{Tr}\,\widehat H_lR(\lambda)$ holds by the definition of $\alpha(\lambda)$ (p.22). The conclusion drawn is that lowering $\lambda$ from $+\infty$ to 0 corresponds to raising $\alpha_l$ from 0 to 1 (pp.21-22). The printed formulas use $d$, $d_l$ and $d_1$ interchangeably for the dimension (pp.21-22).

My reading: this matches traces, it does not equate solutions. In the eigenbasis of $\widehat H_l$ the full correction is multiplied by $\gamma_i/(\gamma_i+\lambda)$ under ridge (near 1 on high-variance input directions, near 0 on low-variance ones) and by the constant $\alpha$ under QEP. The two corrected weights coincide only when all $\gamma_i$ are equal. B.4 opens by describing the tuning of $\alpha_l$ as equivalent to tuning the ridge strength (p.21), which claims more than Prop. B.7 shows.

### Theorem 5.2 (informal, p.6) and Theorem B.5 (pp.19-20)

Informal statement (p.6), for $f_\theta(X)=\sigma_L(W_L\sigma_{L-1}(\cdots\sigma_1(W_1X)\cdots))$ with Lipschitz $\sigma_l$:

$$\big\|f_\theta(X)-f_{\hat\theta_{\mathrm{QEP}}}(X)\big\|_F\le\big\|f_\theta(X)-f_{\hat\theta_{\mathrm{BASE}}}(X)\big\|_F .$$

Formal statement (Theorem B.5, p.19). Assumptions: each $\sigma_l$ is $\gamma_l$-Lipschitz in $\|\cdot\|_F$ with $\sigma_l(0)=0$; $X_1=\widehat X_1=X$. The hypothesis on the rounding error reads "Fix any matrices $E_l$" (Theorem B.5, p.19), with $\widehat W_l^{\mathrm{BASE}}:=W_l+E_l$ and $\widehat W_l^{\mathrm{QEP}}:=W_l^*(\alpha_l)+E_l$. With residuals $R_l^M:=W_lX_l-\widehat W_l^M\widehat X_l^M$ define

$$\mathcal{U}^M:=\sum_{k=1}^{L}\Big(\prod_{s=k+1}^{L}\gamma_s\|W_s\|_2\Big)\gamma_k\big\|R_k^M\big\|_F,\qquad M\in\{\mathrm{BASE},\mathrm{QEP}\}.$$

Claim: $\mathcal{U}^{\mathrm{QEP}}\le\mathcal{U}^{\mathrm{BASE}}$ for every $\{\alpha_l\}\subset[0,1]$, from which the theorem concludes $\|\delta^{\mathrm{QEP}}_{L+1}\|_F\le\mathcal{U}^{\mathrm{QEP}}\le\mathcal{U}^{\mathrm{BASE}}$ and $\|\delta^{\mathrm{BASE}}_{L+1}\|_F\le\mathcal{U}^{\mathrm{BASE}}$.

Proof as printed (pp.19-20):

1. $\|\delta^M_{l+1}\|_F\le\gamma_l\|R_l^M\|_F$ by Lipschitz continuity; repeating this over the layers gives $\|\delta^M_{L+1}\|_F\le\mathcal{U}^M$.
2. Per-layer claim (Eq. 17): $\|R_l^{\mathrm{QEP}}\|_F\le\|R_l^{\mathrm{BASE}}\|_F$ for all $l$. Writing $\widehat X_l:=\widehat X_l^{\mathrm{QEP}}$, the paper gets $R_l^{\mathrm{QEP}}=W_l\delta_l(I-\alpha_lP_l)-E_l\widehat X_l$ and defines a BASE residual on that same input, $\tilde R_l^{\mathrm{BASE}}:=W_l\delta_l-E_l\widehat X_l$, so that $R_l^{\mathrm{QEP}}=\tilde R_l^{\mathrm{BASE}}-\alpha_lW_l\delta_lP_l$. Lemma B.8 gives $\|W_l\delta_l(I-\alpha_lP_l)\|_F\le\|W_l\delta_l\|_F$. From this the proof concludes, citing the triangle inequality, that $\|R_l^{\mathrm{QEP}}\|_F\le\|\tilde R_l^{\mathrm{BASE}}\|_F$, and then sets $\widehat X_l=\widehat X_l^{\mathrm{BASE}}$ in that inequality to obtain Eq. (17).
3. Sum over layers with nonnegative weights.

What I find wrong with it (my analysis):

- **(a) Bounds versus errors.** The informal theorem orders the two output errors. The formal one orders two upper bounds. $\|\delta^{\mathrm{QEP}}\|\le\mathcal{U}^{\mathrm{QEP}}\le\mathcal{U}^{\mathrm{BASE}}$ together with $\|\delta^{\mathrm{BASE}}\|\le\mathcal{U}^{\mathrm{BASE}}$ says nothing about $\|\delta^{\mathrm{QEP}}\|$ against $\|\delta^{\mathrm{BASE}}\|$. ($\mathcal{U}^M$ is also loose: its $k=L$ term alone bounds the output error by step 1.)
- **(b) The triangle-inequality step does not follow.** $\|A(I-\alpha P)\|\le\|A\|$ does not imply $\|A(I-\alpha P)-B\|\le\|A-B\|$. With $A=W_l\delta_l$ and $B=E_l\widehat X_l$ (so $BP_l=B$), the exact relation is

  $$\big\|R_l^{\mathrm{QEP}}\big\|_F^2=\big\|\tilde R_l^{\mathrm{BASE}}\big\|_F^2-\alpha_l(2-\alpha_l)\big\|W_l\delta_lP_l\big\|_F^2+2\alpha_l\big\langle W_l\delta_lP_l,\;E_l\widehat X_l\big\rangle_F .$$

  For $\alpha_l>0$ the per-layer inequality therefore holds if and only if $\langle W_l\delta_lP_l,E_l\widehat X_l\rangle_F\le(1-\alpha_l/2)\|W_l\delta_lP_l\|_F^2$. It holds when the rounding error is uncorrelated with the correctable part of the propagated error, and the gain is then exactly $\alpha_l(2-\alpha_l)\|W_l\delta_lP_l\|_F^2$, largest at $\alpha_l=1$. It fails when the base method's rounding error already cancels propagated error.
- **(c) Counterexample to Theorem B.5 as stated.** Scalars, $L=2$, $\sigma_l=\mathrm{id}$, $X=1$, $W_1=W_2=1$, $E_1=-0.1$, $E_2=1/9$. Layer 1 is the same for both methods ($\delta_1=0$): $\widehat X_2=0.9$, $\delta_2=0.1$, $R_1=0.1$. BASE: $\widehat W_2=10/9$, output $1$, $R_2^{\mathrm{BASE}}=0$. QEP: $W_2^*(\alpha)=1+\alpha/9$, $\widehat W_2=1+(1+\alpha)/9$, output $1+0.1\alpha$, $R_2^{\mathrm{QEP}}=-0.1\alpha$. Hence $\mathcal{U}^{\mathrm{QEP}}=0.1+0.1\alpha>\mathcal{U}^{\mathrm{BASE}}=0.1$, and the output error is $0.1\alpha$ against $0$, for every $\alpha\in(0,1]$.
- **(d) The last step swaps streams.** $R_l^{\mathrm{QEP}}$ is defined on $\widehat X_l^{\mathrm{QEP}}$ and $R_l^{\mathrm{BASE}}$ on $\widehat X_l^{\mathrm{BASE}}$. These differ as soon as an earlier layer has been corrected. The argument compares both residuals on one stream and then substitutes the other.
- **(e) Stated bookkeeping (p.15).** The same $E_l$ is used for BASE and QEP on the grounds that the two differ by a few percent at most, and the first-order analysis is justified with relative errors $\|E_l\|_F/\|W_l\|_F$ of $10^{-2}$ to $10^{-1}$ for INT8 rounding. No magnitude is given for INT2-INT4, the settings actually evaluated. The preceding paragraph assumes invertibility of $H_l$ and, as printed, of $\widehat W_l$ (p.15).

What survives: on a fixed quantized input stream, and when the rounding error is uncorrelated with $W_l\delta_lP_l$, correcting layer $l$ lowers that layer's pre-activation residual by $\alpha_l(2-\alpha_l)\|W_l\delta_lP_l\|_F^2$. That is a greedy one-layer statement, not a guarantee on the network output.

### Proposition 5.4 (p.6) / Corollary B.6 (pp.20-21)

The main text (p.6) states that the output quantization error of QEP decreases monotonically as each $\alpha_l$ approaches 1. The result is called Proposition 5.4 on p.6 and Corollary 5.4 in the heading of B.3 (p.19).

What B.3 proves, for a single layer with $\delta_l$, $\widehat X_l$ and $E_l$ held fixed and $0\le\alpha'\le\alpha\le1$ (p.20):

$$\big\|W_l\delta_l(I-\alpha P_l)\big\|_F\le\big\|W_l\delta_l(I-\alpha'P_l)\big\|_F\qquad(18)$$

$$W_lX_l-\widehat W_l(\alpha)\widehat X_l=W_l\delta_l(I-\alpha P_l)-E_l\widehat X_l\qquad(19)$$

$$\big\|W_lX_l-\widehat W_l(\alpha)\widehat X_l\big\|_F\le\big\|W_l\delta_l(I-\alpha P_l)\big\|_F+\|E_l\|_2\big\|\widehat X_l\big\|_F\qquad(20)$$

So an upper bound on one layer's residual is monotone in $\alpha$. Neither that residual itself nor the network output error is shown to be monotone.

### Lemma B.8 (p.22)

For any $Z$ and any orthogonal projection $P$ ($P^2=P$, $P^\top=P$) and $0\le\alpha'\le\alpha\le1$: $\|Z(I-\alpha P)\|_F\le\|Z(I-\alpha'P)\|_F\le\|Z\|_F$ (Eq. 22).

The printed proof writes $f(\alpha):=\|Z(I-\alpha P)\|_F^2=\|Z\|_F^2-2\alpha(1-\alpha)\,\mathrm{Tr}(Z^\top ZP)$ and $f'(\alpha)=-(2-\alpha)t$ with $t=\mathrm{Tr}(Z^\top ZP)\ge0$. Both expressions are wrong as printed (the first would give $f(1)=\|Z\|_F^2$). Corrected (mine): $(I-\alpha P)^2=I-\alpha(2-\alpha)P$, so $f(\alpha)=\|Z\|_F^2-\alpha(2-\alpha)t$ and $f'(\alpha)=-2(1-\alpha)t\le0$ on $[0,1]$. The lemma itself is true.

With damping, $P_l$ becomes $\widehat X_l^\top(\widehat H_l+\rho I)^{-1}\widehat X_l$ and is no longer idempotent, so the printed proof does not carry over word for word, although p.15 says the analysis stays valid with $\rho I$ added. The inequality still holds because $0\preceq P_l\preceq I$ makes $(I-\alpha P_l)^2$ decreasing in $\alpha$ (my check).

### Error accumulation under independent quantization (B.2, pp.15-18)

- **Prop. B.1 (pp.15-16)**, first-order expansion with $E_k:=\widehat W_k-W_k$ and $J_s$ the Jacobian of $\sigma_s$ (defined on p.18 as the Fréchet derivative at $W_sX_s$):

  $$\delta_l=-\sum_{k=1}^{l-1}\Big(\prod_{s=k+1}^{l-1}J_sW_s\Big)J_kE_kX_k+O\Big(\max_{k\le l-1}\|E_k\|_F^2\Big),$$

  obtained by unrolling $\delta_l=-J_{l-1}E_{l-1}X_{l-1}+J_{l-1}W_{l-1}\delta_{l-1}+O(\cdot)$ from $\delta_1=0$ (p.16).
- **Prop. B.2 (pp.16-17)**, exact upper bound. Assumptions: $\sigma_l$ is $\gamma_l$-Lipschitz in $\|\cdot\|_F$ with $\sigma_l(0)=0$, and $\|W_l\|_2>0$. With $G_{L-1}:=\prod_{l=1}^{L-1}\gamma_l\|W_l\|_2$ and $r:=\max_k\|E_k\|_2/\|W_k\|_2$,

  $$\|\delta_L\|_F\le\big((1+r)^{L-1}-1\big)\,G_{L-1}\,\|X\|_F\qquad(7)$$

  Steps: $\|X_l\|_F\le G_{l-1}\|X\|_F$ (Eq. 8); $W_lX_l-\widehat W_l\widehat X_l=-E_lX_l+\widehat W_l\delta_l$; $\|\delta_{l+1}\|_F\le\gamma_l\big(\|E_l\|_2\|X_l\|_F+\|\widehat W_l\|_2\|\delta_l\|_F\big)$ (Eq. 9); with $a_l:=\|\delta_l\|_F/(G_{l-1}\|X\|_F)$, $a_{l+1}\le r+(1+r)a_l$, so $a_l\le(1+r)^{l-1}-1$.
- **Prop. B.3 (pp.17-18)**, first-order upper bound. With $\delta_L^{(1)}:=\frac{d}{dt}\big|_{t=0}\delta_L(t)$ along $\widehat W_l(t)=W_l+tE_l$, and $\sigma_l$ also Fréchet differentiable at $W_lX_l$: $\|\delta_L^{(1)}\|_F\le(L-1)\,r\,G_{L-1}\|X\|_F$ (Eq. 10), and $\le(L-1)\,r\,(1+\varepsilon)^{L-1}\|X\|_F$ if $\gamma_l\|W_l\|_2\le1+\varepsilon$ for all $l$ (Eq. 11).
- **Prop. B.4 (p.18)**, a lower bound in a toy case. One-dimensional linear network, $W_l=1+\varepsilon$, $E_l\equiv c_E>0$, input $C>0$: $|\delta_L|\ge(L-1)c_EC(1+\varepsilon)^{L-2}$ (Eq. 15), hence $|\delta_L|\ge\frac{c_EC}{1+\varepsilon}(1+\varepsilon)^{L-1}$ (Eq. 16).

My comments. B.2 and B.3 are upper bounds, so they cannot show that errors do grow exponentially. B.4 is a lower bound only for a scalar linear chain in which every error has the same sign and the signal itself grows like $(1+\varepsilon)^{L-1}$; the relative error there is $(1+c_E/(1+\varepsilon))^{L-1}-1$ (my arithmetic from the expressions on p.18). The model throughout is a plain chain $x\mapsto\sigma_l(W_lx)$. Residual connections, attention and normalization, which is the architecture being quantized, are not modelled.

### Damping (C.1, p.22)

Following GPTQ, a scalar $\lambda$ is added to the diagonal of $\widehat H_l$, and C.1 says $\lambda$ is set to the mean of the diagonal of $\widehat H_l$ (p.22). As printed this is the full mean, not a small fraction of it; GPTQ uses 1% of the mean diagonal (GPTQ.md, p.5 of that paper). Read literally, the implemented correction is $\alpha_lW_l\delta_l\widehat X_l^\top(\widehat H_l+\bar\gamma I)^{-1}$ with $\bar\gamma=\mathrm{Tr}(\widehat H_l)/d_l$: the ridge solution of Eq. (21) scaled by $\alpha_l$. By the paper's own map, $\alpha(\bar\gamma)\le1/2$ (Jensen: $x\mapsto x/(x+\bar\gamma)$ is concave), so damping alone would at least halve the correction in the trace sense. I cannot tell from the PDF whether a percentage factor was dropped from the text. The code would settle it.

Damping also changes what is being solved (my derivation; $\rho$ is the damping constant, the symbol used on p.15). With $\rho>0$ the orthogonality used above for Eq. (5) fails, since $\widehat X_l(I-P_l)\ne0$ for the damped $P_l$. What holds instead: the ridge objective $f(\widehat W)=\|W_lX_l-\widehat W\widehat X_l\|_F^2+\rho\|W_l-\widehat W\|_F^2$ is quadratic with Hessian $\widehat H_l+\rho I$ and minimizer $\widehat W_l^*(\rho)$ of Eq. (21), so

$$f(\widehat W)=f\big(\widehat W_l^*(\rho)\big)+\mathrm{Tr}\Big[\big(\widehat W-\widehat W_l^*(\rho)\big)\big(\widehat H_l+\rho I\big)\big(\widehat W-\widehat W_l^*(\rho)\big)^\top\Big].$$

So if the base method works with the same damped Hessian, as GPTQ does (GPTQ.md, Algorithm 1 of that paper), then correcting with the damped inverse at $\alpha_l=1$ and running the base method targets exactly the discrete ridge problem of Prop. 5.3 with $\lambda_l=\rho$, up to the base method's own greedy approximation. In the damped pipeline the ridge problem is the objective at $\alpha_l=1$, and $\alpha_l<1$ is a further shrink on top of it.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 3, Sec. 5.1-5.3, Sec. 6 and C.1:

```
inputs: FP model
        base quantizer B in {RTN, GPTQ, AWQ, QuIP}, with its own default calibration data (p.7)
        correction data: 128 segments x 2048 tokens from C4 (p.7)
        alpha_l: 1/2 by default; 0 for the MLP layers of Llama-2-70B (p.7)
        damping lambda (C.1, p.22)

for each linear layer l, input side first (p.3):
    X_l    <- input of layer l in the FP model                        # full-precision stream
    Xhat_l <- input of layer l with layers 1..l-1 already quantized    # quantized stream
    if alpha_l > 0:
        delta_l <- X_l - Xhat_l
        C_l     <- delta_l Xhat_l^T                 # d_l x d_l; the only extra statistic (p.6)
        Hhat_l  <- Xhat_l Xhat_l^T + lambda I       # lambda = mean(diag(Hhat_l)) as printed (C.1)
        Wstar_l <- W_l + alpha_l * W_l C_l Hhat_l^{-1}                  # Eq. 6
    else:
        Wstar_l <- W_l                              # no correction cost on this layer (p.6)
    What_l <- B(Wstar_l)     # Eq. 5: the base method, run on Wstar_l in place of W_l, Hessian Hhat_l
```

The QEP + RTN rows of the tables are then plain rounding of `Wstar_l`.

Not specified in the paper: the order of the linear layers inside a Transformer block; whether FP-stream activations are stored or recomputed; for AWQ, which the paper says uses FP activations (p.4), whether the scale search moves to quantized-stream statistics as Eq. (5) requires; which statistics come from which dataset when the base method's calibration set (the Pile for AWQ) differs from the correction set (C4).

Cost, as stated by the paper:

- The only extra computation is the cross term $\delta_l\widehat X_l^\top$, because $\widehat H_l^{-1}$ is already computed by the base method (p.6).
- Setting $\alpha_l=0$ on selected layers removes their correction cost and is said to cut correction time by roughly one third to one half (p.6). Using the same calibration data for correction and quantization is said to cut preprocessing by roughly one half to one third through shared steps (p.8).
- Table 3 (below) is the only measurement. There is no complexity formula and no memory figure.

Cost, my estimate (not in the paper): accumulating $\delta_l\widehat X_l^\top$ is $O(d_l^2m)$, the same order as the Hessian; applying $\widehat H_l^{-1}$ and forming $W_lC_l\widehat H_l^{-1}$ is $O(d_l^3+n_ld_l^2)$. For RTN and AWQ, which have no Hessian inverse of their own, the Hessian and its inversion are new costs as well. A second (FP) activation stream has to be carried next to the quantized one; for scale, GPTAQ, which carries the same FP stream, reports about 12 GB to hold one block's FP inputs on LLaMA2-7B (GPTQv2.md, App. C of that paper).

## Experimental setup

- **Models (p.7; Tables 1-2)**: Llama-2-7B, Llama-2-13B, Llama-2-70B, Llama-3-8B, Mistral-7B. Appendix Tables 5-10 cover the three Llama-2 models only. Exact checkpoints (base or chat/instruct, Mistral version) are not stated.
- **What is quantized**: weights only (p.7). Activations and the KV cache stay in full precision and are not discussed. Whether embeddings and the output head are quantized is not stated.
- **Bit widths and granularity**: per-channel INT4, INT3, INT2 in the main text; group-wise INT4g128, INT3g128, INT2g32, INT2g64, INT2g128 in Appendix D (p.7; Tables 5-10). QuIP appears per-channel only (Tables 1, 2, 11).
- **Quantizer**: described only as linear quantization (p.7). Symmetric or asymmetric grid, clipping or range search, GPTQ block size and ordering, AWQ search grid, QuIP settings: none stated; only the calibration sets are said to follow each method's original implementation (p.7). Cross-check, my inference: the RTN rows track the RTN rows of OmniQuant's Table 1 closely (Llama-2-7B W4A16g128 5.72 there, 5.726 here; W3A16 539.48 there, 539.866 here; OmniQuant.md), which points to the same min-max RTN setup.
- **Propagation strength**: $\alpha_l=1/2$ for all layers, except $\alpha_l=0$ for the MLP layers of Llama-2-70B. No tuning (p.7).
- **Calibration (p.7)**: each base method keeps the default calibration set of its original implementation, C4 for GPTQ and QuIP and the Pile for AWQ; their sizes are not stated. The correction term uses 128 randomly sampled segments of 2048 tokens from C4, following GPTQ's setup. So QEP+AWQ sees C4 and the Pile, and QEP+RTN sees C4 while RTN sees no data.
- **Baselines**: RTN, GPTQ, AWQ, QuIP, each with and without QEP (p.7), and OmniQuant on Llama-2-7B (Table 11, p.23). The paper does not say that any number is taken from prior work; they read as the authors' own runs. GPTAQ, which Appendix A describes as optimizing the same local objective (p.14), is not run.
- **Evaluation (p.7)**: perplexity on WikiText2, PTB and C4; zero-shot accuracy on ARC-Easy, PiQA and StoryCloze. Harness, evaluation sequence length and dataset splits are not stated. Tables 5-10 have no FP16 row.
- **Seeds**: QuIP was run with five seeds, and the main-text tables list the best seed of each configuration (D.3, p.23). Nothing is said about seeds for RTN, GPTQ or AWQ.
- **Hardware (p.7)**: a single NVIDIA V100 GPU for all experiments.

## Results

Conventions for the with/without tables. Each cell is `without QEP / with QEP`, values exactly as printed. A **bold** cell is a pair in which QEP is worse than the base method; that marking is mine, by value, and ties and pairs containing N/A are left plain. (The paper's tables instead bold the better value of each pair.) All win/loss counts are my counts from the printed values.

### Table 1 (p.8): WikiText-2 perplexity, per-channel

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B | Llama-3-8B | Mistral-7B |
|---|---|---|---|---|---|---|
| FP16 | - | 5.472 | 4.883 | 3.319 | 6.137 | 5.255 |
| INT4 | RTN | 6.116 / 6.017 | 5.206 / 5.165 | 3.672 / 3.621 | 8.540 / 8.021 | 5.997 / 5.877 |
| INT4 | GPTQ | 6.083 / 5.933 | 5.167 / 5.127 | 3.594 / 3.576 | 147.912 / 9.509 | 5.643 / 5.528 |
| INT4 | AWQ | 5.831 / 5.756 | 5.064 / 5.041 | 3.484 / 3.479 | 7.108 / 6.981 | 5.716 / 5.636 |
| INT4 | QuIP | 8.434 / 5.753 | 5.137 / 5.034 | 3.826 / 3.485 | 6.998 / 6.650 | 11.109 / 5.479 |
| INT3 | RTN | 539.866 / 17.309 | 10.688 / 7.458 | 7.530 / 5.648 | 2276.227 / 86.430 | 29.390 / 10.241 |
| INT3 | GPTQ | 10.881 / 7.898 | 6.632 / 6.245 | 4.860 / 4.102 | 64.457 / 18.845 | 8.247 / 7.347 |
| INT3 | AWQ | 15.299 / 11.131 | 6.448 / 6.092 | 4.362 / 4.103 | 11.802 / 10.713 | 7.902 / 7.169 |
| INT3 | QuIP | 12.048 / 6.154 | 5.503 / 5.347 | 4.135 / 3.813 | 8.288 / 7.703 | 7.108 / 5.842 |
| INT2 | RTN | **17783.918 / 97153.266** | **51152.832 / 61158.555** | 26077.172 / 26063.672 | 1437176.750 / 554142.313 | 78488.328 / 50540.059 |
| INT2 | GPTQ | 13051.469 / 7214.328 | **1301.395 / 2782.353** | 107.458 / 52.472 | **236596.891 / 282245.188** | 3543.708 / 1665.287 |
| INT2 | AWQ | **199448.797 / 229888.406** | 93036.517 / 74735.836 | **81834.344 / 88684.156** | 1044956.250 / 639158.313 | **31391.543 / 32668.666** |
| INT2 | QuIP | 65.593 / 11.972 | 11.232 / 8.417 | 6.536 / 5.869 | 70.518 / 27.326 | 26.632 / 9.586 |

- QEP is better in 53 of 60 pairs: 20 of 20 at INT4, 20 of 20 at INT3, 13 of 20 at INT2. All 7 regressions are INT2 cells of RTN, GPTQ or AWQ, where both numbers are unusable.
- INT4 on Llama-2 with RTN, GPTQ or AWQ: the change is between -0.005 (AWQ, 70B) and -0.150 (GPTQ, 7B) PPL (my arithmetic).
- INT3: every pair improves, for example Llama-2-7B GPTQ 10.881 to 7.898, AWQ 15.299 to 11.131, QuIP 12.048 to 6.154.
- INT2: only QuIP gives usable numbers. QuIP+QEP is 11.972 / 8.417 / 5.869 / 27.326 / 9.586 against FP16 5.472 / 4.883 / 3.319 / 6.137 / 5.255. The lowest INT2 value from any other base method is 52.472 (GPTQ+QEP, Llama-2-70B).
- The lowest entry per model is QuIP+QEP at every bit width, except Llama-2-70B at INT4 (AWQ+QEP 3.479, QuIP+QEP 3.485).
- Cross-layer correction and within-layer compensation add up at INT3: Llama-2-7B RTN 539.866, RTN+QEP 17.309, GPTQ 10.881, GPTQ+QEP 7.898.
- Baseline anomalies, as printed. GPTQ on Llama-3-8B is 147.912 at INT4, worse than RTN (8.540) and worse than GPTQ at INT3 (64.457). QuIP at INT4 is worse than RTN on Llama-2-7B (8.434 vs 6.116), Llama-2-70B (3.826 vs 3.672) and Mistral-7B (11.109 vs 5.997), and QuIP on Mistral-7B is worse at INT4 (11.109) than at INT3 (7.108). The largest INT4 gains of QEP sit on exactly these cells.

### Table 2 (p.9): zero-shot accuracy averaged over ARC-Easy, PIQA and StoryCloze

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B | Llama-3-8B | Mistral-7B |
|---|---|---|---|---|---|---|
| FP16 | - | 0.7601 | 0.7840 | 0.8014 | 0.7920 | 0.8056 |
| INT4 | RTN | 0.6802 / 0.6844 | **0.7160 / 0.7131** | 0.7325 / 0.7343 | 0.7643 / 0.7686 | 0.7831 / 0.7921 |
| INT4 | GPTQ | **0.6817 / 0.6795** | **0.7134 / 0.7104** | 0.7306 / 0.7308 | 0.4812 / 0.7531 | **0.7906 / 0.7904** |
| INT4 | AWQ | 0.6832 / 0.6870 | 0.7120 / 0.7126 | 0.7257 / 0.7331 | 0.7821 / 0.7879 | 0.7956 / 0.7967 |
| INT4 | QuIP | 0.6500 / 0.6920 | **0.7248 / 0.7167** | 0.7285 / 0.7311 | **0.7872 / 0.7800** | 0.7204 / 0.8012 |
| INT3 | RTN | 0.4770 / 0.5802 | 0.6082 / 0.6550 | 0.6402 / 0.6939 | 0.4560 / 0.5388 | 0.6448 / 0.6963 |
| INT3 | GPTQ | 0.6367 / 0.6549 | 0.6747 / 0.6853 | 0.7043 / 0.7078 | 0.4891 / 0.5901 | 0.7305 / 0.7422 |
| INT3 | AWQ | 0.5840 / 0.6264 | 0.6886 / 0.6916 | 0.7209 / 0.7283 | 0.7074 / 0.7216 | 0.7534 / 0.7675 |
| INT3 | QuIP | 0.6232 / 0.6804 | 0.7034 / 0.7128 | 0.7246 / 0.7273 | 0.7433 / 0.7549 | 0.7422 / 0.7933 |
| INT2 | RTN | 0.4139 / 0.4199 | **0.4283 / 0.4191** | **0.4147 / 0.4145** | **0.4183 / 0.4108** | **0.4130 / 0.4084** |
| INT2 | GPTQ | 0.4162 / 0.4263 | 0.4222 / 0.4283 | 0.4356 / 0.4714 | 0.4116 / 0.4228 | **0.4159 / 0.4148** |
| INT2 | AWQ | **0.4213 / 0.4162** | **0.4176 / 0.4165** | 0.4129 / 0.4140 | **0.4164 / 0.4150** | 0.4177 / 0.4181 |
| INT2 | QuIP | 0.4667 / 0.5926 | 0.5945 / 0.6404 | 0.6628 / 0.6998 | 0.4600 / 0.5121 | 0.5422 / 0.6858 |

- QEP is better in 46 of 60 pairs: 14 of 20 at INT4, 20 of 20 at INT3, 12 of 20 at INT2.
- INT4: apart from the three anomalous baselines (GPTQ on Llama-3-8B 0.4812 to 0.7531; QuIP on Llama-2-7B 0.6500 to 0.6920; QuIP on Mistral-7B 0.7204 to 0.8012), every change is within ±0.009, and 6 of the 20 changes are negative.
- INT3: gains from +0.0027 (QuIP, Llama-2-70B) to +0.1032 (RTN, Llama-2-7B) (my arithmetic).
- INT2: RTN, GPTQ and AWQ lie between 0.4084 and 0.4714 with or without QEP. Tables 8-10 show what that is per task on Llama-2: PIQA about 0.50, StoryCloze about 0.48, ARC-Easy about 0.26, with GPTQ on 70B a little higher. Only QuIP is clearly above that floor, and QEP adds +0.0370 to +0.1436 to it.
- The paper's example (p.8) checks out: Llama-2-70B QuIP+QEP at INT2 (0.6998) is close to RTN at INT3 (0.6402; 0.6939 with QEP) and GPTQ at INT3 (0.7043; 0.7078 with QEP).
- Unexplained: on the three Llama-2 models the best INT4 entry is 0.0681 / 0.0592 / 0.0671 below FP16, while on Llama-3-8B and Mistral-7B it is 0.0041 / 0.0044 below (my arithmetic). Table 1 shows no such split in perplexity. Tables 8-10 print no FP16 per-task values, so the gap cannot be traced from the PDF.

### Table 3 (p.8): runtime of the quantization process

| | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|
| GPTQ | 14.9m | 26.4m | 2.9h |
| AWQ | 13.6m | 25.4m | 2.4h |
| QEP + RTN | 10.9m | 19.6m | 1.7h |

RTN itself takes a few seconds, so QEP+RTN is essentially the cost of the correction term (p.8). My arithmetic: that is 73% / 74% / 59% of a GPTQ run and 80% / 77% / 71% of an AWQ run. Totals for QEP+GPTQ, QEP+AWQ and QEP+QuIP are not reported, nor is QuIP's own runtime.

### Table 4 (pp.8-9): calibration-set robustness, Llama-2-7B, WikiText2 perplexity minus RTN's

| Calibrated on | C4 | PTB | WikiText2 |
|---|---|---|---|
| GPTQ | -0.25 | +0.07 | -0.46 |
| QEP + RTN | -0.33 | -0.30 | -0.49 |

Neither the caption nor the text gives the bit width or group size. The C4 column equals the INT3g128 differences in Table 5 (6.411 - 6.662 = -0.251 and 6.330 - 6.662 = -0.332), and no other setting in Table 5 gives these values, so the setting is presumably INT3g128 (my inference).

### Table 5 (p.24): WikiText-2 perplexity, Llama-2, eight settings

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | 5.726 / 5.687 | 4.984 / 4.966 | 3.463 / 3.431 |
| INT4g128 | GPTQ | 5.698 / 5.609 | 4.987 / 4.969 | 3.419 / 3.416 |
| INT4g128 | AWQ | 5.599 / 5.580 | 4.987 / 4.969 | 3.408 / 3.404 |
| INT4 | RTN | 6.116 / 6.017 | 5.206 / 5.165 | 3.672 / 3.621 |
| INT4 | GPTQ | 6.083 / 5.933 | 5.167 / 5.127 | 3.594 / 3.576 |
| INT4 | AWQ | 5.831 / 5.756 | 5.064 / 5.041 | 3.484 / 3.479 |
| INT3g128 | RTN | 6.662 / 6.330 | 5.518 / 5.412 | 3.978 / 3.882 |
| INT3g128 | GPTQ | 6.411 / 6.160 | 5.459 / 5.358 | 3.880 / 3.838 |
| INT3g128 | AWQ | 6.247 / 6.108 | 5.315 / 5.295 | 3.740 / 3.724 |
| INT3 | RTN | 539.866 / 17.309 | 10.688 / 7.458 | 7.530 / 5.648 |
| INT3 | GPTQ | 10.881 / 7.898 | 6.632 / 6.245 | 4.860 / 4.102 |
| INT3 | AWQ | 15.299 / 11.131 | 6.448 / 6.092 | 4.362 / 4.103 |
| INT2g32 | RTN | 90.692 / 12.249 | 10.563 / 7.920 | 6.802 / 5.869 |
| INT2g32 | GPTQ | 12.023 / 9.245 | 8.394 / 7.362 | 5.621 / 5.445 |
| INT2g32 | AWQ | 15887.204 / 51.874 | 106933.227 / 80654.797 | 63663.707 / 37096.516 |
| INT2g64 | RTN | 431.595 / 19.371 | 26.220 / 9.917 | 10.312 / 6.992 |
| INT2g64 | GPTQ | 278.302 / 14.737 | 11.584 / 8.685 | 6.546 / 6.030 |
| INT2g64 | AWQ | **217111.860 / 241136.594** | **121737.148 / 126944.578** | **71703.781 / 74227.539** |
| INT2g128 | RTN | 4270.828 / 35.291 | 122.063 / 12.779 | 27.268 / 8.799 |
| INT2g128 | GPTQ | 43.915 / 17.886 | **16.653 / 19.952** | 8.123 / 6.825 |
| INT2g128 | AWQ | **222344.250 / 247751.203** | **122795.898 / 126813.172** | **72446.680 / 74192.570** |
| INT2 | RTN | **17783.918 / 97153.266** | **51152.832 / 61158.555** | 26077.172 / 26063.672 |
| INT2 | GPTQ | 13051.469 / 7214.328 | **1301.395 / 2782.353** | 107.458 / 52.472 |
| INT2 | AWQ | **199448.797 / 229888.406** | 93036.517 / 74735.836 | **81834.344 / 88684.156** |

- QEP is better in 60 of 72 pairs. Regressions: AWQ at INT2g64 and INT2g128 on all three models (collapsed either way), GPTQ at INT2g128 on Llama-2-13B (16.653 to 19.952), and five INT2 per-channel cells.
- INT4g128: changes of -0.003 to -0.089 PPL. INT3g128: -0.016 to -0.332 (my arithmetic).
- With groups, 2-bit RTN and GPTQ become usable once corrected: RTN at INT2g128 goes 4270.828 to 35.291, 122.063 to 12.779 and 27.268 to 8.799; GPTQ+QEP at INT2g32 is 9.245 / 7.362 / 5.445.
- A refit followed by plain rounding is level with GPTQ at g128: INT3g128 RTN+QEP 6.330 / 5.412 / 3.882 against GPTQ 6.411 / 5.459 / 3.880; INT4g128 5.687 / 4.966 / 3.431 against 5.698 / 4.987 / 3.419. GPTQ stays ahead on 70B.
- AWQ at 2 bits collapses in every setting except INT2g32 on Llama-2-7B with QEP (15887.204 to 51.874).
- The INT4g128 Llama-2-13B pairs for GPTQ and for AWQ are identical (4.987 / 4.969).

### Table 6 (p.25): PTB perplexity, Llama-2 (N/A is numerical overflow, per the caption)

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | 61.750 / 47.798 | 53.835 / 49.503 | **24.146 / 24.604** |
| INT4g128 | GPTQ | N/A / N/A | 51.133 / 50.072 | **24.101 / 24.243** |
| INT4g128 | AWQ | 43.894 / 40.445 | **53.863 / 55.345** | **24.525 / 24.554** |
| INT4 | RTN | 82.641 / 50.168 | 60.749 / 53.117 | 23.545 / 23.346 |
| INT4 | GPTQ | N/A / 124291.961 | 53.561 / 53.537 | 24.720 / 24.149 |
| INT4 | AWQ | 60.261 / 46.937 | **56.152 / 57.445** | 25.542 / 24.411 |
| INT3g128 | RTN | 55.467 / 48.576 | 64.638 / 54.866 | **23.586 / 24.776** |
| INT3g128 | GPTQ | N/A / N/A | **57.079 / 62.083** | **24.091 / 24.092** |
| INT3g128 | AWQ | 64.932 / 52.356 | **57.273 / 61.479** | **24.668 / 26.309** |
| INT3 | RTN | 37167.801 / 5514.820 | 294.802 / 113.856 | 64.002 / 34.212 |
| INT3 | GPTQ | 44807.926 / N/A | 106.715 / 81.117 | 27.839 / 27.469 |
| INT3 | AWQ | 130.308 / 81.606 | 121.698 / 93.260 | 26.887 / 25.592 |
| INT2g32 | RTN | 20280.412 / 1685.683 | 262.244 / 96.913 | 63.428 / 36.677 |
| INT2g32 | GPTQ | 18292.635 / N/A | 152.169 / 110.507 | **29.163 / 30.465** |
| INT2g32 | AWQ | 47850.137 / 3741.642 | 60977.195 / 47591.414 | 48520.398 / 20185.246 |
| INT2g64 | RTN | 9252.538 / 1096.720 | 551.510 / 158.306 | 153.528 / 42.991 |
| INT2g64 | GPTQ | N/A / N/A | 275.949 / 187.477 | **37.024 / 37.384** |
| INT2g64 | AWQ | **202939.484 / 220728.234** | **113584.867 / 117658.867** | **79866.031 / 82598.511** |
| INT2g128 | RTN | 9685.755 / 4462.478 | 1213.282 / 207.651 | 767.896 / 63.806 |
| INT2g128 | GPTQ | 10694.694 / N/A | 395.689 / 325.407 | 56.685 / 45.569 |
| INT2g128 | AWQ | **202164.484 / 222388.375** | **113784.242 / 117059.742** | **80543.727 / 82493.251** |
| INT2 | RTN | 31824.279 / 10824.680 | **42619.883 / 55286.305** | **26063.672 / 26077.172** |
| INT2 | GPTQ | N/A / N/A | 3868.426 / 3850.578 | **2438.034 / 4050.844** |
| INT2 | AWQ | **183984.766 / 198744.750** | 87673.695 / 62160.063 | **90442.352 / 91939.883** |

- QEP is better in 41 pairs and worse in 23; 8 pairs contain N/A, namely all eight GPTQ pairs on Llama-2-7B. GPTQ+QEP at INT4 on Llama-2-7B prints 124291.961.
- At INT4g128 and INT3g128 on Llama-2-70B, QEP is worse in all six cells.
- The INT2 RTN pair on Llama-2-70B (26063.672 / 26077.172) is the WikiText-2 pair of Table 5 (26077.172 / 26063.672) with the two values swapped.
- INT2 RTN+QEP on Llama-2-7B is 10824.680 here and 108424.680 on C4 in Table 7.
- No FP16 PTB perplexity is printed for reference.

### Table 7 (p.26): C4 perplexity, Llama-2

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | 7.584 / 7.513 | 6.869 / 6.839 | 5.826 / 5.786 |
| INT4g128 | GPTQ | 7.522 / 7.421 | 6.860 / 6.828 | 5.778 / 5.770 |
| INT4g128 | AWQ | 7.443 / 7.416 | 6.840 / 6.829 | 5.772 / 5.767 |
| INT4 | RTN | 8.165 / 7.945 | 7.146 / 7.067 | 6.012 / 5.947 |
| INT4 | GPTQ | 7.866 / 7.719 | 7.069 / 6.998 | 5.905 / 5.880 |
| INT4 | AWQ | 7.721 / 7.634 | 6.962 / 6.932 | 5.842 / 5.828 |
| INT3g128 | RTN | 8.977 / 8.510 | 7.582 / 7.402 | 6.266 / 6.150 |
| INT3g128 | GPTQ | 8.502 / 8.185 | 7.463 / 7.316 | 6.105 / 6.072 |
| INT3g128 | AWQ | 8.300 / 8.105 | 7.310 / 7.264 | 6.036 / 6.019 |
| INT3 | RTN | 524.279 / 21.436 | 13.883 / 10.284 | 10.886 / 8.202 |
| INT3 | GPTQ | 11.780 / 9.950 | 8.826 / 8.429 | 7.067 / 6.869 |
| INT3 | AWQ | 17.418 / 13.934 | 9.049 / 8.257 | 6.631 / 6.353 |
| INT2g32 | RTN | 225.440 / 16.148 | 13.879 / 10.561 | 9.720 / 8.459 |
| INT2g32 | GPTQ | 14.365 / 11.839 | 10.719 / 9.685 | 7.932 / 7.717 |
| INT2g32 | AWQ | 9028.133 / 51.811 | 76591.883 / 49645.738 | 57596.215 / 33026.816 |
| INT2g64 | RTN | 553.766 / 22.089 | 30.445 / 12.762 | 15.155 / 9.850 |
| INT2g64 | GPTQ | 20.860 / 14.084 | 13.394 / 11.039 | 8.981 / 8.508 |
| INT2g64 | AWQ | **164477.422 / 181582.719** | **95241.625 / 98917.820** | **64913.477 / 67203.359** |
| INT2g128 | RTN | 4811.772 / 34.022 | 131.665 / 15.398 | 47.878 / 12.081 |
| INT2g128 | GPTQ | 33.370 / 18.184 | 18.008 / 12.704 | 10.535 / 9.433 |
| INT2g128 | AWQ | **168465.266 / 187329.625** | **95617.305 / 98457.031** | **65646.594 / 67248.492** |
| INT2 | RTN | **28258.385 / 108424.680** | **52642.387 / 71050.250** | **24912.074 / 29042.623** |
| INT2 | GPTQ | 3048.671 / 276.638 | **299.684 / 629.527** | 56.719 / 30.874 |
| INT2 | AWQ | **156266.797 / 177576.750** | 81233.602 / 64098.504 | **73251.945 / 75607.211** |

- QEP is better in 60 of 72 pairs. Regressions: AWQ at INT2g64 and INT2g128 (six cells) and six INT2 per-channel cells.
- The correction term is itself estimated on C4 segments (p.7), so the QEP rows here are in-distribution.

### Tables 8-10 (pp.27-29): per-task accuracy, Llama-2

Table 8, PIQA:

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | 0.773 / 0.773 | **0.792 / 0.790** | 0.804 / 0.806 |
| INT4g128 | GPTQ | 0.770 / 0.771 | 0.789 / 0.792 | **0.807 / 0.806** |
| INT4g128 | AWQ | **0.768 / 0.764** | 0.790 / 0.791 | 0.807 / 0.810 |
| INT4 | RTN | 0.763 / 0.767 | **0.789 / 0.788** | 0.811 / 0.812 |
| INT4 | GPTQ | 0.755 / 0.761 | **0.789 / 0.787** | 0.804 / 0.811 |
| INT4 | AWQ | 0.760 / 0.763 | **0.789 / 0.784** | 0.807 / 0.814 |
| INT3g128 | RTN | 0.757 / 0.761 | 0.770 / 0.779 | 0.793 / 0.806 |
| INT3g128 | GPTQ | 0.758 / 0.764 | 0.778 / 0.782 | 0.806 / 0.807 |
| INT3g128 | AWQ | 0.760 / 0.765 | 0.780 / 0.780 | 0.805 / 0.805 |
| INT3 | RTN | 0.563 / 0.677 | 0.705 / 0.752 | 0.724 / 0.764 |
| INT3 | GPTQ | 0.720 / 0.745 | 0.757 / 0.770 | 0.783 / 0.791 |
| INT3 | AWQ | 0.647 / 0.725 | 0.760 / 0.770 | 0.787 / 0.801 |
| INT2g32 | RTN | 0.588 / 0.693 | 0.696 / 0.735 | 0.760 / 0.771 |
| INT2g32 | GPTQ | 0.690 / 0.714 | 0.732 / 0.748 | 0.772 / 0.776 |
| INT2g32 | AWQ | 0.568 / 0.702 | 0.505 / 0.514 | **0.503 / 0.501** |
| INT2g64 | RTN | 0.597 / 0.676 | 0.614 / 0.710 | 0.714 / 0.748 |
| INT2g64 | GPTQ | 0.647 / 0.677 | 0.705 / 0.713 | 0.745 / 0.765 |
| INT2g64 | AWQ | 0.502 / 0.702 | 0.506 / 0.506 | 0.502 / 0.504 |
| INT2g128 | RTN | 0.511 / 0.652 | 0.566 / 0.678 | 0.635 / 0.721 |
| INT2g128 | GPTQ | 0.581 / 0.659 | 0.639 / 0.683 | 0.715 / 0.747 |
| INT2g128 | AWQ | 0.501 / 0.501 | 0.505 / 0.507 | 0.503 / 0.503 |
| INT2 | RTN | 0.509 / 0.510 | 0.493 / 0.506 | 0.499 / 0.510 |
| INT2 | GPTQ | **0.500 / 0.493** | **0.509 / 0.507** | 0.511 / 0.544 |
| INT2 | AWQ | **0.507 / 0.505** | 0.504 / 0.504 | 0.502 / 0.504 |

Table 9, StoryCloze:

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | 0.765 / 0.770 | 0.785 / 0.788 | 0.791 / 0.794 |
| INT4g128 | GPTQ | 0.768 / 0.771 | 0.784 / 0.789 | 0.793 / 0.798 |
| INT4g128 | AWQ | 0.777 / 0.777 | 0.782 / 0.785 | 0.792 / 0.798 |
| INT4 | RTN | 0.756 / 0.763 | 0.777 / 0.777 | 0.796 / 0.798 |
| INT4 | GPTQ | 0.765 / 0.766 | **0.776 / 0.775** | **0.794 / 0.792** |
| INT4 | AWQ | 0.760 / 0.766 | 0.774 / 0.777 | 0.789 / 0.794 |
| INT3g128 | RTN | 0.749 / 0.756 | 0.766 / 0.773 | **0.790 / 0.789** |
| INT3g128 | GPTQ | **0.763 / 0.759** | **0.776 / 0.770** | 0.793 / 0.796 |
| INT3g128 | AWQ | 0.761 / 0.761 | 0.767 / 0.782 | 0.795 / 0.795 |
| INT3 | RTN | 0.546 / 0.672 | 0.669 / 0.728 | 0.738 / 0.776 |
| INT3 | GPTQ | 0.722 / 0.745 | 0.752 / 0.766 | 0.780 / 0.782 |
| INT3 | AWQ | 0.689 / 0.702 | **0.767 / 0.764** | **0.787 / 0.782** |
| INT2g32 | RTN | 0.645 / 0.704 | 0.668 / 0.721 | 0.745 / 0.776 |
| INT2g32 | GPTQ | 0.758 / 0.763 | 0.715 / 0.748 | 0.724 / 0.766 |
| INT2g32 | AWQ | 0.660 / 0.703 | 0.511 / 0.570 | 0.516 / 0.569 |
| INT2g64 | RTN | 0.607 / 0.670 | 0.617 / 0.696 | 0.718 / 0.766 |
| INT2g64 | GPTQ | 0.654 / 0.712 | 0.686 / 0.720 | 0.756 / 0.758 |
| INT2g64 | AWQ | **0.476 / 0.474** | 0.479 / 0.479 | **0.476 / 0.475** |
| INT2g128 | RTN | 0.509 / 0.651 | 0.577 / 0.677 | 0.647 / 0.741 |
| INT2g128 | GPTQ | 0.588 / 0.649 | 0.634 / 0.690 | 0.724 / 0.753 |
| INT2g128 | AWQ | 0.475 / 0.475 | 0.478 / 0.478 | 0.476 / 0.476 |
| INT2 | RTN | 0.468 / 0.488 | **0.491 / 0.487** | 0.482 / 0.482 |
| INT2 | GPTQ | 0.485 / 0.514 | 0.501 / 0.513 | 0.539 / 0.589 |
| INT2 | AWQ | **0.489 / 0.482** | **0.478 / 0.476** | 0.475 / 0.477 |

Table 10, ARC-Easy:

| Bits | Method | Llama-2-7B | Llama-2-13B | Llama-2-70B |
|---|---|---|---|---|
| INT4g128 | RTN | **0.554 / 0.540** | 0.567 / 0.572 | 0.596 / 0.596 |
| INT4g128 | GPTQ | **0.531 / 0.521** | 0.573 / 0.579 | 0.586 / 0.592 |
| INT4g128 | AWQ | **0.537 / 0.526** | 0.577 / 0.580 | 0.585 / 0.592 |
| INT4 | RTN | 0.521 / 0.524 | **0.582 / 0.574** | 0.590 / 0.593 |
| INT4 | GPTQ | **0.525 / 0.512** | **0.575 / 0.570** | **0.594 / 0.589** |
| INT4 | AWQ | 0.529 / 0.532 | 0.572 / 0.577 | 0.580 / 0.591 |
| INT3g128 | RTN | **0.528 / 0.517** | **0.569 / 0.556** | **0.575 / 0.572** |
| INT3g128 | GPTQ | **0.521 / 0.515** | 0.568 / 0.568 | **0.580 / 0.569** |
| INT3g128 | AWQ | **0.534 / 0.527** | 0.561 / 0.561 | **0.597 / 0.592** |
| INT3 | RTN | 0.322 / 0.391 | 0.450 / 0.485 | 0.459 / 0.541 |
| INT3 | GPTQ | 0.468 / 0.474 | 0.514 / 0.520 | 0.550 / 0.551 |
| INT3 | AWQ | 0.416 / 0.452 | 0.539 / 0.540 | 0.588 / 0.602 |
| INT2g32 | RTN | 0.339 / 0.426 | 0.445 / 0.474 | 0.533 / 0.557 |
| INT2g32 | GPTQ | 0.421 / 0.441 | 0.481 / 0.486 | 0.506 / 0.547 |
| INT2g32 | AWQ | 0.352 / 0.449 | 0.272 / 0.280 | 0.263 / 0.263 |
| INT2g64 | RTN | 0.332 / 0.390 | 0.371 / 0.430 | 0.467 / 0.557 |
| INT2g64 | GPTQ | 0.377 / 0.404 | 0.455 / 0.458 | 0.485 / 0.548 |
| INT2g64 | AWQ | **0.266 / 0.265** | 0.270 / 0.270 | 0.262 / 0.263 |
| INT2g128 | RTN | 0.269 / 0.376 | 0.253 / 0.407 | 0.395 / 0.479 |
| INT2g128 | GPTQ | 0.338 / 0.367 | 0.383 / 0.418 | 0.443 / 0.508 |
| INT2g128 | AWQ | **0.266 / 0.265** | 0.269 / 0.269 | 0.260 / 0.261 |
| INT2 | RTN | **0.265 / 0.262** | 0.253 / 0.264 | **0.263 / 0.261** |
| INT2 | GPTQ | 0.263 / 0.272 | 0.256 / 0.265 | 0.257 / 0.281 |
| INT2 | AWQ | **0.267 / 0.262** | 0.270 / 0.270 | **0.262 / 0.261** |

- PIQA: QEP better in 55, worse in 10, tied in 7 of 72 pairs. StoryCloze: 51 / 12 / 9. ARC-Easy: 45 / 20 / 7.
- ARC-Easy at INT3g128: QEP is worse in 7 cells and tied in 2, never better. At INT4g128 and INT4 together it is worse in 7 of 18.
- The large gains are where the baseline was near collapse, for example RTN at INT2g128 on Llama-2-7B: PIQA 0.511 to 0.652, StoryCloze 0.509 to 0.651, ARC-Easy 0.269 to 0.376.
- PIQA for AWQ+QEP at INT2g64 on Llama-2-7B prints 0.702, the same value as at INT2g32, although that configuration has WikiText-2 perplexity 241136.594 (Table 5), StoryCloze 0.474 and ARC-Easy 0.265.
- Consistency with Table 2 (my check): the Llama-2 columns of Table 2 equal the mean of the three per-task values to within 0.0004 for every RTN, GPTQ and AWQ row, with two exceptions. INT2 RTN without QEP on Llama-2-13B: Table 2 has 0.4283, the mean of 0.493, 0.491 and 0.253 is 0.4123. INT2 RTN with QEP on Llama-2-70B: Table 2 has 0.4145, the mean of 0.510, 0.482 and 0.261 is 0.4177.

### Table 11 (p.23): comparison with OmniQuant, LLaMA-2-7B, WikiText-2 perplexity

| Method | INT4 | INT3 | INT2 |
|---|---|---|---|
| RTN+QEP | 6.017 | 17.309 | 97153.266 |
| GPTQ+QEP | 5.933 | 7.898 | 7214.328 |
| AWQ+QEP | 5.756 | 11.131 | 229888.406 |
| QuIP+QEP | 5.753 | 6.154 | 11.972 |
| OmniQuant | 5.880 | 7.065 | NaN |

NaN stands for divergence, per the caption. How OmniQuant was run is not stated.

### Figures

- **Figure 1 (p.2)**: bar chart of Table 1 for the three Llama-2 models. In the INT2 panel every RTN, GPTQ and AWQ bar is cut off at the axis limit except QEP-GPTQ on 70B (52.472 in Table 1); the caption explains that cut-off bars exceed the axis.
- **Figure 2 (p.4)**: $\Delta_m$ against block index $m$ for Llama2-7B with the first 10 blocks quantized by RTN (BASE) or RTN+QEP, in three panels (2, 3, 4 bits). No values are printed. Visual reading: on the linear axis both curves are indistinguishable from zero across the quantized blocks and for some blocks after them; they separate and rise through the later full-precision blocks, the QEP curve below the BASE curve; both jump at the last plotted points. In the 2-bit panel the last BASE point lies above the highest printed tick (15.0).
- **Figure 3 (p.23)**: QuIP against QEP-QuIP, mean of five seeds with SEM bars, perplexity (top) and average accuracy (bottom), for Llama-2 7B/13B/70B at INT4/INT3/INT2. No values are printed. Visual reading: at 13B and 70B the two curves nearly coincide in the perplexity panels. At 7B the QuIP mean is above QEP-QuIP in all three: between the printed 20 and 30 ticks at INT4 and at INT3, and near the 80 tick at INT2, with tall error bars at INT4 and INT3. Table 1's QuIP values for Llama-2-7B (8.434, 12.048, 65.593) are best seeds (p.23) and lie below those plotted means, far below at INT4 and INT3.

### How results differ at 2, 3 and 4 bits

- **4 bits**: small. Per-channel Llama-2 gains are at most 0.150 PPL for RTN/GPTQ/AWQ (Table 1), group-128 gains at most 0.089 (Table 5), accuracy changes within ±0.009 and mixed in sign (Table 2). With no variance reported, cells such as Llama-2-70B GPTQ INT4g128 3.419 to 3.416 cannot be told from noise.
- **3 bits**: per-channel INT3 is where QEP separates. All 20 pairs improve on both perplexity and accuracy (Tables 1, 2). With g128 the gain shrinks to 0.016-0.332 PPL (Table 5) and ARC-Easy does not improve (Table 10).
- **2 bits**: per-channel RTN, GPTQ and AWQ are collapsed with or without QEP (Tables 1, 2). QuIP is the only base method that is usable at INT2 per-channel, and QEP improves it on all five models. With groups, RTN+QEP and GPTQ+QEP become usable, for example Llama-2-70B at INT2g128: RTN 27.268 to 8.799, GPTQ 8.123 to 6.825 (Table 5).
- **Model size**: the gains shrink with size within Llama-2 (Fig. 1 caption, p.2; Table 1).

## Ablations and sensitivity

- **Propagation strength $\alpha$: not ablated.** One value, 1/2, is used everywhere, with 0 on the Llama-2-70B MLP layers (p.7). There is no sweep, no $\alpha=1$ result (the value the paper's own Prop. 5.4 favours), and no 70B run with the MLP correction switched on. The paper says tuning $\alpha_l$ could help further and puts it out of scope (p.7).
- **Calibration set (Table 4, pp.8-9)**: one model, one unstated bit setting, three calibration sets, GPTQ and QEP+RTN only. GPTQ calibrated on PTB is 0.07 PPL worse than RTN; QEP+RTN is 0.30-0.49 better than RTN on all three sets. No AWQ row, no QEP+GPTQ row, no variance.
- **Calibration size**: not varied; 128 x 2048 tokens only (p.7).
- **Seeds (D.3 and Fig. 3, p.23)**: QuIP only, five seeds, mean and SEM plotted, no numbers printed.
- **Bit width and granularity**: the grid of Tables 5-10 (eight settings, three Llama-2 models, RTN/GPTQ/AWQ).
- **Depth (Fig. 2, p.4)**: RTN only, Llama2-7B, first 10 blocks quantized.
- **Runtime (Table 3, p.8)**: QEP+RTN against GPTQ and AWQ.
- **Damping**: a fixed rule (C.1, p.22), not ablated.
- **Which layers are corrected**: only the 70B MLP exception, which is a setting and not a study.

## Limitations

### Stated by the authors

- QEP depends on a small calibration set, like other layer-wise PTQ methods, so its results are sensitive to data quality; the authors add that it overfits less than GPTQ and AWQ (p.9).
- It introduces a per-layer parameter $\alpha_l$. A fixed value such as 1/2 is said to work well in most cases, and learning $\alpha_l$ automatically is left for future work (p.9).
- Left as future work elsewhere: layer-wise, data-aware or resource-aware tuning of $\alpha_l$ (p.6, p.7); combination with non-linear and block-wise quantization (p.9); interaction with extreme low-bit formats (p.14).

### Mine: theory

1. **The headline guarantee is not established.** Theorem 5.2 is stated as an ordering of output errors (p.6). Theorem B.5 orders upper bounds, its triangle-inequality step is invalid, a two-layer scalar counterexample contradicts it under its own hypothesis of arbitrary $E_l$, and the final step substitutes one activation stream for another (details under Mathematics). Appendix A's contrast with GPTAQ, that QEP's analysis supplies a guarantee of reduced global error (p.14), rests on this theorem.
2. **Prop. 5.4 overstates Corollary B.6.** The text claims monotone decrease of the output error in $\alpha_l$ (p.6); the appendix shows monotonicity of an upper bound on one layer's residual (p.20).
3. **The ridge link is trace matching.** Uniform scaling by $\alpha$ is not the ridge solution of Eq. (21) unless $\widehat H_l$ is a multiple of the identity (pp.21-22).
4. **Theory and practice point in opposite directions.** Every result in Appendix B favours $\alpha_l=1$. The experiments use 1/2 and 0 (p.7). The reason given is overfitting (p.6), which nothing in Appendix B can express, because every quantity there is evaluated on the calibration data. No held-out reconstruction error is reported.
5. **Exponential growth is not shown.** B.2 and B.3 are upper bounds; B.4 is a same-sign scalar toy (p.18). The network model has no residual stream, attention or normalization.
6. **First-order regime.** The justification uses INT8 magnitudes (p.15); the experiments are INT2-INT4.
7. Printed slips: the algebra in the proof of Lemma B.8 (p.22); invertibility assumed for $\widehat W_l$ (p.15); $\delta_{l-1}\ne0$ where $\delta_l$ is meant (p.5); quantized activations printed without the hat (p.3); mixed $d$, $d_l$, $d_1$ (pp.21-22); Proposition 5.4 versus Corollary 5.4 (p.6, p.19).

### Mine: evidence

8. **No ablation of the one new hyperparameter.** See Ablations. The statements that $\alpha$ is crucial against overfitting, especially in MLP blocks, and that $\alpha=0$ on MLP layers acts as an implicit regularizer (both p.6) have no supporting experiment.
9. **Unequal calibration budgets.** RTN+QEP uses 128 x 2048 C4 tokens and RTN uses none; AWQ+QEP uses C4 on top of the Pile (p.7). For these two base methods the with/without comparison mixes the FP-input target with extra calibration data.
10. **Calibration/test overlap.** The correction term is estimated on C4 and Table 7 evaluates on C4; Table 4 calibrates on WikiText2 and evaluates on WikiText2. The splits are not stated (p.7, p.8).
11. **Best-seed reporting.** The main tables list the best seed per configuration (p.23), which is selection on the reported test metric. Figure 3 shows the QuIP baseline on Llama-2-7B to be worse on average than its best seed at all three bit widths, by a wide margin and with wide error bars at INT4 and INT3 (visual), which sits poorly with D.3's statement that seed-to-seed variation is small (p.23). It is not stated whether best-of-seeds also applies to RTN, GPTQ and AWQ.
12. **No variance for RTN, GPTQ, AWQ.** Gains at INT4g128 and INT3g128 are 0.003-0.332 PPL (Table 5), and 0.005-0.150 at per-channel INT4 on Llama-2 for RTN/GPTQ/AWQ (Table 1), all from single reported numbers.
13. **Broken or weak baselines carry the largest gains.** GPTQ on Llama-3-8B (147.912 at INT4, worse than its own INT3 result) and QuIP at INT4 (worse than RTN on three of five models) in Table 1. Other notes in this project report GPTQ on Llama-3-8B at 4 bits near 6.5 under different settings (6.54 at g128 in FirstOrderError.md, Table 2 of that paper; 6.54 with QuaRot in GPTQv2.md, Table 7 of that paper), so 147.912 looks like a failed run and not a property of GPTQ. QEP's QuIP baseline on Llama-2-70B (3.826 / 4.135 / 6.536) is worse than QuIP's published 3.531 / 3.853 / 6.326 (2307.13304-quip.md, Table 1 of that paper).
14. **Consistent improvement holds for WikiText-2 and C4 perplexity at 3 bits and above, not beyond.** PTB: 23 regressions in 64 defined pairs (Table 6), although D.1 presents the extra perplexity tables as further validation of consistent gains (p.22). ARC-Easy: 20 regressions in 72, and none of the nine INT3g128 cells improves (Table 10), although D.2 presents the per-task tables as further confirmation (p.23). Table 2 at INT4: 6 of 20 negative.
15. **INT2 claims.** Sec. 6.1 says QEP makes INT2 quantization achievable at practical perplexity (p.7). That is true only for QuIP, and QuIP+QEP is still 1.7 to 4.5 times FP16 perplexity (my arithmetic from Table 1). The same paragraph says RTN, GPTQ and AWQ improve similarly at INT2g32, INT2g64 and INT2g128 (p.7); for AWQ at INT2g64 and INT2g128, QEP is worse on all three models and both numbers are above 70000 (Table 5).
16. **Less overfitting than AWQ (p.9)** has no data behind it: Table 4 has no AWQ row.
17. **Overhead.** The correction is described as needing significantly less time than existing methods (p.8). It is 59-80% of a GPTQ or AWQ run (my arithmetic from Table 3), and it comes on top of the base method. No total runtime for QEP+GPTQ/AWQ/QuIP, no memory, and the 70B figure skips the MLP layers.
18. **Figure 2.** One model, RTN only, only 10 blocks quantized, an unnormalized metric, measured on calibration data. The roughly exponential accumulation inside the quantized blocks that the text reads from it (p.4) is not visible on the plotted linear scale, where the curves are flat near zero over those blocks (visual). The jump at the final points is not discussed.
19. **OmniQuant comparison (Table 11).** The OmniQuant numbers (5.880 / 7.065 / NaN) are worse than OmniQuant's own for the same model and bit widths, 5.74 / 6.58 / 37.37 (OmniQuant.md, Table 1 of that paper). Against the published figures QuIP+QEP (5.753) is not the lowest at INT4, and OmniQuant does not diverge at 2 bits. The run configuration is not given (p.23).
20. **Scope.** Weight-only; no activation or KV-cache quantization; perplexity plus three multiple-choice tasks; no generation or instruction-following evaluation; five models from two families plus Mistral.
21. **Attribution.** The FP-target objective of Eq. (3) is AdaRound's asymmetric reconstruction (AdaRound.md, Eq. 25 of that paper) and GPTAQ's asymmetric calibration (GPTQv2.md, Eq. 4 of that paper); the closed-form refit of Prop. 5.1 is the regression refit of OBC's sequential variant (OBC.md, A.8 of that paper). The reference list (pp.10-13) has no AdaRound entry; OBC is cited only as a layer-wise framework (p.3); GPTAQ is discussed in Appendix A (p.14) but not run.

### Inconsistencies inside the PDF

- Table 2, INT2 RTN: two Llama-2 entries disagree with the per-task tables (see Tables 8-10 above); 0.4283 also appears as the INT2 GPTQ+QEP value for Llama-2-13B.
- Table 6, INT2 RTN on Llama-2-70B repeats the WikiText-2 values of Table 5 in swapped order.
- Table 8, AWQ+QEP at INT2g64 on Llama-2-7B: PIQA 0.702 for a model whose other metrics are at collapse level.
- Table 5, INT4g128 on Llama-2-13B: GPTQ and AWQ pairs identical.
- Tables 6 and 7, INT2 RTN+QEP on Llama-2-7B: 10824.680 (PTB) and 108424.680 (C4).
- Table 1: GPTQ on Llama-3-8B and QuIP on Mistral-7B are better at INT3 than at INT4.
- Table 6: N/A for GPTQ on Llama-2-7B in all eight settings, although WikiText-2 and C4 are finite for the same models (Tables 5, 7).
- D.3's statement on small seed variation (p.23) against the error bars in Figure 3.
- Citations: Mistral-7B is cited as [Jiang, 2024], which the reference list gives as a master's thesis on LLM-integrated applications (p.7, p.12); Llama-2 and Llama-3 are cited as [Touvron et al., 2023], the LLaMA paper (p.7, p.10).

## Relation to other work in this project

The paper's own map (Sec. 2, pp.2-3) follows a 2025 PTQ benchmark and splits layer-wise PTQ into compensation-based (GPTQ), rotation-based (QuIP) and salience-based (AWQ) methods; QEP is tested on one representative of each plus RTN (p.7).

- **GPTQ (GPTQ.md)**. GPTQ builds each Hessian from quantized-prefix inputs and matches $WX$ with the same $X$ on both sides; that note already records that this does not pull a layer back toward the FP model's activations. QEP changes exactly that target and leaves GPTQ's solver alone. At INT3g128 the gain over GPTQ is 0.042-0.251 PPL on Llama-2 (Table 5).
- **GPTAQ (GPTQv2.md)**. Same objective. GPTAQ folds the residual term into GPTQ's column sweep ($W_{:,q}P_{q,:}$ with $P=((\Delta XX^\top L)\odot M_U)L^\top$); QEP applies one closed-form refit before any quantizer, which is what lets it sit in front of RTN, AWQ and QuIP. QEP's own framing (p.14) is that GPTAQ is tied to GPTQ and has no global guarantee. There is no head-to-head. FirstOrderError.md records that the FOEM authors ran GPTAQ with a coefficient of 0.2 taken from GPTAQ's code repository (Sec. 4 of that paper), so partial correction is not unique to QEP. The same note shows GPTAQ is not uniformly better than GPTQ in an independent reproduction (Llama3-8B 4-bit 6.61 vs 6.54).
- **AdaRound (AdaRound.md)**. Asymmetric reconstruction (Eq. 25 there) is this objective with the activation function included; it took that paper's Table 4 from 66.56 ± 0.12 to 68.37 ± 0.07. AdaRound solves it by gradient descent on rounding variables; QEP's contribution over it is the closed-form weight refit that needs no gradients.
- **OBC (OBC.md)**. The sequential variant refits the dense weights by closed-form regression on compressed-model inputs before quantizing (A.8 there), which is Prop. 5.1 with $\alpha=1$ if, as the wording suggests, the regression target is the dense layer output. OBC found it helped only at 2 bits on ResNet18 (64.04 to 64.93, Table 10 there). QEP's Tables 1 and 5 show the same pattern on LLMs: negligible at 4 bits, large at 3 bits per-channel and at 2 bits with groups.
- **AWQ (AWQ.md)**. The g128 baselines here agree with AWQ's Table 4 to within 0.03 (INT3-g128 AWQ 6.24 / 5.32 / 3.74 there, 6.247 / 5.315 / 3.740 here). QEP asserts that AWQ calibrates on FP activations (p.4); the AWQ PDF does not say which prefix it uses (AWQ.md). AWQ's own claim of robustness to calibration data (its Figure 8b) is in tension with QEP's untested statement that it overfits less than AWQ (p.9).
- **QuIP (2307.13304-quip.md)**. QuIP+QEP is the best configuration in this paper. Against QuIP's published Llama-2-70B numbers the gain is 0.046 / 0.040 / 0.457 PPL at 4 / 3 / 2 bits (my arithmetic), much less than against the in-paper baseline (0.341 / 0.322 / 0.667). That note observes that at 2 bits incoherence processing matters more than the rounding rule; QEP's INT2 table agrees: only the rotated method is usable, with or without correction.
- **OmniQuant (OmniQuant.md)**. Block-wise learned clipping; weights are never refit. See limitation 19 for the mismatch with Table 11.
- **FOEM (FirstOrderError.md)**. Within-layer drift correction with a damping factor $\beta=0.1$, where the theory-exact $\beta=1$ is worse than GPTQ. QEP is the cross-layer counterpart with the same pattern: a derived full correction, used at a fraction.
- **MagR, GuidedQuant (MagR.md, GuidedQuant.md)**. MagR.md records quantized-prefix inputs with no correction toward FP activations. GuidedQuant.md records independent per-layer quantization with no propagation of upstream error at all (an inference in that note). Both are candidates for a QEP-style refit; untested.
- **Survey (QuantizationSurvey.md)**. The survey describes TurboBoA as compensating for errors propagated from preceding quantized layers. QEP and GPTAQ belong to the same family, and the survey has no quantitative treatment of it.
- **Calibration sensitivity (CalibrationOutliers.md, AWQ.md)**. CalibrationOutliers.md reports that under 4-bit GPTQ the newer models, Llama-2 7B included, are not affected by calibration-set quality (Sec. 4.1 of that paper). QEP's Table 4 has GPTQ moving by 0.32 PPL between C4 and PTB calibration (my arithmetic from -0.25 and +0.07) at what appears to be INT3g128, from single runs. Different bit widths, so no direct conflict, but Table 4 alone is thin support for calling GPTQ calibration-sensitive on this model. AWQ.md's Figure 8(b) numbers (OPT-6.7B, INT3-g128) point the same way as Table 4 with much larger gaps.
- **Named by the paper but not in this project's notes**: Defensive Quantization, a gradient-based method with an orthogonality penalty on the weights against error amplification, and a list of extreme low-bit formats (1-bit parameterizations, binary-factor formats) that Appendix A proposes combining with QEP (p.14).

Cross-paper numbers for Llama-2-7B, weight-only, per-channel, WikiText-2 perplexity. Quantizer details, rotations and calibration sets differ between papers, so this is context and not a controlled comparison:

| Method | 4-bit | 3-bit | 2-bit | Source |
|---|---|---|---|---|
| GPTQ | 6.083 | 10.881 | 13051.469 | this paper, Table 1 |
| GPTQ + QEP | 5.933 | 7.898 | 7214.328 | this paper, Table 1 |
| QuIP + QEP | 5.753 | 6.154 | 11.972 | this paper, Table 1 |
| OmniQuant, as run here | 5.880 | 7.065 | NaN | this paper, Table 11 |
| GPTQ, as reported by OmniQuant | 5.83 | 8.37 | 7.7e3 | OmniQuant.md, Table 1 there |
| OmniQuant, own paper | 5.74 | 6.58 | 37.37 | OmniQuant.md, Table 1 there |
| QuaRot + GPTQ | 5.60 | 6.08 | 20.7 | GPTQv2.md, Table 7 there |
| QuaRot + GPTAQ | 5.54 | 5.86 | 9.02 | GPTQv2.md, Table 7 there |

Two things stand out. The GPTQ baseline here is weaker than the one OmniQuant reports at 4 and 3 bits. And QuaRot+GPTAQ reports lower perplexity than QEP's best configuration at all three bit widths; that paper calibrates on WikiText-2 for these tables (GPTQv2.md), which favours it on this metric.

What QEP adds: a closed-form, quantizer-agnostic way to use the FP-input target; evidence over four base methods and eight settings that the target matters most at 3 bits per-channel and at 2 bits with groups and little at 4 bits; and runtime showing the refit costs about as much as GPTQ itself. What it contradicts or leaves in tension: OmniQuant's and QuIP's published numbers (above), and its own theory, which prefers $\alpha=1$.

## Open questions and research hooks

1. **$\alpha$ sweep with a held-out split.** Run $\alpha\in\{0,0.25,0.5,0.75,1\}$ for RTN and GPTQ at INT3 and INT2g64 on Llama-2-7B and record, per layer, the Eq. (3) residual on the calibration half and on a held-out half. The overfitting account predicts the calibration residual falls monotonically in $\alpha$ while the held-out residual has an interior minimum. If the held-out curve is also monotone, $\alpha<1$ is not about overfitting.
2. **Closed-form per-layer $\alpha$.** On a held-out split $(X_l',\widehat X_l')$ the continuous residual is $W_l\delta_l'-\alpha C_l\widehat X_l'$ with $C_l=W_l\delta_l\widehat X_l^\top\widehat H_l^{-1}$ fitted on the other split, so $\alpha_l^\star=\langle W_l\delta_l',C_l\widehat X_l'\rangle_F/\|C_l\widehat X_l'\|_F^2$, clipped to $[0,1]$ (my derivation). This is the automatic choice of $\alpha_l$ that p.9 leaves open, for the price of one more accumulation. Compare with fixed 1/2.
3. **Spectral shrinkage instead of a scalar.** Compare $\alpha W_l\delta_l\widehat X_l^\top\widehat H_l^{-1}$ with the true ridge solution of Eq. (21) at matched $\alpha(\lambda)$, and with a correction restricted to the top-$k$ eigen-directions of $\widehat H_l$. If overfitting lives in low-variance directions, ridge should win at equal trace. This would also show what the damping of C.1 is really doing.
4. **Separate the FP target from the extra data.** Controls for limitation 9: RTN with a bias or scale correction fitted on the same C4 tokens; AWQ with C4 added to its own calibration set; QEP+AWQ with the correction estimated on the Pile only.
5. **Where does the correction hurt?** Measure $\langle W_l\delta_lP_l,E_l\widehat X_l\rangle_F$ against $(1-\alpha/2)\|W_l\delta_lP_l\|_F^2$ per layer, starting with the cells where QEP is worse: GPTQ at INT2 on Llama-2-13B (1301.395 to 2782.353) and at INT2g128 (16.653 to 19.952). GPTQ shapes its rounding error with the same Hessian, so correlation is plausible there.
6. **Weight drift with depth.** Log $\|W_l^*(\alpha)-W_l\|_F/\|W_l\|_F$ and the change in per-channel min-max range by layer and bit width. Hypothesis (mine): at INT2 per-channel the refit widens channel ranges, which costs a min-max grid more than the refit gains, and this is why RTN goes from 17783.918 to 97153.266 on Llama-2-7B. Test QEP followed by a clipping search.
7. **Head-to-head with GPTAQ** under one quantizer, calibration set and rotation: GPTQ, GPTQ+QEP($\alpha$), GPTAQ, GPTAQ+QEP. Are the pre-quantization refit and the in-sweep residual term redundant or additive? Repeat on QuaRot- or SpinQuant-rotated weights.
8. **QEP with FOEM.** FOEM pulls latent weights back toward $W_l$ (FirstOrderError.md). Once the target is $W_l^*$, should the pull-back aim at $W_l^*$ instead?
9. **Normalized, full-depth error curves.** Redo Figure 2 with $\Delta_m/\|f_m(X)\|_F^2$, all blocks quantized, held-out text, GPTQ and AWQ as well as RTN, and fit per-block growth rates. Is growth exponential in a residual stream, and how much of the final jump is the unnormalized norm?
10. **Seed variance everywhere.** Five seeds for RTN, GPTQ and AWQ with and without QEP at INT4g128 and INT3g128, to see which of the 0.003-0.332 PPL gains exceed noise. And explain why QuIP on Llama-2-7B is unstable across seeds while QuIP+QEP is not (Fig. 3): is it the FP target or the heavy damping? Control: QuIP with the damping of C.1 and $\alpha=0$.
11. **Calibration size for the cross term.** $\delta_l\widehat X_l^\top$ is a $d_l\times d_l$ cross-covariance estimated from the same tokens as $\widehat H_l$. Sweep 16 to 512 segments and report the held-out residual.
12. **Activation and KV-cache quantization.** With quantized activations $\delta_l$ also carries activation error, which GPTAQ exploits by quantizing activations first (GPTQv2.md, Table 6 there). Does the refit help at W4A4, and does $\alpha$ need to change?
13. **PTB.** Why do GPTQ models of Llama-2-7B overflow on PTB (Table 6) when WikiText-2 and C4 are finite, and why does QEP hurt PTB on 70B at g128?

## Reproducibility

- **Code**: https://github.com/FujitsuResearch/qep (p.1). Not inspected, so nothing here is verified against it.
- **Stated hyperparameters**: $\alpha_l=1/2$, and 0 for Llama-2-70B MLP layers (p.7); correction data 128 x 2048-token segments from C4 (p.7); damping $\lambda$ = mean diagonal of $\widehat H_l$ as printed (C.1, p.22); base methods calibrated on the default set of their original implementation, C4 (GPTQ, QuIP) or the Pile (AWQ) (p.7).
- **Seeds**: five for QuIP, values not listed; main tables report the best seed (p.23). None stated for RTN, GPTQ, AWQ.
- **Hardware and runtime**: one NVIDIA V100 (p.7). Correction time 10.9m / 19.6m / 1.7h on Llama-2 7B / 13B / 70B (Table 3, as QEP+RTN).
- **Not stated**: model checkpoints; symmetric or asymmetric grid and any clipping; GPTQ, AWQ and QuIP settings; base-method calibration sizes; whether embeddings and head are quantized; layer order inside a block; which calibration data the Figure 2 diagnostic used; evaluation harness, sequence length and splits; OmniQuant configuration; total runtime and memory with QEP on top of GPTQ, AWQ or QuIP; whether the damping is the full mean diagonal or a fraction of it.
- **Verdict**: Eq. (6) and C.1 are enough to reimplement the correction. The tables cannot be reproduced from the PDF alone because the base-method settings, the seeds and the best-seed selection rule are not given.
