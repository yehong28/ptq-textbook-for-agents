# Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching for Extreme Low-Bit Quantization of Large Language Models

- **PDF**: `ptq/inbox/pdf/CrossLayerCompensation.pdf`. The title printed on p.1 is the one above and matches the paper named in the task (arXiv 2607.14630).
- **Authors (p.1)**: Ryo Noda, sole author.
- **Affiliations (p.1)**: none printed. The only contact is a personal Gmail address.
- **Venue / status (p.1)**: arXiv preprint dated July 2026. No venue and no peer-review statement. A note under the abstract says the methods are the subject of a pending patent application (p.1).
- **arXiv stamp (p.1, left margin)**: arXiv:2607.14630v1 [cs.NE] 16 Jul 2026.
- **Code**: no URL on any page. The abstract says the equation-level unit tests and the exact training configurations are released (p.1); the Reproducibility paragraph says notebooks reproducing Tables 1-3 are available from the author (p.8).

## Read coverage

- 10 pages, all read in full: main text pp.1-8 (Sections 1-6 and the Reproducibility paragraph), references pp.8-9 (25 entries, read as a list), Appendix A and B on p.9, Appendix C on p.10. Nothing was skimmed.
- Read both ways for every page: the page-marked text extraction and the rendered three-page PDF chunks (pp.1-3, 4-6, 7-9, 10) in `ptq/inbox/text/2607.14630/`. Equations (1)-(9), Lemma 1, Corollary 1, the appendix equations and Tables 1-3 were checked on the rendered pages, including which cells are bold. I confirmed the copy in `inbox/pdf/` exists but did not open it separately.
- The paper has no figures and no algorithm box, so there are no plot values to lose. It has three tables.
- Not recoverable because it is not in the PDF: anything in the code base or notebooks the text refers to (CKA values, per-seed results, a per-term split of $E_{GE}$, loss curves).
- [FROM MEMORY] marks anything not in the PDF. "Mine" marks my own derivation or my arithmetic on printed numbers.

## Core problem

Layer-wise PTQ minimizes each layer's reconstruction error by itself. The error made at layer $l$ perturbs the input of layer $l+1$ and compounds with depth, which the paper says causes severe degradation at extreme low bit widths (abstract p.1; pp.1-2). In its own experiment at 1.125 bits/weight on Qwen2.5-1.5B, sign rounding gives a perplexity ratio of about $2.2\times10^{9}$ and independent layer-local reconstruction about $1.4\times10^{3}$ (Table 1, p.6). The paper further argues that the existing accumulation-aware methods (QEP, YAQA, TurboBoA, ResComp) are *sequential-commit*: each layer's codes are fixed once, in order, and nothing learned from later layers flows back to earlier decisions (p.2).

Claimed fix (pp.2-5): keep the discrete codes and scales of all layers as free variables of one objective. Its main term is the accumulated error at the last layer, described by the recursion $e_{l+1}=A_le_l+q_l$, so that later layers can be driven to cancel earlier errors. A second, optional term matches feature statistics (means, sketched covariances, token Gram matrices) between teacher and student. Binary codes are optimized through a tanh relaxation with annealed sharpness and a per-group log-scale.

In plain terms (my reading, from Corollary 1 and p.4): the accumulated-error condition trains the whole quantized network by backpropagation so that its final hidden state matches the FP16 teacher's in relative squared error. The recursion explains why that objective permits cancellation. The teacher-operator recursion (4) is not executed in the experiments (p.4); the exact Lemma 1 form enters only implicitly, as the difference of two forward passes (Corollary 1, p.4; conclusion, p.8). No experiment measures cancellation.

Contributions as the paper lists them (p.2): (1) the recursive accumulated-error objective with the exactness lemma, said to license an implementation that never forms a Jacobian; (2) finite-sample statistics matching under relative normalization, with the same quantity ($E_{GE}$) monitored as an equivalence metric at evaluation time; (3) the tanh latent parameterization for binary codes, claimed to be exactly mirror descent under a binary-entropy mirror map, with an initialization said to reproduce the teacher's signs and magnitudes; (4) controlled ablations with seeds fixed in advance, at 1.125 and 4.125 bits, in and out of domain, reporting all results including the negative finding that statistics matching is not a quality driver. Novelty the paper disclaims (p.3): the latent-weight machinery is called standard; the contribution is said to be not the mirror map itself but its combination with a group-wise log-scale, an annealing schedule with sign-fixing criteria and the joint objective; the statistics term is positioned as an equivalence-preserving regularizer, not a quality driver.

## Mathematics

Notation collisions to watch (mine): $q$ is the code matrix in Eq. (1) but $q_l$ is a layer residual in Eq. (2); $\mathcal D$ is the value set, $D$ the statistics loss of Eq. (6), (D) an experimental condition and $\lambda_D$ the distillation weight; $k$ is the projection width (64) in Sec. 3.3 and the logit top-$k$ (256) in Sec. 3.5; $r$ is the log-scale in Sec. 3.4 and an undefined rank-like symbol in the CKA remark (p.4, p.7).

### 1. Group-wise discrete parameterization (Sec. 3.1, Eq. 1, p.3)

$$\widehat W = s\odot q,\qquad q\in\mathcal D^{m\times n} \tag{1}$$

$W\in\mathbb R^{m\times n}$. Each row is cut into groups of $G$ consecutive entries, with one scale $s>0$ per group broadcast inside the group. Binary: $\mathcal D=\{-1,+1\}$, storage $1+16/G$ bits per weight, 1.125 bits at $G=128$ with FP16 scales. INT4: $\mathcal D=\{-8,\dots,7\}$, 4.125 bits. No zero-point or offset appears. The paper states that the later derivations do not depend on $\mathcal D$ (p.3).

### 2. Error dynamics (Sec. 3.2, Eqs. 2-4, p.3)

Teacher $h_{l+1}=F_l(h_l)$, student $\hat h_{l+1}=\hat F_l(\hat h_l)$, shared input $h_0=\hat h_0=x$, deviation $e_l:=\hat h_l-h_l$.

$$q_l:=\hat F_l(h_l)-F_l(h_l)\quad\text{(local residual, evaluated at teacher features)} \tag{2}$$

$$A_l:=\left.\frac{\partial F_l}{\partial h}\right|_{h_l}\quad\text{(propagation operator)} \tag{3}$$

$$e_{l+1}=A_le_l+q_l,\qquad e_0=0 \tag{4}$$

The paper obtains (4) by expanding $\hat h_{l+1}-h_{l+1}=\hat F_l(h_l+e_l)-F_l(h_l)$ to first order in $e_l$ (p.3). It notes that $A_l$ never has to be formed: Jacobian-vector products, low-rank sketches or finite differences suffice (pp.3-4).

Filled-in step (mine). Let $\hat J_l=\partial\hat F_l/\partial h|_{h_l}$. Then

$$e_{l+1}=\underbrace{\hat F_l(h_l)-F_l(h_l)}_{q_l}+\hat J_le_l+O(\|e_l\|^2)=A_le_l+q_l+(\hat J_l-A_l)\,e_l+O(\|e_l\|^2).$$

So (4) with the teacher Jacobian drops the Taylor remainder and also the cross term $(\hat J_l-A_l)e_l$, which is linear in $e_l$ and, to leading order, linear in the weight perturbation (exactly so for a linear layer, see the sanity case below). Appendix B (p.9) prints the same decomposition and counts the cross term as second order in the perturbations. Assumptions, stated or implied: $F_l$ and $\hat F_l$ differentiable at $h_l$; $\|e_l\|$ small; and $\hat J_l\approx A_l$, i.e. a small weight perturbation. The last one is weak at 1 bit: for a zero-mean Gaussian weight group, sign binarization with the scale $s=\operatorname{mean}|w|$ leaves a relative error $\|w-s\,\mathrm{sign}(w)\|/\|w\|=\sqrt{1-2/\pi}\approx0.60$ (mine).

Linear sanity case (mine). With $F_l(h)=W_lh$, $\hat F_l(h)=\hat W_lh$, $\Delta W_l=\hat W_l-W_l$, the exact relation is $e_{l+1}=\hat W_le_l+\Delta W_lh_l=\hat W_le_l+q_l$. The teacher-operator form $W_le_l+q_l$ misses $\Delta W_le_l$, so (4) is inexact even for a linear network.

Unrolled form (mine), from (4) with the operators held fixed:

$$e_L=\sum_{l=0}^{L-1}T_l\,q_l,\qquad T_l:=A_{L-1}A_{L-2}\cdots A_{l+1},\quad T_{L-1}=I,$$

$$\|e_L\|^2=\sum_l\|T_lq_l\|^2+2\sum_{l<l'}\langle T_lq_l,\;T_{l'}q_{l'}\rangle .$$

A layer-local method minimizes each $\|q_l\|^2$ separately. The joint objective differs in two ways: every residual is weighted by its downstream transfer $T_l$, and the cross terms can be negative. The design principle the paper draws from (4) is the second effect: a later $q_l$ can be chosen to cancel the propagated $A_le_l$, which is impossible when each $q_l$ is minimized alone (p.3). The experiments do not separate the two effects.

### 3. Lemma 1 and Corollary 1 (p.4)

**Lemma 1.** Define the finite-difference map of the quantized layer, $\hat A_l(e):=\hat F_l(h_l+e)-\hat F_l(h_l)$. The recursion $e_{l+1}=\hat A_l(e_l)+q_l$, $e_0=0$, gives $e_l=\hat h_l-h_l$ exactly for every $l$ and for arbitrary nonlinear layer maps.

Proof as printed, by induction. $e_0=0=\hat h_0-h_0$. If $h_l+e_l=\hat h_l$, then

$$e_{l+1}=\big[\hat F_l(h_l+e_l)-\hat F_l(h_l)\big]+\big[\hat F_l(h_l)-F_l(h_l)\big]=\hat F_l(\hat h_l)-F_l(h_l)=\hat h_{l+1}-h_{l+1}.$$

**Corollary 1.** Minimizing $\|e_L\|^2$ under this recursion is identical to minimizing the squared deviation of final-layer features obtained from two forward passes. With the teacher-side finite difference $A_l(e)=F_l(h_l+e)-F_l(h_l)$, (4) holds only to first order in $e_l$.

My reading:
- The lemma is an add-and-subtract identity. It uses nothing about quantization and holds for any two networks with the same layer structure and the same input.
- $\hat A_l$ depends on the student's own weights, so the exact recursion is affine in $e$ only for linear layers. The introduction's description of a linear recursion (p.2) fits (4), not the exact form.
- Error of the teacher-side finite difference (mine): $e_{l+1}-[A_l(e_l)+q_l]=\hat A_l(e_l)-A_l(e_l)=(\hat J_l-J_l)e_l+O(\|e_l\|^2)$, again first order in $e_l$ times the weight perturbation.
- Practical content: the accumulated error is the student's final features minus the teacher's. The paper says the recursion is not run with the teacher Jacobian in practice (p.4).
- The numerical check of the lemma is on random linear networks only, to $10^{-10}$ absolute tolerance (p.4, p.7).

### 4. Accumulated-error loss (Eq. 5, p.4)

$$L_E=\mathbb E_x\!\left[\frac{\|e_L(x)\|_2^2}{\|h_L(x)\|_2^2+\epsilon}\right] \tag{5}$$

Relative normalization and identity readout, meaning no LM-head or other metric weighting. Gradients reach all layers' codes and scales by automatic differentiation (p.4). Not stated: $\epsilon$; whether $x$ is a token or a sequence, i.e. where the ratio is taken; whether $h_L$ is before or after the final normalization. Only the last layer enters; there is no intermediate $e_l$ term.

### 5. Feature-statistics loss (Sec. 3.3, Eq. 6, p.4)

$H,\hat H\in\mathbb R^{n\times d}$ hold $n$ token features of one layer from teacher and student on the same inputs, with means $\mu,\hat\mu$. A fixed random projection $R\in\mathbb R^{d\times k}$ has $k=64$ and entries $\mathcal N(0,1/k)$. $P=(H-\mu)R$, $\hat P=(\hat H-\hat\mu)R$, $C=\frac1{n-1}P^\top P$ (size $k\times k$), and the centered empirical kernel is $K=\frac1d(H-\mu)(H-\mu)^\top$ (size $n\times n$).

$$D=\underbrace{\frac{\|\hat\mu-\mu\|_2^2}{\|\mu\|_2^2+\epsilon}}_{D_\mu}+\underbrace{\frac{\|\hat C-C\|_F^2}{\|C\|_F^2+\epsilon}}_{D_C}+\underbrace{\frac{\|\hat K-K\|_F^2}{\|K\|_F^2+\epsilon}}_{D_K} \tag{6}$$

$L_{GE}$ is the mean of $D$ over a layer set $S$: every $L/4$ blocks plus the final block. $E_{GE}$ is the same quantity on held-out data, used as a statistical-equivalence metric. The paper states that $E_{GE}\approx0$ certifies that the teacher's first- and second-order feature statistics and token-relation structure survive quantization (p.4), and Sec. 4.4 calls a low $E_{GE}$ the teacher-equivalence certificate (p.7). It says the relative normalization makes deep and shallow layers commensurable and keeps the loss dimensionless (p.4). The paper adds a scope statement: (6) is a finite-sample functional criterion, not a claim that the two networks are mathematically equivalent (p.4). The acronym GE is never expanded. Not stated: $n$, $\epsilon$, the exact block indices in $S$, and whether the same $R$ is used for training and for $E_{GE}$.

Structure of the three terms (all mine, ignoring $\epsilon$):
- $C=R^\top\Sigma R$ with $\Sigma=\frac1{n-1}(H-\mu)^\top(H-\mu)$, so $\hat C-C=R^\top(\hat\Sigma-\Sigma)R$ is a 64-dimensional sketch of the covariance difference. For symmetric $M$ and the Gaussian $R$ above, $\mathbb E_R\|R^\top MR\|_F^2=(1+\tfrac1k)\|M\|_F^2+\tfrac1k(\operatorname{tr}M)^2$. In expectation $D_C$ therefore mixes a Frobenius term with a total-variance term $(\operatorname{tr}\hat\Sigma-\operatorname{tr}\Sigma)^2/k$, and its denominator carries $(\operatorname{tr}\Sigma)^2/k$.
- $D_K$ is a scale-aware form of linear CKA. With $\rho=\|\hat K\|_F/\|K\|_F$ (my symbol for this ratio; not the clip constant $\rho=0.95$ of Eq. 8) and $\mathrm{CKA}=\langle\hat K,K\rangle_F/(\|\hat K\|_F\|K\|_F)$, expanding the square gives $D_K=1+\rho^2-2\rho\,\mathrm{CKA}$; at $\rho=1$, $D_K=2(1-\mathrm{CKA})$. The factors $1/d$ and $1/(n-1)$ cancel in the ratios.
- $D_K$ needs token-paired features. For two independent samples of the same distribution, $\rho\approx1$ and CKA is near its small-sample floor (Appendix C), so $D_K\approx2$, not 0. This does not fit a literal reading of unit test (4) on p.7, which says the loss is zero exactly when the distributions match.
- Bounds at equal norms: $D_\mu\le4$, $D_C\le2$, $D_K\le2$ (covariance and Gram matrices are positive semidefinite, so their inner product is non-negative). Printed $E_{GE}$ values are 1.41-1.56 in-domain without the statistics term and 0.26-0.48 with it (Tables 1, 3); without the per-term split they cannot be interpreted further.
- Zero set: $D_K=0$ iff $\hat H-\hat\mu=(H-\mu)Q$ for some orthogonal $Q$; then $D_C=0$ iff $R^\top Q^\top\Sigma QR=R^\top\Sigma R$, and $D_\mu=0$ iff $\hat\mu=\mu$. Any $Q$ that commutes with $\Sigma$ meets the first two conditions while leaving the mean free to match, for example a sign flip of any subset of principal components about the mean. So $D=0$ does not imply $\hat H=H$, and a fixed FP16 LM head is not invariant to such $Q$. This is a candidate explanation for condition (C), which has the best in-domain $E_{GE}$ and collapsed perplexity (Table 1). It is a hypothesis; the paper does not test it.

### 6. Latent binary codes (Sec. 3.4, Eqs. 7-8, p.5; Appendix A, p.9)

Each binary group has latent variables $z$ and a log-scale $r=\log s$; the definition of $r$ is in the sentence before Eq. (7), not in the numbered equation (p.5).

$$\widehat W=s\,u,\qquad u=\tanh(\beta z) \tag{7}$$

$$s_0=\operatorname{mean}|W_{\text{group}}|,\qquad z_0=\frac1{\beta_0}\operatorname{artanh}\!\big(\operatorname{clip}(W/s_0,\pm\rho)\big),\qquad\rho=0.95 \tag{8}$$

Mirror map (p.5; Appendix A, p.9):

$$\psi_\beta(u)=\frac1\beta\Big[\tfrac{1+u}{2}\log\tfrac{1+u}{2}+\tfrac{1-u}{2}\log\tfrac{1-u}{2}\Big],\quad u\in(-1,1),$$

$$\nabla\psi_\beta(u)=\frac{1}{2\beta}\log\frac{1+u}{1-u}=\frac1\beta\operatorname{artanh}(u),\qquad\nabla\psi_\beta^{*}(z)=\tanh(\beta z).$$

Filled-in steps (mine). Differentiating termwise, $\frac{d}{du}\big[\tfrac{1\pm u}{2}\log\tfrac{1\pm u}{2}\big]=\pm\tfrac12\log\tfrac{1\pm u}{2}\pm\tfrac12$; the constants cancel and the logarithms combine. The conjugate is $\psi_\beta^{*}(z)=\sup_u[zu-\psi_\beta(u)]=\frac1\beta\log(2\cosh\beta z)$, whose derivative is $\tanh(\beta z)$.

Schedule (p.5): $\beta$ is annealed from 1 to 16 exponentially over training. In the final 20% of steps the forward pass uses $\mathrm{sign}(z)$ while gradients go through the tanh surrogate (*hard-forward*). Final codes are $B=\mathrm{sign}(z)$. Two diagnostics are named for sign freezing: the flip rate $R_{flip}$ (fraction of sign changes per interval) and the softness $R_{soft}=\mathbb E|u-\mathrm{sign}(z)|$; terminal values were $R_{flip}\approx3\times10^{-4}$ and $R_{soft}\approx0.028$. No freezing rule or threshold is given. The log parameterization keeps $s>0$, which the paper presents as the guard against scale collapse (p.5). The paper words this as a positive lower bound on $s$, inside an $\ell_\infty$-box view in which $su$ lies in $[-s,+s]$ per weight (p.5); $s=e^{r}$ gives positivity only, not a bound away from zero (mine). Appendix A adds that as $\beta\to\infty$ minimizers of linearized objectives over $[-1,1]$ concentrate on $\{\pm1\}$, so annealing moves from soft averaging to vertex selection (p.9).

Checks (mine):
- Initialization. $s_0\tanh(\beta_0z_0)=\operatorname{clip}(W,\pm0.95\,s_0)$. The initial soft model is the teacher clipped at 0.95 times the group mean magnitude, not the teacher. The sentence before (8) says the teacher is reproduced exactly at $\beta=\beta_0$ (p.5), and contribution 3 says the initialization reproduces the teacher's signs and magnitudes (p.2); Sec. 4.5 item (1) and Appendix A state the clipped version, with the clip there to keep artanh inside its domain (p.7, p.9). So the clip is disclosed; the sentences on p.2 and p.5 overstate how exactly the teacher is reproduced. The clipped share is $P(|w|>0.95\,\mathbb E|w|)$, about 45% for Gaussian weights and $e^{-0.95}\approx39\%$ for Laplace weights; for Gaussian weights the clipped init has relative error about 0.50 against 0.60 for the hard sign. Signs are preserved, so $\mathrm{sign}(z_0)=\mathrm{sign}(W)$ and the hard model at step 0 is condition (A) (Appendix A, p.9).
- Mirror-descent claim. Mirror descent with map $\psi_\beta$ updates the dual variable with the primal gradient: $z^{+}=z-\eta\,\partial J/\partial u$. Backpropagation through (7) gives $\partial J/\partial z=\beta(1-u^2)\,\partial J/\partial u$. Gradient descent on $z$ therefore equals mirror descent only up to the elementwise factor $\beta(1-u^2)=1/\psi_\beta''(u)$, which goes to 0 as $|u|\to1$. Appendix A writes the step with $\partial J/\partial z$ (p.9). In addition the optimizer is AdamW (p.5), $\beta$ changes during training so the mirror map is not fixed, and the last 20% of steps use a sign forward pass. The statement that the procedure is exactly mirror descent (p.5) does not describe the algorithm that was run. [FROM MEMORY] Ajanthan et al. [16] write the dual update with the primal gradient.
- $\beta_0$ has no printed value; the schedule implies 1. The text says the annealing runs exponentially over training (p.5), which reads as reaching 16 at the last step, but no formula is given, so where $\beta$ stands when the hard-forward phase begins is not pinned down. The unit test uses $\beta=64$ (p.7); training stops at 16.

### 7. Total objective (Sec. 3.5, Eq. 9, p.5)

$$J=\lambda_EL_E+\lambda_{GE}L_{GE}+\lambda_DL_{KD} \tag{9}$$

$L_{KD}$ is a temperature-$\tau$ KL on the teacher's top-$k$ logits with $k=256$, $\tau=2$, used only in distillation conditions. Not stated: the KL direction, whether the top-256 probabilities are renormalized, any $\tau^2$ factor, and the values of $\lambda_E$ and $\lambda_D$.

### 8. Appendices B and C (pp.9-10)

Appendix B, as printed:

$$e_{l+1}=\hat F_l(h_l+e_l)-F_l(h_l)=\underbrace{\hat F_l(h_l+e_l)-\hat F_l(h_l)}_{\hat A_l(e_l)}+q_l=A_le_l+q_l+O(\|e_l\|^2)+(\hat A_l-A_l)(e_l).$$

The last term is described as second order in the perturbations, a product of the weight perturbation and $e_l$; Lemma 1 absorbs all higher-order terms. The line is consistent if $(\hat A_l-A_l)$ denotes the difference of Jacobians (my reading).

Appendix C: for centered linear CKA between independent random $n\times d$ representations with $d\ll n$, the expected value concentrates near $d/n$, not 0. The unit tests use $n=400$, $d=16$ and check CKA $<5\,d/n$ and exact invariance under orthogonal transforms. Check (mine): for i.i.d. Gaussian $X,Y$, $\mathbb E\|X^\top Y\|_F^2=d^2n$ and $\mathbb E\|X^\top X\|_F^2=nd(n+d+1)$, so the ratio of expectations is $d/(n+d+1)=16/417\approx0.038$ against $d/n=0.04$ and a test threshold of 0.2. The main text calls the bias order $r/n$ (p.4, p.7) without defining $r$. No CKA value is printed anywhere in the paper.

## Algorithm

The paper has no algorithm box. Reconstructed from Secs. 3.1-3.5 and 4.1 (binary case):

```
inputs: FP16 teacher; calibration pool (WikiText-2 train, 0.13M tokens); G = 128;
        weights (lambda_E, lambda_GE, lambda_D); seed
# initialisation (Eq. 8)
for every group of G consecutive weights in every row of the 196 block linears:
    s0 = mean(|W_group|);  r = log(s0)
    z  = artanh(clip(W / s0, -0.95, +0.95)) / beta0
# training (Sec. 4.1): T = 1000 steps, batch 8 x 512 tokens, AdamW
for t in 1..T:
    beta  = exponential schedule from 1 to 16                 # exact formula not given
    u     = sign(z) in the forward pass if t > 0.8 T          # gradient through tanh(beta z)
            else tanh(beta z)
    W_hat = exp(r) * u                                        # Eq. 7, per group
    run teacher and student on the same batch                 # two forward passes, Cor. 1
    L_E   = mean_x ||h_hat_L - h_L||^2 / (||h_L||^2 + eps)    # Eq. 5
    L_GE  = mean over layers in S of (D_mu + D_C + D_K)       # Eq. 6
    L_KD  = temperature-2 KL on the teacher's top-256 logits  # Sec. 3.5
    J     = lambda_E L_E + lambda_GE L_GE + lambda_D L_KD     # Eq. 9
    AdamW step on z (lr 5e-4) and on r (lr 5e-3)
# output
B = sign(z), s = exp(r): 1 bit per weight plus one FP16 scale per group (1 + 16/G bits)
```

- Condition switches (pp.5-6): (G) logit distillation only; (C) $\lambda_E=\lambda_D=0$; (D) $\lambda_{GE}=\lambda_D=0$; (E) is (C)+(D) with $\lambda_{GE}=0.1$. (A) is $B=\mathrm{sign}(W)$, $s=\operatorname{mean}|W|$ without training. (B) reconstructs each layer's output independently.
- INT4: 300 steps, learning rates $2\times10^{-5}$ for the latent weights and $5\times10^{-4}$ for $\log s$ (p.5). The INT4 relaxation, its gradient estimator, clipping and scale initialization are not described; Sec. 3.4 covers the binary case only. The only hint is the remark that the INT4 learning rates reflect the raw scale of INT4 latents (p.5), which suggests latent full-precision weights on their original scale and not the tanh latents of Eq. (7) (my inference). If batch and length are unchanged, as Table 2's caption implies, that is 1,228,800 tokens, about 9.5 passes over the pool (mine).
- Cost per step: one teacher forward plus one student forward and backward. The paper counts this as one extra forward pass (p.4) or one extra teacher-parallel forward per step (p.7).
- Calibration cost: 1,000 steps × batch 8 × length 512, printed as 4.1M tokens, drawn from a 0.13M-token pool (p.5). That is about 31.5 passes over the pool (mine: 4,096,000 / 130,000).
- Wall-clock: about 9 minutes per binary condition-seed on a single A100 (p.5). No INT4 or (B) timing.
- A layer-recursive implementation with explicit operator application costs about 3× condition (D) (p.7). No result from such an implementation is reported.
- Memory is not reported. My estimate: AdamW over $1.31\times10^{9}$ latents needs the latent, its gradient and two moment buffers, about $4\times4$ bytes $\times1.31\times10^{9}\approx21$ GB in FP32 before activations. The same accounting for a model with about $6.5\times10^{9}$ block weights [FROM MEMORY for a 7B-class model] gives about 104 GB.

## Experimental setup

All from Sec. 4.1 (p.5) unless noted.

- **Model**: Qwen2.5-1.5B. Base or instruct variant not stated.
- **Tensors quantized**: weights of all 196 linear matrices in the transformer blocks, about $1.31\times10^{9}$ parameters. Embedding and LM head stay FP16. Activations and the KV cache are not quantized and are never mentioned. Biases and normalization parameters are not mentioned.
- **Bit widths**: 1.125 bits/weight (binary) and 4.125 bits/weight (INT4), both including one FP16 scale per group (p.3, p.6). The binary quantized part is 184.2 MB, 7.0% of FP16.
- **Granularity**: one scale per group of $G=128$ consecutive entries within a row (p.3). No other granularity is tried.
- **Calibration data**: WikiText-2 train, 0.13M tokens. Consistent with 256 sequences of 512 tokens (131,072), which is my inference; the paper gives only the token count.
- **Evaluation**: WikiText-2 test, 33K tokens. Out of domain: C4 validation and CNN/DailyMail articles; their sizes are not given. Metrics: perplexity ratio to the FP16 teacher, and $E_{GE}$. 33K is consistent with 64 sequences of 512 tokens (32,768), which is my inference; the evaluation sequence length and stride are not stated, and neither is the data on which the $E_{GE}$ of Table 1 is computed beyond the caption's word held-out (p.6).
- **Teacher perplexity**: 11.951 (WikiText-2), 16.18 (C4), 14.70 (CNN/DailyMail).
- **Optimization**: AdamW; learning rates $5\times10^{-4}$ ($z$) and $5\times10^{-3}$ ($\log s$); $\beta$ from 1 to 16; hard-forward for the last 20%.
- **Seeds**: {1234, 2025, 7}, fixed before any result was seen and not changed; every completed run is reported; results are mean ± standard deviation over seeds.
- **Hardware**: a single A100.
- **Baselines**: every row in Tables 1-3 is the author's own run. No number is imported from another paper and no public PTQ implementation is run. Condition (B) is the author's own layer-local reconstruction, described as a controlled proxy for the GPTQ family; QEP-style sequential propagation is not re-implemented (p.7).
- Consistency check [FROM MEMORY]: Qwen2.5-1.5B has 28 blocks, hidden size 1536, MLP width 8960 and grouped-query attention with 2 key/value heads of width 128. That gives 7 linear matrices per block, 28 × 7 = 196, and 28 × 46,792,704 = 1,310,195,712 weights, matching the paper's 196 and $\approx1.31\times10^{9}$. Under the same recollection $L=28$, so the layer set $S$ steps every 7 blocks.

## Results

### Table 1 (p.6): binary, 1.125 bits/weight, 3 seeds, mean ± sd

Caption: the PPL ratio is validation perplexity divided by the teacher's 11.951; $E_{GE}$ is Eq. (6) on held-out data, lower is better. Bold as printed.

| Condition | PPL ratio | $E_{GE}$ |
|---|---|---|
| (A) RTN (no training) | $\sim2.2\times10^{9}$ | — |
| (B) layer-local reconstruction | $\sim1.4\times10^{3}$ | — |
| (G) logit distillation only | 14.09 ± 0.53 | 1.56 ± 0.07 |
| (C) statistics matching only | 262 ± 47 | **0.29 ± 0.09** |
| (D) accumulated error only | **9.56 ± 0.15** | 1.41 ± 0.12 |
| (E) combination (C)+(D) | 11.50 ± 0.20 | 0.48 ± 0.24 |

### Table 2 (p.6): INT4, 4.125 bits/weight, same teacher and protocol, 3 seeds

| Condition | PPL ratio |
|---|---|
| (a) nearest rounding | 1.201 ± 0.000 |
| (b) layer-local | 1.088 ± 0.003 |
| (c) statistics only | 1.176 ± 0.006 |
| (d) accumulated error only | **1.060 ± 0.002** |
| (e) combination | 1.060 ± 0.003 |

No $E_{GE}$ column and no distillation row at INT4.

### Table 3 (p.7): out-of-domain evaluation, calibration on WikiText-2 only, 3 seeds

| Condition | PPL WT-2 | PPL C4 | PPL CNN/DM | $E_{GE}$ WT-2 | $E_{GE}$ C4 | $E_{GE}$ CNN/DM |
|---|---|---|---|---|---|---|
| (G) distill. only | 13.91 ± 0.21 | 73.8 ± 3.5 | 54.1 ± 2.0 | 1.56 ± 0.07 | 1.70 ± 0.09 | 2.99 ± 2.05 |
| (C) stats only | 313 ± 114 | 780 ± 306 | 484 ± 192 | 0.29 ± 0.07 | 0.62 ± 0.28 | 0.42 ± 0.24 |
| (D) accum. error | **9.62 ± 0.13** | **46.1 ± 1.4** | **33.4 ± 0.8** | 1.41 ± 0.12 | 1.46 ± 0.16 | 1.52 ± 0.12 |
| (E) combination | 11.57 ± 0.14 | 62.9 ± 1.8 | 44.9 ± 1.1 | **0.26 ± 0.03** | **0.53 ± 0.08** | **0.88 ± 0.15** |

PPL columns are ratios to the teacher on the same set. No (A)/(B) rows and no INT4 rows.

### The paper's reading

- Binary (Sec. 4.2, p.6): (D) beats (B) by more than two orders of magnitude and (G) by 32% relative; the (D)-(G) gap exceeds 8σ and the ordering holds in every seed. Statistics matching is not a quality driver: (C) collapses perplexity while having the best $E_{GE}$. (E) is near (D) in quality and near (C) in $E_{GE}$. The paper calls the (E) result a functional interaction and not an additive aggregation: neither single mechanism reaches both low perplexity and low $E_{GE}$, and only the joint optimization finds solutions good under both criteria (p.6). It also reads the (B)-(D) gap as a direct measurement of the value of the cancellation structure in (4) (p.6).
- INT4 (Sec. 4.3, p.6): (d) and (e) beat (b) by about 9σ; taken as support that the mechanism belongs to the objective, not to the value set. The section says the objective is identical, with no bit-specific modification (p.6).
- OOD (Sec. 4.4, p.7): the (D)/(G) gap widens from 1.45× in-domain to 1.60× on C4 and 1.62× on CNN/DailyMail. Conditions with $L_{GE}$ keep $E_{GE}$ at 0.42-0.88 off-domain against 1.41-2.99 without it. Stated negative: the OOD degradation factor of (E) is not better than (D)'s, 5.43 against 4.79 on C4; statistics matching buys no perplexity robustness and costs about 20% in quality.
- Conclusion (p.8): large, seed-stable gains over layer-local and distillation-only training at 1.125 bits; transfer unchanged to 4.125 bits; graceful degradation out of domain; error compensation owns output quality and statistics matching owns the preservation of the teacher's representational statistics. The author believes that the exactness lemma, by reducing the operator formalism to two forward passes, makes the approach practical at larger scales, and plans fully binarized experiments including embedding and LM head. No experiment above 1.5B parameters backs the practicality statement, which limitation 1 concedes (p.7).

### Arithmetic checks (mine, on the printed entries)

- 32% relative: (14.09 − 9.56) / 14.09 = 32.2%. Holds.
- Two orders of magnitude: $1.4\times10^{3}$ / 9.56 ≈ 146. Holds.
- More than 8σ: σ is not defined. 4.53 / 0.53 = 8.5 using the sd of (G); 4.53 / $\sqrt{0.53^2+0.15^2}$ = 8.2 in quadrature. A Welch test on the printed means and sds with 3 seeds per arm gives $t\approx14.2$ with about 2.3 degrees of freedom, a two-sided $p$ between about 0.0007 (3 df) and 0.005 (2 df). Strong, but not what 8σ suggests under a normal reading.
- About 9σ at INT4: 0.028 / 0.003 = 9.3 using the sd of (b) alone. In quadrature it is 7.8 for (d) and 6.6 for (e).
- 1.45×, 1.60×, 1.62×: 13.91/9.62 = 1.446, 73.8/46.1 = 1.601, 54.1/33.4 = 1.620. Holds, using Table 3. Table 1 would give 14.09/9.56 = 1.47 in-domain.
- 5.43 against 4.79: 62.9/11.57 = 5.44 and 46.1/9.62 = 4.79 from the rounded entries. The other factors, not printed: (G) 5.31 on C4 and 3.89 on CNN/DM; (D) 3.47 and (E) 3.88 on CNN/DM; (C) 2.49 and 1.55.
- About 20% quality cost of (E) over (D): 11.50/9.56 = 1.203 (Table 1) and 11.57/9.62 = 1.203 (Table 3) in-domain. Off-domain it is 62.9/46.1 = 1.364 on C4 and 44.9/33.4 = 1.344 on CNN/DM, i.e. 36% and 34%.
- 0.42-0.88 against 1.41-2.99: the off-domain entries without $L_{GE}$ are 1.70, 2.99 (G) and 1.46, 1.52 (D), so the off-domain range is 1.46-2.99. The printed 1.41 is (D)'s in-domain value. The upper end 2.99 is a single cell with sd 2.05.
- Off-domain growth of $E_{GE}$ (Table 3, off-domain value ÷ WikiText-2 value): (E) 0.53/0.26 = 2.0 on C4 and 0.88/0.26 = 3.4 on CNN/DM; (C) 2.1 and 1.4; (D) 1.04 and 1.08; (G) 1.09 and 1.92. In relative terms the conditions trained with $L_{GE}$ lose more of their $E_{GE}$ off-domain than (D) does; they stay lower in absolute value. Against (D), the gaps in combined sd ($\Delta/\sqrt{s_1^2+s_2^2}$) are 8.1 for (C) and 9.3 for (E) on WikiText-2, 2.6 and 5.2 on C4, and 4.1 and 3.3 on CNN/DM. Against (G) on CNN/DM they are 1.2 and 1.0, because of that cell's sd. So the claim that statistics matching keeps the discrepancy low off-domain (abstract, p.1; p.7) holds in direction for every pair, with a much thinner margin than in-domain.
- Where (E) sits between (D) and (G): (11.50 − 9.56) / (14.09 − 9.56) = 0.43 of the way from (D) to (G) in Table 1, 0.45 on WikiText-2 in Table 3, 0.61 on C4 and 0.56 on CNN/DM. Off-domain, (E) is closer to distillation-only than to (D), which qualifies the statement that (E) sits near (D) in quality (p.6). In Table 1 the (E)-(D) gap is 1.94, about 7.8 combined sd.
- 7.0%, 184.2 MB, 4.1M: 1.125/16 = 7.03%; $1.31\times10^{9}\times1.125/8$ = 184.2 MB; 1,000 × 8 × 512 = 4,096,000. Hold.

### Absolute perplexities implied by the ratios (mine; the paper prints ratios only)

Ratio times the teacher perplexity from p.5.

| Condition | WT-2 (Table 1) | WT-2 (Table 3) | C4 | CNN/DM |
|---|---|---|---|---|
| Teacher FP16 (printed) | 11.951 | 11.951 | 16.18 | 14.70 |
| (G) | 168.4 | 166.2 | 1194 | 795 |
| (C) | 3131 | 3741 | 12620 | 7115 |
| (D) | 114.3 | 115.0 | 746 | 491 |
| (E) | 137.4 | 138.3 | 1018 | 660 |

(A) is about $2.6\times10^{10}$ and (B) about $1.7\times10^{4}$ on WikiText-2. INT4: (a) 14.35, (b) 13.00, (c) 14.05, (d) 12.67, (e) 12.67. [FROM MEMORY] The Qwen2.5 vocabulary is about 152K tokens, so a uniform predictor would score about $1.5\times10^{5}$: (A) is far worse than uniform and (B) is only about 9 times better than uniform.

### Appendix and verification results

- The appendices contain no experimental results. A is the mirror-map derivation, B the first-order form, C the CKA bias statement with the unit-test sizes $n=400$, $d=16$ (pp.9-10).
- Sec. 4.5 (p.7) lists five NumPy unit tests, independent of the training code: (1) the initialization (8) reproduces $\tanh(\beta_0z_0)=\operatorname{clip}(W/s_0,\pm\rho)$ to $10^{-12}$ and keeps teacher signs; (2) $\beta=64$ drives $|u-\mathrm{sign}(z)|$ below 0.02; (3) centered linear CKA is 1 under orthogonal transforms and shows the small-sample bias on independent representations; (4) the statistics loss (6) is zero iff the distributions match and responds to mean and variance shifts; (5) the Lemma 1 recursion equals the forward difference on random linear networks to $10^{-10}$. The tests themselves are not in the PDF.

## Ablations and sensitivity

- The only ablation is the loss-term switch of Eq. (9), run at two value sets (Tables 1-2) and evaluated on three corpora for the binary case (Table 3).
- Binary ordering by perplexity: (D) < (E) < (G) < (C) < (B) < (A) (Table 1). INT4 ordering: (d) = (e) < (b) < (c) < (a) (Table 2). Two differences between the regimes: statistics-only beats layer-local at 1.125 bits (262 against $\sim1.4\times10^{3}$) but loses to it at 4.125 bits (1.176 against 1.088); and adding the statistics term costs about 20% at 1.125 bits but nothing measurable at 4.125 bits (1.060 ± 0.003 against 1.060 ± 0.002). No $E_{GE}$ is reported at INT4 (Table 2), so the division of labour between the two terms is shown at 1.125 bits only.
- Seed sensitivity: small for (D) and (E), large for (C) (262 ± 47; 313 ± 114 in Table 3) and for (G)'s $E_{GE}$ on CNN/DM (2.99 ± 2.05).
- The in-domain $E_{GE}$ gap between (C) and (E) in Table 1 (0.29 ± 0.09 against 0.48 ± 0.24) is within noise (mine: Welch $t\approx1.3$). In Table 3 (E) is lower than (C) on WikiText-2 and C4 and higher on CNN/DM.
- Training diagnostics: only the terminal $R_{flip}\approx3\times10^{-4}$ and $R_{soft}\approx0.028$ (p.5). No curves.
- Not varied anywhere: group size $G$; $\lambda_{GE}$ (one value, 0.1); $\beta$ range and schedule; hard-forward fraction; $\rho$; number of steps; calibration size or domain; layer set $S$; projection width $k$; logit top-$k$ and $\tau$; model; intermediate bit widths between 1.125 and 4.125. No (D)+(G) condition. No per-term results for $D_\mu$, $D_C$, $D_K$.

## Limitations

### Stated by the authors (Sec. 5, p.7)

1. Scale: everything is measured at 1.5B parameters; behaviour at 8B+ is extrapolation, and larger models may quantize more gracefully, which could shrink or grow the gaps.
2. Scope: embedding and LM head stay FP16; fully binarized configurations, including tied embedding/output projections, are designed but not measured.
3. Baselines: (B) is the author's own layer-local implementation, a proxy for the GPTQ family and not a comparison with tuned public implementations; QEP-style sequential propagation is not re-implemented.
4. Metrics: perplexity and $E_{GE}$ only; no downstream tasks.
5. Statistics: three seeds are enough for the headline gaps but not for fine distinctions such as INT4 (d) against (e).
6. Compute: one extra teacher-parallel forward per step for the exact loss; about 3× condition (D) for layer-recursive implementations with explicit operator application.

Also stated elsewhere: (6) is not a claim of mathematical equivalence (p.4); statistics matching gives no extra perplexity robustness off-domain (p.7).

### Mine: method and framing

- Lemma 1 is an identity, and by Corollary 1 condition (D) is final-hidden-state distillation trained end to end. The recursion, the operator $A_l$ and the cancellation argument are never used in the computation. The paper does not hide this: Corollary 1 says it (p.4), limitation 6 prices a layer-recursive implementation separately at about 3× condition (D) (p.7), and the conclusion says the lemma collapses the operator formalism into two forward passes (p.8). The objection is to the framing, which presents the accumulated error as an explicit state of a recursion (p.2, p.8) and names (D) error compensation, when what is computed is a feature-matching loss.
- No experiment measures error accumulation or cancellation: no per-layer $\|e_l\|/\|h_l\|$, no $\|q_l\|$, no held-out value of $L_E$, although $L_E$ is the quantity being optimized. The (B)-(D) gap is presented as a direct measurement of the value of the cancellation structure (p.6), but it confounds cancellation with downstream weighting ($T_l$ in my unrolled form) and with end-to-end training in general.
- The method is not PTQ in the usual sense, and the paper does not call it PTQ: it speaks of training (p.8) and places its setting in the conversion-based literature next to OneBit (p.3). All $1.31\times10^{9}$ latent weights are trained by backpropagation through the whole network for 4.1M tokens against a teacher, which is closer to short quantization-aware distillation with a small calibration pool. The paper is nonetheless framed against layer-wise PTQ (abstract, p.1) and uses a layer-local proxy as its main foil, so the headline two-orders-of-magnitude gap compares an end-to-end trained model with a layer-local one whose budget is not given.
- Eq. (4) is first order in the weight perturbation as well as in $e_l$; at 1 bit that perturbation is of order 0.6 in relative norm for Gaussian weights (mine), so (4) is an explanatory device, not an accurate model, in the regime the paper targets. The paper does not use (4) numerically (p.4), so this bears on the explanation and not on the reported numbers.
- The exact-mirror-descent statement and the exact-teacher-initialization statement do not hold as written (Mathematics, section 6).

### Mine: baselines

- (B) minimizes each $q_l$ in isolation (p.6), and $q_l$ is defined at teacher features (Eq. 2), so each layer presumably sees FP inputs (my inference; the paper does not say which inputs (B) uses). Nothing in the text indicates sequential propagation of quantized inputs, and the paper says QEP-style propagation is not re-implemented (p.7). Whether (B) has any GPTQ-style second-order within-layer compensation is not stated; it is described only as layer-local output reconstruction, each layer independently (p.5). Its training budget, its parameterization, and whether a layer is a linear matrix or a block are not given. Its binary result is printed only as an order of magnitude, without sd, and without $E_{GE}$; the INT4 counterpart (b) has an sd (1.088 ± 0.003, Table 2).
- No public method is run on the same model: GPTQ, QEP, BiLLM and OneBit are cited (pp.1-3) but not compared. At INT4 there is no GPTQ or AWQ row.
- (G) is a top-256, temperature-2 KL. There is no full-vocabulary KL, no cross-entropy baseline, no (D)+(G), and no (G) row at INT4, so the claim that error compensation beats distillation rests on the binary regime only.
- No block-wise sequential baseline, the natural intermediate between layer-local and joint.

### Mine: evaluation

- Perplexity only, and the absolute level is poor. The best binary model has a WikiText-2 perplexity of about 114 and a C4 perplexity of about 746 (mine, from the ratios). The comparison is among badly degraded models.
- Evaluation uses 33K tokens of WikiText-2 test (p.5). [FROM MEMORY] The full test split is on the order of 0.3M subword tokens, so this is a subset, and the teacher's 11.951 is not comparable with WikiText-2 numbers in other papers.
- One model, one group size, one calibration corpus.
- Overfitting claim: the paper says of (D), "the mechanism is not overfitting the calibration domain" (p.7). Table 3 supports only a relative statement, that (D) degrades less than (G). Conditions (G), (D) and (E) have OOD ratios 3.5 to 5.4 times their in-domain ratios (mine), after about 31 passes over a 0.13M-token pool; (C) has 1.5 to 2.5 times, from an already collapsed level. The conclusion's description of graceful OOD degradation (p.8) sits beside implied perplexities of about 491 and 746 for (D), the best condition.
- $E_{GE}$ is one aggregate number. The per-term and per-layer split is missing, so it is unknown whether (D)'s 1.41 comes from intermediate layers, which $L_E$ does not constrain, or from the final layer. If the same $R$ is used in training and evaluation, $D_C$ tests only the 64 sketched directions that were trained. Since (C) has the best in-domain $E_{GE}$ and collapsed perplexity, a low $E_{GE}$ is not evidence of functional equivalence, and no condition is near 0 (minimum 0.26).
- The claimed consumers of statistics matching (feature reuse, probing, cascaded systems; p.7) are not tested.
- Bits per weight cover the block linears only. [FROM MEMORY] Qwen2.5-1.5B has a tied 151,936 × 1536 embedding, about 233M parameters and about 467 MB in FP16, roughly 2.5 times the 184.2 MB binarized part. If so the whole model is about 3.4 bits per parameter, about 21% of FP16, not 7.0%. The paper is open about the scope: the abstract says transformer blocks only (p.1), Sec. 4.1 labels the 184.2 MB as quantized-part capacity (p.5), and the FP16 embedding and head are limitation 2 (p.7). The 7.0% is correct for the quantized part; it is not a whole-model figure, and the paper gives none.
- Statistics: 3 seeds; sd type (sample or population) not stated; what the seed controls is not stated; pre-registration is self-declared with no registry. Hyperparameter selection is not described, so it is unknown whether learning rates, the schedule or $\lambda_{GE}$ were tuned against the evaluation split.
- Leakage: calibration is WikiText-2 train and evaluation WikiText-2 test, so there is no stated overlap, but the main table is in-domain by construction.

### Mine: unreported overhead

- Training memory; INT4 runtime; cost of the statistics term ($K$ is $n\times n$); cost of (B).
- No inference implementation, speed or latency for the group-binary format.
- The 3× figure for the layer-recursive variant comes with no result or description.

### Mine: internal inconsistencies in the PDF

- Table 1's caption says validation perplexity; Sec. 4.1 says evaluation is on WikiText-2 test (pp.5-6).
- Sec. 4.4 says Table 3 evaluates the same checkpoints (p.7), yet its WikiText-2 column differs from Table 1: (G) 13.91 ± 0.21 against 14.09 ± 0.53; (C) 313 ± 114 against 262 ± 47; (D) 9.62 ± 0.13 against 9.56 ± 0.15; (E) 11.57 ± 0.14 against 11.50 ± 0.20. $E_{GE}$ is identical for (G) and (D), differs in sd for (C) (0.07 against 0.09), and differs strongly for (E) (0.26 ± 0.03 against 0.48 ± 0.24). No explanation is given.
- Sec. 4.2 says (C) has the best $E_{GE}$ of all conditions (p.6). True in Table 1; in Table 3 (E) is lower on WikiText-2 and C4.
- Table 3 prints (E)'s CNN/DM $E_{GE}$ of 0.88 ± 0.15 in bold although (C)'s 0.42 ± 0.24 is lower.
- The off-domain range 1.41-2.99 (abstract p.1; p.7) includes an in-domain value; the off-domain minimum is 1.46.
- The 20% quality cost is quoted in the off-domain paragraph (p.7) but is the in-domain figure; off-domain it is 34-36% (mine). The abstract calls the cost modest (p.1).
- The abstract says the objective transfers unchanged to INT4 (p.1) and Sec. 4.3 says there is no bit-specific modification (p.6). Read strictly as a statement about the loss this holds, and the changed settings are disclosed: the INT4 runs use 300 steps and different learning rates (p.5). What is missing is the INT4 parameterization, so the claim cannot be checked beyond the loss, and the procedure as a whole is not unchanged.
- The abstract says unit tests and configurations are released (p.1); p.8 says notebooks are available from the author; no location is given.
- The CKA bias is order $r/n$ in the text (p.4, p.7) and $d/n$ in Appendix C (p.10), which calls the bias rank-driven, so $r$ is presumably the rank. Appendix C refers to reported CKA values; p.4 says CKA is reported in the code base, and none appears in the PDF.
- Reference [7] is printed without authors (p.8).
- The condition letters run (A), (B), (G), (C), (D), (E) (pp.5-6); there is no (F). The paper says every completed run is reported (p.5) and does not say whether a condition (F) was planned.

## Relation to other work in this project

- **GPTQ** (`GPTQ.md`): strictly per-layer objective whose only cross-layer mechanism is sequential input propagation through already-quantized blocks. Condition (B) here apparently lacks even that (inferred from Eq. 2 and from p.7, where sequential propagation is said not to be re-implemented; the paper does not state (B)'s inputs), so it is weaker than GPTQ as that note describes it. The paper concedes that (B) is a proxy (p.7).
- **QEP** (`QEP.md`): the paper's reference [4], and the method it names when it says sequential propagation is not re-implemented (p.7). Per that note, QEP keeps the FP pre-activation $W_lX_l$ as the target while the quantized layer sees quantized-stream inputs, refits $W_l$ in closed form with a strength $\alpha_l$ (1/2 by default) and then runs an unchanged layer-wise quantizer, one linear layer at a time. In this paper's notation that is a greedy reduction of $\|e_{l+1}\|$ followed by a commit (mine), which fits the sequential-commit label (p.2). This paper says QEP reports its largest gains in the extremely low-bit regime (p.2). The QEP note qualifies that: QEP's lowest setting is INT2, with no binary experiment; at per-channel INT2, RTN, GPTQ and AWQ are collapsed with or without QEP; with groups it helps a lot, for example Llama-2-7B at INT2g128, GPTQ 43.915 to 17.886 and RTN 4270.828 to 35.291 against FP16 5.472 (Tables 1 and 5 of that paper per the note), ratios 3.3 and 6.4 (mine). Different model, tokenizer and bit width, so no ranking against the 9.56 here can be drawn; but QEP is the closest published sequential baseline and the one limitation 3 concedes is missing. The QEP note also records a per-depth error plot (Figure 2 of that paper), the kind of measurement this paper does not report, and the same weakness found here: a first-order argument justified at small perturbations and applied at very low bit widths.
- **GPTAQ / GPTQv2** (`GPTQv2.md`), **AdaRound** (`AdaRound.md`), **OmniQuant** (`OmniQuant.md`): all feed quantized-stream inputs and target the FP-stream output of a layer or block. In this paper's notation they greedily minimize $\|e_{l+1}\|$ at each step and commit (mine). This paper minimizes only $\|e_L\|$, jointly. The comparison between greedy-per-step and joint-final is exactly the one the paper asserts and does not run. AdaRound's own evidence for the asymmetric target is +1.81 top-1 (66.56 to 68.37, its Table 4 per the note).
- **BRECQ** (`BRECQ.md`): its Theorem 3.1 derives the network-output error $\mathbb E[\Delta z^\top H\Delta z]$ as the second-order target, and its Table 1 finds net-wise reconstruction worst at 2-bit weights on ImageNet CNNs (54.15 / 40.76 against layer-wise 65.19 / 52.13 and block-wise 66.39 / 59.67), attributed to overfitting 1024 samples. $L_E$ is a net-wise objective with an identity metric on the last hidden state. This paper reaches the opposite ranking, in-domain, on an LLM at 1.125 bits. The two are not directly comparable, but the 3.5-5.4× OOD degradation here is consistent with BRECQ's overfitting concern.
- **AQLM** (`AQLM.md`): already uses a global end-to-end KL fine-tune after block-wise calibration, with codes frozen, and reports 6.59 to 6.14 Wiki2 on a 7B model at 2 bits. **SpinQuant** (`SpinQuant.md`) learns rotations against an end-to-end loss on 800 WikiText-2 samples. **PrefixQuant** (`PrefixQuant.md`) fine-tunes all weights and that note classes it nearer to block-wise QAT than PTQ. So the statement that information never flows back to earlier layers (p.2) is true of the GPTQ family it names, not of the field; the related-work section mentions end-to-end distillation only in the binary line (OneBit, FBI-LLM; p.3), does not discuss end-to-end fine-tuning stages of PTQ pipelines, and cites QuIP# and SpinQuant only as preconditioning (p.3). What this paper adds over AQLM's stage is that the discrete codes themselves are trained, and that final-feature MSE is compared against logit KD (9.56 against 14.09, Table 1). PV-Tuning is recorded in `GuidedQuant.md` as an end-to-end fine-tuning stage, and EfficientQAT's Block-AP in `PrefixQuant.md` as block-wise training of all weights. [FROM MEMORY] PV-Tuning updates the discrete codes end to end; EfficientQAT's end-to-end phase trains only the quantization step sizes after the block-wise phase. Neither paper is cited here.
- **GuidedQuant** (`GuidedQuant.md`): after end-to-end fine-tuning, the advantage of a better layer-wise method mostly vanishes at 3 bits (5.53 against 5.50). That fits this paper's finding that the end-to-end term carries the quality.
- **BiLLM** (`BiLLM.md`): backpropagation-free binary PTQ. That note records WikiText2 35.04 on LLaMA-7B (FP 5.68) and 69.97 on OPT-1.3B (FP 14.62), ratios of 6.2 and 4.8 (mine), at about 1.1 nominal bits with a caveat that true storage is about 1.5-2.1 bits/weight. Different models, tokenizers and bit accounting, so no ranking can be drawn; but it shows that published layer-wise binary PTQ does not collapse to a ratio of $10^{3}$, and it is the comparison this paper most needs.
- **AWQ** (`AWQ.md`): Llama-2-7B INT4-g128 gives FP16 5.47, RTN 5.73, GPTQ 5.69, AWQ 5.60, ratios 1.048, 1.040, 1.024 (mine). Here nearest rounding at the same nominal format is 1.201 and the best result 1.060 on a 1.5B model. Again not comparable, and again no public baseline was run on Qwen2.5-1.5B.
- **OBC** (`OBC.md`): sequential handling of accumulated error helps only at 2 bits (64.04 to 64.93), not at 3 or 4. Same pattern as here: a very large gap at 1.125 bits, 1.088 to 1.060 at 4.125 bits.
- **AdaRound** again: it found sigmoid with temperature annealing worse and noisier than an explicit rounding regularizer (65.22 ± 0.67 against 66.25 ± 0.15, its Table 3 per the note). This paper's $\beta$ annealing is the temperature route and is not compared against a regularizer.
- No dedicated note exists in `ptq/papers/` for YAQA, TurboBoA, ResComp or OneBit. QEP has one (`QEP.md`, see above). `QuantizationSurvey.md` records TurboBoA as compensating errors propagated from preceding quantized layers, which agrees with this paper's description of [6]; `ScaleSensitivity.md` has ResComp results.

## Open questions and research hooks

1. Cancellation or weighting? Quantize one layer at a time and record the final-feature deviation $e_L^{(l)}$; compare $\|e_L\|^2$ of the fully quantized model with $\sum_l\|e_L^{(l)}\|^2$. A ratio below 1 is direct evidence of cancellation. Do it for (B), (G), (D). Cost: $L$ forward passes.
2. Depth profile. Plot $\|e_l\|/\|h_l\|$ per block for each condition. Does (D) let intermediate error grow and cancel it late? Does adding intermediate $L_E$ terms at the layers in $S$ help or hurt perplexity and OOD ratios?
3. Greedy against joint, matched. Train with the same latent parameterization and token budget, minimizing $\|e_{l+1}\|$ block by block with quantized-stream inputs, then compare with joint $\|e_L\|$. This isolates sequential-commit from joint optimization.
4. Readout-aware error. Replace the identity readout in (5) by the LM-head matrix or a Fisher weighting as in BRECQ's Theorem 3.1, and run (D)+(G).
5. Why does (C) collapse? Fit one orthogonal Procrustes map from (C)'s final features to the teacher's; if folding it into the LM head restores perplexity, the collapse is the rotation ambiguity of Eq. (6).
6. What does $E_{GE}$ measure? Report $D_\mu$, $D_C$, $D_K$ per layer, check $D_K=1+\rho^2-2\rho\,\mathrm{CKA}$ numerically, and recompute $D_C$ with a fresh $R$ and with the full covariance.
7. Does $E_{GE}$ predict anything downstream? Train linear probes on teacher features and apply them to (D) and (E) features.
8. OOD gap against calibration budget. Vary the pool from 0.13M tokens to a single pass over 4M, and mix domains. Does the 3.5-5.4× degradation factor fall?
9. True mirror descent. Update $z$ with $\partial J/\partial u$ in place of $\partial J/\partial z$, with fixed and annealed $\beta$; compare flip rates and final perplexity. Compare $\beta$ annealing with an AdaRound-style regularizer.
10. Public baselines on the same model and the full WikiText-2 test set: GPTQ, GPTAQ, BiLLM, OneBit near 1.1 bits; GPTQ and AWQ at INT4-g128.
11. Where does joint optimization start to matter? Run 2 and 3 bits, with a distillation row and $E_{GE}$ at every width.
12. Scale and footprint. Does the AdamW state for 7B-class models fit, or does it need block-wise latent offloading? Report whole-model bits including the embedding, and run the planned fully binarized configuration (p.8).
13. Downstream tasks at the absolute perplexity levels reached here.

## Reproducibility

- **Given**: model name; $G=128$; calibration source and token count; steps, batch and length; AdamW with two learning rates per regime; $\beta$ range; hard-forward fraction; $\rho=0.95$; projection width 64; logit top-256 and $\tau=2$; $\lambda_{GE}=0.1$ for (E); seeds {1234, 2025, 7}; teacher perplexities; hardware and binary runtime (Secs. 3.3-3.5, 4.1; pp.4-6).
- **Missing**: $\epsilon$ in (5) and (6); $\lambda_E$, $\lambda_D$, and $\lambda_{GE}$ for (C); AdamW betas, weight decay, learning-rate schedule and warm-up; the exact $\beta$ schedule and $\beta_0$; the sign-freezing rule; $n$ and the indices in $S$; whether $R$ is re-drawn for evaluation; KL details; the INT4 parameterization and initialization; all details of (B); numerical precision of training; how calibration sequences are sampled; the model variant; OOD evaluation sizes; evaluation sequence length and stride; the data behind the $E_{GE}$ column of Table 1; the sd definition; what the seeds control; how hyperparameters were chosen.
- **Code**: none linked. Unit tests and notebooks are described (p.1, p.7, p.8) but not included.
- **Runtime**: about 9 minutes per binary condition-seed on one A100 (p.5); the four trained binary conditions over three seeds are then about 1.8 A100-hours (mine). INT4 runtime and memory are not reported.
- **Verdict**: the binary (D) run can probably be approximated from the PDF, since it needs only Eq. (5), Eqs. (7)-(8) and the listed hyperparameters, with guesses for the missing optimizer settings. (B), (G), the INT4 runs and exact $E_{GE}$ values cannot be reproduced from the PDF alone.
