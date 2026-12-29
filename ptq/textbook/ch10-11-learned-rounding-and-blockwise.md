# Chapters 10-11. Learned rounding, reconstruction, and block-wise optimization

> Draft status: written from the reading notes in `ptq/papers/` and the review summaries in `ptq/rejected_papers/` only. No numbers were re-checked against the PDFs in this pass. Citations have the form [Note name, Table/Figure/page]; the page or table is the one the note attributes the number to. Flags such as [FROM MEMORY] are carried over from the notes. Passages marked **(inference)** are this chapter's own reasoning and are not claims made by any cited paper.

Notation used throughout. A linear layer has weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$ and quantized weights $\hat W$, with error $E=W-\hat W$. $X\in\mathbb{R}^{d_{in}\times n}$ is the layer input produced by the **full-precision (FP) prefix** of the network on the calibration set; $\hat X$ is the input to the same layer produced by the **already-quantized prefix**. $H=XX^\top$ and $\hat H=\hat X\hat X^\top$ are the corresponding proxy Hessians. $Q$ is the quantizer, $\Delta$ its step, $b$ the bit-width. The plain layer objective is $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. A transformer block is $\mathcal F_\ell(\cdot\,;\theta_\ell)$ with FP parameters $\theta_\ell$ and quantized parameters $\hat\theta_\ell$; $Z_\ell$ is the FP residual stream entering block $\ell$ and $\hat Z_\ell$ the quantized stream.

Paper notation is translated into this. Two translations matter: AdaRound writes $s$ for the step and $\hat x$ for the quantized-path input [AdaRound, Eq. 1, Eq. 25]; GPTAQ uses the opposite convention, with $X$ for the quantized-path input and $\tilde X$ for the FP input, and a row-vector layout [GPTQv2, Sec. 3.1 p.2]. In this chapter $X$ is always FP and $\hat X$ always quantized-path.

---

## 1. Motivation and the fundamental problem

The second-order chapter treated the layer problem $\min_{\hat W}\mathrm{tr}(EHE^\top)$ as given and asked how to solve it greedily. This chapter asks three prior questions.

1. **What is the variable?** GPTQ-type methods move the not-yet-quantized weights to compensate for rounding error. Learned-rounding methods keep weights on the grid cell they started in and choose only the direction of rounding (AdaRound). A third family freezes weights and rounding entirely and learns a handful of quantizer parameters per channel (OmniQuant).
2. **What is the objective?** The output of one linear map, of one residual block, of the whole network, or the task loss. Each choice keeps a different part of the true Hessian and has a different exposure to overfitting on a calibration set of the order of $10^2$ to $10^3$ sequences.
3. **Which activations enter the objective?** The student can be fed $X$ or $\hat X$, and the target can be computed from $X$ or $\hat X$. These four combinations are different optimization problems, and the literature uses at least three of them, often without saying which.

The fundamental tension is this. The quantity we care about is the change in task loss. Its exact second-order expansion couples every weight to every other weight. Every tractable method truncates that coupling, and every truncation is an assumption about which interactions are small. The assumptions fail in a specific order as the perturbation grows: at 4 bits almost any local objective works and methods are indistinguishable; at 2 bits the choice of objective, input stream and calibration set decides between a usable model and a collapsed one. BRECQ states the diagnosis for CNNs: the layer-diagonal Hessian assumption stops holding "when $\Delta w$ grows higher" [BRECQ, p.1, p.3]. The LLM evidence in Section 6 shows the same ordering, with the added complication that the local objectives stop predicting downstream accuracy.

A motivating data point for why rounding itself is worth optimizing: on the first layer of ResNet18 at 4 bits, round-to-nearest gives 52.29% top-1, always-ceil and always-floor give 0.10%, stochastic rounding gives 52.06 ± 5.52 over 100 draws, and the best of the 100 draws gives 63.06%; 48 of the 100 random draws beat nearest [AdaRound, Table 1 p.3, p.2]. Nearest rounding is a mediocre point in a neighbourhood that contains much better ones.

---

## 2. Mathematics from first principles

### 2.1 From task loss to a per-layer quadratic

Let $w$ be all weights flattened and $\delta=\hat w-w$. AdaRound starts from

$$\mathbb{E}\big[L(w+\delta)-L(w)\big]\approx \delta^\top g+\tfrac12\,\delta^\top \mathcal H\,\delta,\qquad g=\mathbb{E}[\nabla_wL],\ \ \mathcal H=\mathbb{E}[\nabla_w^2L],$$

and drops the gradient term on the assumption that the network is trained to convergence [AdaRound, Eqs. 2-6 p.2]. The two-weight toy example makes the point of the whole chapter: for $\mathcal H=\begin{bmatrix}1&0.5\\0.5&1\end{bmatrix}$ the cost is $\delta_1^2+\delta_2^2+\delta_1\delta_2$, so opposite-sign errors are rewarded, and nearest rounding, which chooses each sign independently, cannot exploit that [AdaRound, Eqs. 7-8 p.2].

**Step 1: block-diagonal in layers.** Ignore all terms of $\mathcal H$ that couple different layers. The problem separates into one quadratic per layer [AdaRound, Eqs. 11-13 p.3].

**Step 2: Kronecker structure.** For a linear layer $z=Wx$,

$$\frac{\partial^2L}{\partial W_{ij}\,\partial W_{mo}}=\frac{\partial^2L}{\partial z_i\,\partial z_m}\,x_jx_o\quad\Longrightarrow\quad \mathcal H^{(W)}=\mathbb{E}\big[xx^\top\otimes\nabla_z^2L\big]$$

[AdaRound, Eqs. 14-16 p.4]. This step is exact for a linear layer when the dependence of $z$ on $W$ is the only path considered.

**Step 3: diagonal output curvature.** Assume $\nabla_z^2L$ is diagonal. The layer problem then decouples across output rows $k$:

$$\min_{E_{k,:}}\ \mathbb{E}\big[(\nabla_z^2L)_{kk}\;E_{k,:}\,xx^\top E_{k,:}^\top\big]$$

[AdaRound, Eqs. 17-18 p.4]. Note that the layer Hessian is still not diagonal; only the cross-row coupling is gone.

**Step 4: data-independent curvature.** Assume $(\nabla_z^2L)_{kk}=c_k$ for every sample. The constant drops out of the argmin and

$$\min_{E_{k,:}}E_{k,:}\,\mathbb{E}[xx^\top]\,E_{k,:}^\top=\min_{E_{k,:}}\mathbb{E}\big[(E_{k,:}x)^2\big]$$

[AdaRound, Eqs. 19-20 p.4]. Summing over rows gives $\mathrm{tr}(EHE^\top)$ with $H=XX^\top$. This is the same quadratic form that OBC and GPTQ take as their starting point; OBC notes that for this objective the OBS assumptions hold exactly because it is exactly quadratic with zero loss at the dense weights [OBC, p.4]. For convolutions the constant is per output channel and shared across spatial positions, which is a stronger assumption than the fully connected case states [AdaRound, App. B Eqs. 30-37 pp.11-12].

So the layer objective is the task-loss expansion after four approximations: zero gradient, no cross-layer terms, no cross-row terms, and curvature that is constant across samples. Every method in this chapter can be read as relaxing one of the four.

### 2.2 Rounding as a QUBO

Fix the grid first (step $\Delta$, clipping range) and restrict each weight to its two neighbours [AdaRound, Eqs. 9-10 p.3]. For this expansion assume both neighboring levels are representable. At saturation, fix any weight whose two clipped choices coincide and retain its error in the cross terms. Write one row as $w=\Delta(\lfloor w/\Delta\rfloor+f)$ with fractional part $f\in[0,1)^{d_{in}}$, and $\hat w=\Delta(\lfloor w/\Delta\rfloor+v)$ with $v\in\{0,1\}^{d_{in}}$. Then $e=w-\hat w=\Delta(f-v)$ and

$$e^\top He=\Delta^2\big(v^\top Hv-2(Hf)^\top v+f^\top Hf\big).$$

Because $v_i^2=v_i$, the diagonal of the quadratic term can be folded into the linear term, giving the standard QUBO form

$$\min_{v\in\{0,1\}^{d_{in}}}\ \sum_{i\ne j}H_{ij}v_iv_j+\sum_i\big(H_{ii}-2(Hf)_i\big)v_i.$$

This explicit form is this chapter's own writing-out of [AdaRound, Eq. 13 and Eqs. 19-20]; the paper states the binary problem and its NP-hardness without displaying the coefficients **(inference for the displayed coefficients)**. Two consequences follow immediately.

- If $H$ is diagonal the problem separates and the solution is $v_i=\mathbf 1[f_i\ge\tfrac12]$, nearest rounding. Diagonal $H$ suffices for the fixed-grid quadratic. Correlated features can still yield a row for which nearest rounding is optimal. Also, $XX^\top$ uses raw second moments, so zero centered covariance alone does not guarantee diagonal $H$.
- The problem has $d_{in}$ binary variables per row and is the same for all rows that share $H$, but the linear term depends on $f$ and so on the row. There are $d_{out}$ independent QUBOs per layer.

AdaRound names two obstacles: the cost of forming the full task-loss Hessian, and NP-hardness [AdaRound, p.3]. Steps 2-4 of Section 2.1 remove the first. The second is handled by relaxation.

### 2.3 The continuous relaxation and its regularizer

Replace $v$ by $h(V)\in[0,1]$ with a real matrix $V$ and optimize

$$\min_V\ \big\|WX-\tilde WX\big\|_F^2+\lambda f_{reg}(V),\qquad \tilde W=\Delta\cdot\mathrm{clip}\big(\lfloor W/\Delta\rfloor+h(V),\,n,\,p\big)$$

[AdaRound, Eqs. 21-22 pp.4-5], with the rectified sigmoid

$$h(V_{ij})=\mathrm{clip}\big(\sigma(V_{ij})(\zeta-\gamma)+\gamma,\,0,\,1\big),\qquad\zeta=1.1,\ \gamma=-0.1,$$

and

$$f_{reg}(V)=\sum_{i,j}\Big(1-\big|2h(V_{ij})-1\big|^{\beta}\Big)$$

[AdaRound, Eqs. 23-24 p.5].

Why these two choices. The stretch $(\zeta,\gamma)$ makes $h$ reach exactly 0 and 1 at finite $V$, and keeps the gradient of $h$ away from zero as $h$ approaches the endpoints; the note records the paper's stated reason as non-vanishing gradients near 0/1 [AdaRound, p.5]. The regularizer has derivative

$$\frac{\partial f_{reg}}{\partial h}=-2\beta\,\mathrm{sign}(2h-1)\,|2h-1|^{\beta-1},$$

which is this chapter's differentiation of the printed formula. For large $\beta$ the factor $|2h-1|^{\beta-1}$ is negligible except very close to the endpoints, so the penalty is nearly flat over the interior and the reconstruction term moves $h$ freely. As $\beta$ decreases the penalty can affect more of the interior. At $h=1/2$ the derivative remains zero for every $\beta>1$, and beyond the clipping thresholds the derivative of $h$ with respect to $V$ vanishes. The paper describes exactly this schedule, high to low [AdaRound, Fig. 2 p.5], and describes the scheme as an instance of Hopfield methods [AdaRound, p.5]. Classical temperature annealing of a plain sigmoid was tried and is worse and noisier (Section 5.1).

What is *not* in the paper: $\lambda$, the endpoints of the $\beta$ schedule, the initialisation of $V$, the hardening rule, and the learning rate beyond "default" [AdaRound, Sec. 3 note on missing hyper-parameters]. The values usually quoted (β from 20 to 2, λ = 0.01, 20% warm-up) are flagged in the note as [FROM MEMORY] of later public implementations and must not be attributed to the paper. BRECQ says it uses "AdaRound's β schedule" without restating it [BRECQ, B.4.4 p.16].

### 2.4 The asymmetric objective, and what it is equivalent to

AdaRound's final objective replaces the student's input by the quantized-path input and inserts the activation function $f_a$:

$$\min_V\ \big\|f_a(WX)-f_a(\tilde W\hat X)\big\|_F^2+\lambda f_{reg}(V)$$

[AdaRound, Eq. 25 p.5]. The target is the FP layer on the FP input; the student sees what it will actually see at inference. The stated motivation is that plain layer-by-layer optimization "does not account for the quantization error introduced due to the previous layers" [AdaRound, p.5].

Drop $f_a$ and study the linear case. With $E=W-\hat W$ and the input drift $D=X-\hat X$,

$$WX-\hat W\hat X=E\hat X+WD=E\hat X+R,\qquad R:=W(X-\hat X).$$

$$\big\|WX-\hat W\hat X\big\|_F^2=\mathrm{tr}(E\hat HE^\top)+2\,\mathrm{tr}(E\hat XR^\top)+\|R\|_F^2.\tag{2.1}$$

This is GPTAQ's objective $\min_{\Delta w}\|\Delta wX-r\|^2$ with $r=w\tilde X-wX$, rewritten in our notation and sign convention [GPTQv2, Eqs. 4-5 p.3]. Three things can be read off (2.1).

**(a) The symmetric objectives are the special cases $R=0$.** GPTQ feeds the quantized-prefix input to both sides, so its objective is $\mathrm{tr}(E\hat HE^\top)$ [GPTQ, p.6 and the note's remark on Eq. 1]. OBC's default and LLM-FP4 feed the FP input to both sides, giving $\mathrm{tr}(EHE^\top)$ [OBC, p.3; LLM-FP4, App. F p.13]. Neither contains the linear term.

**(b) The unconstrained minimizer is a regression refit.** Setting the derivative of (2.1) with respect to $E$ to zero gives $E^\star=-R\hat X^\top\hat H^{-1}$, i.e.

$$W^\star=W+W(X-\hat X)\hat X^\top\hat H^{-1}=WX\hat X^\top\hat H^{-1}.$$

$W^\star$ is the least-squares regression of the FP output $WX$ onto the quantized-path input $\hat X$. This is exactly the refit that OBC's sequential variant performs before running OBQ: "first refit the dense weights by closed-form regression $W^\top=(XX^\top)^{-1}XY^\top$ on the new inputs" [OBC, A.8 p.18]. The note does not spell out what $Y$ is; the identification with the dense-model output $WX$ is this chapter's reading **(inference)**. OBC's reason is that with compressed-model inputs the dense weights are no longer a minimizer, so the zero-gradient assumption behind OBS breaks.

**(c) Pythagorean split (inference).** Since $(WX-W^\star\hat X)\hat X^\top=WX\hat X^\top-W^\star\hat H=0$, the cross term vanishes in

$$\big\|WX-\hat W\hat X\big\|_F^2=\underbrace{\big\|WX-W^\star\hat X\big\|_F^2}_{\text{irreducible given }\hat X}+\underbrace{\mathrm{tr}\big((W^\star-\hat W)\hat H(W^\star-\hat W)^\top\big)}_{\text{symmetric objective around }W^\star}.\tag{2.2}$$

So asymmetric calibration is *symmetric calibration of a different matrix*: refit, then quantize the refit weights under $\hat H$. This identity is not stated in either note; it follows from (2.1) and is consistent with both [OBC, A.8] and the form of GPTAQ's update below. It has a practical reading that Section 8 returns to: the refit moves weights off their trained values by an amount set by a regression on $n$ calibration tokens, so the asymmetric objective is more exposed to calibration noise than the symmetric one, and damping of $\hat H$ acts as ridge regularization of the refit.

**GPTAQ's constrained solution.** Fix coordinate $q$ of a row to its quantized value and minimize over the rest. With Lagrangian $\|\Delta wX-r\|^2+\lambda(\Delta we_q^\top+w_q-\hat w_q)$ (paper notation: $X$ is the quantized-path input, $H=XX^\top$), stationarity gives $\Delta w=-\tfrac\lambda2H^{-1}_{q,:}+rX^\top H^{-1}$, and eliminating $\lambda$ gives

$$\Delta w=\frac{\hat w_q-w_q}{H^{-1}_{qq}}H^{-1}_{q,:}\;+\;rX^\top H^{-1}_{-q}$$

[GPTQv2, Eqs. 7-9 p.3, App. A.1 pp.13-14]. The first term is GPTQ's update. The second is the refit of (b) restricted to the coordinates that are still free, with $H^{-1}_{-q}$ the inverse Hessian after Gaussian elimination of coordinate $q$. As coordinates are fixed one by one the refit acts on a shrinking set, which is how the method interpolates between a full refit at the first column and none at the last.

Making this cheap needs three more steps [GPTQv2, Sec. 4.2 pp.4-5]: (i) fixed left-to-right column order so all rows share one $H^{-1}_{-q}$; (ii) decomposing the residual per input neuron, $R=W\,\Delta X=\sum_qW_{:,q}\Delta X_{q,:}$, and correcting only the $q$-th component at step $q$, which turns the second term into the rank-one product $W_{:,q}P_{q,:}$ with $P_{q,:}=\Delta X_{q,:}X^\top H^{-1}_{-q:}$ independent of the weight updates; (iii) with $H^{-1}=LL^\top$, $H^{-1}_{-q:}=L_{q+1:,q+1:}L_{q+1:,q+1:}^\top$ (Lemma 4.1) and hence

$$P=\big((\Delta XX^\top L)\odot M_U\big)L^\top$$

with $M_U$ the strictly upper-triangular mask (Theorem 4.2). The note flags that step (ii) is greedy: the paper asserts that no re-estimation of $R$ is needed because $W_{:,q}$ already carries earlier updates, but does not prove that the column-wise scheme equals the joint optimum of its Eq. 11 [GPTQv2, "Hidden assumptions"].

### 2.5 From layer to block: Gauss-Newton and Fisher

BRECQ relaxes the "no cross-layer terms" assumption. Let $z^{(n)}=f(\theta)$ be the network output. The exact Hessian is

$$\frac{\partial^2L}{\partial\theta_i\partial\theta_j}=\sum_k\frac{\partial L}{\partial z^{(n)}_k}\frac{\partial^2z^{(n)}_k}{\partial\theta_i\partial\theta_j}+\sum_{k,l}\frac{\partial z^{(n)}_k}{\partial\theta_i}\frac{\partial^2L}{\partial z^{(n)}_k\partial z^{(n)}_l}\frac{\partial z^{(n)}_l}{\partial\theta_j}$$

[BRECQ, Eq. 5 p.3]. At convergence $\nabla_{z^{(n)}}L\approx0$, the first sum is dropped, and $\mathcal H\approx G=J^\top H(z^{(n)})J$ with $J=\partial z^{(n)}/\partial\theta$ [BRECQ, Eq. 6]. Then

$$\delta^\top\mathcal H\delta\approx(J\delta)^\top H(z^{(n)})(J\delta)\approx\Delta z^{(n)\top}H(z^{(n)})\,\Delta z^{(n)},$$

using the first-order expansion $\Delta z^{(n)}\approx J\delta$ [BRECQ, Theorem 3.1 Eq. 7, App. A.1 Eqs. 12-15 p.12]. The note records index typos in the printed proof and gives the corrected reading used here [BRECQ, Sec. 2.2].

Two approximations are stacked: Gauss-Newton, and linearization of the output in $\delta$. The second is a small-perturbation assumption of the same kind the paper criticises layer-wise methods for at 2 bits, and the paper does not discuss this tension [BRECQ, Sec. 2.2 note]. That is worth holding on to: the theorem that motivates output-space reconstruction is itself least trustworthy in the regime where it is most needed.

Restricting $\theta$ to the layers $k..\ell$ of one block and $z$ to that block's output gives

$$\Delta\tilde\theta^\top\bar{\mathcal H}(\tilde\theta)\Delta\tilde\theta=\mathbb{E}\big[\Delta z^{(\ell)\top}H(z^{(\ell)})\,\Delta z^{(\ell)}\big],$$

which keeps all intra-block off-diagonal terms and drops inter-block ones [BRECQ, p.4]. Layer, block, stage and network reconstruction are nested sub-blocks of the same Hessian [BRECQ, Fig. 1b p.4].

Finally the output curvature $H(z^{(\ell)})$. AdaRound's choice is $cI$. BRECQ substitutes the diagonal empirical Fisher, giving the working objective

$$\min_{\hat\theta_\ell}\ \mathbb{E}\Big[\Delta z^{(\ell)\top}\,\mathrm{diag}\Big(\big(\tfrac{\partial L}{\partial z^{(\ell)}_1}\big)^2,\dots,\big(\tfrac{\partial L}{\partial z^{(\ell)}_a}\big)^2\Big)\,\Delta z^{(\ell)}\Big]$$

[BRECQ, Eqs. 9-10 p.5]. The identity Hessian = Fisher needs the model distribution to match the data distribution; the paper concedes this and says "this is the best we can do" [BRECQ, p.5]. In terms of Section 2.1, this relaxes assumption 4 (constant curvature) while keeping assumption 3 (diagonal output curvature).

LLM block-wise methods drop the Fisher weight again. OmniQuant's objective is

$$\min_{\Theta_1,\Theta_2}\ \big\|\mathcal F(W,Z)-\mathcal F\big(Q_w(W;\Theta_1,\Theta_2),\,Q_a(\hat Z;\Theta_2)\big)\big\|^2$$

with a plain squared norm [OmniQuant, Eq. 1 p.5, Algorithm 1 p.13]. AQLM's block step minimizes $\|\mathrm{block}(X_{block})-Y_{block}\|_2^2$ [AQLM, Sec. 3.4 pp.5-6]. PrefixQuant uses block-output MSE without printing an equation [PrefixQuant, Sec. 4.3 p.6]. So for LLMs "block-wise reconstruction" means the BRECQ unit with the AdaRound curvature.

### 2.6 Shrinking the variable: OmniQuant's parameterization

AdaRound has one free variable per weight. OmniQuant argues that weight-rounding optimization does not scale to billions of parameters and learns a few quantization parameters instead [OmniQuant, pp.3-5].

**Learnable Weight Clipping (LWC).**

$$W_q=\mathrm{clamp}\Big(\Big\lfloor\tfrac Wh\Big\rceil+z,\,0,\,2^b-1\Big),\quad h=\frac{\gamma\max(W)-\beta\min(W)}{2^b-1},\quad z=-\Big\lfloor\frac{\beta\min(W)}{h}\Big\rceil,$$

with $\gamma,\beta\in[0,1]$ learnable through a sigmoid [OmniQuant, Eq. 2 p.5]. $\gamma=\beta=1$ is MinMax. The parameterization is *relative* to the current min and max, unlike PACT (absolute threshold) or LSQ (absolute step and zero point). This matters because the second module keeps changing the weight distribution during training; a relative range tracks it, an absolute one goes stale [OmniQuant, Sec. A6 p.20]. The paper does not state the gradient estimator for the rounding; STE is implied, and the note flags the code-level detail as [FROM MEMORY]. The granularity of $(\gamma,\beta)$ is not in the equation; the appendix text speaks of clipping per "quantized group" [OmniQuant, Fig. A1 text p.18].

**Learnable Equivalent Transformation (LET).** For a linear layer in row-input convention,

$$Y=XW+B=\big[(X-\delta)\oslash s\big]\cdot\big[s\odot W\big]+\big[B+\delta W\big],$$

which is an identity before quantization and changes what the quantizers see [OmniQuant, Eq. 3 p.6]. For attention, $\mathrm{Softmax}(QK^\top)=\mathrm{Softmax}\big((Q\oslash s_a)(s_a\odot K^\top)\big)$ [OmniQuant, Eq. 5]. All factors fold into neighbouring normalization or linear layers, so there is no inference cost [OmniQuant, p.6].

The degrees of freedom are therefore a few scalars per channel per layer. In the language of Section 2.2, OmniQuant does not solve the QUBO at all: every weight is rounded to nearest on a grid whose step and offset are learned against the block output.

### 2.7 A taxonomy of objectives

Putting the pieces together, a method is specified by four choices.

| Choice | Options seen in the notes |
|---|---|
| Reconstruction unit | linear layer; block; stage; network output; task loss |
| Output metric | identity; diagonal Fisher; KL on logits |
| Student input / target input | FP/FP ("parallel", "reset"); quantized/quantized ("carry"); quantized student, FP target (asymmetric, two-stream) |
| Free variables | compensated weights (GPTQ family); rounding bits (AdaRound, BRECQ); clipping and scaling (OmniQuant); codebooks and scales with frozen codes (AQLM); all weights (PrefixQuant fine-tuning, QAT) |

The terms "carry", "reset" and "paired" for the input choice are the ones used in [ScaleSensitivity, p.43].

---

## 3. Historical development: what each paper added

**AdaRound (ICML 2020, CNNs).** Recasts rounding as a task-loss QUBO, derives the layer MSE objective from it under explicit assumptions, replaces the combinatorial solve by a relaxation with an annealed regularizer, and introduces the asymmetric objective with the activation function included. Prior layer-wise MSE work used the same objective without the task-loss derivation [AdaRound, p.4]. Evaluated at 4-bit weights only; nothing at 2 or 3 bits [AdaRound, Sec. 7].

**BRECQ (ICLR 2021, CNNs).** Shows layer-wise reconstruction breaks at 2 bits, proves the output-space form of the second-order objective, introduces reconstruction granularity as a design axis, and weights the block output error by a diagonal Fisher. It reuses AdaRound's rounding parameterization for weights and adds learned step sizes for activations [BRECQ, App. B.4.1 pp.14-15]. It explicitly disclaims having derived the optimal granularity: "The choice of block-wise optimization comes from our experiments" [BRECQ, p.5].

**OBC (NeurIPS 2022, CNNs and BERT).** Not a learned-rounding paper, but it supplies two controls this chapter needs: a strong layer-wise method calibrated independently on FP inputs, compared in one table against sequential AdaRound and block-wise BRECQ, and a sequential variant that needs a regression refit [OBC, Table 4 p.9, Table 10 and A.8 p.18].

**GPTQ (ICLR 2023).** States that AdaRound, BRECQ and OBQ work up to about 100M parameters in a few GPU hours and do not scale [GPTQ, p.3], and takes the compensation route instead. Its only cross-layer mechanism is feeding each block the output of the quantized prefix [GPTQ, p.6].

**LLM-QAT (2023 preprint).** The end-to-end pole: all weights trained against a logit-distillation loss on about 100k self-generated sequences [LLM-QAT-verified, Sec. 2.1-2.2, Eq. 4 p.5]. Useful here mostly for what it shows about intermediate-feature matching and data overfitting.

**OmniQuant (ICLR 2024).** Brings block-wise gradient-based reconstruction to LLMs by shrinking the variable to clipping strengths and equivalent-transformation factors, with a two-stream pipeline (FP target stream, quantized student stream). Positions itself between PTQ and QAT: 128 samples and hours, against LLM-QAT's 100k samples and 90 hours [OmniQuant, Fig. 1(a) p.2].

**AQLM (2024).** Vector quantization, but it contributes a clean block-tuning ablation: after layer-wise code search, continuous parameters of the block are tuned against the block output with discrete codes frozen, and optionally the whole model is tuned end-to-end with a KL loss (adopted from QuIP#) [AQLM, Sec. 3.4, App. A].

**PrefixQuant (2025 preprint).** Uses block-wise fine-tuning of quantization parameters *and* weights as its last stage, with separate learning rates [PrefixQuant, p.7]. The note observes this is closer to block-wise QAT than to classical PTQ [PrefixQuant, "Hidden assumptions"].

**SliM-LLM (ICML 2025).** A mixed-precision method; its "+" variant is OmniQuant with group-wise bit allocation added and its own calibration search removed [SliMLLM, App. B.1 p.12]. Relevant as an instance of stacking a calibration-dependent discrete choice on top of block-wise learning.

**GPTAQ (ICML 2025; file `GPTQv2.pdf`, title on the PDF is "GPTAQ").** Brings AdaRound's asymmetric objective into the GPTQ closed-form framework without any gradient steps [GPTQv2, Sec. 4]. The survey lists a follow-up, ResComp, in its method table but does not explain asymmetric calibration [QuantizationSurvey, Table 1 p.48 and note on Sec. 4.2].

**FragCal (NeurIPS 2026).** No new quantizer. It holds each method's update rule fixed and varies only the calibration mixture, which makes it the only source in the notes that compares single-pass and iterative methods under matched seeds on downstream accuracy at 2, 3 and 4 bits [FragCal, Sec. 3, Tables 2-4].

**Not read as papers.** SignRound, TesseraQ, LRQ, EfficientQAT, CDQuant, QuantEase, FlexRound, QuIP#, PV-Tuning and AffineQuant appear in this chapter only through numbers or descriptions quoted in the notes above, or through OpenReview review summaries (Section 11). They are not cited as if read.

---

## 4. Algorithms in consistent pseudocode

All algorithms are written against one driver that makes the input choice explicit.

```
Driver(model, calib, UNIT, INPUT_MODE, LOCAL_SOLVER):
    Z  <- embed(calib)            # FP stream
    Zq <- Z                       # quantized stream
    for unit u in order (UNIT in {layer, block}):
        if INPUT_MODE == "reset":      S, T <- Z,  u_fp(Z)     # FP in, FP target
        if INPUT_MODE == "carry":      S, T <- Zq, u_fp(Zq)    # quantized in, FP unit on quantized in
        if INPUT_MODE == "two-stream": S, T <- Zq, u_fp(Z)     # quantized in, FP target
        u_q <- LOCAL_SOLVER(u_fp, S, T)
        Z   <- u_fp(Z)            # only needed for reset / two-stream
        Zq  <- u_q(Zq)            # only needed for carry / two-stream
    return model with every u replaced by u_q
```

| Method | UNIT | INPUT_MODE | Source for the input choice |
|---|---|---|---|
| OBC (default) | layer | reset, layers independent | [OBC, p.3] |
| OBC sequential | layer | two-stream via regression refit (this chapter's reading, see Section 2.4) | [OBC, A.8 p.18] |
| LLM-FP4 | layer | reset ("parallel") | [LLM-FP4, App. F p.13] |
| GPTQ | layer, propagated per block | carry | [GPTQ, p.6] |
| AdaRound, Eq. 25 | layer | two-stream | [AdaRound, Eq. 25 p.5] |
| GPTAQ | layer | two-stream | [GPTQv2, Algorithm 2 p.16] |
| OmniQuant | block | two-stream | [OmniQuant, Algorithm 1 p.13] |
| AQLM block tuning | block | carry | [AQLM, Algorithm 1 p.6] |
| BRECQ | block | **not stated in the paper** | [BRECQ, Sec. 3 note] |
| PrefixQuant fine-tuning | block | **not stated in the paper** | [PrefixQuant, Sec. 4.3 note] |

For BRECQ the note adds, flagged [FROM MEMORY], that the released code feeds quantized-prefix inputs with FP-model targets, and says to verify against the repository before citing. For GPTQ the text does not say whether layers inside one block see each other's quantized outputs [GPTQ, p.6 note]; GPTAQ's Algorithm 2 does re-forward the partially quantized block for each layer [GPTQv2, Algorithm 2 p.16].

### 4.1 AdaRound (one layer)

```
AdaRoundLayer(W, S=Xq, T=f_a(W X), b):
    Delta <- argmin_Delta || W - RTN(W; Delta) ||_F^2       # grid fixed first  [AdaRound, p.6]
    V     <- init                                           # not stated in the paper
    for it in 1..10k:                                       # Adam, batch 32    [AdaRound, p.6]
        W_soft <- Delta * clip(floor(W/Delta) + h(V), n, p)
        loss   <- || T - f_a(W_soft S) ||_F^2 + lambda * f_reg(V; beta)
        anneal beta high -> low;  V <- Adam step
    return Delta * clip(floor(W/Delta) + 1[h(V) >= 0.5], n, p)   # hardening rule not stated
```

Assembled from [AdaRound, pp.4-6]. 1024 calibration images; 2048 images and 20k iterations for the literature-comparison table.

### 4.2 BRECQ (one block)

```
BRECQBlock(block_fp, S, T=block_fp output z, labels):
    g <- dL/dz on the FP model                               # needs a task loss and a backward pass
    for it in 1..20000:                                      # batch 32
        zq   <- block with soft-rounded weights (AdaRound parameterization) applied to S
        loss <- E[ (z - zq)^T diag(g^2) (z - zq) ] + lambda * sum(1 - |2 sigma(v) - 1|^beta)
        update rounding variables v of ALL layers in the block       (Adam, lr 1e-3)
        if activations quantized: update activation step sizes (LSQ) (Adam, lr 4e-5)
    harden v
```

[BRECQ, Algorithm 1 p.5, B.4.4 p.16]. The Fisher weights are computed once on the FP model and not refreshed as earlier blocks are quantized [BRECQ, Sec. 7 note]. Layers outside any block get plain layer reconstruction [BRECQ, p.16].

### 4.3 OmniQuant (one block)

```
OmniQuantBlock(block_fp, S=Zq, T=block_fp(Z)):
    Theta1 <- LWC (gamma, beta) = 1                          # MinMax start
    Theta2 <- LET (s from SmoothQuant, delta from OS+)       # [OmniQuant, Sec. 4.1 p.7]
    for epoch in 1..20 (40 for W2A16):                       # AdamW, batch 1
        for (s_i, t_i) in (S, T):
            B'   <- fold LET(Theta2) into block_fp weights
            B'   <- round-to-nearest on the LWC(Theta1) grid; quantize activations by MinMax
            loss <- || t_i - B'(s_i) ||^2
            update Theta1 (lr 5e-3), Theta2 (lr 1e-2)
    return B' with Theta1, Theta2 fused
```

[OmniQuant, Algorithm 1 p.13, Sec. 4.1 p.7]. LET is skipped for the second FFN linear layer and switched off entirely for LLaMA weight-only runs [OmniQuant, p.6, p.7, Table A3].

### 4.4 GPTAQ (one layer)

```
GPTAQLayer(W, Xq, X):                         # Xq quantized-path input, X FP input
    Hq   <- Xq Xq^T ;  G <- (X - Xq) Xq^T
    L    <- InverseCholesky(Hq + damp*I)      # damp = 1% of mean diagonal for LLMs
    P    <- ((G @ L) * M_U) @ L^T             # strictly-upper mask M_U
    for i in 0, B, 2B, ...:
        for j in i .. i+B-1:
            Q[:,j]    <- quant(W[:,j])
            Err[:,j-i] <- (W[:,j] - Q[:,j]) / L[j,j]
            W[:,j:i+B] <- W[:,j:i+B] - Err[:,j-i] L^T[j, j:i+B]      # GPTQ term
                                     + W[:,j] P[j, j:i+B]            # asymmetric term
        W[:,i+B:] <- W[:,i+B:] - Err L^T[i:i+B, i+B:] + W[:,i:i+B] P[i:i+B, i+B:]
    return Q
```

[GPTQv2, Algorithm 1 p.5]. The asymmetric term uses the current compensated column $W_{:,j}$, not the rounded column [GPTQv2, "Hidden assumptions"]. Activation quantization is switched on before weight calibration so that $X-\hat X$ contains activation error; GPTQ baselines in the headline tables use the opposite order [GPTQv2, p.6 and footnote 2].

### 4.5 Block tuning with frozen discrete codes (AQLM)

```
BlockTuneFrozenCodes(block_q, S=Zq, T=block_fp(Zq)):
    theta <- continuous parameters of block_q (codebooks, row scales, norm scales, biases)
    while loss improves by >= tau:
        loss  <- || block_q(S; theta) - T ||^2
        theta <- Adam step                    # discrete codes are never revisited
```

[AQLM, Algorithm 1 p.6]. The same procedure applies to scalar quantizers by tuning their scales [AQLM, App. L Table 16 p.20].

### 4.6 End-to-end variants

Three end-to-end recipes appear in the notes and differ in variable, not in loop structure: KL distillation over continuous parameters with frozen codes (AQLM, adopted from QuIP#) [AQLM, App. A Eq. 9]; logit distillation over all weights with a quantizer in the forward pass (LLM-QAT) [LLM-QAT-verified, Eq. 4]; cross-entropy over rotation matrices with weights frozen (SpinQuant) [SpinQuant, Eq. 2 note].

---

## 5. Why each approach works or fails

### 5.1 Learned rounding

*Works because* $H$ has off-diagonal mass and nearest rounding ignores it (Section 2.2). The size of the effect on CNNs is very large: all-layer 4-bit ResNet18 goes from 23.99 (nearest) to 65.83 by solving the local-MSE QUBO, to 66.56 with the relaxation, to 68.60 with the asymmetric objective and ReLU [AdaRound, Tables 2 and 4].

*The relaxation is not just a cheap approximation of the QUBO solver.* On the first layer, the relaxation (69.58) beats the cross-entropy-method solution of the local-MSE QUBO (69.39), which in turn beats the cross-entropy-method solution of the *task-loss Hessian* QUBO (68.62) [AdaRound, Table 2]. The paper reads this as the approximations not hurting; the note points out that solver quality and objective quality are confounded, since both QUBOs use the same heuristic solver. An off-the-shelf QUBO solver (qbsolv) without initialization near nearest-rounding is *worse than nearest*, 41.98 against 52.29 [AdaRound, Table 10 p.11]. Good solutions live near RTN, and a method that searches the whole hypercube uniformly does badly.

*Why not a straight-through estimator on the same objective?* STE gives 66.63 against AdaRound's 68.60 on the same asymmetric objective, even though the STE run can move weights beyond floor/ceil. The authors attribute this to biased STE gradients, stated as belief, not tested [AdaRound, Table 5 p.7].

*Why an explicit regularizer?* Sigmoid with temperature annealing gives 65.22 ± 0.67 over all layers; sigmoid with $f_{reg}$ gives 66.25 ± 0.15; rectified sigmoid with $f_{reg}$ gives 66.56 ± 0.12 [AdaRound, Table 3 p.7]. Most of the gain, and most of the variance reduction, is from the regularizer; the rectified sigmoid adds a little.

*Fails when* the perturbation is large. BRECQ's re-implementation of AdaRound at 2-bit weights gives 55.96 / 47.95 / 32.54 on ResNet-18 / ResNet-50 / MobileNetV2 against BRECQ's 66.30 / 72.40 / 59.67 [BRECQ, Table 2 p.7]. The 2-bit AdaRound rows are BRECQ's own re-runs, so the size of the gap depends on those [BRECQ, "Hidden assumptions"]. OBC's table gives AdaRound 63.37 and 71.58 at 2 bits on ResNet18/50 under a different grid and with all layers quantized per-channel asymmetrically [OBC, Table 4 p.9], which is a much smaller gap to BRECQ (64.70 / 72.41). The two tables are not like-for-like, and the disagreement itself says the 2-bit failure of layer-wise learned rounding is strongly setup-dependent.

*Does not scale to LLMs in its original form.* GPTQ and OmniQuant both say so [GPTQ, p.3; OmniQuant, pp.3-5]; AWQ excludes AdaRound and BRECQ as needing backpropagation and says they "do not outperform GPTQ", with no numbers [AWQ, p.7]. The notes contain no measurement of AdaRound itself on an LLM.

### 5.2 Block reconstruction

*Works because* it keeps the intra-block cross-layer terms of the Gauss-Newton matrix, and *stops helping beyond the block because* the number of samples does not support a larger unit. BRECQ's Table 1 is the whole empirical basis: at 2-bit weights, block beats layer by 1.20 points on ResNet-18 and 7.54 on MobileNetV2, stage is between, and net-wise is the worst of the four by a wide margin [BRECQ, Table 1 p.6]. The paper's reading is a bias/variance trade: layer-wise ignores dependency but acts as a regularizer, net-wise models everything and overfits 1024 samples [BRECQ, p.4]. No held-out reconstruction-loss curves are shown to support the overfitting explanation directly, and the claim that off-diagonal Hessian mass concentrates within blocks is never measured [BRECQ, Sec. 5 and Sec. 7 notes].

*What the Fisher weight contributes is unknown.* The paper never reports block reconstruction with plain MSE against Fisher-weighted [BRECQ, Sec. 7 note]. Since LLM block-wise methods dropped the weight and still work, the block unit is at least sufficient on its own; whether the Fisher weight would help on LLMs is not answered by anything in the notes. GuidedQuant uses an end-loss-derived weighting inside a layer-wise objective and discusses BRECQ as the block-level alternative without comparing [GuidedQuant, D.11 p.24].

### 5.3 Learning quantizer parameters instead of rounding

*Works because* the search space is tiny, so 128 sequences constrain it well, and because the objective is the block output, so the parameters trade error between layers. OmniQuant's own diagnostic: LWC reduces the weight-space $\ell_1$ error by only 5-30% but the last-block output error by 30-60% [OmniQuant, Table A13 p.18]. The output objective buys output fidelity largely independently of weight error.

*The gains are concentrated where the grid is the problem.* On LLaMA weight-only, removing LET costs 0.03 PPL, so LLaMA weight-only OmniQuant is LWC alone, i.e. a learned per-channel (or per-group) clipping range with nearest rounding [OmniQuant, Table A3 p.15]. FragCal's "RTN-opt" (a scale-search initialization with zero iterations) reaches a six-model mean of 0.386 at W2G128 against OmniQuant's 0.388, GPTQ's 0.306 and AWQ's 0.308 [FragCal, Table 2 p.5]. **(Inference)** At 2 bits with group size 128 a good grid alone reproduces OmniQuant-LWC's average accuracy in that benchmark; what separates the stronger iterative methods (SignRound V2 at 0.536, AQLM at 0.596) is something other than the clipping range. FragCal's OmniQuant is LWC-only at 20 epochs and its SignRound is a later implementation, so this is a statement about those configurations [FragCal, Table 1, "Hidden assumptions"].

*Fails* in four documented ways.
- **No weight movement means no compensation.** Weights are never adjusted, and the combination with GPTQ-style compensation is not explored [OmniQuant, limitations note].
- **Absolute thresholds go stale.** Inside the same pipeline PACT and LSQ are worse than MinMax at W4A4 (18.25 and 15.03 against 14.49; LWC 11.26) [OmniQuant, Table A14 p.20].
- **Scaling cannot remove what it cannot represent.** Without any prefix, block-wise fine-tuning recovers Llama-2-7B at W4A4KV4 with static activation quantization only from 333.52 to 17.63 PPL, against 6.01 with a two-token prefix [PrefixQuant, Table 9 p.13]. Token-wise outliers are outside the per-channel transformation family, and block reconstruction cannot absorb them.
- **Model-specific collapses.** OPT-66B at W2A16g128: OmniQuant 30.84 against AWQ 14.54 on WikiText2 (PTB 139.17 against 19.33) [OmniQuant, Tables A20-A22]; not discussed in the paper. On LLaMA-2-70B at W4A4, GPTAQ's table quotes OmniQuant at 41.1 PPL against 3.71 for QuaRot+GPTQ [GPTQv2, Tables 1-2]; these are numbers quoted by a competing paper.

### 5.4 Two-stream and asymmetric objectives

*Works because* the student is trained on the input distribution it will see, and the target stays anchored to the FP trajectory so drift is pulled back and not merely tolerated. AdaRound's only quantitative evidence on cross-layer error is this step: +1.81 points from the asymmetric input, +0.23 more from including ReLU [AdaRound, Table 4 p.7]. For GPTAQ the gain grows monotonically as bits fall (Section 6.3).

*The two terms do different jobs.* On LLaMA3-8B W4A4, the asymmetric term alone gives *worse* perplexity than GPTQ (7.97 against 7.80) but *better* zero-shot accuracy (69.0 against 67.1); both together give 7.36 / 69.6 [GPTQv2, Table 5 p.8]. The paper does not explain the disagreement between metrics.

*Carry mode does not correct drift at all.* GPTQ's target is $W\hat X$: the layer reproduces its own FP weights on a perturbed input [GPTQ, note on Eq. 1]. AQLM's block step is the block-level version of the same thing: each block is trained to reproduce the FP block's response to quantized-prefix activations and is not asked to pull activations back [AQLM, "Mechanism 2"]. GPTAQ's Fig. 2 is described as showing per-channel input error growing with depth under GPTQ; the plotted values did not extract [GPTQv2, Fig. 2 note].

*Where the asymmetric choice has not been tested.* OmniQuant states its two-stream design only in pseudocode and does not ablate it against same-input reconstruction [OmniQuant, cross-layer note]. BRECQ and PrefixQuant do not state the input source. So for block-wise gradient methods on LLMs there is no ablation of input mode anywhere in the notes.

*A counterexample.* LLM-FP4 reports that parallel calibration on FP inputs "yields better results than its sequential counterparts" and that enlarging the reconstruction unit does not help or hurts, both without numbers [LLM-FP4, App. F pp.12-13]. That method searches roughly two scalars and a format per tensor with 32 calibration samples; the note's reading, labelled as the note-taker's, is that with so few free parameters there is nothing to compensate with, and sequential inputs only add noise.

### 5.5 End-to-end objectives

*Work because* they are the only objective that sees the task. *Fail* by overfitting or by being expensive. LLM-QAT trained on WikiText drives WikiText2 perplexity to 5.5, about half the FP value of 10.7, while C4 perplexity and zero-shot accuracy get worse [LLM-QAT-verified, Table 3 p.8]. AQLM's end-to-end stage is worth 0.45 PPL on 7B at 2 bits (6.59 to 6.14) and 0.08 at 3 bits, and its paper calls the block-wise stage "agnostic of the actual task" [AQLM, App. A, p.8]. After end-to-end tuning, AQLM and QuIP# are within 0.08 PPL everywhere [AQLM, Table 4 p.9], and after PV-Tuning the advantage of a better layer-wise objective mostly disappears at 3 bits (5.53 against 5.50) and narrows at 2 bits (6.78 against 6.53) [GuidedQuant, Table 15 p.23]. **(Inference)** Once an end-to-end stage is affordable, the local objective mostly determines the initialization.

---

## 6. Empirical evidence compared across papers

Unless stated otherwise, numbers in different rows of a table come from different papers with different calibration sets, grids, group sizes, and evaluation code. They are placed side by side to show orders of magnitude and trends, not rankings.

### 6.1 The approximation ladder on a CNN

ResNet18, 4-bit weights, FP activations, per-layer symmetric grid, ImageNet top-1; FP baseline 69.68. All from one paper, so the rows are like-for-like.

| Step | First layer only | All layers | Source |
|---|---|---|---|
| Nearest | 52.29 | 23.99 | [AdaRound, Table 2 p.6] |
| Task-loss Hessian QUBO (cross-entropy method) | 68.62 ± 0.17 | N/A | [AdaRound, Table 2] |
| Local MSE QUBO | 69.39 ± 0.04 | 65.83 ± 0.14 | [AdaRound, Table 2] |
| Continuous relaxation | 69.58 ± 0.03 | 66.56 ± 0.12 | [AdaRound, Table 2] |
| + asymmetric input | | 68.37 ± 0.07 | [AdaRound, Table 4 p.7] |
| + ReLU inside the loss | | 68.60 ± 0.09 | [AdaRound, Table 4] |
| STE on the same final objective | | 66.63 ± 0.06 | [AdaRound, Table 5 p.7] |
| Empirical bias correction | | 38.87 | [AdaRound, Table 8 p.8] |

The grid interacts with rounding: with a MinMax grid nearest gives 0.23 and AdaRound 61.96; with the weight-MSE grid 23.99 and 68.60; with an output-MSE grid 42.89 and 68.62 [AdaRound, Table 6 p.7; row labels were garbled in extraction and are ordered as the text describes]. Learned rounding rescues a poor grid to a large extent, and a better grid gives it almost nothing extra once it is reasonable.

### 6.2 Granularity and bit-width on CNNs

Reconstruction unit at 2-bit weights, FP activations (one paper, like-for-like):

| Model | Layer | Block | Stage | Net | Source |
|---|---|---|---|---|---|
| ResNet-18 | 65.19 | 66.39 | 66.01 | 54.15 | [BRECQ, Table 1 p.6] |
| MobileNetV2 | 52.13 | 59.67 | 54.23 | 40.76 | [BRECQ, Table 1 p.6] |

Layer-wise learned rounding against block-wise, weight-only. The two halves of this table are **not** comparable with each other: BRECQ keeps first and last layers at 8 bits and its FP baselines differ (71.08 / 77.00) from OBC's (69.76 / 76.13); OBC uses asymmetric per-channel grids on all layers.

| Source table | Method | RN18 4b | RN18 3b | RN18 2b | RN50 4b | RN50 3b | RN50 2b |
|---|---|---|---|---|---|---|---|
| [BRECQ, Table 2 p.7] | AdaRound (3b, 2b are BRECQ's re-runs) | 68.71 | 68.07 | 55.96 | 75.23 | 73.42 | 47.95 |
| [BRECQ, Table 2 p.7] | BRECQ | 70.70 | 69.81 | 66.30 | 76.29 | 75.61 | 72.40 |
| [OBC, Table 4 p.9] | AdaRound | 69.34 | 68.37 | 63.37 | 75.84 | 75.14 | 71.58 |
| [OBC, Table 4 p.9] | BRECQ | 69.37 | 68.47 | 64.70 | 75.88 | 75.32 | 72.41 |
| [OBC, Table 4 p.9] | OBQ (independent, FP inputs) | 69.56 | 68.69 | 64.04 | 75.72 | 75.24 | 70.71 |
| [OBC, Table 10 p.18] | OBQ sequential | 69.56 | 68.68 | 64.93 | | | |

Readings. At 4 and 3 bits, a layer-wise method calibrated independently on FP inputs matches block-wise sequential reconstruction. At 2 bits the block-wise method leads on ResNet50, and making OBQ sequential recovers the ResNet18 gap while leaving 4 and 3 bits unchanged [OBC, Table 10]. Cross-layer handling is a 2-bit phenomenon in these data. GPTQ's CNN table agrees at the top end: on par with AdaRound, BRECQ and OBQ at 4 bits, slightly behind at 3 bits [GPTQ, Table 1 p.7].

### 6.3 LLM weight-only quantization at 2, 3 and 4 bits

LLaMA-2-7B, WikiText2 perplexity, FP16 5.47. Rows from different papers differ in calibration set, grid symmetry, clipping, rotation and group size, as marked.

| Setting | Method | W4 | W3 | W2 | Source |
|---|---|---|---|---|---|
| per-channel, no rotation | GPTQ | 5.83 | 8.37 | 7.7e3 | [OmniQuant, Table 1 p.7] |
| per-channel, no rotation | OmniQuant (LWC only) | 5.74 | 6.58 | 37.37 | [OmniQuant, Table 1 p.7] |
| per-channel, QuaRot rotation | QuaRot + RTN | 6.76 | 146 | 9.7e3 | [GPTQv2, Table 7 p.16] |
| per-channel, QuaRot rotation | QuaRot + GPTQ | 5.60 | 6.08 | 20.7 | [GPTQv2, Table 7 p.16] |
| per-channel, QuaRot rotation | QuaRot + GPTAQ | 5.54 | 5.86 | 9.02 | [GPTQv2, Table 7 p.16] |
| group 128 | GPTQ | 5.61 | 6.29 | 36.77 | [OmniQuant, Table 1 p.7] |
| group 128 | GPTQ | 5.61 | 6.29 | 60.45 | [SliMLLM, Table 12 p.20, Table 1 p.7] |
| group 128 | OmniQuant | 5.58 | 6.03 | 11.06 | [OmniQuant, Table 1 p.7] |
| group 128 | SliM-LLM (GPTQ + mixed groups) | 5.59 | 6.24 | 16.01 | [SliMLLM, Table 12, Table 1] |
| group 128 | SliM-LLM+ (OmniQuant + mixed groups) | 5.57 | 5.94 | 10.87 | [SliMLLM, Table 12, Table 2 p.7] |

Observations.

1. **4 bits does not discriminate.** With group 128, every method is within 0.04 PPL. On C4, OmniQuant ties GPTQ exactly on six of seven LLaMA models at W4A16g128 [OmniQuant, Table A19 p.23]. FragCal finds the same on downstream accuracy: six-model means at W4G128 lie between 0.627 (data-free RTN) and 0.638 against FP 0.643 [FragCal, Table 2 p.5].
2. **Block-wise learning separates at per-channel 3 bits and below**, and grouping closes most of the gap again at 3 bits.
3. **At 2 bits the baseline is not reproducible across papers.** GPTQ at W2g128 on LLaMA-2-7B is 36.77 in one paper and 60.45 in another; on LLaMA-1-7B the two are 44.01 and 152.31 [OmniQuant, Table 1; SliMLLM, Table 1]. Every "x% better than GPTQ at 2 bits" claim inherits that uncertainty. FragCal finds GPTQ and AWQ at W2G128 at or below data-free RTN on the panel mean, with all twelve model cells below its functional threshold [FragCal, Table 2 and Table 18].
4. **A closed-form asymmetric method on rotated weights beats block-wise learning on unrotated weights at 2 bits per-channel** (9.02 against 37.37). The OmniQuant row here is quoted inside GPTAQ's table [GPTQv2, Table 7], and the comparison confounds rotation, clipping search and method.
5. **Gain from the asymmetric term by bit-width** (GPTQ to GPTAQ, same paper, like-for-like): LLaMA-2-7B 5.60→5.54, 6.08→5.86, 20.7→9.02; LLaMA-3-8B 6.54→6.46, 7.59→7.25, 23.2→13.4; LLaMA-2-70B 3.41→3.40, 3.72→3.66, 5.60→5.18 [GPTQv2, Table 7 p.16]. About 1% at 4 bits, 2-12% at 3 bits, 7-56% at 2 bits by the note's arithmetic; the paper's "about 50%" at W2 holds for some models and not for LLaMA-2-13B or 70B.

Block-wise fine-tuning of all weights at low bits, Llama-3, group 128, with 4096 RedPajama sequences of 2048 tokens (a much larger budget than the rows above) [PrefixQuant, Table 12 p.14]:

| Model | Precision | EfficientQAT (as quoted) PPL / acc | PrefixQuant PPL / acc |
|---|---|---|---|
| Llama-3-8B (FP 6.14 / 72.71) | W3 | 7.34 / 70.80 | 7.17 / 72.10 |
| Llama-3-8B | W2 | 13.55 / 58.95 | 11.97 / 64.00 |
| Llama-3-70B (FP 2.85 / 80.03) | W3 | 4.89 / 75.65 | 4.79 / 77.75 |
| Llama-3-70B | W2 | 16.79 / 67.88 | 11.01 / 72.61 |

The EfficientQAT numbers are as quoted by PrefixQuant; EfficientQAT itself was not read. The comparison confounds the prefix with rotation [PrefixQuant, Sec. "2, 3 and 4 bits" note].

### 6.4 Weight-and-activation quantization

LLaMA-2-7B at W4A4, WikiText2 perplexity. Not like-for-like: Softmax output stays at 16 bits in OmniQuant's W4A4 [OmniQuant, "Hidden assumptions"]; the rotated methods use activation clipping 0.9 and MSE weight clipping [GPTQv2, Sec. 5.1 p.6].

| Method | PPL | Source |
|---|---|---|
| SmoothQuant | 83.12 | [OmniQuant, Table A23 p.25] |
| OmniQuant (LWC + LET, block-wise) | 14.26 | [OmniQuant, Table A23 p.25] |
| QuaRot + RTN | 7.98 | [GPTQv2, Table 1 p.6] |
| QuaRot + GPTQ | 6.00 | [GPTQv2, Table 1 p.6] |
| QuaRot + GPTAQ | 5.86 | [GPTQv2, Table 1 p.6] |
| SpinQuant + GPTQ / + GPTAQ | 5.90 / 5.85 | [GPTQv2, Table 2 p.7] |

A learned per-channel scaling inside a block objective does not approach what a fixed rotation followed by nearest rounding achieves. The survey's collated table says the same for Llama-3-8B, where scaling-only methods including OmniQuant are listed at $10^2$ to $10^3$ PPL against single digits for rotation and learned-transform methods; the note warns that column alignment in that table should be re-verified [QuantizationSurvey, Table 4 p.52]. The Atom note makes the parallel point that a purely local method with a better format beats OmniQuant by a wide margin at W4A4 and W3A3, as the note-taker's own reading of that paper's tables [Atom-verified, cross-layer section]. **(Inference)** At W4A4 the representation dominates the optimizer.

The asymmetric term matters most where the baseline is fragile: LLaMA-3-70B W4A4 goes from 9.44 (QuaRot+GPTQ) to 6.93 (GPTAQ); at W2A4 the five models go 102→17.9, 444→39.1, 32.6→11.2, 15.5→8.57, 6.68→5.64 [GPTQv2, Table 1 p.6]. Part of the headline gain is the activation-first ordering: on LLaMA-3-8B, GPTAQ is 7.68 with weights-first and 7.36 with activations-first, while GPTQ is 7.80 and 7.78 [GPTQv2, Table 6 p.9].

OmniQuant's component ablation at W4A4 (average PPL / average accuracy on LLaMA-7B): SmoothQuant 28.78 / 38.41; LET 16.97 / 48.83; LET + grid-searched clipping 15.82 / 49.59; SmoothQuant + LWC 15.80 / 50.15; LET + LWC 12.87 / 52.65 [OmniQuant, Table A2 p.14]. Joint optimization of the two parameter sets beats alternating at equal epochs (12.87 against 13.51-13.56) and is matched by alternating with doubled epochs (12.80) [OmniQuant, Table A8 p.16].

### 6.5 What block tuning is worth

| Setting | Before | After | Source |
|---|---|---|---|
| AQLM, LLaMA-2-7B, 2.02 bits, Wiki2 / C4, no tuning → full block tuning | 8.18 / 10.59 | 6.93 / 8.84 | [AQLM, Table 7 p.15] |
| same, tuning RMSNorm only | 8.18 / 10.59 | 8.31 / 10.46 | [AQLM, Table 7] |
| same, tuning AQ parameters only | 8.18 / 10.59 | 6.92 / 8.85 | [AQLM, Table 7] |
| AQLM, 7B 2 bits, block-wise → + end-to-end KL | 6.59 | 6.14 | [AQLM, p.8] |
| AQLM, 7B 3 bits, block-wise → + end-to-end KL | 5.46 | 5.38 | [AQLM, p.8] |
| PrefixQuant-O2, Llama-3-8B, W4A8KV4 / W4A4KV4, 0 → 20 epochs | 6.90 / 7.93 | 6.63 / 7.42 | [PrefixQuant, Table 8 p.13] |
| OmniQuant, LLaMA-7B W3A16, 0 → 20 epochs | 24.04 | 6.49 | [OmniQuant, Table A9 p.16] |
| OmniQuant, LLaMA-7B W2A16, 0 → 40 → 80 epochs | 1.1e5 | 15.47 → 14.77 | [OmniQuant, Table A9] |
| GPTQ + block tuning of scales, 7B, 2.14 bits (untuned number not given) | | 16.77 / 17.53 | [AQLM, Table 16 p.20] |

Two points. First, AQLM without block tuning (8.18) is level with QuIP# without global tuning (8.22), so AQLM's block-wise margin at 7B 2 bits comes from the tuning stage and not from the representation; this is the note's reading of Tables 1 and 7 [AQLM, "Findings buried in appendices" 1]. Second, AQLM reports three different numbers for nominally the same 7B 2.02-bit configuration (6.59, 6.93, 6.64) without explanation [AQLM, "Internal inconsistencies"], so sub-0.3 PPL differences involving that configuration are not interpretable.

### 6.6 Calibration-set sensitivity of reconstruction methods

| Method | Setting | Evidence | Source |
|---|---|---|---|
| AdaRound | RN18 W4 | within 2% of FP with 256 images; < 0.2% average loss with out-of-domain images; plot values not extracted | [AdaRound, Fig. 4 p.8] |
| BRECQ | RN18 W4, 64 → 1024 images | 70.4 → 70.7 | [BRECQ, Fig. 3 p.14] |
| BRECQ | RN18 W2, 64 → 1024 images | 61.11 → 66.39, still rising (+0.74 at the last doubling) | [BRECQ, Fig. 3 p.14] |
| OmniQuant | LLaMA-7B W3A16, 16 → 256 samples | 6.47 → 6.46, flat | [OmniQuant, Table A11 p.17] |
| OmniQuant | LLaMA-7B W4A4, 16 / 32 / 64 / 128 / 256 samples | 11.56 / 11.48 / 11.40 / 11.23 / 11.41, non-monotone | [OmniQuant, Table A11] |
| OmniQuant | LLaMA-7B W4A4, calibrate on WikiText2 vs C4, test on WikiText2 | 11.23 vs 12.17 | [OmniQuant, Table A10 p.17] |
| AQLM | LLaMA-2-7B 2.3 bits, 128 → 4096 sequences | 6.994 (SD 0.127) → 6.267 (SD 0.005) | [AQLM, Table 8 p.16] |
| PrefixQuant | Llama-3-8B W4A4KV4, 256 → 1024 sequences of 1024 | 7.46 → 7.41 | [PrefixQuant, Table 7 p.13] |
| PrefixQuant | same, fixed tokens, 256×2048 / 512×1024 / 1024×512 | 7.65 / 7.42 / 7.65 | [PrefixQuant, Table 7] |
| GPTAQ, GPTQ, SliM-LLM | any | no calibration ablation in the paper | [GPTQv2; GPTQ; SliMLLM, calibration sections] |

The series assignment in BRECQ's Fig. 3 follows the legend order because the plot was not seen [BRECQ, Sec. 5]. AQLM asserts that GPTQ saturates at about 256 sequences while AQLM and QuIP# keep improving, with no table [AQLM, Sec. 4.3 p.8].

The common pattern is that the amount of calibration data matters at 2 bits and barely at 4, for CNNs and LLMs alike. FragCal gives the only controlled statement about *composition*: replacing a generic Pile calibration set by one supplemented with task-format documents changes ten-task mean accuracy as follows [FragCal, Table 4 p.6].

| Method | Class in the paper | W2G128 | W3G128 | W4G128 |
|---|---|---|---|---|
| RTN-opt | single-pass | −0.05 pp | −0.02 | −0.02 |
| AWQ | single-pass | +0.02 | −0.04 | −0.03 |
| GPTQ | single-pass | −0.44 | +0.23 | −0.07 |
| OmniQuant (LWC only) | iterative | +1.78 (n=5) | −0.05 | −0.08 |
| SignRound V2 | iterative | +1.83 | +0.36 | +0.01 |
| AQLM | iterative | +0.73 | n/a | n/a |

The paper's own caveats apply: at W2 the single-pass baselines are collapsed, so the class contrast is confounded with baseline accuracy; effective sample counts are not matched across methods; and at 70B GPTQ, once functional, responds more than SignRound V2 in percentage points (+2.33 against +0.86) [FragCal, App. A p.15, Table 5 p.6]. The paper establishes no 3-bit class advantage [FragCal, App. B Table 17].

### 6.7 Local loss against downstream quality

| Observation | Source |
|---|---|
| Changing calibration data lowers SignRound V2's fixed-reference block MSE by 5.12% with +1.83 pp accuracy, but raises AQLM's by 5.76% with +0.73 pp and AWQ's by 7.80% with −0.04 pp; sign mismatches in 2/6 to 5/6 models per method | [FragCal, Table 8 p.9] |
| A second optimization pass reaches about $10^{-4}$ of the first-pass loss; 15 of 20 cells lose accuracy, median −0.26 pp | [FragCal, Table 35 p.29] |
| An optimizer variant lowers calibration loss by 6.3-29.7%; accuracy changes −0.69 to +0.57 pp | [FragCal, Table 34 p.29] |
| GPTQ's own Hessian-weighted loss drops about 75% under the new calibration set while its fixed-reference MSE rises and accuracy barely moves | [FragCal, Table 28 p.26] |
| Proxy loss ranks LDLQ ≈ greedy at 2 bits, yet greedy collapses end-to-end (4817 PPL on OPT-30b against 71.7) | [2307.13304-quip, Table 14 and note] |
| Asymmetric term alone: worse PPL, better zero-shot accuracy than GPTQ | [GPTQv2, Table 5 p.8] |
| Block-wise fine-tuning improves PPL but lowers average accuracy for Llama-2-7B and Llama-2-13B at W4A4KV4 (67.06 → 66.74, 66.84 → 66.37, 70.45 → 70.05) | [PrefixQuant, Table 14 p.17] |
| Adding hidden-state matching to logit distillation: zero-shot average 63.1 → 34.9, C4 PPL 7.7 → 22.3 | [LLM-QAT-verified, Table 5 p.9] |
| End-to-end KL tuning on 70B at 2 bits: PPL 3.94 → 3.83, average accuracy 68.75 → 68.20 | [AQLM, Tables 1 and 4] |

FragCal's MSE row for SignRound V2 uses one seed against four-seed accuracy means, and the second-pass experiment starts from an already quantized checkpoint so the target changes [FragCal, note caveats]. LLM-QAT does not give the loss weights for the extra distillation terms, so a mis-scaled loss cannot be ruled out [LLM-QAT-verified, cross-layer note].

---

## 7. Computational and memory cost

Reported quantization cost. Hardware differs across rows.

| Method | Model | Cost | Source |
|---|---|---|---|
| AdaRound | ResNet18 | 10 min, one GTX 1080 Ti | [AdaRound, p.6] |
| BRECQ | ResNet18 | within 20 min, one GTX 1080 Ti; 0.4 GPU h at W4A4 | [BRECQ, p.6, Table 4] |
| AdaRound / BRECQ / OBQ / AdaQuant / BitSplit | ResNet50 to 4 bits, one RTX 3090 | 55 / 53 / 65 / 17 / 124 min | [OBC, Table 6] |
| GPTQ | small CNNs | under 1 min, against about 1 h for the reconstruction methods | [GPTQ, p.6] |
| GPTQ | OPT-175B | 4.2 h, one A100-80G | [GPTQ, Table 2] |
| GPTQ → GPTAQ | 7B/8B; 13B; 70B, one A100 | 0.2 → 0.3 h; 0.4 → 0.5 h; 1.8 → 2.7 h | [GPTQv2, Table 2 p.7] |
| OmniQuant weight-only | LLaMA-7B / 13B / 30B / 65B, one A100-80G, 20 epochs | 1.1 / 2.2 / 4.5 / 8.9 h | [OmniQuant, Table A12 p.17] |
| OmniQuant weight-activation | same | 1.6 / 3.3 / 7.3 / 14.4 h | [OmniQuant, Table A12] |
| PrefixQuant block fine-tuning (20 epochs) | Llama-3-8B / 70B, one A100-80G | 2.2 h / 17 h | [PrefixQuant, Table 6 p.12] |
| SpinQuant rotation learning (as reported by GPTAQ) | 7B-13B / 70B | 3.3-4.0 h / 28 h | [GPTQv2, Table 2] |
| AQLM layer + block stage | 7B / 70B | about 1 day on one A100 / 10-14 days on one GPU | [AQLM, App. D p.14] |
| AQLM end-to-end stage | 7B / 70B | 3-6 h on four A100 / 1-2 days on 8 A100 | [AQLM, p.14] |
| LLM-QAT | LLaMA-7B | 100k samples, 90 h as quoted by OmniQuant; LLM-QAT itself reports no wall-clock | [OmniQuant, Fig. 1(a); LLM-QAT-verified, compute section] |
| FragCal's runs, W2G128, 7B, one Intel Max 1550 tile | RTN-opt / AWQ / GPTQ / OmniQuant / SignRound V2 / AQLM | about 5 min / 20 min / 45 min / 35 min / 35 min / 6-24 h | [FragCal, App. F.4 p.23] |

OmniQuant states it is about 5x slower than GPTQ [OmniQuant, p.17]. FragCal's stack has LWC-only OmniQuant *faster* than GPTQ (35 against 45 minutes) [FragCal, App. F.4], on different hardware with the GPTQ Cholesky offloaded to CPU [FragCal, "Hidden assumptions"]. The "5x" is therefore implementation- and configuration-dependent.

**Scaling (inference, from the algorithm descriptions).** Closed-form layer methods cost a Hessian accumulation, $O(n\,d_{in}^2)$, plus a solve that GPTQ gives as $O(\max\{d_{out}d_{in}^2,d_{in}^3\})$ per layer [GPTQ, p.4]. Gradient block methods cost (epochs × samples) forward-backward passes through one block: for OmniQuant's default that is 20 × 128 = 2560 steps per block at batch 1 and 2048 tokens, independent of the number of trainable parameters to first order; for BRECQ it is 20,000 steps at batch 32 over 1024 images, i.e. 625 passes over the calibration set per block [BRECQ, Sec. 8 note]. The cost of a block method is therefore set by the data budget and epoch count, which is why 2-bit runs, which need more epochs and more data (Sections 6.5, 6.6), are disproportionately expensive.

**Memory.** Block methods need one block and its activations for backpropagation, plus the stored calibration streams. Two-stream methods store two streams. GPTAQ quantifies its overhead: an extra $d_{in}\times d_{in}$ matrix $P$ per layer (down_proj on LLaMA-2-7B: 0.48 → 0.70 GB of calibration memory), and about 12 GB to hold the FP inputs of one block on LLaMA-2-7B, which can be offloaded to CPU [GPTQv2, App. C Tables 8-9 pp.16-17]. The time overhead per layer is under 10% for $d_{in}<4096$ and 30-40% beyond [GPTQv2, Sec. 5.6]. BRECQ adds a labelled backward pass through the FP network for the Fisher weights, whose cost is not reported [BRECQ, Sec. 8]. OmniQuant, PrefixQuant and SliM-LLM report no memory figures for the optimization itself.

---

## 8. Hidden assumptions and implementation tricks

**The grid is fixed before the rounding is learned.** AdaRound sets $\Delta$ by weight MSE under nearest rounding and declares joint optimization of step and rounding non-trivial, because changing the step changes the QUBO [AdaRound, p.6, p.7]. BRECQ does not say how the weight step is initialized, nor whether reported accuracies use per-channel or per-layer steps [BRECQ, "Hidden assumptions"]. OmniQuant takes the opposite route: learn the grid, never the rounding.

**Convergence assumptions are used twice and never checked.** Zero gradient to drop the first-order term, and zero output-gradient for Gauss-Newton [AdaRound, p.2-3; BRECQ, p.3].

**BRECQ is not label-free.** The Fisher weight needs a task loss and a backward pass on calibration data; how the loss is obtained for the distilled-data and detection runs is not specified [BRECQ, "Hidden assumptions"].

**First and last layers.** BRECQ's headline tables keep them at 8 bits; its appendix shows this is worth little at 4 bits and 1.4 to 4 points at 2 bits [BRECQ, Table 6 p.13; row labels inferred by the note-taker and marked unverified]. AdaRound quantizes them [AdaRound, p.8].

**Initialization carries prior methods inside.** OmniQuant initializes scaling from SmoothQuant and shifting from Outlier Suppression+; identity initialization costs up to 0.77 average PPL at W4A4 [OmniQuant, Table A6 p.15]. Before any training the method is at 24.04 (W3A16) and 33.93 (W4A4) [OmniQuant, Table A9, epoch 0].

**"W4A4" is not always 4-bit everywhere.** OmniQuant keeps the Softmax output at 16 bits; block-wise calibration can compensate 8- and 6-bit Softmax but not 4-bit (average PPL 12.87 / 12.91 / 13.20 / 18.80 for 16 / 8 / 6 / 4 bits) [OmniQuant, Table A7 p.16].

**Epoch counts drift between tables.** OmniQuant's Table 1 entries for LLaMA-1-7B match the 40-epoch row at W4A16 and the 20-epoch row at W3A16 of its own epoch ablation, and the calibration ablations match the 40-epoch values; this is the note-taker's inference from matching numbers [OmniQuant, "Hidden assumptions"].

**In-distribution headline metrics.** OmniQuant, SliM-LLM and GPTAQ's main tables calibrate on WikiText2 training text and report WikiText2 test perplexity [OmniQuant, Sec. 4.1; SliMLLM, p.6; GPTQv2, Sec. 5.3]. PrefixQuant reproduces baselines on Pile "to avoid over-fitting" and treats SpinQuant's WikiText2 number as overfit [PrefixQuant, p.6, p.11, p.14].

**Damping regularizes the asymmetric refit.** GPTAQ uses 1% damping for LLMs and 10% for ViTs "for improved generalization" [GPTQv2, p.6]. In the light of (2.2) this is ridge regularization of a regression on calibration tokens **(inference)**; the paper does not ablate it.

**Baseline asymmetries.** GPTAQ's headline GPTQ rows use weights-then-activations and GPTAQ rows the reverse [GPTQv2, footnote 2 p.6]. OmniQuant re-implements SmoothQuant and OS+ under a per-channel/per-token setting [OmniQuant, p.8]. Every 2-bit baseline and most 3-bit baselines in BRECQ are the authors' re-implementations [BRECQ, "Hidden assumptions"].

**Stacked discrete choices use the calibration set again.** In SliM-LLM the calibration data enters the proxy Hessian, the salience ranking and the KL objective of the bit allocation; the allocation search uses plain fake-quantization without compensation and is then executed with GPTQ [SliMLLM, calibration and cross-layer sections]. Its "+" variant does not say how the per-layer allocation is combined with block-wise training.

**Per-group side information is not counted.** Group-wise scales raise the true bit-rate (OmniQuant reports 4.16 and 3.15 effective bits for g128 [OmniQuant, Table A15 p.21]); SliM-LLM's per-row, per-group scales and zero points are not counted in its quoted bit-widths [SliMLLM, "Hidden assumptions"]. Gains from smaller groups at 2 bits (Section 6.3) partly reflect extra bits.

**Later implementations are not the published method.** FragCal's "SignRound V2" is AutoRound 0.12.0 with post-publication changes, including a per-group choice between two 2-bit grids, and reproduces much higher accuracy than the published version (five-task mean 64.73 against 57.88 on Llama-2-7B W2G128) [FragCal, Table 51 p.37]. Its "OmniQuant" is LWC without LET.

---

## 9. Competing explanations and contradictory evidence

**Why does layer-wise reconstruction fail at 2 bits?**
- *Cross-layer Hessian terms* [BRECQ, p.3]. Supported by the granularity table, but the Hessian off-diagonals are never measured.
- *Uncorrected input drift.* GPTAQ's account: the target itself is computed from a drifted input [GPTQv2, Sec. 4 p.3]. Supported by the bit-width trend of its gain and by OBC's sequential result. This explanation needs no change of unit.
- *The grid.* QuIP's ablations suggest that at 2 bits the range rule and incoherence processing matter more than the rounding algorithm: nearest rounding with incoherence processing reaches 12.04 on OPT-30b against 11.48 for the full method and 71.70 for GPTQ without it [2307.13304-quip, Table 2 and note]. FragCal's RTN-opt result points the same way (Section 5.3).

These are not exclusive, and no experiment in the notes varies unit, input mode and grid independently on one model.

**Is a bigger unit better?** BRECQ: block beats layer, network is worst [BRECQ, Table 1]. LLM-FP4: larger units do not help a search-only method [LLM-FP4, App. F]. AQLM: end-to-end tuning helps at 2 bits with diminishing returns at 3 [AQLM, p.8], and hurts Mistral-7B 3-bit perplexity (5.02 → 5.12) [AQLM, Table 13]. LLM-QAT: end-to-end logits work, adding intermediate hidden-state matching is destructive [LLM-QAT-verified, Table 5]. A reconciliation **(inference)**: the useful unit size grows with the data budget and with the number of free parameters that can use it. BRECQ's net-wise run had 1024 images; AQLM's end-to-end stage uses 4-16M tokens [AQLM, App. A p.13]; LLM-QAT uses 100k sequences.

**Should the student be pulled back to the FP trajectory?** AdaRound, OmniQuant and GPTAQ say yes. AQLM and GPTQ do not do it and AQLM is strong at 2 bits. LLM-FP4 says FP inputs on both sides are best for its method. LLM-QAT's hidden-state result warns that forcing intermediate activations to match can hurt when the final output is what matters. No paper in the notes compares carry against two-stream at block level.

**Do reconstruction methods overfit the calibration set?** AWQ argues GPTQ's reconstruction "may overfit the calibration set" and distort out-of-distribution behaviour [AWQ, p.2], and its note records GPTQ below RTN on a code benchmark as supporting evidence [AWQ, note on Table 8]. OmniQuant calls its calibration sensitivity marginal on the basis of a variance statistic; the note's reading of the same table is an 8% in-distribution advantage at W4A4 [OmniQuant, Table A10]. SliM-LLM+ is slightly better than OmniQuant on WikiText2 at 2 bits and worse on C4 for LLaMA-1-7B (14.99 against 12.97) and LLaMA-2-7B (18.18 against 15.02) with WikiText2 calibration [SliMLLM, Table 10 p.19, Table 2]. FragCal shows iterative methods' downstream accuracy at 2 bits depends on calibration composition by one to two points, with the gain concentrated on the task families that were supplemented (+3.86 pp on targeted against +0.20 pp on strictly non-targeted tasks for SignRound V2) [FragCal, Table 6 p.7], while an out-of-suite task, GSM8K, gets worse (0.058 → 0.048) [FragCal, Table 40]. Whether to call that overfitting or adaptation is a matter of what the deployment distribution is; the data show that the optimized parameters carry information about the calibration text at 2 bits.

**Is learned rounding or learned clipping the stronger lever for LLMs?** OmniQuant argues for a small parameter set. In FragCal's benchmark the rounding-based iterative method is far ahead of LWC-only OmniQuant at W2 (0.536 against 0.388) and slightly ahead at W3 (0.623 against 0.604) [FragCal, Table 2], under that paper's implementations. OmniQuant with LET, and OmniQuant at 40 epochs, were not in that comparison.

**PTQ against QAT.** OmniQuant claims learning a few parameters is "more beneficial than the global weight tuning utilized by QAT" on the basis of LLaMA-7B W4A4 (52.65 against 46.43 for LLM-QAT+SmoothQuant) [OmniQuant, Table 2, p.8]. LLM-QAT's own table shows it fails at A4 without SmoothQuant (37.6) [LLM-QAT-verified, Table 6], so the comparison is against a weak point of the QAT method. FPTQ reports beating LLM-QAT at W4A8, but the note finds that table internally inconsistent and says the LLaMA-13B comparison is unreliable [FPTQ-verified, Table 5 and "Internal inconsistencies"].

**Does compensation compose with learned transformations?** Applying GPTQ after FPTQ's activation equalization hurts in five of six cells [FPTQ-verified, Table 7 p.9]. SpinQuant finds that learning rotations with weight quantization in the loop and then running GPTQ is worse than learning them on activation quantization only (61.0 against 64.1) [SpinQuant, Table 3 p.8]. Both suggest that two stages which each try to absorb the same error interfere.

---

## 10. Findings buried in appendices

- **Random hypercube search loses to nearest rounding.** qbsolv 41.98 against nearest 52.29 on the first layer [AdaRound, App. A Table 10 p.11].
- **Calibration size is a 2-bit phenomenon** in BRECQ, and the 2-bit curve is unsaturated at 1024 images, so its reported 2-bit numbers are data-limited [BRECQ, App. B.2 Fig. 3].
- **Zero-shot BRECQ with distilled data** holds at 4 bits (69.32 at W4A4) but trails real data by 5.45 points at 2 bits [BRECQ, Table 4, Fig. 3].
- **All-4-bit ResNet-18 beats 2-bit with 8-bit ends** on both latency and accuracy; a bit-allocation fact that competes with the reconstruction story [BRECQ, App. B.1 p.13].
- **OmniQuant W2A16 has not converged at 40 epochs** (15.47 → 14.77 at 80) [OmniQuant, Table A9].
- **256 calibration samples are worse than 128 at W4A4** on both test sets, not discussed [OmniQuant, Table A11].
- **AWQ beats OmniQuant at W2 on OPT** on C4 for three model sizes and by a factor of two on OPT-66B, contrary to "consistently outperforms" in the text [OmniQuant, Tables A20-A22].
- **LWC alone is worse than nothing on LLaMA-13B W4A4** (5.4e3 against 1.8e3), not commented on [OmniQuant, Table A3].
- **Learned clipping at 2 bits clips little**: for W2A16g128, half the clipping scales are above 0.95 [OmniQuant, Sec. A5 p.18].
- **GPTAQ's only full 2/3/4-bit sweep is in its appendix** [GPTQv2, Table 7 p.16]; the same appendix states that weight-only quantization alone produces residual output error.
- **OBC's sequential variant needs a refit**, which is the unconstrained asymmetric solution (Section 2.4) [OBC, A.8 p.18].
- **Block tuning of GPTQ scales still leaves 16.77 PPL at 2.14 bits** on 7B [AQLM, Table 16 p.20].
- **128 calibration sequences cost AQLM 0.73 PPL and about 25 times the run-to-run standard deviation** relative to 4096 [AQLM, Table 8 p.16].
- **Fine-tuning with one prefix token is worse than no fine-tuning** for Mistral-7B at W4A4KV4 (7.08 against 6.12) [PrefixQuant, Table 9 p.13].
- **SliM-LLM's KL allocation objective beats MSE strongly on LLaMA-7B (14.58 against 21.94) and barely on LLaMA-2-7B (16.01 against 16.86)**; several other cells of that appendix table conflict with the main tables [SliMLLM, Table 6 p.15, "Anomalies" 2].
- **A second pass over an already quantized model** lowers local loss by four orders of magnitude and loses accuracy in 15 of 20 cells [FragCal, Table 35 p.29].
- **Most of SignRound V2's iteration gain arrives early**: 84-91% of the 10-to-200-iteration gain by iteration 50, on tables the paper labels "historical" [FragCal, App. J Tables 36-38].

---

## 11. Failed approaches and rejected submissions

### 11.1 Failures documented in papers that were read

| Approach | Outcome | Source |
|---|---|---|
| Off-the-shelf QUBO solver without RTN-neighbourhood initialization | worse than nearest | [AdaRound, Table 10] |
| Temperature-annealed sigmoid relaxation | lower mean, about four times the standard deviation (±0.67 against ±0.15) | [AdaRound, Table 3] |
| STE on the asymmetric layer objective | 2 points below AdaRound | [AdaRound, Table 5] |
| Empirical bias correction as the fix for rounding error | 38.87 against 68.60 | [AdaRound, Table 8] |
| Network-output reconstruction with 1024 samples | worst granularity | [BRECQ, Table 1] |
| AdaQuant at 2-bit weights | collapses even sequentially | [BRECQ, Table 2; OBC, Table 4] |
| PACT / LSQ thresholds inside an equivalent-transformation pipeline | worse than MinMax at W4A4 | [OmniQuant, Table A14] |
| LSQ or statistics-based clipping in LLM QAT | below plain MinMax; clipping starts above 10000 PPL | [LLM-QAT-verified, Table 4, p.4] |
| LET on the second FFN linear layer | skipped; authors conjecture unstable gradients from sparse features | [OmniQuant, p.6, p.15] |
| 4-bit Softmax output under block calibration | not compensated | [OmniQuant, Table A7] |
| Hidden-state distillation added to logit distillation | destructive | [LLM-QAT-verified, Table 5] |
| GPTQ compensation after logarithmic activation equalization | worse in five of six cells | [FPTQ-verified, Table 7] |
| Block-wise fine-tuning in the presence of token outliers | recovers only to 17.63 PPL | [PrefixQuant, Table 9] |
| Larger reconstruction unit, and sequential calibration, for FP-format search | no better or worse; unquantified | [LLM-FP4, App. F] |
| Gradient-learned FP format and range in PTQ | overfits, worse than MinMax | [LLM-FP4, Sec. 4.1, App. E] |
| Second optimization pass | lower loss, lower accuracy | [FragCal, Table 35] |
| Task-informed calibration for LWC on Gemma-2-9B at W2 | −5.62 pp | [FragCal, App. F.5 p.24] |

### 11.2 Rejected or withdrawn submissions (reviews only)

Everything in this subsection comes from OpenReview reviews, meta-reviews and decisions summarized in `ptq/rejected_papers/`. **The papers themselves and the author rebuttals were not read**, so nothing here judges whether the reviewers were right. Scores may be post-rebuttal values. For the second batch only the first few hundred characters of each review were read. "Later published" statements in the summaries are from memory unless marked otherwise.

| Submission | Venue, scores | Reviewers' main objections | Source |
|---|---|---|---|
| SignRound (rounding via signed gradient descent) | ICLR 2024; 5, 5, 6, 5 | no AdaRound or FlexRound comparison; no justification for sign-SGD; marginal above 7B | [rejected batch 2, row 16] |
| TesseraQ | ICLR 2025; 3, 5, 6, 6, 5 | SpinQuant reported stronger; no justification of progressive rounding over STE; one section unclear | [rejected batch 2, row 17] |
| LRQ (low-rank weight-scaling matrices) | ICLR 2024; 3, 6, 6, 6 | marginal over FlexRound (65.93 against 65.86 on Llama-2-70B); its own rank ablation shows rank barely matters, undercutting the overfitting motivation | [rejected batch 2, row 6] |
| EfficientQAT | ICLR 2025; 3, 3, 3 | block-wise then end-to-end training judged not novel; weight-only against weight-activation baselines called unfair | [rejected batch 2, row 11] |
| CDQuant (greedy coordinate descent) | ICLR 2025; 5, 5, 6 | 5-10x slower than GPTQ; marginal at W4A16; advantage mostly on smaller models | [rejected batch 2, row 1] |
| QuantEase (coordinate-descent layer-wise) | ICLR 2024; 3, 3, 5 | perplexity-only; per-channel only while baselines normally use group 128; outlier-aware variant has no latency numbers | [rejected batch 2, row 3] |
| DiscQuant (discrepancy-theory rounding) | ICLR 2025; 6, 3, 6, 3 | low-rank gradient covariance assumption; needs full-model optimization; baselines only RTN and GPTQ | [rejected batch 2, row 2] |
| Rethinking Output Alignment for 1-bit PTQ | ICLR 2026; withdrawn | analysis liked, method helps only on the last FC layer of each block, gains tiny | [rejected batch 1, item 5] |
| Null Space Optimization | ICLR 2026; 4, 6, 4, 6 | a per-channel scalar cannot represent a projection; small gains; heavy dependence on calibration data | [rejected batch 1, item 3] |
| FPTQ | ICLR 2024; 3, 3, 6 | too close to SmoothQuant, no W4A8 SmoothQuant baseline, no W4A8 kernel | [rejected batch 1, item 2] |
| LLM-QAT | ICLR 2024; 5, 5, 5, 5 | components known; no AdaRound/FlexRound/OmniQuant baselines; GPTQ row looked wrong | [rejected batch 1, item 6] |
| SliM-LLM | ICLR 2025; 5, 5, 5, 6, 6 | quantized model slower than FP16; KL divergence applied to non-distributions | [rejected batch 2, row 14] |

Points relevant to this chapter, all at review level.

- **The comparison reviewers asked for most is missing from the read literature.** SignRound was faulted for no AdaRound or FlexRound comparison; LLM-QAT for no AdaRound, FlexRound or OmniQuant baselines. The notes likewise contain no head-to-head of AdaRound-style rounding against GPTQ on an LLM.
- **LRQ's rank ablation.** The review summary flags that the method's own ablation shows rank barely matters, which, if accurate, suggests the benefit over FlexRound is not from reducing the parameter count. That bears on the argument "fewer learned parameters overfit less" used in Section 5.3; it is a single reviewer-reported datum about a paper not read.
- **The layer-error against block-error mismatch.** The withdrawn output-alignment paper's analysis, as described by reviewers, is that lower layer-wise error does not imply lower block-wise error. This agrees with the independent evidence in Section 6.7.
- **Runtime against GPTQ is the bar for layer-wise alternatives.** CDQuant was rejected mostly for being 5-10x slower for a marginal gain.
- **Rejection is a weak signal here.** The summary notes, from memory and to be verified, that SignRound became the basis of a widely used tool, that EfficientQAT, SliM-LLM and FlatQuant were later published, and that LLM-QAT appeared at ACL Findings. PrefixQuant, a read paper, uses EfficientQAT's block stage as its baseline [PrefixQuant, Table 12].

---

## 12. Open problems

1. **Input mode at block level.** No ablation in the notes compares carry against two-stream for a gradient-based block method on an LLM. OmniQuant does not ablate it; BRECQ and PrefixQuant do not state which they use. The experiment is cheap: one switch in the driver of Section 4.
2. **Asymmetric refit and generalization.** By (2.2) the asymmetric objective quantizes regression-refit weights. How far the refit moves the weights at 2 bits, and whether held-out error tracks calibration error, is unmeasured; GPTAQ reports no weight-perturbation statistics and no calibration ablation, and evaluates perplexity on the corpus it calibrates on [GPTQv2, limitations note].
3. **Greedy against joint asymmetric solution.** The per-neuron residual decomposition is not compared with the jointly optimal update [GPTQv2, limitations note].
4. **Fisher weighting on transformers.** BRECQ never isolates it; LLM block methods omit it. Its gradients are also stale with respect to upstream quantization [BRECQ, Sec. 12].
5. **Is the off-diagonal Hessian mass actually intra-block in transformers?** Not measured for CNNs in BRECQ and not measured for LLMs in any note. The residual stream couples every block to every later block, which is not the structure BRECQ's argument assumes **(inference)**.
6. **An objective that predicts downstream accuracy at 2 bits.** Local MSE, own-data Hessian-weighted loss, held-out cross-entropy and perplexity all fail to track accuracy in at least one controlled comparison (Section 6.7). The survey poses the general form: which perturbations are corrected by later computation and which persistently redirect generation, which decides "when local reconstruction objectives are sufficient and when sequence-level optimization is needed" [QuantizationSurvey, Sec. 8.1 p.61].
7. **Combining weight movement with learned quantizer parameters.** OmniQuant never moves weights; GPTQ-family methods never learn the grid against a block output. FPTQ and SpinQuant report negative interactions when stages are stacked naively. PrefixQuant trains both with separate learning rates but does not isolate the contributions.
8. **How the data budget should scale with bit-width.** PrefixQuant asserts "lower precision requires more training data" from another paper's settings and does not measure it [PrefixQuant, p.12]. AQLM and BRECQ show unsaturated curves at 2 bits. Nobody reports the curve for a fixed method across 2, 3 and 4 bits on an LLM with seed variance.
9. **Why some models collapse under block-wise learning** (OPT-66B at W2; LLaMA-2-7B much harder than LLaMA-1-7B at W2A16, 37.37 against 15.47 [OmniQuant, Table 1]; Gemma-2-9B's negative response to task-informed calibration).
10. **Reproducible 2-bit baselines.** Section 6.3 shows a factor of 1.6 to 3.5 between two papers' GPTQ numbers at the same nominal setting. Without a shared baseline, improvements below that factor are not established.
11. **AdaRound's own assumptions at transformer depth.** Whether a constant diagonal output curvature and an input-only treatment of propagated error hold for attention blocks at 2-3 bits is listed as open in the AdaRound note and is not addressed by any later note.

---

## 13. Sources

Notes actually used, with read coverage as stated in each note.

| Note | Paper | Coverage as stated in the note |
|---|---|---|
| `AdaRound.md` | Up or Down? Adaptive Rounding for PTQ (ICML 2020) | 12/12 pages from text extraction; Figures 1-4 by caption only; Table 6 row labels garbled; equations reconstructed |
| `BRECQ.md` | BRECQ (ICLR 2021) | all 16 pages of extracted text; figures by caption and surviving data labels; Table 6 row labels inferred and unverified; one code-level statement flagged [FROM MEMORY] |
| `OmniQuant.md` | OmniQuant (ICLR 2024) | all 25 pages from text extraction; plotted content of several figures not readable |
| `GPTQv2.md` | GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration (ICML 2025). The PDF title is "GPTAQ"; the note treats it as the expected paper under a renamed title, with the renaming flagged [FROM MEMORY] | all 17 pages from text extraction; Fig. 2 and Fig. 4 values not extracted; equations reconstructed |
| `FPTQ-verified.md` | FPTQ (arXiv 2023) | all 17 pages of extracted text; plots by caption only; several tables internally inconsistent |
| `SliMLLM.md` | SliM-LLM (ICML 2025) | 21 of 21 pages of extracted text; plots not read; some rows with ambiguous column alignment; several appendix tables flagged unreliable |
| `LLM-QAT-verified.md` | LLM-QAT (arXiv 2023 preprint) | all 15 pages; figures by caption; a column slip in unquoted rows of Tables 1, 2, 7 is possible. The older `LLM-QAT.md` was not used |
| `FragCal.md` | When Calibration Data Matter in Sub-4-Bit Language Model Quantization (NeurIPS 2026 footer) | 47 pages read in full from text extraction; figures as extracted axis text only; Figure 1 and 2 label pairings unconfirmed |
| `AQLM.md` | Extreme Compression of LLMs via Additive Quantization | pp.1-20 read in full; extraction warning about skipped form content; no figure data; venue flagged [FROM MEMORY] |
| `OBC.md` | Optimal Brain Compression (NeurIPS 2022) | all 20 pages from extracted text; figures by caption |
| `GPTQ.md` | GPTQ (ICLR 2023) | all 16 pages from text extraction; figures by caption |
| `PrefixQuant.md` | PrefixQuant (arXiv 2025) | all 23 pages of extracted text; figures not viewed; two table rows with missing cells |
| `LLM-FP4.md` | LLM-FP4 | all 14 pages of extracted text; figures by caption. `QServeCheck.md` is a second note on the same PDF content (filename mismatch recorded there) and was not cited separately |
| `2307.13304-quip.md` | QuIP (NeurIPS 2023) | full main text and Supplement A, B, C.1-C.8 and the start of C.9 via an HTML rendering; rest of C.9, Algorithm 5 and the proofs supplement not read |
| `QuantizationSurvey.md` | A Survey of LLM Quantization (arXiv 2026) | main text pp.1-64 in full; references skimmed; no appendix; table column alignment to be re-verified |
| `ScaleSensitivity.md` | Scale Sensitivity in Low-Bit PTQ (arXiv 2026) | all 56 pages from text extraction; most figure curves not readable. Used only for the carry / reset / paired terminology |
| `SpinQuant.md` | SpinQuant | all 24 pages from text extraction. Used for the end-to-end objective and its Table 3 |
| `AWQ.md` | AWQ | pp.1-11 in full, references skimmed, no appendix in that version; figures by caption |
| `GuidedQuant.md` | GuidedQuant | all 27 pages. Used for its post-PV-Tuning table and its remark on BRECQ |
| `Atom-verified.md` | Atom | all 14 pages. Used only for the note-taker's observation about OmniQuant at W4A4 |
| `rejected_papers/00-quick-review-summaries.md` | eight OpenReview threads | official reviews, meta-reviews and decisions read; rebuttals and papers not read |
| `rejected_papers/01-quick-review-summaries-batch2.md` | seventeen OpenReview threads | ratings, the first ~450 characters of each review's weaknesses, the first ~650 characters of each meta-review, and decisions; rebuttals and papers not read; "later published" statements from memory |

Not used as sources because no note of the paper itself exists in `ptq/papers/`: SignRound, TesseraQ, LRQ, EfficientQAT, CDQuant, QuantEase, FlexRound, QuIP#, PV-Tuning, AffineQuant, AdaQuant. Where their numbers appear above they are quoted from a table in one of the notes listed and attributed to that note.

Material this chapter needed and the notes do not contain: any measurement of AdaRound or BRECQ on an LLM; the algorithm of SignRound beyond its one-line description; an ablation of input mode for a block-wise gradient method; an ablation of the Fisher weight; held-out reconstruction-loss curves for any block-wise method.
