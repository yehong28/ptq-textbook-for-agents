# Chapter 9. Orthogonal rotations and incoherence processing

Notation used throughout (every paper's notation is translated into this). A linear layer is $y = Wx$ with $W\in\mathbb{R}^{d_{out}\times d_{in}}$; calibration inputs are the columns of $X\in\mathbb{R}^{d_{in}\times n}$; $H = XX^\top$; $Q$ is the quantizer with step $\Delta$ and $b$ bits; $\hat W = Q(W)$, $E = W-\hat W$; the layer objective is $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. Orthogonal matrices are written $R$ (generic), $U,V$ (two-sided), $\mathsf{H}_d$ (normalised Walsh–Hadamard of size $d$, to keep it apart from the proxy Hessian $H$). An input-side rotation is $\tilde W = WR$, $\tilde x = R^\top x$, so $\tilde H = R^\top HR$.

Citations are of the form [Note, Table/Figure/page]. Statements marked **[inference]** are mine and are not made by the cited papers. Flags such as [READER] and [FROM MEMORY] are carried over from the notes.

---

## 1. Motivation and the fundamental problem

A uniform quantizer is an axis-aligned object. Its step is set by the largest coordinate in a group (a row, a token, a tensor), and its error is roughly the same for every coordinate in that group. A tensor whose energy sits in a few coordinates therefore wastes almost all of its levels: the range is set by the outliers, the bulk is rounded to zero or to one or two levels.

LLMs have this structure in three places.

- **Residual-stream and FFN activations.** A few channels are large for every token ("normal" outliers), and a few tokens carry values around 1400–1600 at the input of the FFN down-projection of early layers ("massive" outliers) [DuQuant, Fig. 1, p.2; SmoothRot, Fig. 1, p.2; PrefixQuant, Fig. 2, p.2]. Activation kurtosis exceeds 200 in many layers of LLaMA-2 7B [SpinQuant, Fig. 3, p.3].
- **Weights.** Individual entries much larger than $\|W\|_F/\sqrt{d_{out}d_{in}}$ force a wide grid [2307.13304-quip, Def. 1].
- **The proxy Hessian.** If the eigenvectors of $H$ are aligned with coordinate axes, error feedback (GPTQ/LDLQ) has nothing to exploit [2307.13304-quip, Thm 4].

The layer objective itself is blind to the basis. For any orthogonal $R$,

$$\mathrm{tr}(EHE^\top)=\mathrm{tr}\big((ER)(R^\top HR)(ER)^\top\big),$$

so rotating $W$ and $X$ consistently changes nothing until a quantizer is applied. The entire subject of this chapter is the single fact that $Q$ does not commute with rotation: $Q(WR)R^\top\neq Q(W)$. Choosing $R$ chooses which lattice, in the original coordinates, the weights and activations are rounded to. The questions are then (i) what property of $R$ makes the rotated lattice a good one, (ii) where in a transformer a rotation can be inserted without changing the function and without paying for it at inference, and (iii) how the choice interacts with the other two tools that act on the same error, namely error feedback (GPTQ) and range selection (clipping).

The short version of the evidence assembled below: rotation is what makes 4-bit activations possible at all; it is not sufficient below 4 bits without error feedback; the benefit comes mainly from the range (crest-factor) side and not from the error-feedback factor $\mathrm{tr}(D)$ that the original theory emphasised; and the results reported for one and the same method differ across papers by more than the gaps between methods.

---

## 2. Mathematics from first principles

### 2.1 Crest factor and the error of a uniform quantizer

Take a group of $N$ real numbers $v$ (a weight row, a weight matrix, one token's activation vector) quantized with a symmetric uniform grid whose range is set by the maximum, $\Delta = \|v\|_\infty/(2^{b-1}-1)$. Under the usual high-resolution model the per-coordinate error variance is $\Delta^2/12$, so

$$\frac{\mathbb{E}\|v-Q(v)\|_2^2}{\|v\|_2^2}\approx\frac{N\Delta^2}{12\|v\|_2^2}=\frac{\kappa(v)^2}{12\,(2^{b-1}-1)^2},\qquad \kappa(v):=\frac{\sqrt N\,\|v\|_\infty}{\|v\|_2}\in[1,\sqrt N].$$

**[inference]** This is my derivation; it is the standard $\Delta^2/12$ argument. $\kappa$ is the crest factor. QuIP's weight incoherence (Def. 1: $|W_{ij}|\le\mu\|W\|_F/\sqrt{d_{out}d_{in}}$ [2307.13304-quip, Def. 1]; same definition in [QuaRot, Eq. 2, p.3]) is exactly $\kappa(W)\le\mu$. So the relative Frobenius error of min–max rounding is bounded by $\mu^2/(12(2^{b-1}-1)^2)$: each halving of $\mu$ is worth one bit. A one-hot vector has $\kappa=\sqrt N$; at $b=4$, $N=4096$ the model predicts a signal-to-noise ratio of $12\cdot 49/4096<1$. A flat $\pm1$ vector has $\kappa=1$.

The model breaks down at 2 bits (three or four levels are not "high resolution") and says nothing about clipping, which trades overload error for a smaller $\Delta$. Both caveats matter later.

### 2.2 Why a random rotation lowers the crest factor

Let $u\in\mathbb{R}^d$ be a fixed unit vector.

*Haar rotation.* If $R$ is Haar-distributed, $R^\top u$ is uniform on the sphere and each coordinate is sub-Gaussian with variance proxy $1/d$: $\Pr(|(R^\top u)_i|>t)\le 2e^{-dt^2/2}$. A union bound gives, with probability at least $1-\delta$,

$$\|R^\top u\|_\infty\le\sqrt{\frac{2\log(2d/\delta)}{d}},\qquad\text{i.e.}\quad\kappa(R^\top u)\le\sqrt{2\log(2d/\delta)}.$$

*Randomised Hadamard.* Let $R^\top=\mathsf{H}_d\,\mathrm{diag}(s)$ with $s\in\{\pm1\}^d$ uniform. Then $(R^\top u)_i=d^{-1/2}\sum_j(\pm1)s_ju_j$ is a Rademacher sum with $\sum_j(u_j/\sqrt d)^2=1/d$, and Hoeffding gives the same tail $2e^{-dt^2/2}$ and the same bound on $\kappa$.

**[inference]** These two derivations are mine (textbook concentration). The notes record only the statement of the result QuIP actually uses: Kronecker products of $k$ random orthogonal factors give $\mu_W=\tilde O(1)$ and $\mu_H=\tilde O(1)$ with high probability, with $k=2$ in practice and cost $O(n(p+q))$ per multiply for $n=pq$ [2307.13304-quip, Lemma 5]. The proofs supplement of QuIP was not read [2307.13304-quip, read level].

Three consequences.

1. Whatever the input, after a random rotation the crest factor is $O(\sqrt{\log d})$ instead of up to $\sqrt d$. For Gaussian data it was already $O(\sqrt{\log d})$, so rotation helps only data that is spiky in the original basis.
2. The randomised Hadamard is special on exactly the inputs that matter. If $u=e_j$ (one dominant channel), $\mathsf{H}_d\mathrm{diag}(s)e_j$ has every entry equal to $\pm1/\sqrt d$: $\kappa=1$, with no logarithm and no randomness. A Haar rotation of $e_j$ gives $\kappa\approx\sqrt{2\log d}$. **[inference]** This is a candidate explanation for the Hadamard-over-random-orthogonal gap in §6.4, which the papers leave unexplained [QuaRot, §12; SpinQuant, §4.3].
3. Rotation preserves the $\ell_2$ norm of every token: $\|R^\top x\|_2=\|x\|_2$. A token whose norm is hundreds of times the median remains so. Rotation removes channel-wise spikiness inside a token; it cannot remove token-wise outliers. **[inference]** This one-line observation is mine; it is the mechanism behind the measurements in §5.3 [PrefixQuant, p.5].

A worked check: the down-projection input of LLaMA-2 7B has width 11008 [GPTQv2, Table 9, p.17], and the massive outlier there is about 1500. Spread evenly, $1500/\sqrt{11008}\approx14.3$ **[my arithmetic]**. Two independent papers report the post-Hadamard maximum at that layer as "near 15" [PrefixQuant, Fig. 2, p.2] and "up to ~15" [SmoothRot, Fig. 1, p.2].

### 2.3 Gaussianisation

Each rotated coordinate is a weighted sum of $d$ original coordinates, so by a central-limit heuristic rotated weights and activations look Gaussian. Evidence: activation kurtosis falls from above 200 to about 3 in all layers after a random rotation [SpinQuant, Fig. 3, p.3]. This is used as an assumption by later work: ResQ's Lemma 4.1 (citing QuIP#) [ResQ, p.4], and Q-Palette, which treats post-rotation quantization as a Gaussian source-coding problem [Q-Palette, Core problem]. It is an assumption, not a theorem, in every note I used; Q-Palette's rotation is one-sided and the accuracy cost of that is not ablated [Q-Palette, p.5 and limitations].

Gaussianisation has a second use: a Gaussian has a known MSE-optimal step. The scale-sensitivity analysis computes it for a symmetric $(2^b-1)$-level grid as $s^*/\sigma=1.2240,\ 0.6508,\ 0.3534$ for $b=2,3,4$ [ScaleSensitivity, B.1.3, p.44], and shows empirically that this search-free rule becomes competitive only after Hadamard incoherence processing and only from 3 bits up (§6.5).

### 2.4 The error-feedback factor $\mathrm{tr}(D)$

Adaptive rounding with linear feedback rounds column $k$ after adding a linear function of the errors already made, $\hat W=Q(W+(W-\hat W)\grave U)$ with $\grave U$ strictly upper triangular. With $\eta$ the raw rounding error, $\hat W-W=\eta(\grave U+I)^{-1}$ and

$$\mathrm{tr}(EHE^\top)=\mathrm{tr}\big(\eta(\grave U+I)^{-1}H(\grave U+I)^{-\top}\eta^\top\big).$$

Choosing $\grave U$ from $H=(\grave U+I)D(\grave U+I)^\top$ cancels the feedback and leaves $\mathrm{tr}(\eta D\eta^\top)$ (LDLQ). For rounding to the integers without clamping, the worst case is $\frac{d_{out}}4\mathrm{tr}(D)$ and the average is $\frac{d_{out}}{12}\mathrm{tr}(D)$ for nearest rounding ($\frac{d_{out}}{6}$ for stochastic); plain rounding gives the same formulas with $\mathrm{tr}(H)$; GPTQ is LDLQ [2307.13304-quip, Thm 1, Lemma 3, Thm 6]. The same $\frac14 s^\top Ds$ bound, with per-coordinate steps $s$, is obtained from the identification of GPTQ with Babai's nearest-plane algorithm, and the expected error under a uniform prior is one third of the worst case [2507.18553-gptq-babai, Thm 4–5, App. D.2]. Both hold only without clipping.

With a common step $\Delta$ the proxy loss therefore factorises:

$$\mathrm{tr}(EHE^\top)\;\lesssim\;\underbrace{\frac{d_{out}\Delta^2}{12}}_{\text{range: }\Delta\propto\mu_W\|W\|_F/\sqrt{d_{out}d_{in}}}\times\underbrace{\mathrm{tr}(D)}_{\text{feedback}}.\tag{9.1}$$

A rotation acts on both factors, through $\mu_W$ and through $D(\tilde H)$.

*What incoherence of $H$ buys.* $H=Q_H\Lambda Q_H^\top$ is $\mu$-incoherent if $|(Q_H)_{ij}|\le\mu/\sqrt{d_{in}}$. Then $\mathrm{tr}(D)\le\frac{\mu^2}{d_{in}}\mathrm{tr}(H^{1/2})^2$, and for rank-$k$ $H$, $\mathrm{tr}(D)\le\frac{\mu^2k}{d_{in}}\mathrm{tr}(H)$ [2307.13304-quip, Lemma 2]. Without incoherence no bound in terms of the spectrum alone can separate LDLQ from plain rounding: over all matrices with the spectrum of $H$, the worst case for LDLQ equals that of nearest rounding and is attained at a diagonal $H$ [2307.13304-quip, Thm 4]. (I state Lemma 2 without proof; the proofs supplement was not read.)

*What rotation cannot change.* **[inference]** Two elementary facts frame Lemma 2. First, $D_{kk}$ is a Schur complement, so $D_{kk}\le H_{kk}$ and $\mathrm{tr}(D)\le\mathrm{tr}(H)$, with equality iff $H$ is diagonal. Second, $\grave U+I$ is unit triangular, so $\det H=\prod_kD_{kk}$, and by AM–GM

$$d_{in}\,(\det H)^{1/d_{in}}\;\le\;\mathrm{tr}(D)\;\le\;\mathrm{tr}(H).$$

Both ends are invariant under $H\mapsto R^\top HR$. So for a full-rank (damped) Hessian the feedback factor can never be pushed below the geometric-mean floor by any rotation, and the best a rotation can do is equalise the pivots $D_{kk}$. When $H$ is rank-deficient the floor is zero and Lemma 2's $\mu^2k/d_{in}$ takes over. A related statement from the notes: rotation preserves the effective rank $\mathrm{tr}(H)/\|H\|_{op}$ for fixed $X$ [ScaleSensitivity, p.50].

Combining (9.1) with Lemma 2 gives a bound of the form $\mu_W^2\mu_H^2\,\|W\|_F^2\,\mathrm{tr}(H^{1/2})^2/(d_{in}^2\,4^b)$ up to constants **[inference]**, which is the shape of QuIP's only end-to-end guarantee, $\tilde O\big(\frac{1}{d_{in}^24^b}\mathrm{tr}(H^{1/2})^2\|W\|_F^2\big)$, proved for a constrained feedback matrix found by ADMM with stochastic rounding so that no weight leaves the grid; that program is not used in practice [2307.13304-quip, Thm 7].

### 2.5 Computational invariance: where a rotation is free

Write the residual stream as $h\in\mathbb{R}^{d}$. A pre-norm block reads $h$ through $\mathrm{RMSNorm}$ and input-side matrices ($W_q,W_k,W_v,W_{up},W_{gate}$) and writes through output-side matrices ($W_o,W_{down}$). After folding the RMSNorm gain $\mathrm{diag}(\alpha)$ into the readers, the norm is $h\mapsto\sqrt d\,h/\|h\|$ and commutes with any orthogonal map: $\|R^\top h\|=\|h\|$ gives $\mathrm{RMSNorm}(R^\top h)=R^\top\mathrm{RMSNorm}(h)$ [QuaRot, Eq. 3 and the [READER] derivation, p.4]. Hence the substitution

$$\tilde h=R^\top h,\qquad \tilde W_{\text{read}}=W_{\text{read}}\,\mathrm{diag}(\alpha)\,R,\qquad \tilde W_{\text{write}}=R^\top W_{\text{write}}$$

(embeddings are writers, the LM head is a reader) leaves the network function unchanged with no runtime operation. Because skip connections tie all blocks to the same stream, a free residual rotation must be one matrix shared by the whole network [QuaRot, §2.4 and §7 [READER]; SpinQuant, §3.1; ResQ, p.7].

Three places are not covered by the residual rotation.

- **Between $W_v$ and $W_o$.** With token columns and attention matrices $A_h$ whose rows index queries, the output is $\sum_h W_o^{(h)}(W_v^{(h)}X)A_h^\top$. Attention mixes tokens on the right while the rotation mixes value channels on the left. Associativity lets a head-size rotation fuse for free: $\tilde W_v^{(h)}=R_2^\top W_v^{(h)}$, $\tilde W_o^{(h)}=W_o^{(h)}R_2$ [QuaRot, Eq. 5–8, p.5–6; SpinQuant, Fig. 5, p.5]. A full cross-head Hadamard factorises as $(I\otimes\mathsf{H}_{d_h})(\mathsf{H}_{n_h}\otimes I)$ when $n_h$ and $d_h$ are powers of two; the first factor is free, the second must be applied online over the head axis [QuaRot, Eq. 9, p.6; note the paper's typo flagged [READER]].
- **Down-projection input.** The activation $a=\sigma(W_{gate}h)\odot(W_{up}h)$ comes out of an elementwise nonlinearity, which does not commute with rotation. The rotation must be computed online, $\tilde a=\mathsf{H}a$, with $\tilde W_{down}=R^\top W_{down}\mathsf{H}^\top$ [QuaRot, §2.5, p.5].
- **Keys and queries.** RoPE sits between $W_q,W_k$ and the inner product, so the rotation is applied online after RoPE, head-wise; scores are unchanged because $(\mathsf{H}q)^\top(\mathsf{H}k)=q^\top k$ [QuaRot, Eq. 10–14, p.6].

A diagonal scaling, unlike a rotation, does commute with the elementwise product on one branch: $\sigma(W_{gate}h)\odot(\Lambda^{-1}W_{up}h)=\Lambda^{-1}[\sigma(W_{gate}h)\odot(W_{up}h)]$. This is what lets a smoothing scale at the down-projection input be absorbed into $W_{up}$ and $W_{down}$ at no cost [SmoothRot, §III, p.3].

### 2.6 Optimising a rotation: the Cayley step

To learn $R$ on the orthogonal group, take the Euclidean gradient $G=\nabla_R\mathcal{L}$, project, and retract with the Cayley transform:

$$\hat G=GR^\top-\tfrac12RR^\top GR^\top,\quad Y=\hat G-\hat G^\top,\quad R'=\big(I-\tfrac\alpha2Y\big)^{-1}\big(I+\tfrac\alpha2Y\big)R$$

[SpinQuant, Eq. 3–4, p.5–6]. With $A=\frac\alpha2Y$ skew-symmetric, $(I-A)^{-1}(I+A)$ is orthogonal because $(I+A)^\top=I-A$ and $(I-A)$ commutes with $(I+A)^{-1}$; so $R'^\top R'=I$ in exact arithmetic [SpinQuant, derivation marked "mine" in the note]. For square $R$ and the printed $G=\nabla_R\mathcal L$, the derivative at $\alpha=0$ is $YR$, a projected ascent direction if nonzero. To minimize, reverse the sign or supply a negative gradient. The released optimizer uses a negative gradient on transposed parameters and five fixed-point iterations [SpinQuant code, train_utils/optimizer.py:33–39, 158–171].

*Why the gradient is not zero.* The full-precision network is invariant to $R$, so the loss gradient can only come from the quantizers. In this chapter's notation, for one layer $f(R)=Q_w(WR)\,Q_a(R^\top x)$, a tangent direction $dR=R\Omega$ with $\Omega^\top=-\Omega$, and a straight-through estimator:

$$df=\tilde W\,\Omega\,Q_a(\tilde x)-Q_w(\tilde W)\,\Omega\,\tilde x=\tilde W\,\Omega\,\varepsilon_a-\varepsilon_w\,\Omega\,\tilde x,\qquad\varepsilon_a=Q_a(\tilde x)-\tilde x,\ \ \varepsilon_w=Q_w(\tilde W)-\tilde W.$$

**[inference]** This is my restatement of SpinQuant's App. B.1, Eq. 5; the note records that the paper does not state the straight-through assumption explicitly. The conclusions agree with the paper's: the gradient vanishes without quantization and is driven by the weight and the activation quantization errors [SpinQuant, App. B.1, p.18–19].

### 2.7 Rotating towards concentration instead of away from it

A Hadamard rotation equalises. PCA does the opposite: it packs energy into few coordinates. ResQ uses both. With an orthogonal basis $U=[U_l\ U_h]$, $U_h\in\mathbb{R}^{d\times r}$, quantize the $r$ high-energy coefficients at $b_H$ bits and the rest at $b_L$:

$$Q(x)\ \to\ Q_L(U_l^\top x)\ \text{and}\ Q_H(U_h^\top x),\qquad Q(W)\ \to\ Q_L(WU_l)\ \text{and}\ Q_H(WU_h),$$

so $\hat W\hat x=Q_L(WU_l)Q_L(U_l^\top x)+Q_H(WU_h)Q_H(U_h^\top x)$: cross terms vanish by block structure and only same-precision kernels are needed [ResQ, Eq. 2–4, p.3–4]. The basis is $U=[P_lR_l\ \ P_hR_h]$ with $P$ from PCA of the activations and $R_l,R_h$ random orthogonal inside each subspace [ResQ, Eq. 5, p.4].

The paper's optimality claim (Thm 4.2) does not follow as printed: it adds Frobenius norms of orthogonal components instead of their squares and substitutes $\|XP_l\|_F=\|X\|_F-\|XP_h\|_F$, which goes the wrong way for an upper bound [ResQ, reader's remarks on the proof]. **[inference]** The squared form is sound: if each part obeys $\mathbb{E}\|v-Q_b(v)\|^2\le c_b^2\|v\|^2$ with $c_L>c_H$, then

$$\mathbb{E}\|x-\hat x\|^2\le c_L^2\|x\|^2-(c_L^2-c_H^2)\|U_h^\top x\|^2,$$

and summed over the calibration set the bound is minimised by maximising $\mathrm{tr}(U_h^\top HU_h)$, i.e. by the top-$r$ eigenvectors of $H$ (Ky Fan). The conclusion is about a bound on activation error at one layer; nothing is shown for weight error or for the output [ResQ, reader's remarks].

---

## 3. Historical development: what each paper added

**QuIP (NeurIPS 2023).** Introduced incoherence as the property that makes error feedback provably useful, the two-sided transform $W\leftarrow UWV^\top$, $H\leftarrow VHV^\top$ with Kronecker-structured random orthogonal factors, and four details that turn out to carry much of the result: a diagonal rescale $\tilde D_i=(H_{ii}/\|W_i\|^2)^{1/4}$, a random permutation inside the fast multiply, a quantization range set from the Frobenius norm ($\rho\|W\|_F/\sqrt{d_{out}d_{in}}$ with $\rho=2.4$ for every model and bit width), and LDLQ with clamp plus optional greedy passes [2307.13304-quip, Alg. 1–3, Supp. B]. Weight-only; the transforms must be undone at inference. It was the first method in these notes to give usable 2-bit perplexity on large models (§6.3).

**QuaRot (NeurIPS 2024).** Moved rotation from "per weight matrix, undone online" to "fused into the network". One randomised Hadamard for the residual stream via computational invariance, fused head-wise Hadamards between $W_v$ and $W_o$, and online Hadamards only where fusion is impossible. Crucially the activations and the KV cache are incoherence-processed too, which gave the first W4A4KV4 result with no channels kept at higher precision [QuaRot, abstract, p.1; pp.2–3]. No incoherence bound is proved; the argument is borrowed and supported by a figure [QuaRot, §2.2].

**SpinQuant (ICLR 2025).** Observed that the random draw matters: over 100 random rotations on LLaMA-2 7B W4A4 the best beats the worst by 13 zero-shot points, and random Hadamards still vary by up to 6 [SpinQuant, §2.2, Fig. 4, p.4]. It learns the fused rotations ($R_1$ global, $R_2$ per layer) by Cayley SGD on the end-to-end cross-entropy of the activation-quantized network with weights frozen, keeps Hadamard for the online ones ($R_3,R_4$), and offers a variant with no online transform at all [SpinQuant, §3.1, Eq. 2].

**DuQuant (NeurIPS 2024).** Separated normal from massive outliers and located massive ones at the down-projection input. Replaced the data-blind Hadamard with a greedy, data-informed block-diagonal rotation, a zigzag channel permutation that evens out outlier mass across blocks, and a second rotation, all on top of a smoothing scale. No GPTQ and no backpropagation in the base variant [DuQuant, §2–3, Eq. 2–5].

**PrefixQuant (arXiv 2024; rejected at ICLR 2025, see §11).** Showed that after rotation the remaining problem is token-wise, not channel-wise, and removed it with a full-precision prefix in the KV cache that pins the outlier tokens to fixed positions [PrefixQuant, Fig. 1–2, §4.1].

**ResQ (arXiv 2024/2025).** Combined rotation with mixed precision by making the high-precision part a PCA subspace of rank $d/8$ instead of a set of channels [ResQ, §4].

**SmoothRot (arXiv 2025).** Put a SmoothQuant-style channel scale before the Hadamard at the down-projection only, where massive outliers live, at zero inference cost; honest about the gain vanishing under GPTQ and learned rotations [SmoothRot, §III, Tables IV–V].

**GPTQ-as-Babai (arXiv 2025).** Not a rotation paper, but it fixes the geometry: GPTQ is nearest-plane decoding in the unreduced basis $X\mathrm{diag}(s)$, the error bound depends on the pivot order through $D$, and a proper basis reduction (LLL) is unusable because it is scale-sensitive per output channel and incompatible with a clipped grid [2507.18553-gptq-babai, Thm 4–5, App. B]. Rotation is the cheap, shared substitute for basis reduction that the lattice view asks for **[inference]**.

**Later analyses.** GPTAQ showed that on a rotated network the asymmetric-calibration correction gains most where plain GPTQ on rotated weights is weakest [GPTQv2, Tables 1, 7]. The scale-sensitivity study showed that Hadamard preprocessing does not flatten the loss landscape in the step size; it makes different scale rules agree [ScaleSensitivity, Figs 13–14, p.8, p.45]. BAQ and Q-Palette showed that incoherence and mixed-precision allocation are substitutes [BAQ, Table 4; Q-Palette, Table 10].

Not read, and therefore not described here beyond what other notes report: QuIP#, QTIP, FlatQuant, OSTQuant, DFRot, BASE-Q, DartQuant, RotateKV. They appear only as rows in other papers' tables or in the survey.

---

## 4. Algorithms in consistent pseudocode

All in the chapter's convention ($y=Wx$; input-side rotation $\tilde W=WR$, $\tilde x=R^\top x$).

**Algorithm 9.1 — Incoherence processing around a layer-wise rounder (QuIP)** [2307.13304-quip, Alg. 1–3, Supp. B]

```
input: W (d_out x d_in), H = X X^T computed on the already-quantized prefix, bits b
H <- H + a * mean(diag H) * I                         # damping
Dt_i <- (H_ii / ||W_i||^2)^(1/4);  W <- W Dt;  H <- Dt^-1 H Dt^-1     # diagonal rescale
draw U (d_out), V (d_in): Kronecker products of 2 random orthogonal factors,
      composed with a random permutation
W <- U W V^T;   H <- V H V^T
s <- rho * ||W||_F / sqrt(d_out d_in),  rho = 2.4     # range from Frobenius norm, not max
What <- LDLQ(W / s, H) with clamp to the b-bit grid   # = GPTQ; optional greedy passes
store What, seeds of U, V, and Dt
inference:  y = U^T ( s * What ) V Dt^-1 x            # two fast transforms per matrix
```

(The note flags that the body text of QuIP's B.1 prints a square root for the rescale while Alg. 1 has the fourth root; the fourth root is what the stated minimisation gives.)

**Algorithm 9.2 — Fused rotation (QuaRot)** [QuaRot, §3 pseudocode, pp.4–7]

```
fold RMSNorm gains diag(alpha) into reader weights
R <- Hd diag(s), s random signs                      # one R for the whole model
readers (W_q, W_k, W_v, W_up, W_gate, head):  W <- W R
writers (embedding, W_o, W_down):             W <- R^T W
per layer:
   W_down <- W_down Hf^T ;  insert online  a <- Hf a  before W_down
   W_v    <- (I (x) Hdh) W_v                          # free, head-wise
   W_o    <- W_o Hfull^T ;  insert online  z <- (Hnh (x) I) z  before W_o
   insert online head-wise Hdh on queries and keys after RoPE
quantize: weights by GPTQ or RTN (per-column symmetric, MSE clip search);
          activations per-token symmetric RTN, clip 0.9;
          K,V asymmetric, group 128, clip 0.95
```

**Algorithm 9.3 — Learned rotation (SpinQuant)** [SpinQuant, §3, §4.1, §4.3.2]

```
init R1 (d x d) and per-layer R2 (dh x dh) as random Hadamard
optionally insert fixed online Hadamards R3 (Q/K) and R4 (down-proj input)   # "had"
build network with activation (and KV) quantizers ON, weights at 16 bits
repeat 100 steps on 800 WikiText-2 samples, lr 1.5 decayed linearly to 0:
    G    <- grad of cross-entropy w.r.t. R            # weights frozen
    Ghat <- G R^T - 1/2 R R^T G R^T ;  Y <- Ghat - Ghat^T
    R    <- (I - a/2 Y)^-1 (I + a/2 Y) R              # fixed-point iteration, no inverse
merge R1, R2 into the weights; quantize weights with GPTQ or RTN
```

**Algorithm 9.4 — Greedy block rotation with zigzag permutation (DuQuant)** [DuQuant, Alg. 1, p.26; §3.2; App. C]

```
greedy_rotation(Xb: n tokens x 2^n channels, Rt with uniform first row, N):
    Rhat <- I ; best <- max|Xb|
    for k = 1..N:
        c  <- channel holding the largest |entry|
        Rk <- E_c * Rt * diag(1, Q') * E_c            # E_c swaps channel c and channel 1; Q' random orthogonal
        Xb <- Xb Rk ; R <- R Rk
        if max|Xb| < best: Rhat <- R ; best <- max|Xb|
    return Rhat

per linear-layer input (statistics = mean activation over calibration samples):
    Lambda <- smoothing scale (alpha = 0.6; 0.5 with LWC)
    Rb     <- greedy_rotation on the block with the largest outlier (N = 256, block 128)
    R(1)   <- BlockDiag(Rb, ..., Rb)                  # one block rotation reused for all blocks
    P      <- zigzag: sort channels by max |.| descending, deal to blocks 1..K, K..1, ...
    R(2)   <- same construction after P
    G <- Lambda R(1) P R(2) ;  W <- W G^-T ;  x <- G^T x applied online
quantize by RTN (asymmetric; activation clip 0.9, weight clip 0.8), or learn weight clipping (LWC)
Q/K and V products: fixed Hadamard
```

($G$ is written in the paper's row convention as $X\Lambda\hat R_{(1)}P\hat R_{(2)}$; the pseudocode transposes it.)

**Algorithm 9.5 — Smoothing before rotation at the down-projection (SmoothRot)** [SmoothRot, §III–IV-A]

```
collect max|a_j| per channel at each down-proj input on the FP model (512 x 512 tokens)
s_j <- max|a_j|^alpha / max|W_down[:, j]|^(1 - alpha)
W_up   <- diag(s)^-1 W_up      # rows = output channels of the up branch
W_down <- W_down diag(s)
then Algorithm 9.2 unchanged
```

**Algorithm 9.6 — PCA subspace with in-subspace rotation (ResQ)** [ResQ, §4, App. C]

```
for U_A (one, residual stream), U_B and U_C (per layer; value outputs, post-RoPE keys):
    C <- covariance of calibration activations (512 Wikitext samples)
    P <- eigenvectors sorted by increasing eigenvalue; P_l = first d - r, P_h = last r,  r = d/8
    U <- [ P_l R_l , P_h R_h ],  R_l, R_h random orthogonal
U_D <- Hadamard at the down-proj input (random orthogonal if no Hadamard of that size)
fuse U_A, U_B, U_D^T as in Algorithm 9.2; U_C and U_D act online
weights: GPTQ, last r input coefficients at 8 bits, rest at 4 (down_proj: all 4)
activations: per-token asymmetric, 4/8 split by coefficient index; query 16-bit
```

The note records that the pooling of the eigendecomposition across layers for the shared $U_A$, and how GPTQ handles the two precisions, are not stated in the paper.

---

## 5. Why each approach works or fails

### 5.1 The benefit is on the range side

QuIP's theory is about $\mathrm{tr}(D)$. Its own measurement says that is not where the gain is: $\mathrm{tr}(D)/\mathrm{tr}(H)$ is 0.540, 0.445, 0.399, 0.384 for OPT-125m to 2.7b before incoherence processing and 0.534, 0.440, 0.393, 0.375 after [2307.13304-quip, Table 6]. Real Hessians are already far from diagonal, so a random rotation does not move the feedback factor. Meanwhile nearest rounding with incoherence processing nearly matches full QuIP at 2 bits on OPT-30b (12.04 against 11.48) while GPTQ without it gives 71.70 [2307.13304-quip, Table 2]. The component ablation points the same way: at 3 bits on OPT-350m incoherence alone (42.28) is worse than the diagonal rescale alone (32.62), and the large step comes from the Frobenius-norm range (26.36) [2307.13304-quip, Table 3]. The note's conclusion, which I adopt: the 2-bit gain must come from the weight side of (9.1), that is from $\mu_W$ and range/clamp behaviour, which Thm 1 does not cover because it assumes no clamping.

The scale-sensitivity study reaches a compatible conclusion from the other direction. Hadamard preprocessing does not reduce the local curvature of the layer loss in the step size (paired ratios span 0.8–1.4) [ScaleSensitivity, Fig. 14]; what changes is that min–max, shrink-search and the Gaussian-analytic rule land near each other. And raising the effective rank of $H$ further, by diagonal scaling or whitening before the Hadamard, makes the analytic step accurate but worsens the best achievable loss by factors of 3.63 and 20.8, because it removes the low-eigenvalue directions that error feedback uses [ScaleSensitivity, Table 9, pp.9–10]. So "more isotropic" is not monotonically better: the range factor wants Gaussian-looking weights, the feedback factor wants an anisotropic $H$.

### 5.2 Rotation and error feedback are complements, with exceptions

On LLaMA-2 with one-sided fused Hadamards, rotation alone does not survive below 4 bits: QuaRot-RTN is above 100 perplexity at 3 bits on 7B and 48.89 on 13B, and above 100 at 2 bits for all sizes; unrotated GPTQ is NaN on 7B at 3 and 2 bits; the combination gives 6.09 / 5.37 / 3.72 at 3 bits [QuaRot, Table 7, p.15]. GPTAQ's table reproduces the pattern on five models [GPTQv2, Table 7, p.16]. The lattice reading: rotation makes the grid well-conditioned for the weights, nearest-plane decoding then exploits correlations in $H$; neither substitutes for the other **[inference]**.

Exceptions the notes record:

- **Learned rotations absorb what GPTQ would fix.** Learning $R$ with weight quantization in the loop and then running GPTQ gives 61.0 zero-shot against 64.1 when $R$ is learned on the activation-quantized, 16-bit-weight network [SpinQuant, Table 3, p.8]. On LLaMA-3 70B, SpinQuant+RTN (70.1 / 4.1) beats SpinQuant+GPTQ (69.5 / 5.5) [SpinQuant, Table 5]. Unexplained in the paper.
- **Smoothing helps RTN and not GPTQ.** SmoothRot improves QuaRot-RTN on three models and is equal or slightly worse on every perplexity cell with GPTQ [SmoothRot, Tables I, IV].
- **GPTQ without rotation under activation quantization can lose to RTN**: LLaMA-2 7B 4-8-16, perplexity 20.2 against 7.9 [SpinQuant, Table 1]; unrotated W4 GPTQ on 7B 8.25 against RTN 6.99 [QuaRot, Table 7, [READER]].

### 5.3 What rotation leaves behind

- **Token-wise outliers.** After rotation the ratio of the largest token to the median at the LLaMA-2 7B down-projection input falls from 4161 to 461, not to 1 [PrefixQuant, p.5]. Two outlier tokens of 2048 account for 94.7% of the 4-bit per-token quantization error at the output of the second block [PrefixQuant, Fig. 1]. This is §2.2 consequence 3. It is why per-token dynamic activation scales are used by every rotation method in these notes, and why static per-tensor quantization fails after rotation alone (141.02 perplexity at W4A4KV4 on LLaMA-3 8B) until the outlier tokens are pinned by a prefix (7.93) [PrefixQuant, Table 5].
- **"Lower" outliers in Q and K** are unchanged by rotation (ratio 9.4 before and after for K on LLaMA-2 7B) [PrefixQuant, Fig. 10, p.18].
- **Massive outliers before the spread.** SmoothRot's premise, from its authors' earlier work, is that rotation alone can amplify 4-bit error when the outlier is extremely large [SmoothRot, §II-B, p.2]. **[inference]** A token dominated by one entry $o$ becomes, after a Hadamard, a vector whose every entry is about $\pm o/\sqrt d$ plus the token's ordinary content; with $o/\sqrt d\approx14$ and a 4-bit per-token grid the ordinary content of that token falls below one step.
- **The first token.** SpinQuant's appendix notes that the first token has large values in several channels and that rotation spreads them across all channels of that token [SpinQuant, App. C, p.20].

### 5.4 Data-informed versus random versus learned

DuQuant's rotation sends the largest channel's mass uniformly over a block of $2^n=128$ channels, reducing it by $\sqrt{128}$, whereas a full Hadamard would reduce it by $\sqrt{d}$. **[inference]** The permutation and the second rotation are what let a block-diagonal transform reach across blocks. The ablations show the structure matters more than the search: without the permutation LLaMA-2 7B is at 7.92; a random permutation already gives 6.40 against 6.28 for zigzag; four greedy steps give 6.34 against 6.28 for 256, and 1024 steps are worse (6.31) [DuQuant, Tables E15, E16, p.23]. Calibration barely enters: random-token calibration matches WikiText-2 [DuQuant, Table E18]. The same holds for SmoothRot's scale statistics (random tokens 7.75 against 7.51 with real data and 8.33 for QuaRot) [SmoothRot, Table III]. The useful information is where the outlier channels are, and that is a property of the model.

Learned rotations change something else. After learning, per-layer activation signal-to-noise improves a lot in a few layers, hardly at all in most, and gets worse in one; the authors hypothesise that the single shared residual basis is being traded between layers in favour of those that matter most to the loss [SpinQuant, App. B.2, Fig. 7c]. This is a hypothesis in the paper, not a test.

### 5.5 Concentrate-then-spend

ResQ's gain over uniform 4-bit rotation methods is real in its tables, but its own control isolates how little of it is due to PCA: against "outlier channels by $\ell_\infty$ at 8 bits plus rotations in both groups", ResQ is better by 0.1–0.2 perplexity at 4 bits and by at most 1.2 (LLaMA-3.2 3B at 3/3/3) [ResQ, Table 4]. Most of the margin comes from an eighth of the coefficients being at 8 bits, an average the note computes as 4.5 bits [ResQ, reader's computation]. The comparison with uniform 4-bit QuaRot and SpinQuant is not iso-bit.

---

## 6. Empirical evidence compared across papers

Every table below mixes numbers from different papers. Models, calibration sets, quantizer symmetry, KV treatment, clipping and group sizes differ; the settings column records what the notes state. Treat differences within a row group of the same source as evidence and differences across sources as context.

### 6.1 LLaMA-2 7B, 4-bit weights and activations, WikiText-2 perplexity (FP 5.47)

| Reported by | Method | PPL | Setting stated in the note | Source |
|---|---|---|---|---|
| QuaRot | QuaRot + RTN | 8.37 | W4A4KV4, sym., calib/eval WikiText-2 | [QuaRot, Table 9, p.16] |
| QuaRot | QuaRot + GPTQ | 6.10 | same | [QuaRot, Table 1, p.8] |
| QuaRot | QuaRot + GPTQ, group 128 | 5.93 | same, grouped | [QuaRot, Table 1, p.8] |
| SpinQuant | SpinQuant no online Hadamard + GPTQ | 9.2 | 4-4-4, asym. min–max activations | [SpinQuant, Table 1, p.7] |
| SpinQuant | SpinQuant with Hadamard + GPTQ | 5.9 | 4-4-4 | [SpinQuant, Table 1, p.7] |
| DuQuant | QuaRot + RTN / + GPTQ | 9.66 / 6.39 | DuQuant settings: asym., quantized query | [DuQuant, Table 8, p.9] |
| DuQuant | DuQuant / + LWC | 6.28 / 6.08 | same | [DuQuant, Table 1, p.7] |
| DuQuant | DuQuant / + LWC | 6.23 / 6.01 | QuaRot's settings | [DuQuant, Table F22, p.25] |
| SmoothRot | QuaRot + RTN / SmoothRot + RTN | 8.33 / 7.51 | W4A4KV4, all reproduced | [SmoothRot, Table I, p.3] |
| SmoothRot | QuaRot + GPTQ / SmoothRot + GPTQ | 6.11 / 6.11 | same | [SmoothRot, Table IV, p.4] |
| SmoothRot | SpinQuant / SmoothRot on SpinQuant's $R$ | 6.32 / 6.47 | released rotations; weight quantizer not stated | [SmoothRot, Table V, p.5] |
| ResQ | QuaRot / SpinQuant / ResQ | 6.1 / 6.0 / 5.8 | 4/4/4; ResQ has 1/8 of coefficients at 8 bits | [ResQ, Table 7, p.15] |
| PrefixQuant | QuaRot / DuQuant / SpinQuant / PQ-O1 | 6.19 / 6.20 / 5.95 / 5.93 | W4A4KV4; baselines on Pile except SpinQuant | [PrefixQuant, Table 2, p.7] |
| GPTAQ | QuaRot + RTN / + GPTQ / + GPTAQ | 7.98 / 6.00 / 5.86 | W4A4, asym. | [GPTQv2, Table 1, p.6] |
| GPTAQ | SpinQuant + GPTQ / + GPTAQ | 5.90 / 5.85 | official SpinQuant checkpoints | [GPTQv2, Table 2, p.7] |
| GuidedQuant | QuaRot / SpinQuant / SpinQuant + GQ | 6.08 / 5.95 / 5.89 | W4A4KV4 | [GuidedQuant, Table 5, p.9] |
| FOEM | SpinQuant + GPTQ / + GPTAQ / + FOEM | 6.69 / 6.66 / 6.55 | W4A4KV4, released rotations, 3-seed mean | [FirstOrderError, Table 4, p.6] |
| Survey | BASE-Q / FlatQuant / OSTQuant | 5.85 / 5.78 / 5.60 | compiled by the survey; those papers were not read; the note asks that column alignment be re-verified | [QuantizationSurvey, Table 4, p.52] |

Reading. Within a source, GPTQ on a rotated model is worth about 2 perplexity over RTN, learned rotations about 0.1–0.2 over random Hadamard with GPTQ, and GPTAQ about 0.15 over GPTQ. Across sources the same nominal configuration, SpinQuant + GPTQ at W4A4KV4, is reported at 5.9, 5.95, 6.0, 6.32 and 6.69. The cross-source spread is several times the within-source gap between methods.

### 6.2 LLaMA-3 70B, 4-bit weights and activations (FP 2.85–2.9)

| Reported by | QuaRot + RTN | QuaRot + GPTQ | SpinQuant | Other | Source |
|---|---|---|---|---|---|
| QuaRot | – | 6.66 (128G: 5.51) | – | – | [QuaRot, Table 11, p.17] |
| SpinQuant | 91.2 (4-4-16) | 20.4 | RTN 4.1, GPTQ 5.5 | – | [SpinQuant, Table 5, p.9] |
| ResQ | – | 5.7 | 6.2 | ResQ 4.1 | [ResQ, Table 1, p.6] |
| PrefixQuant | – | 6.82 | – | DuQuant 5.67, PQ-O1 4.16 | [PrefixQuant, Table 2, p.7] |
| GPTAQ | 46.6 | 9.44 | + GPTQ 6.14, + GPTAQ 5.00 | QuaRot + GPTAQ 6.93 | [GPTQv2, Tables 1–2] |
| DuQuant | – | – | – | DuQuant 4.9 | [DuQuant, Table D7, p.20] |

QuaRot + GPTQ on this one model is reported between 5.7 and 20.4. SpinQuant is better than QuaRot in SpinQuant's and GPTAQ's runs and worse in ResQ's (6.2 against 5.7, with lower zero-shot and MMLU as well) [ResQ, Table 1]. No note contains an explanation of the model's fragility; QuaRot's own paper says only that LLaMA-3 is more sensitive [QuaRot, p.16], and after rotation alone the o_proj input of LLaMA-3 70B shows a lower-outlier ratio of 70.2, which that paper does not discuss [PrefixQuant, Fig. 15b].

### 6.3 Weight-only, 2–4 bits

Fused one-sided Hadamard, LLaMA-2, per-column asymmetric (FP 5.47 / 4.88 / 3.32) [QuaRot, Table 7, p.15]; "Inf" is perplexity above 100, "NaN" a GPTQ failure:

| Method | 7B W4 / W3 / W2 | 13B W4 / W3 / W2 | 70B W4 / W3 / W2 |
|---|---|---|---|
| RTN | 6.99 / Inf / Inf | 6.32 / Inf / Inf | 4.45 / 42.11 / Inf |
| GPTQ | 8.25 / NaN / NaN | 5.65 / 9.51 / Inf | 3.87 / 5.91 / 25.30 |
| QuaRot + RTN | 6.76 / Inf / Inf | 5.48 / 48.89 / Inf | 3.66 / 5.25 / Inf |
| QuaRot + GPTQ | 5.60 / 6.09 / 22.07 | 5.00 / 5.37 / 10.41 | 3.41 / 3.72 / 5.60 |

GPTAQ on the same base improves the 2-bit column to 9.02 / 7.72 / 5.18 [GPTQv2, Table 7, p.16].

Two-sided QuIP, OPT-30b, WikiText-2 (FP 9.56) [2307.13304-quip, Table 2]:

| | 4b | 3b | 2b |
|---|---|---|---|
| GPTQ | 9.59 | 10.32 | 71.70 |
| Nearest | 10.77 | 1564.9 | 41547.8 |
| Nearest + incoherence processing | 9.77 | 9.89 | 12.04 |
| QuIP | 9.60 | 9.79 | 11.48 |

QuIP on LLaMA-2 as reported by a third party (WikiText-2, 7B / 13B / 70B): W4 5.94 / 5.01 / 3.53, W3 6.50 / 5.34 / 3.85, W2 27.13 / 10.09 / 6.33 [MagR, Table 3]; the 70B values agree with QuIP's own table (3.531, 3.853, 6.326) [2307.13304-quip, Table 1]. Adding MagR's $\ell_\infty$ preprocessing before QuIP gives 13.31 / 9.40 at 2 bits on 7B / 13B [MagR, Table 9, p.16].

These two families disagree on a basic point (§9.1): rounding to nearest after QuIP's processing is fine at 2 bits on OPT-30b; rounding to nearest after QuaRot's rotation is not usable at 2 or even 3 bits on LLaMA-2 7B/13B. The models, the transforms (two-sided Kronecker with rescale and permutation against one-sided fused Hadamard), and the range rules (Frobenius $\rho=2.4$ against per-column MSE search) all differ.

### 6.4 Which rotation: random orthogonal, Hadamard, learned

| Comparison | Numbers | Source |
|---|---|---|
| Fused $R$ random orthogonal (QR) vs Hadamard, W4A4KV4 PPL, LLaMA-2 7B / 13B / 70B | 7.45 / 5.84 / 4.07 vs 6.10 / 5.40 / 3.79 | [QuaRot, Table 8, p.15] |
| No learning, random orthogonal vs Hadamard, LLaMA-2 7B, RTN, 4-4-16: zero-shot; PPL | 49.4 ± 2.8 vs 59.0 ± 1.0; 15.9 ± 4.04 vs 8.2 ± 0.73 | [SpinQuant, Table 4, p.9] |
| Cayley from either init, same setting: zero-shot; PPL | 61.6 ± 0.4 and 61.8 ± 0.4; 6.2 ± 0.06 and 6.1 ± 0.03 | [SpinQuant, Table 4, p.9] |
| End-to-end SQNR, LLaMA-2 7B W4A4: $R=I$ / random / learned | −2.9 / 0.9 / 6.8 dB | [SpinQuant, Table 19, p.20] |
| Learned vs random Hadamard, $R_{1,2}$ only, zero-shot, 4-4-16 (L3.2-3B / L3-8B / Mistral) | 52.9 / 51.9 / 52.7 vs 49.8 / 49.5 / 51.4 | [SpinQuant, Table 2, p.8] |
| Same with $R_{1..4}$ | 61.0 / 65.8 / 68.4 vs 59.0 / 64.2 / 52.7 | [SpinQuant, Table 2, p.8] |
| Hadamard vs DuQuant rotation without permutation, LLaMA-2 7B / 13B PPL | 9.66 / 6.73 vs 7.92 / 5.96 | [DuQuant, Table F23, p.25] |

Caveats from the notes: the number of seeds behind the ± values is not stated; the Mistral "random Hadamard $R_{1..4}$" entry (52.7) is identical to the Mistral no-Hadamard learned entry and may be a copy error in the paper, and SpinQuant's largest headline gain rests on it [SpinQuant, Table 2 remark]. After Cayley optimisation the initialisation no longer matters.

### 6.5 Rotation and the choice of step size (weight-only GPTQ, per-channel, symmetric $(2^b-1)$-level grid)

LLaMA-3.1 8B Instruct, WikiText-2 perplexity, "raw" against Hadamard incoherence processing on the input side ("HIP") [ScaleSensitivity, Tables 1, 2, 7]:

| Scale rule | W3 raw | W3 HIP | W2 raw | W2 HIP |
|---|---|---|---|---|
| Shrink-2.4 search | 14.050 | 9.095 | 158.59 | 39.16 |
| Proxy-static search | 11.756 | 9.229 | 157.51 | 31.38 |
| Min–max | 41.473 | 15.396 | 7.87e5 | 6.82e5 |
| Gaussian-analytic (no search) | 930,372.777 | 9.214 | 2.18e5 | 119.45 |

(FP16 7.213.) The grid here is ternary at W2 and has no zero point, so these numbers are not comparable with the asymmetric $2^b$-level tables above [ScaleSensitivity, §9]. The note also records that the same W2 HIP Shrink-2.4 configuration appears as 39.16 in one table and 60.17 in another of the same paper.

### 6.6 Incoherence against bit allocation

| Setting | Without allocation | With allocation | Source |
|---|---|---|---|
| OPT-125M, 2-bit avg, "mild" transform, WikiText-2 | 3032.47 | 647.92 | [BAQ, Table 4, p.15] |
| same, Haar transform | 81.09 | 79.14 | [BAQ, Table 4, p.15] |
| LLaMA-3.1 8B, no incoherence processing, group-64 non-uniform, 3.25 bits | 8063.91 | 7.34 | [Q-Palette, Table 10, p.26] |

BAQ's "QuIP" is a home-made block-diagonal transform, not the published method [BAQ, §App. C note]. The pattern is consistent across both: when columns are made equally sensitive by rotation there is nothing left for mixed precision to allocate, and when they are not, allocation recovers what rotation would have.

---

## 7. Computational and memory cost

**Offline.**

| Method | Cost | Hardware | Source |
|---|---|---|---|
| QuaRot rotation, LLaMA-2 70B | 5 min; GPTQ on top a further 2 h | one A100 | [QuaRot, p.7] |
| QuaRot (whole pipeline), 7B / 13B / 70B | 20 min / 36 min / 5.1 h | A100 | [DuQuant, Table F24, p.25] |
| DuQuant (RTN variant), 7B / 13B / 70B | 50 s / 71 s / 270 s; LWC variant not reported | one A100 | [DuQuant, Table 12, p.10] |
| SpinQuant rotation learning | LLaMA-2 7B 25 min, 13B 30 min, 70B about 3.5 h; hardware not stated | – | [SpinQuant, Table 15, p.19] |
| SpinQuant as measured by GPTAQ | 3.3–4.0 GPU-h (7B–13B), 28 GPU-h (70B), run on 8 A100s | A100 | [GPTQv2, Table 2, p.7] |
| QuaRot / ResQ / SpinQuant as measured by ResQ, LLaMA-3 8B | 17 min / 35 min / 1 h 41 min (SpinQuant on 4 GPUs) | A100 | [ResQ, Table 6, p.14] |
| SmoothRot scale calibration | "a few seconds" | one A100 | [SmoothRot, p.4] |
| DuQuant as measured by GPTAQ, LLaMA-2 7B / 70B | 2.1 / 15 GPU-h | A100 | [GPTQv2, Table 2] |

SpinQuant's cost is reported as 25 minutes by its authors and as 3.3 GPU-hours (GPTAQ) or 1 h 37 min (ResQ) by others for the same model; DuQuant's as 50 seconds by its authors and 2.1 GPU-hours by GPTAQ, which presumably timed the LWC variant **[inference]**. Learned rotations need backpropagation through the whole model; the memory footprint is not reported [SpinQuant, hidden assumptions]. The learned parameters are about 0.26% of the weights, and a Cayley step costs about twice a plain SGD step [SpinQuant, p.6].

**Online.** A Walsh–Hadamard transform costs $O(d\log d)$; for $d=2^nm$ with a known Hadamard of size $m$, $O(d(m+n))$ [QuaRot, §2.1, p.3]. A block-diagonal rotation with block size $b$ costs $O(db)$ per vector [QuantizationSurvey, p.15].

| Scheme | Online transforms | Measured overhead | Source |
|---|---|---|---|
| QuIP | two fast transforms per weight matrix | 81 ms/token vs 53 ms for GPTQ, OPT-66B, A6000, batch 1 (about 1.5×) | [2307.13304-quip, Table 4] |
| QuIP#/QTIP-style, per block | 14 (reduced to 4 by one-sided shared rotations) | – | [Q-Palette, p.5] |
| QuaRot | "1½ per layer" by its count (FFN + head axis), plus head-wise on Q and K | at most 7% on a 4-bit linear layer; FFN-size layer 0.75 → 0.80 ms on 7B | [QuaRot, Fig. 7, p.18] |
| SpinQuant with Hadamard | two per block ($R_3,R_4$); it counts QuaRot as four | about 8% (58.88 → 63.90 ms/token, LLaMA-3 8B, M1 Pro CPU, W4A8) | [SpinQuant, Table 6, p.10] |
| SpinQuant without Hadamard | none | – | [SpinQuant, §3.1] |
| DuQuant | two block rotations and a permutation at every linear-layer input | 8.9% (7B), 9.3% (13B) extra; decode, one layer, batch 64: 499 ms vs QuaRot 457 ms vs SmoothQuant 437 ms | [DuQuant, Fig. 5 and Table 10, p.10] |
| ResQ | online $U_C$ (8-bit dense matmul) and Hadamard $U_D$ per layer | 14% slower than a pure INT4 kernel; single block, batch 1, RTX 3090 | [ResQ, §5.3, p.8] |

Two system-level facts temper all of the above. QuaRot's 4-bit KV cache is slower than FP16 at batch sizes up to 8 [QuaRot, Table 15, p.20], and its timings are for one transformer block, never the full model [QuaRot, §12]. In a serving system, W4A4 with QuaRot or Atom was measured slower than TensorRT-LLM FP16 on Ampere/Hopper GPUs, and the online Hadamard in attention is named as an obstacle to a fast KV4 path [QServe, Fig. 2b and p.10]. SpinQuant's GPU latency was measured with fp8, not int4 [SpinQuant, A.6]. Online Hadamards in FP16 instead of FP32 change nothing measurable [QuaRot, Table 10].

---

## 8. Hidden assumptions and implementation tricks

1. **Architecture.** Pre-norm with a norm whose gain folds into the next weight. LayerNorm needs its mean-centering handled; QuaRot says only that the "linear parts" are fused [QuaRot, p.4]. Eq. (9) of QuaRot needs $n_h,d_h$ powers of two [QuaRot, p.6].
2. **Hadamard existence.** Where no Hadamard of the needed size exists, a random orthogonal matrix is substituted; ResQ applies this to QuaRot's rows for Qwen2.5-0.5B and 7B, exactly the rows where QuaRot collapses (219.9 and 4035.9) [ResQ, Table 8 footnote]. Since random orthogonal is known to be worse (§6.4), those two rows may measure the substitution and not the method **[inference]**.
3. **Dynamic per-token activation scales.** All W4A4 results here compute a max per token at runtime. It is a real cost and, by §2.2, the thing that handles the token-norm variation rotation cannot [QuaRot, hidden assumptions; PrefixQuant, Table 1].
4. **"4-bit" is not everything.** RMSNorm stays FP32, queries FP16, the attention product is computed in FP16 after dequantising K and V [QuaRot, p.7]; ResQ and SpinQuant also keep the query at 16 bits [ResQ, App. C]. DuQuant quantizes the query [DuQuant, Table F20]. The residual stream itself is never quantized [QuaRot, p.10].
5. **Clipping constants.** Activation clip 0.9 and KV clip 0.95 were chosen by a one-model ablation in which the whole range of outcomes is 5.828–5.938 [QuaRot, Table 5]; DuQuant fixes 0.9 and 0.8 with no ablation [DuQuant, p.18]; SpinQuant uses asymmetric min–max with no clipping and finds clipping adds at most 0.3 zero-shot points [SpinQuant, Table 12]; QuIP uses $\rho=2.4$ everywhere with no sensitivity study in what was read [2307.13304-quip, things to carry].
6. **Symmetric vs asymmetric.** QuaRot's main pipeline is symmetric, its weight-only appendix asymmetric; DuQuant re-ran QuaRot under asymmetric settings. The same method moves by 0.3 perplexity (6.10 → 6.39 on LLaMA-2 7B) from this alone [DuQuant, Tables 8, F20, F22].
7. **Calibration equals evaluation.** QuaRot, SpinQuant and ResQ calibrate on WikiText-2 and report WikiText-2 perplexity [QuaRot, §4; SpinQuant, calibration; ResQ, calibration]. PrefixQuant greys SpinQuant's rows for that reason and re-runs the others on Pile [PrefixQuant, Table 2 caption]; QServe reports both, though which row is which was lost in extraction [QServe, Table 2 footnotes].
8. **What the rotation is learned against.** SpinQuant learns on W16A4, not on the target W4A4 (Table 3), with a straight-through gradient that the paper does not specify [SpinQuant, hidden assumptions].
9. **One block rotation reused.** DuQuant computes the greedy rotation on the block with the largest outlier and applies it to all blocks; its Algorithm 1 never assigns an output if no step lowers the max [DuQuant, Remark 2; [MY READING]].
10. **Seeds.** QuaRot's sign vector, QuIP's factors, DuQuant's $Q'$ and ResQ's $R_l,R_h$ are random and no variance is reported by those papers [QuaRot, §4; DuQuant; ResQ]. SpinQuant is the only one with ± values.
11. **GPTQ's inputs.** Whether GPTQ's Hessians on the rotated model are collected with activation quantization on is not stated by QuaRot or ResQ [QuaRot, §7; ResQ]. GPTAQ shows the order matters for its own method (7.68 against 7.36 on LLaMA-3 8B) and little for GPTQ [GPTQv2, Table 6].
12. **SmoothRot's $\alpha$** is found by a per-model search whose criterion is not stated; the figure plots test perplexity [SmoothRot, calibration].

---

## 9. Competing explanations and contradictory evidence

### 9.1 Why does rotation help: $\mathrm{tr}(D)$, crest factor, or Gaussianisation?

- *Feedback factor.* QuIP's theorems. Contradicted by QuIP's Table 6 (unchanged $\mathrm{tr}(D)/\mathrm{tr}(H)$) and by Nearest + incoherence ≈ QuIP at 2 bits [2307.13304-quip, Tables 2, 6].
- *Crest factor / range.* Supported by QuIP's Table 3, by the activation-side evidence (the whole W4A4 literature), and by §2.1. But on LLaMA-2 a one-sided Hadamard with nearest rounding fails at 3 bits [QuaRot, Table 7], so a lower crest factor is not enough either.
- *Gaussianisation making the step predictable.* Supported at 3 bits and above; at 2 bits the Gaussian-optimal step is clearly worse than search even after rotation (119.45 against 31.38) [ScaleSensitivity, Table 7].

**[inference]** A reading that reconciles these: at 4 bits and above the range factor dominates and almost any incoherent basis works; at 2–3 bits both factors of (9.1) and the choice of step are binding, the high-resolution model of §2.1 fails, and results depend on the full recipe. On QuIP's 2.4: with $\|W\|_F/\sqrt{d_{out}d_{in}}=\sigma$, QuIP's range is $2.4\sigma$; the Gaussian-optimal half-range $s^*M_B$ from [ScaleSensitivity, p.44] is $1.22\sigma$, $1.95\sigma$, $2.47\sigma$ at 2, 3, 4 bits (my arithmetic). So $\rho=2.4$ is near the Gaussian optimum at 4 bits and not at 2, on that paper's grid; QuIP's grid is not specified in the note, so this is suggestive only.

### 9.2 Is a learned rotation better than a random Hadamard?

Yes within SpinQuant (Tables 2, 4, 5, 19) and in GPTAQ's runs on LLaMA-3 (7.26 against 7.80 on 8B; 6.14 against 9.44 on 70B). On LLaMA-2 the difference with GPTQ is 0.1 perplexity and disappears with GPTAQ (5.85 both; 5.19 against 5.17 on 13B) [GPTQv2, Table 2]. GPTAQ's own claim is that QuaRot + GPTAQ, with no fine-tuning, matches SpinQuant + GPTQ [GPTQv2, p.7]. In ResQ's reproduction SpinQuant loses to QuaRot on LLaMA-3 70B [ResQ, Table 1]. And FOEM, using the released rotations, reports SpinQuant + GPTQ at 6.69 on LLaMA-2 7B, worse than every QuaRot + GPTQ number in §6.1 [FirstOrderError, Table 4]. The learned-rotation advantage is real on some models and is not robust to who runs it.

### 9.3 Is GPTQ needed on top of a good rotation?

QuaRot: yes, by a wide margin. DuQuant: no, RTN on a data-informed rotation matches QuaRot + GPTQ [DuQuant, Table 8]; but under QuaRot's own settings QuaRot + GPTQ has the better WikiText-2 perplexity on 7B (6.1 against 6.23), so the claim holds only against QuaRot + RTN [DuQuant, Table F22 and the note's remark]. SpinQuant: GPTQ adds up to 2.3 points and sometimes subtracts [SpinQuant, Tables 5, 16]. SmoothRot: a better pre-conditioner helps RTN and not GPTQ [SmoothRot, Table IV]. **[inference]** The common thread is that GPTQ and transform refinements compete for the same residual error, so improvements measured with RTN overstate what survives GPTQ.

### 9.4 Does the calibration set matter for rotation methods?

For locating outlier channels, no: random tokens suffice [DuQuant, Table E18; SmoothRot, Table III]. For learned rotations, one model and two datasets show no effect at 4 bits [SpinQuant, Table 13], and 128 samples equal 800 on perplexity [SpinQuant, Table 11]. ResQ reports saturation beyond 128 samples on one model and an unclear trend on another [ResQ, Fig. 6b]. None of these tests goes below 4 bits.

### 9.5 Hadamard vs random orthogonal

Established empirically twice (§6.4) and explained nowhere in the notes [QuaRot, §12; SpinQuant, contradictions]. §2.2 consequence 2 is my candidate.

### 9.6 Incoherence vs learned codebooks

AQLM argues rotation is unnecessary when codebooks are learned on calibration data; after global fine-tuning it and QuIP# are equivalent in its own table [AQLM, p.3 and Table 4 remark]. VPTQ and MagR both count the online transforms of QuIP-style methods against them [VPTQ, p.2; MagR, p.2, with the note's [FROM MEMORY] caveat that this criticism applies to rotations and not to fusable diagonal scalings].

---

## 10. Findings buried in appendices

- $\mathrm{tr}(D)/\mathrm{tr}(H)$ is unchanged by incoherence processing [2307.13304-quip, Table 6, Supp. C.1].
- The random permutation alone moves OPT-125m mean perplexity by −0.22 / −9.96 / −74.2 at 4 / 3 / 2 bits; the paper's only justification is preventing correlation between attention heads [2307.13304-quip, Table 5].
- Stochastic rounding inside LDLQ, which the guarantee of Thm 7 needs, is worse than nearest everywhere and catastrophically so at 2 bits [2307.13304-quip, Table 15]. There is an explicit $(W,H)$ for which clamped LDLQ is asymptotically worse than nearest rounding [2307.13304-quip, §5.2 / C.3].
- The layer-wise proxy does not predict 2-bit quality: LDLQ ≈ greedy on proxy loss, but greedy alone collapses end-to-end (4817 on OPT-30b) [2307.13304-quip, Table 14 and note].
- Hadamard beats random orthogonal by 1.35 perplexity on 7B [QuaRot, Table 8, p.15].
- Two-bit keys are a cliff (LLaMA-2 7B 8.06 with 4-bit values) while two-bit values are mild (5.75); the rotated KV cache inherits the key/value asymmetry [QuaRot, Table 6, p.14].
- The isolated losses of A4, KV4 and W4 on 7B sum to 0.53 perplexity against 0.63 for the combination, not a clean decomposition because the weight-only table is asymmetric [QuaRot, Table 5 [READER]].
- Learning the rotation improves SQNR in few layers and worsens it in one [SpinQuant, App. B.2].
- A random channel permutation gives most of the zigzag gain; four greedy steps give most of the greedy gain; 1024 steps "begin to overfit" [DuQuant, Tables E15–E16].
- DuQuant loses to FP16 in pairwise MT-Bench judgement 68 to 36 on Vicuna-7B, which the text calls comparable [DuQuant, Table D5, p.19].
- Removing ResQ's down-projection Hadamard $U_D$ is worse than removing the whole residual projection on LLaMA-3 8B (1607 against 37.4) [ResQ, Table 5, p.8].
- QuaRot collapses on small Qwen2.5 models (1.5B: 6599.9; 3B: 68.8) [ResQ, Table 8, p.16]; on Qwen-2 7B the down-projection outlier ratio is only 142 and rotation barely changes it (137) [PrefixQuant, Fig. 17, p.22].
- Rotation alone leaves a lower-outlier ratio of 70.2 at the o_proj input of LLaMA-3 70B [PrefixQuant, Fig. 15b].
- Applying a GPTQ-style correction after a Babai step changes nothing [2507.18553-gptq-babai, App. C.4]; any-order pivoting barely moves $\mathrm{tr}(D)$ for O and Down layers [2507.18553-gptq-babai, Table 2].
- Several W4 baselines are worse than their W3 counterparts in the scale-sensitivity study, an admission in an appendix [ScaleSensitivity, p.48].

---

## 11. Failed approaches and rejected submissions

**Negative results reported in the papers read.**

- Smoothing + rotation gives nothing with GPTQ and is slightly worse on SpinQuant's learned rotations (6.47 against 6.32) [SmoothRot, Tables IV–V]. The authors suggest re-learning the rotation after smoothing; untested.
- Learning rotations with the weight quantizer in the loop, then GPTQ: worse than leaving weight error to GPTQ [SpinQuant, Table 3].
- SpinQuant without online Hadamards at 4-bit activations leaves a 7.6–10.9 point gap on LLaMA-2 7B/13B [SpinQuant, §4.2]. Fused rotations alone are not enough for A4.
- QuIP's provable clamped variant (Thm 7) was judged too expensive and is not used [2307.13304-quip, Thm 7].
- LLL basis reduction for the GPTQ lattice: $O(c^4)$ per channel and incompatible with clipping [2507.18553-gptq-babai, App. B]. Simply enlarging the step to avoid clipping is counterproductive because the bound grows with the step squared [2507.18553-gptq-babai, §5].
- Whitening before the Hadamard: step becomes predictable, achievable loss worsens 20.8× [ScaleSensitivity, Table 9].
- A second permutation in DuQuant: more cost, no gain [DuQuant, Fig. 5 and pp.9–10].
- Random prefixes in PrefixQuant are far worse than chosen ones (66.51 and 80.05 perplexity) [PrefixQuant, Table 10].
- Two stated theorems do not hold as printed: DuQuant's Thm 1 proof ends in an equality that is false for block size above 2, although the algorithm guarantees the statement operationally [DuQuant, [MY READING]]; ResQ's Thm 4.2 (§2.7).
- Phi-2 remains badly degraded at W4A4 under DuQuant (20.65 against 9.71) and Phi-3-mini loses 17 zero-shot points at INT4 with QuaRot-RTN [DuQuant, Table D6; QuaRot, Table 13].

**Rejected or withdrawn submissions.** For everything in this list only the review threads were summarised; the papers and rebuttals were not read, with the one exception noted.

- *FlatQuant* (ICLR 2025, scores 5, 5, 3, 5, 8, reject). Reviewers: "flatness" not rigorously tied to quantization error, with a counterexample from one reviewer; learnable transform, scaling and clipping seen as borrowed; online Kronecker transform overhead relative to SpinQuant [rejected_papers/01, row 12]. In the survey's compilation FlatQuant has among the best W4A4 rows (LLaMA-2 7B 5.78, LLaMA-3 70B 3.77) [QuantizationSurvey, Table 4]. The objection was to the explanation and the cost, not to the numbers.
- *PrefixQuant* (ICLR 2025, 3, 3, 3, reject). Reviewers: overlap with CushionCache and QFeP, tested only at context 2048, mechanism unclear [rejected_papers/01, row 15]. The paper itself was read [PrefixQuant]; its appendix does contain a context-8192 table.
- *OSAQ* (ICLR 2026, reject): no comparison with QuaRot, DuQuant or SpinQuant; "stable Hessian null space" assumption not quantified [rejected_papers/01, row 10].
- *Null Space Optimization* (ICLR 2026, reject): a plug-in for GPTQ and QuaRot; reviewers doubted the mathematical basis and the gain, and a QuaRot baseline run was flagged as doubtful [rejected_papers/00, §3 and "what stands out"].
- *SINQ* (ICLR 2026, reject): dual-axis scaling seen as an extension of AWQ, SmoothQuant and Hadamard ideas; no throughput [rejected_papers/01, row 7].
- *TesseraQ* (ICLR 2025, reject): SpinQuant reported stronger [rejected_papers/01, row 17].

The pattern the summaries draw: after 2024 a W4A4 method that does not compare against rotation baselines is rejected for that alone, and transforms that add online cost must report throughput [rejected_papers/01, "what stands out"]. "Block Rotation for MXFP4" and "GSR W4A4" are in the queue of threads found and not yet read [rejected_papers/01, queue].

---

## 12. Open problems

1. **A bound for the clipped grid.** Every guarantee in §2.4 assumes no clamping, which is the opposite of the 2–3 bit regime where rotation matters most [2307.13304-quip, open questions; 2507.18553-gptq-babai, open questions].
2. **Decomposing the gain.** No paper measures separately how much of the low-bit gain from incoherence is clamp avoidance, how much is $\Delta$ reduction, and how much is $\mathrm{tr}(D)$ [2307.13304-quip, open questions].
3. **Why Hadamard beats Haar**, and whether the answer is the one-hot argument of §2.2.
4. **The optimal rotation.** Is there a closed form given known outlier axes and magnitudes? Left open by SpinQuant [SpinQuant, §4.4]. Relatedly: a preprocessing that improves Gaussianity without destroying the anisotropy error feedback needs [ScaleSensitivity, limitations].
5. **A shared residual basis across depth.** One $R_1$ (or $U_A$) serves every layer; per-layer optimality is impossible without online cost, and neither SpinQuant nor ResQ analyses the compromise [SpinQuant, B.2; ResQ, cross-layer].
6. **Rotation objective vs error feedback.** Why GPTQ sometimes hurts on learned rotations, and why smoothing gains vanish under GPTQ. A joint objective is missing.
7. **LLaMA-3 70B and small Qwen.** Reported numbers for the same method differ by a factor of three; no diagnosis in any note.
8. **Below 4 bits for activations.** QuaRot, SpinQuant, DuQuant and SmoothRot report none; ResQ's 3/3/3 has an eighth of coefficients at 8 bits [QuaRot, §6; SpinQuant, limitations; DuQuant; ResQ, Table 4].
9. **Token-wise outliers without a prefix**, and the residual lower outliers at o_proj that neither rotation nor prefix removes [PrefixQuant, §4.1 observations].
10. **Seed variance and calibration/evaluation overlap** as reporting standards. Only one paper gives ± values.
11. **Scale-aware basis reduction shared across output channels**, the lattice-theoretic generalisation of what a rotation does [2507.18553-gptq-babai, open questions].
12. **Full-model throughput** with online transforms on current serving stacks; existing numbers are single-block or CPU [QuaRot, §12; ResQ, §5.3; QServe, p.10].

---

## 13. Sources

Notes used, with read coverage as each note states it. No PDF or page-marked source text was consulted beyond the notes, and nothing was looked up outside the disk.

**Primary for this chapter**

| Note | Coverage stated in the note |
|---|---|
| `2307.13304-quip.md` | Full main text; Supplement A, B, C.1–C.8 and start of C.9. Not read: rest of C.9, Algorithm 5 listing, the proofs supplement. Read via ar5iv HTML. |
| `QuaRot.md` | All 21 pages (main, references, App. A.1–A.10); figures by caption only. |
| `SpinQuant.md` | All 24 pages; figures by caption only; Eq. 1, 3, 4, 5 reconstructed from flattened text. |
| `DuQuant.md` | All 29 pages incl. App. A–I; references skimmed; checkmark columns of Tables 6–7 lost in extraction; Eq. 1, 2, 5 reconstructed. |
| `SmoothRot.md` | All 6 pages; no appendix exists; Fig. 3 curve values not recoverable. |
| `ResQ.md` | All 18 pages incl. App. A–G; plotted values of Figs 1(d,e), 3, 5, 6, 7 not readable. |
| `2507.18553-gptq-babai.md` | Full main text + App. B, C, D, E.1–E.3, start of E.4. Not read: rest of E.4, E.5, E.6. |

**Secondary (specific tables or statements only)**

| Note | Coverage stated in the note |
|---|---|
| `GPTQv2.md` | All 17 pages. |
| `PrefixQuant.md` | All 23 pages; figures as captions and surviving annotations. |
| `ScaleSensitivity.md` | All 56 pages; most figure curves not readable. |
| `FirstOrderError.md` | All 9 pages; no appendix in this version. |
| `GuidedQuant.md` | All 27 pages. |
| `MagR.md` | All 16 pages. |
| `BAQ.md` | All 17 pages. |
| `Q-Palette.md` | Pages 1–27 in full. |
| `QServe.md` | All 19 pages; several figure labels garbled. |
| `QuantizationSurvey.md` | Main text pp.1–64 in full; references skimmed; the note asks that table column alignment be re-verified against the PDF before quoting. |
| `AQLM.md` | All 20 pages (pypdf extraction). |
| `VPTQ.md` | All 16 pages. |

**Review summaries (reviews only; papers and rebuttals not read)**: `rejected_papers/00-quick-review-summaries.md`, `rejected_papers/01-quick-review-summaries-batch2.md`.

**Carried flags.** [READER] items from the QuaRot note (the one-line RMSNorm derivation, the typo in its Eq. 9 text, the isolated-loss arithmetic, the remark on unrotated GPTQ vs RTN); [MY READING] items from the DuQuant note (Thm 1 proof, Algorithm 1 output); the "derivation mine" items of the SpinQuant note (Cayley orthogonality, straight-through assumption); the reader's remarks on ResQ's Thm 4.2 and its 4.5-bit average; the [FROM MEMORY] caveat in the MagR note about which transforms incur inference overhead. Possible copy errors flagged in the notes and repeated here: SpinQuant Table 2 Mistral row; ScaleSensitivity Table 7 vs Table 8; QuIP B.1 square root vs fourth root.

**Gaps.** QuIP#, QTIP, FlatQuant, OSTQuant, DFRot, BASE-Q, DartQuant and RotateKV have no notes; they appear above only through other papers' tables or the survey. The derivations in §2.1, §2.2, the invariants in §2.4, the tangent-space gradient in §2.6 and the squared-form bound in §2.7 are mine and are marked as such.
