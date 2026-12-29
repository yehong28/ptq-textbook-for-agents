# Why Does Post-Training Quantization Work?

- **PDF**: `ptq/inbox/pdf/WhyPTQWorks.pdf` (45 pages, counted with pypdf). The title printed on p.1 is the heading of this note. It matches the paper named in the task (arXiv 2609.11716).
- **Authors (p.1)**: Yuxiang Chen (1,2), Michael Beyer (3), Jun Zhu (1), Jianfei Chen (1; corresponding author)
- **Affiliations (p.1)**: (1) Dept. of Comp. Sci. and Tech., Institute for AI, BNRist Center, THBI Lab, Tsinghua-Bosch Joint ML Center, Tsinghua University; (2) College of AI, Tsinghua University; (3) Bosch AI Research, Renningen, Germany
- **Venue / status**: the running head of every page reads Preprint. No venue is printed.
- **arXiv stamp (p.1 margin)**: arXiv:2609.11716v1 [cs.LG], 10 Sep 2026
- **Code**: none. No page prints a repository link or a release statement. The text layer has no hit for github, open-source or released code, and the only link target outside the reference list is the arXiv stamp (checked in the PDF link annotations).
- **Kind of paper**: mechanistic analysis. It proposes no quantization algorithm and has no algorithm box. It contains 2 propositions, 4 theorems, 24 numbered equations, 3 numbered tables plus a notation table, and 26 figures.

## Read coverage

- 45 pages, all read in full from the page-marked text (`ptq/inbox/text/WhyPTQWorks.txt`): main text pp.1-9 (Sec. 1-6); acknowledgments and references pp.10-14 (references read as a list); appendix contents p.15; App. A related work pp.15-17; App. B notation p.17; App. C proofs pp.17-24; App. D experimental details pp.25-27; App. E additional analysis E.1-E.11 pp.28-45.
- Rendered pages: all 15 three-page PDF chunks were opened (pp.1-45). Every numbered equation (1)-(24), Tables 1-3, the notation table and Figures 1-26 were checked on the rendered page. Pages 10-14 are references and p.15 is the appendix table of contents plus the opening sentence of App. A; they carry no equation, table or figure.
- Numbers printed inside figures are transcribed (Figs. 1, 2, 3, 4, 5(A), 7, 8(C), 12, 18, 20, 23, 25(A)). Where a printed label is tied to a curve only by colour or position (Figs. 3, 4(B), 5(A), 8(C), 12, 18, 25(A)), I read the label positions and fill colours from the PDF content stream with pypdf and matched them to the legend. The dataset assignment in Figs. 5(A) and 25(A) (blue C4, green WikiText-103, orange GSM8K) relies on the legend colours as seen on the rendered page.
- Not recovered: values of curves that carry no printed label. That covers the curves of Figs. 1-3, 5(B,C), 6-11, 13-17, 19, 21, 22, 24, 26 and the rank panels of Figs. 20, 23 and 25, apart from the end-point labels and fit parameters quoted below. For these I use the prose, the captions and printed axis ticks. A few qualitative readings are marked "visual". No number in this note is read off a plot.
- Not in the PDF at all: perplexity, any generation benchmark, hardware, runtime, memory, seed values, the random-initialization scheme, hidden sizes or parameter counts of the models, and any bit-width other than 4-bit formats.
- No text addressed to an automated reader was found in the PDF.
- Tags: **(mine)** marks my own derivation, arithmetic or judgement. **[FROM MEMORY]** marks something recalled that is not in the PDF. "visual" marks a qualitative reading of a plot. Statements of the paper are paraphrased with page numbers, not quoted.

## Core problem

There is no method in this paper, so the thing that fails is an explanation and not a baseline.

- **The puzzle (p.1).** Weight-only PTQ perturbs every weight, so the hidden states of the quantized model differ from those of the full-precision (FP) model at every layer, and one would expect those differences to pile up with depth. In practice 4-bit round-to-nearest (RTN) barely hurts: casting Qwen3-32B to NVFP4 with no calibration lowers accuracy by 0.43 percentage points on average over six zero-shot benchmarks (p.1; Fig. 4(A), p.6), although the model never saw quantization noise during training.
- **The usual explanation, and why the paper rejects it (p.1, p.3).** Quantized weights stay close to their FP values (per-matrix cosine about 0.9955, p.3), so each layer should add little error. But randomly initialized weights have the same reconstruction error under NVFP4 (Table 1, p.25), and the quantized random-init Qwen3-32B ends with 5.5× the absolute and 6.7× the relative hidden error of the pretrained checkpoint (Fig. 1, p.3). Weight closeness is therefore not sufficient; something acquired in pretraining slows the growth.
- **Claimed explanation: two mechanisms acting in series (p.2).**
  1. *Counteraction* (Sec. 3). The error a block newly adds to the residual stream tends to point against the error the block inherits, so the two partly cancel and the error norm grows slowly. It is absent at random initialization, appears during pretraining, and comes from the block's response to its perturbed input, not from the weight perturbation itself (Sec. 5.2, pp.8-9).
  2. *LM-head geometry* (Sec. 4). The error that reaches the LM head is mostly a rotation of its input, with little change of length. In high dimension a rotation by angle $\alpha$ changes the angle to any fixed LM-head row by only about $\alpha\sqrt{2/(\pi(d-1))}$, and a token's relative score change scales with the tangent of its projection angle, which is smaller for high-ranked tokens. Scores and probabilities of the top tokens are therefore the best preserved.
- **Stated gap in prior work (p.1; App. A, pp.16-17).** Earlier work reduces or diagnoses quantization damage but does not explain how errors propagate through a pretrained model or why they change the output so little.

## Mathematics

A hat marks the quantized model and $\Delta$ the quantized-minus-original difference. Everything is per decoding position unless an expectation is written; the position index is dropped as in the paper (p.2).

### 1. Setup (Sec. 2, pp.2-3; notation table, App. B, p.17)

- Tokens $x_{1:n}$ from vocabulary $\mathcal V$; embedding $h_i^{(0)}\in\mathbb R^d$; $L$ Transformer blocks. Block $\ell$ makes a residual update (p.2):

$$u_i^{(\ell)} := F^{(\ell)}\big(h^{(\ell-1)}_{1:i}\big),\qquad h_i^{(\ell)} = h_i^{(\ell-1)} + u_i^{(\ell)} .$$

  $F^{(\ell)}$ is the whole block, attention and MLP contributions together (p.2). The analysis never looks inside a block.
- Output (p.2): $h_{LM} = \mathrm{Norm}(h_n^{(L)})$, $z = W_{LM}h_{LM}\in\mathbb R^{|\mathcal V|}$, $p=\mathrm{softmax}(z/T)$, with $T=1$ unless stated.
- A linear layer is $Y = XW^\top$; weight quantization replaces it by $\hat Y = XQ(W)^\top$ (p.2).
- Paired passes (p.2). The original model $\mathcal M$ and the quantized model $\widehat{\mathcal M}$ read the same prefix $x_{1:i}$ at every position, so the comparison is teacher-forced and $\hat h^{(0)}=h^{(0)}$. With $u^{(\ell)}=F^{(\ell)}(h^{(\ell-1)}_{1:i})$ and $\hat u^{(\ell)}=\hat F^{(\ell)}(\hat h^{(\ell-1)}_{1:i})$:

$$h^{(\ell)} = h^{(\ell-1)} + u^{(\ell)},\qquad \hat h^{(\ell)} = \hat h^{(\ell-1)} + \hat u^{(\ell)},\qquad \Delta h^{(\ell)} := \hat h^{(\ell)} - h^{(\ell)},\qquad \Delta u^{(\ell)} := \hat u^{(\ell)} - u^{(\ell)} \tag{1}$$

- $\Delta h^{(\ell)}$ is the *hidden error* at layer $\ell$ (p.3) and $\Delta u^{(\ell)}$ the *block-update error* (p.4). At the head, $\hat h_{LM}=\mathrm{Norm}(\hat h^{(L)})$, $\Delta h_{LM}:=\hat h_{LM}-h_{LM}$ and $\Delta z:=\hat z-z=W_{LM}\Delta h_{LM}$, because both models use the same FP LM head (p.3).
- $\mathbb E$ averages over positions within a sequence first and then equally over sequences (p.2).
- Output quality is measured by cross-entropy (CE) and forward $D_{KL}(p\,\|\,\hat p)$ (p.3).

### 2. Squared hidden-error recurrence (Prop. 1, Eq. 2, p.4; proof App. C.1, p.17)

Subtracting the two residual updates in (1) gives $\Delta h^{(\ell)}=\Delta h^{(\ell-1)}+\Delta u^{(\ell)}$. Expanding the square:

$$\|\Delta h^{(\ell)}\|_2^2-\|\Delta h^{(\ell-1)}\|_2^2=\|\Delta u^{(\ell)}\|_2^2+2\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle \tag{2}$$

This is exact at every position and needs no assumption. The paper calls the case $\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle<0$ *counteraction* (p.4): the new error cancels part of the inherited one.

### 3. Relative recurrence (Thm. 1, Eq. 3, p.4; proof p.18)

Define $R^{(\ell)}:=\|\Delta h^{(\ell)}\|_2/\|h^{(\ell)}\|_2$. For every $\ell$ with $h^{(\ell-1)},h^{(\ell)},u^{(\ell)}$ nonzero:

$$\big(R^{(\ell)}\big)^2-\big(R^{(\ell-1)}\big)^2=\underbrace{\Big(\frac{\|u^{(\ell)}\|_2}{\|h^{(\ell)}\|_2}\Big)^{2}\Big[\Big(\frac{\|\Delta u^{(\ell)}\|_2}{\|u^{(\ell)}\|_2}\Big)^{2}-\big(R^{(\ell-1)}\big)^2\Big]}_{T_{\mathrm{add}}}+\underbrace{\frac{2\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle}{\|h^{(\ell)}\|_2^2}}_{T_{\mathrm{inter}}}\;\underbrace{-\,\frac{2\langle h^{(\ell-1)},u^{(\ell)}\rangle}{\|h^{(\ell)}\|_2^2}\big(R^{(\ell-1)}\big)^2}_{T_{\mathrm{align}}} \tag{3}$$

The paper's names (p.4): $T_{\mathrm{add}}$ is the relative additional error (block update against block input, scaled by the update-to-hidden norm ratio), $T_{\mathrm{inter}}$ the error interaction, $T_{\mathrm{align}}$ the residual-norm contribution. If $\langle h^{(\ell-1)},u^{(\ell)}\rangle>0$ the update lengthens $h^{(\ell)}$ and lowers the relative error (p.4).

Proof as printed (p.18):

1. By Prop. 1, $(R^{(\ell)})^2=\big(\|\Delta h^{(\ell-1)}\|^2+\|\Delta u^{(\ell)}\|^2+2\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle\big)/\|h^{(\ell)}\|^2$.
2. Use $\|\Delta h^{(\ell-1)}\|^2=\|h^{(\ell-1)}\|^2(R^{(\ell-1)})^2$ and subtract $(R^{(\ell-1)})^2$:
   $(R^{(\ell)})^2-(R^{(\ell-1)})^2=\dfrac{\|\Delta u^{(\ell)}\|^2+2\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle}{\|h^{(\ell)}\|^2}+\Big(\dfrac{\|h^{(\ell-1)}\|^2}{\|h^{(\ell)}\|^2}-1\Big)(R^{(\ell-1)})^2$.
3. From $\|h^{(\ell)}\|^2=\|h^{(\ell-1)}\|^2+\|u^{(\ell)}\|^2+2\langle h^{(\ell-1)},u^{(\ell)}\rangle$: $\dfrac{\|h^{(\ell-1)}\|^2}{\|h^{(\ell)}\|^2}-1=-\dfrac{\|u^{(\ell)}\|^2+2\langle h^{(\ell-1)},u^{(\ell)}\rangle}{\|h^{(\ell)}\|^2}$.
4. Substitute, then factor $\dfrac{\|\Delta u^{(\ell)}\|^2-\|u^{(\ell)}\|^2(R^{(\ell-1)})^2}{\|h^{(\ell)}\|^2}=\Big(\dfrac{\|u^{(\ell)}\|}{\|h^{(\ell)}\|}\Big)^2\Big[\Big(\dfrac{\|\Delta u^{(\ell)}\|}{\|u^{(\ell)}\|}\Big)^2-(R^{(\ell-1)})^2\Big]$.

Steps the paper leaves implicit, and readings (mine):

- **Telescoping.** $\hat h^{(0)}=h^{(0)}$ gives $R^{(0)}=0$, so $(R^{(L)})^2=\sum_{\ell=1}^{L}\big(T^{(\ell)}_{\mathrm{add}}+T^{(\ell)}_{\mathrm{inter}}+T^{(\ell)}_{\mathrm{align}}\big)$. This is what the cumulative curves in Fig. 2 plot (caption, p.4).
- **Regrouping.** $T_{\mathrm{add}}+T_{\mathrm{align}}=\dfrac{\|\Delta u^{(\ell)}\|^2}{\|h^{(\ell)}\|^2}-\Big(1-\dfrac{\|h^{(\ell-1)}\|^2}{\|h^{(\ell)}\|^2}\Big)(R^{(\ell-1)})^2$. So (3) can equally be read as injected error energy, plus the interaction, minus a dilution term from growth of the clean norm. The paper's grouping splits the dilution between $T_{\mathrm{add}}$ (the $-\|u\|^2R^2$ part) and $T_{\mathrm{align}}$ (the $-2\langle h,u\rangle R^2$ part). Two consequences. $T_{\mathrm{add}}$ is not a pure injection term: it is negative whenever a block's update is relatively cleaner than its input, $\|\Delta u\|/\|u\|<R^{(\ell-1)}$. And every percentage stated relative to $T_{\mathrm{add}}$ below depends on this choice of grouping.
- **Identity, not model.** (2) and (3) hold for any pair of trajectories. Their empirical content lies entirely in the measured signs and sizes of the terms.

### 4. Source of the interaction (Sec. 5.2, pp.8-9; App. E.6, Eq. 22, p.36)

Exact split of the block-update error into a part that changes the weights at a fixed clean input and a part that changes the input at fixed quantized weights:

$$\Delta u^{(\ell)}=\underbrace{\hat F^{(\ell)}(h^{(\ell-1)})-F^{(\ell)}(h^{(\ell-1)})}_{\Delta u^{(\ell)}_{\mathrm{weight}}\ \text{(direct weight effect)}}+\underbrace{\hat F^{(\ell)}(\hat h^{(\ell-1)})-\hat F^{(\ell)}(h^{(\ell-1)})}_{\Delta u^{(\ell)}_{\mathrm{response}}\ \text{(response to block-input error)}} \tag{22}$$

$T_{\mathrm{inter}}$ is linear in $\Delta u$, so $T^{(\ell)}_{\mathrm{inter}}=T^{(\ell)}_{\mathrm{inter,weight}}+T^{(\ell)}_{\mathrm{inter,response}}$, each equal to $2\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}_{\cdot}\rangle/\|h^{(\ell)}\|_2^2$ (p.36). The split is not unique. The paper also uses the other path (p.37, unnumbered):

$$\Delta u^{(\ell)}=\big[\hat F^{(\ell)}(\hat h^{(\ell-1)})-F^{(\ell)}(\hat h^{(\ell-1)})\big]+\big[F^{(\ell)}(\hat h^{(\ell-1)})-F^{(\ell)}(h^{(\ell-1)})\big],$$

where the second bracket is the response of the *original* block to the same input error.

Linear-response reading (mine; none of this is in the paper). To first order in the input error, $\Delta u^{(\ell)}_{\mathrm{response}}\approx\hat J_\ell\,\Delta h^{(\ell-1)}$, with $\hat J_\ell$ the Jacobian of the quantized block map at the clean prefix. It acts on the errors at all prefix positions, because $F^{(\ell)}$ reads $h_{1:i}$; I suppress that index. Then

$$\langle\Delta h,\Delta u_{\mathrm{response}}\rangle\approx\Delta h^\top\hat J_\ell\,\Delta h=\Delta h^\top\tfrac12\big(\hat J_\ell+\hat J_\ell^\top\big)\Delta h .$$

Counteraction is thus the statement that the symmetric part of the block Jacobian has a negative Rayleigh quotient along the accumulated error direction. Writing $e=\Delta h^{(\ell-1)}$ and $w=\Delta u^{(\ell)}_{\mathrm{weight}}$,

$$\|\Delta h^{(\ell)}\|^2\approx\underbrace{\|(I+\hat J_\ell)e\|^2}_{\text{propagated}}+\underbrace{\|w\|^2}_{\text{injected}}+2\langle(I+\hat J_\ell)e,\,w\rangle,\qquad\frac{\|(I+\hat J_\ell)e\|^2}{\|e\|^2}=1+2cr+r^2,$$

with $r=\|\hat J_\ell e\|/\|e\|$ and $c=\cos\angle(e,\hat J_\ell e)$. A block shrinks the inherited error in absolute norm only if $r<-2c$. The paper measures the first half of the cross term, $\langle e,w\rangle$, to be near zero (cosine within 0.02 of zero at every block, p.37); the second half, $\langle\hat J_\ell e,w\rangle$, is not reported. Two consequences. First, $\|\Delta u\|^2$ in Prop. 1 and in $T_{\mathrm{add}}$ contains $\|\hat J_\ell e\|^2$, so the added-error term grows with the inherited error and is not an exogenous injection. Second, for an isotropic perturbation $\mathbb E[e^\top Je]=\sigma^2\,\mathrm{tr}(J)$, so a test with Gaussian residual noise would tell whether counteraction reflects $\mathrm{tr}(J_\ell)<0$ (generic contraction) or the particular directions that quantization error takes.

### 5. Counteraction-free trajectories (Sec. 3.3, p.5; App. E.7, Eqs. 23-24, p.38)

Two modified quantized trajectories, both started from $h^{(0)}$. At each block the block-input error and the block-update error are recomputed on the modified trajectory: $\Delta h^{(\ell-1)}:=\hat h^{(\ell-1)}-h^{(\ell-1)}$ and $\Delta u^{(\ell)}:=\hat F^{(\ell)}(\hat h^{(\ell-1)})-F^{(\ell)}(h^{(\ell-1)})$ (p.38). The equal-norm error orthogonal to the block-input error is

$$\Delta u^{(\ell)}_{\perp}:=\|\Delta u^{(\ell)}\|_2\;\frac{\Delta u^{(\ell)}-\dfrac{\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle}{\|\Delta h^{(\ell-1)}\|_2^2}\Delta h^{(\ell-1)}}{\Big\|\Delta u^{(\ell)}-\dfrac{\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle}{\|\Delta h^{(\ell-1)}\|_2^2}\Delta h^{(\ell-1)}\Big\|_2}.$$

$$\hat h^{(\ell)}_{\mathrm{rem}}=\hat h^{(\ell-1)}_{\mathrm{rem}}+u^{(\ell)}+\begin{cases}\Delta u^{(\ell)}_{\perp}, & 17\le\ell\le48\\ \Delta u^{(\ell)}, & \text{otherwise}\end{cases} \tag{23}$$

$$\hat h^{(\ell)}_{\mathrm{rev}}=\hat h^{(\ell-1)}_{\mathrm{rev}}+u^{(\ell)}+\begin{cases}-\Delta u^{(\ell)}, & 17\le\ell\le48\ \text{and}\ \langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle<0\\ \Delta u^{(\ell)}, & \text{otherwise}\end{cases} \tag{24}$$

Blocks 17-48 are where counteraction is strongest in Qwen3-32B (p.5); for Qwen3-8B the window is blocks 6-23 (p.39). Both interventions keep $\|\Delta u^{(\ell)}\|_2$ at the intervened block, though later block-update errors change along the new trajectory. A deterministic fallback for degenerate projections exists and was never triggered. The same position filter is applied to each modified trajectory (p.38).

Readings (mine). Under removal, Prop. 1 gives $\|\Delta h^{(\ell)}\|^2=\|\Delta h^{(\ell-1)}\|^2+\|\Delta u^{(\ell)}\|^2$ exactly on the intervened blocks, the same quadrature law that the random-init model follows (Eq. 21 below). Under reversal the interaction keeps its size and changes sign. Both keep the full norm of $\Delta u$, including its response part, so they rotate or flip the response and do not delete it. The counterfactual that deletes propagation altogether, $\Delta h^{(L)}=\sum_\ell\Delta u^{(\ell)}_{\mathrm{weight}}$, is not reported. The modified trajectories also need the FP model at every block, so they are oracle constructions, not something a deployed model can do.

### 6. Length-angle decomposition (Prop. 2, Eq. 4, p.5; proof App. C.2, p.18)

For $h^{(\ell)}\ne0$, $\hat h^{(\ell)}\ne0$:

$$\Big(\frac{\|\Delta h^{(\ell)}\|_2}{\|h^{(\ell)}\|_2}\Big)^2=\Big(\frac{\|\hat h^{(\ell)}\|_2}{\|h^{(\ell)}\|_2}-1\Big)^2+2\,\frac{\|\hat h^{(\ell)}\|_2}{\|h^{(\ell)}\|_2}\Big[1-\cos\angle\big(h^{(\ell)},\hat h^{(\ell)}\big)\Big] \tag{4}$$

Proof (p.18): $\|\Delta h\|^2=\|\hat h\|^2+\|h\|^2-2\langle h,\hat h\rangle=(\|\hat h\|-\|h\|)^2+2\|h\|\|\hat h\|(1-\cos\angle)$, then divide by $\|h\|^2$. With equal norms the left side is $2[1-\cos\angle(h,\hat h)]$. The first term is the length-mismatch contribution, the second the angular contribution (p.6).

### 7. Score decomposition at the LM head (Eq. 9, App. C.3, p.18)

With $z_k=\langle w_k,h_{LM}\rangle=\|w_k\|_2\|h_{LM}\|_2\cos\theta_k$, $\hat z_k=\|w_k\|_2\|\hat h_{LM}\|_2\cos\hat\theta_k$ and $\rho=\|\hat h_{LM}\|_2/\|h_{LM}\|_2$:

$$\hat z_k-z_k=(\rho-1)z_k+\rho\,\|w_k\|_2\|h_{LM}\|_2\big(\cos\hat\theta_k-\cos\theta_k\big) \tag{9}$$

Proof: subtract the two expressions and add and subtract $\|w_k\|\|\hat h_{LM}\|\cos\theta_k$. If $\hat h_{LM}=c\,h_{LM}$ with $c>0$ then $\hat z=cz$ and every pairwise ordering is kept (p.18).

### 8. Rotation theorem (Thm. 2, Eqs. 5-7, p.7; proof App. C.4, Eqs. 10-13, pp.19-22)

Definitions: $\alpha:=\angle(h_{LM},\hat h_{LM})$, $\theta_k:=\angle(w_k,h_{LM})$, $\hat\theta_k:=\angle(w_k,\hat h_{LM})$, $\rho:=\|\hat h_{LM}\|_2/\|h_{LM}\|_2$, $\Delta z_k:=\hat z_k-z_k$.

Assumptions (p.7): $d\ge3$; $h_{LM}$, $\hat h_{LM}$, $w_k$ nonzero; $z_k\ne0$; $\alpha,\theta_k\in(0,\pi)$; and, conditional on the measured $\alpha$, the direction of the rotation from $h_{LM}$ to $\hat h_{LM}$ is uniformly distributed over all directions orthogonal to $h_{LM}$. Expansions are as $\alpha\to0^+$ for fixed $d$ and $\theta_k$.

$$\mathbb E\big|\hat\theta_k-\theta_k\big|=\alpha\mu_d+O(\alpha^2),\qquad\mu_d:=\frac{\Gamma\big(\frac{d-1}{2}\big)}{\sqrt\pi\,\Gamma\big(\frac d2\big)}=\sqrt{\frac{2}{\pi(d-1)}}\,\big(1+O(d^{-1})\big) \tag{5}$$

$$\frac{\Delta z_k}{z_k}=(\rho\cos\alpha-1)+\rho\tan\theta_k\sin\alpha\cdot q_k,\qquad q_k^2\sim\mathrm{Beta}\Big(\frac12,\frac{d-2}{2}\Big) \tag{6}$$

$$\mathbb E\Big|\frac{\Delta z_k}{z_k}\Big|=\alpha\,|\tan\theta_k|\,\mu_d+O(\alpha^2)\qquad\text{if }\rho=1 \tag{7}$$

$q_k$ is symmetric about zero. (6) is an exact identity; only the distribution of $q_k$ uses the isotropy assumption.

Proof steps (pp.19-22):

1. *Geometry.* Let $\bar h:=h_{LM}/\|h_{LM}\|$, $\bar w_k:=w_k/\|w_k\|$, $P_\perp:=I-\bar h\bar h^\top$, $\xi_k:=P_\perp w_k/\|P_\perp w_k\|$ (nonzero because $\theta_k\in(0,\pi)$). Then $\bar w_k=\cos\theta_k\,\bar h+\sin\theta_k\,\xi_k$. Likewise $\hat h_{LM}/\|\hat h_{LM}\|=\cos\alpha\,\bar h+\sin\alpha\,\eta$ with $\eta:=P_\perp\hat h_{LM}/\|P_\perp\hat h_{LM}\|$, a unit vector orthogonal to $\bar h$. Define the directional coordinate $q_k:=\langle\eta,\xi_k\rangle$. Taking the inner product of the two decompositions:

$$\cos\hat\theta_k=\cos\theta_k\cos\alpha+\sin\theta_k\sin\alpha\,q_k \tag{10}$$

2. *Distribution of $q_k$.* Under the assumption, $\eta$ is uniform on the unit sphere $S^{d-2}$ of the $(d-1)$-dimensional subspace orthogonal to $h_{LM}$. Represent $\eta\overset{d}{=}g/\|g\|$ with $g=(G_1,\dots,G_{d-1})$ i.i.d. standard normal in an orthonormal basis whose first vector is $\xi_k$. Then $q_k\overset{d}{=}G_1/\sqrt{G_1^2+\dots+G_{d-1}^2}$ and $q_k^2\overset{d}{=}G_1^2/(G_1^2+\sum_{j\ge2}G_j^2)$ with independent $\chi^2_1$ and $\chi^2_{d-2}$, hence $q_k^2\sim\mathrm{Beta}(\tfrac12,\tfrac{d-2}{2})$. Density: $f_d(q)=\dfrac{\Gamma((d-1)/2)}{\sqrt\pi\,\Gamma((d-2)/2)}(1-q^2)^{(d-4)/2}$ on $(-1,1)$; $\mathbb E[q_k]=0$.
3. *Mean absolute value.* $\mathbb E|q_k|=2\dfrac{\Gamma((d-1)/2)}{\sqrt\pi\,\Gamma((d-2)/2)}\displaystyle\int_0^1q(1-q^2)^{(d-4)/2}dq=\dfrac{\Gamma((d-1)/2)}{\sqrt\pi\,\Gamma(d/2)}=\mu_d$. (The integral is $1/(d-2)$ and $\Gamma(d/2)=\tfrac{d-2}{2}\Gamma(\tfrac{d-2}{2})$; this line is mine.) The typical size of $q_k$ is $O(d^{-1/2})$, which is the source of the attenuation.
4. *Projection angle.* With $g_k(\alpha):=\cos\theta_k\cos\alpha+\sin\theta_k\sin\alpha\,q_k$ and $\hat\theta_k=\arccos g_k(\alpha)$: $\dfrac{d\hat\theta_k}{d\alpha}\Big|_{\alpha=0}=-\dfrac{g_k'(0)}{\sqrt{1-g_k(0)^2}}=-\dfrac{\sin\theta_k\,q_k}{\sin\theta_k}=-q_k$. The Taylor remainder is uniform in $q_k\in[-1,1]$ for fixed $\theta_k\in(0,\pi)$, so $\hat\theta_k-\theta_k=-\alpha q_k+O(\alpha^2)$ and taking expectations gives (5).
5. *Relative score.* $\hat z_k/z_k=\rho\cos\hat\theta_k/\cos\theta_k=\rho\cos\alpha+\rho\tan\theta_k\sin\alpha\,q_k$ by (10); subtract one to get (6). At $\rho=1$, $\cos\alpha-1=O(\alpha^2)$ and $\sin\alpha=\alpha+O(\alpha^3)$ give $\Delta z_k/z_k=\alpha\tan\theta_k\,q_k+O(\alpha^2)$ and hence (7).
6. *Finite angle (pp.21-22).* For $A,B\ge0$ and $q\sim f_d$ define

$$\Psi_d(A,B):=\mathbb E_q\big[\,|-A+Bq|\,\big] \tag{11}$$

   With $I_x(a,b)$ the regularized incomplete beta function, splitting the expectation at $q=t:=A/B$ and using symmetry gives $\Psi_d=A\Pr(|q|\le t)+2B\int_t^1qf_d(q)\,dq$, with $\Pr(|q|\le t)=I_{t^2}(\tfrac12,\tfrac{d-2}{2})$ and $2\int_t^1qf_d(q)\,dq=\mu_d(1-t^2)^{(d-2)/2}$:

$$\Psi_d(A,B)=\begin{cases}A, & B=0\ \text{or}\ A\ge B\\[2pt] A\,I_{(A/B)^2}\big(\tfrac12,\tfrac{d-2}{2}\big)+B\mu_d\big[1-(A/B)^2\big]^{(d-2)/2}, & 0\le A<B\end{cases} \tag{12}$$

   At $\rho=1$, $\Delta z_k/z_k=-(1-\cos\alpha)+\tan\theta_k\sin\alpha\,q_k$, so $\mathbb E|\Delta z_k/z_k|=\Psi_d(1-\cos\alpha,\,|\tan\theta_k\sin\alpha|)$ exactly. Since $|\Psi_d(A,B)-\Psi_d(A',B')|\le|A-A'|+|B-B'|$:

$$\mathbb E\Big|\frac{\Delta z_k}{z_k}\Big|=\Psi_d\Big(\frac{\alpha^2}{2},\,\alpha|\tan\theta_k|\Big)+O(\alpha^3) \tag{13}$$

Checks and remarks (mine):

- Numerically, $1/\mu_d=89.667$ at $d=5120$ from the exact gamma ratio, against $\sqrt{\pi(d-1)/2}=89.671$. The paper's predicted attenuation of 89.7× for Qwen3-32B (p.8) therefore corresponds to $d\approx5120$. The paper never prints $d$ for any model.
- Illustration at $\rho=1$, $\alpha=12.47^\circ$ (the measured mean, p.6), $d=5120$ and a hypothetical $\cos\theta_k=0.1$: first-order (7) gives 0.0242, second-order (13) gives 0.0312, the exact $\Psi_d$ 0.0310. The deterministic shift $1-\cos\alpha=0.0236$ is as large as the first-order term, so at the measured angles the regime is not $\alpha\to0$ for the highest-scoring tokens, and (13) is the formula to use there.
- (5)-(7) are expectations over the rotation direction $\eta$ for one fixed token. Fig. 5(A) reports a vocabulary mean for the realized $\eta$ at each position. The two agree only if the directions $\xi_k$ are themselves spread evenly in the subspace orthogonal to $h_{LM}$, so the comparison of 89.7× with the measured 78.6× tests the isotropy of the LM-head rows as much as that of the rotation.

### 9. From scores to log-probabilities (Thm. 3, Eq. 8, p.8; proof App. C.5, p.23)

At one position, with $\Delta\log p_k:=\log\hat p_k-\log p_k$:

$$\begin{aligned}\Delta\log p_k&=\Delta z_k-\log\mathbb E_{j\sim p}e^{\Delta z_j}=\Delta z_k-\mathbb E_{j\sim p}\Delta z_j-\mathrm{KL}(p\,\|\,\hat p)&&\text{(exact)}\\ \Delta\log p_k&=\Delta z_k-\mathbb E_{j\sim p}\Delta z_j+O\big(\mathrm{Var}_{j\sim p}(\Delta z_j)\big)&&\text{(first order)}\\ \Delta\log p_k&=\Delta z_k-\mathbb E_{j\sim p}\Delta z_j-\tfrac12\mathrm{Var}_{j\sim p}(\Delta z_j)+O\big(\mathbb E_{j\sim p}|\Delta z_j-\mathbb E_{i\sim p}\Delta z_i|^3\big)&&\text{(second order)}\end{aligned} \tag{8}$$

The expansions are for uniformly small centered score changes. Proof (p.23): with $Z=\sum_je^{z_j}$ and $\hat Z=\sum_je^{z_j+\Delta z_j}=Z\,\mathbb E_{j\sim p}e^{\Delta z_j}$, $\hat p_k=p_ke^{\Delta z_k}/\mathbb E_{j\sim p}e^{\Delta z_j}$, and $\mathrm{KL}(p\|\hat p)=\mathbb E_{k\sim p}\log(p_k/\hat p_k)=\log\mathbb E_{j\sim p}e^{\Delta z_j}-\mathbb E_{j\sim p}\Delta z_j$. With $m:=\mathbb E_{j\sim p}\Delta z_j$ and $x_j:=\Delta z_j-m$: $\mathbb E_pe^{x_j}=1+\tfrac12\mathbb E_px_j^2+O(\mathbb E_p|x_j|^3)$, so $\log\mathbb E_pe^{x_j}=\tfrac12\mathrm{Var}_{j\sim p}(\Delta z_j)+O(\mathbb E_p|x_j|^3)$.

### 10. Exact softmax identities and ranking conditions (Thm. 4, Eqs. 14-17, App. C.6, pp.23-24)

$$\mathrm{KL}(p\,\|\,\hat p)=\log\mathbb E_{k\sim p}e^{\Delta z_k}-\mathbb E_{k\sim p}\Delta z_k \tag{14}$$

$$-\log\hat p_g+\log p_g=\log\mathbb E_{k\sim p}e^{\Delta z_k}-\Delta z_g\qquad(g\text{ the ground-truth next token}) \tag{15}$$

Both are unchanged when the same scalar is added to every $\Delta z_k$. A unique top-1 token $a$ stays top-1 exactly when

$$z_a-z_j>\Delta z_j-\Delta z_a\quad\text{for every }j\ne a \tag{16}$$

and a unique top-$K$ set $S_K$ is kept exactly when

$$z_a-z_j>\Delta z_j-\Delta z_a\quad\text{for every }a\in S_K,\ j\notin S_K \tag{17}$$

So Flip@1 counts how often relative score changes exceed the original top-1 margin, not how often any score changes (p.24).

### 11. Consequences the paper does not write down (mine)

All of this subsection is my derivation from the paper's equations.

- **(a) Vector form of the score change.** From $\hat h_{LM}=\rho\|h_{LM}\|(\cos\alpha\,\bar h+\sin\alpha\,\eta)$:
  $$\Delta z=(\rho\cos\alpha-1)\,z+\rho\sin\alpha\,\|h_{LM}\|\,W_{LM}\eta .$$
  This is exact and needs no isotropy. Entry $k$ of the second term is $\rho\sin\alpha\,\|h_{LM}\|\,\|P_\perp w_k\|\,q_k$, i.e. the $q_k$ term of (6) multiplied by $z_k$ (use $z_k\tan\theta_k=\|h_{LM}\|\|w_k\|\sin\theta_k=\|h_{LM}\|\|P_\perp w_k\|$). The first term multiplies every logit by $\rho\cos\alpha$. When $\rho\cos\alpha<1$ it is a uniform shrink, equivalent to a temperature of $1/(\rho\cos\alpha)$, and it cannot change any ranking. All ranking changes come from the second term.
- **(b) Absolute score noise is nearly the same for every token.** Under isotropy $\mathbb E q_k^2=1/(d-1)$, so the token-specific term has standard deviation $\rho\sin\alpha\,\|h_{LM}\|\,\|w_k\|\sin\theta_k/\sqrt{d-1}$. Fig. 24 plots $\mathbb E[\cos\theta_{\pi_r}]$ on an axis from $-0.02$ to $0.10$ (p.43; axis ticks printed, curve position visual), so $\sin\theta_k$ is within about 1% of 1 at every rank. The rank trend of the *relative* score change is then the trend of $|\tan\theta_k|\approx1/|\cos\theta_k|=\|w_k\|\|h_{LM}\|/|z_k|$. Rank is defined by $z$, so for comparable row norms the finding that higher-ranked tokens have smaller relative score changes is close to a restatement of the fact that higher-ranked tokens have larger scores. The relative score is also not invariant to adding a constant to all logits, which leaves $p$ unchanged. The invariant statement is the one about log-probabilities.
- **(c) Why top tokens keep their log-probability under equal noise.** By the exact line of (8), $\Delta\log p_k=(\Delta z_k-\mathbb E_{j\sim p}\Delta z_j)-\mathrm{KL}$. The $p$-weighted mean is dominated by the high-probability tokens, so their own noise is largely subtracted out. With independent noise of variance $\sigma^2$ on every score, $\mathrm{Var}(\Delta z_k-\mathbb E_p\Delta z)=\sigma^2\big[(1-p_k)^2+\sum_{j\ne k}p_j^2\big]$, which tends to 0 as $p_k\to1$ and is at least $\sigma^2$ as $p_k\to0$. So the rank trend of Fig. 5(C) would appear even with rank-independent score noise. The paper does not plot absolute $|\Delta z|$ by rank, which would separate the two readings.
- **(d) KL in closed form.** Combining (14) with the expansion in the proof of Thm. 3: $\mathrm{KL}(p\|\hat p)=\tfrac12\mathrm{Var}_{j\sim p}(\Delta z_j)+O(\mathbb E_p|x_j|^3)$. Inserting (a) and averaging over an isotropic $\eta$, with $\bar w_p:=\sum_jp_jw_j$:
  $$\mathbb E_\eta\,\mathrm{KL}\approx\tfrac12(1-\rho\cos\alpha)^2\,\mathrm{Var}_{j\sim p}(z_j)+\frac{\rho^2\sin^2\alpha\,\|h_{LM}\|^2}{2(d-1)}\sum_jp_j\big\|P_\perp(w_j-\bar w_p)\big\|^2 .$$
  The cross term vanishes because it is linear in $\eta$. KL is governed by the $p$-weighted spread of LM-head rows around their $p$-mean, which is zero for a one-token distribution. This is the quantitative form of the paper's remark that KL stays small because it weights tokens by their original probabilities (p.8).
- **(e) CE change against KL.** Subtracting (14) from (15): $\Delta\mathrm{CE}_g=\mathrm{KL}(p\|\hat p)+\mathbb E_{j\sim p}\Delta z_j-\Delta z_g$. If the true next token were distributed as $p$, the last two terms would cancel on average and $\mathbb E[\Delta\mathrm{CE}]=\mathbb E[\mathrm{KL}]$. See Results, part G, for what the data show.
- **(f) Flip condition.** With (a) and $\alpha<90^\circ$, token $j$ overtakes the top-1 token $a$ exactly when $\tan\alpha\,\|h_{LM}\|\,\langle P_\perp(w_j-w_a),\eta\rangle\ge z_a-z_j$. $\rho$ drops out, in line with the remark after Eq. (9) that a pure rescaling keeps every ordering. Under isotropy the left side has standard deviation $\tan\alpha\,\|h_{LM}\|\,\|P_\perp(w_j-w_a)\|/\sqrt{d-1}$, so a flip needs a margin of at most a few multiples of that.

### 12. Quantizers (App. D.1, Eqs. 18-19, p.25; App. E.9, p.41)

**NVFP4 with RTN (p.25).** Each value is a 4-bit E2M1 floating-point code with two levels of shared scale. The signed value set is $\mathcal Q_{E2M1}=\{0,\pm0.5,\pm1,\pm1.5,\pm2,\pm3,\pm4,\pm6\}$, so $q_{\max}=6$. Each row of $W\in\mathbb R^{d_{out}\times d_{in}}$ is cut into consecutive groups $\mathcal G_b$ of 16 entries along the input dimension (the last group zero-padded if needed).

$$s_W=\frac{\max_{i,j}|W_{ij}|}{q_{\max}f_{\max}}=\frac{\max_{i,j}|W_{ij}|}{6\times448} \tag{18}$$

with $f_{\max}=448$ the largest finite E4M3 magnitude. Per group: $\tilde s_b=\dfrac{1}{q_{\max}}\max_{(i,j)\in\mathcal G_b}\Big|\dfrac{W_{ij}}{s_W}\Big|$, $s_b=\mathrm{cast}_{E4M3}(\tilde s_b)$.

$$q_{ij}=\mathrm{RTN}_{\mathcal Q_{E2M1}}\Big(\frac{W_{ij}}{s_Ws_b}\Big),\qquad Q(W)_{ij}=s_Ws_bq_{ij},\qquad(i,j)\in\mathcal G_b \tag{19}$$

RTN picks the nearest E2M1 value and clips to $[-6,6]$. An all-zero tensor or group maps to zero. Quantization is simulated: $Q(W)$ is cast back to the computation dtype before each linear operation, so the experiments measure numerical effect only, not the runtime or memory of a packed 4-bit kernel (p.25).

Remarks (mine): the factor $6\times448$ makes every ideal group scale at most 448, inside the E4M3 range (the paper says this in words, p.25). Storage is $4+8/16=4.5$ bits per weight plus one tensor scale, taking E4M3 as an 8-bit code from its name; the paper prints no bits-per-weight figure (`H-Scale.md` and `MicroscalingFP4.md` record the same 4.5). The rounding mode of $\mathrm{cast}_{E4M3}$ is not specified. The paper's 4-bit setting therefore means about 4.5 bits per weight.

**Weight reconstruction metrics (D.2, p.25).** Frobenius cosine $\langle W,Q(W)\rangle_F/(\|W\|_F\|Q(W)\|_F)$ and relative error $\|Q(W)-W\|_F/\|W\|_F$.

**Asymmetric INT4 (E.9, p.41).** The W4A16_ASYM scheme of llmcompressor: groups of 128 consecutive values along the input dimension, each group range extended to include zero, signed codes $q_{\min}=-8$, $q_{\max}=7$. With group $w_{\min},w_{\max}$:

$$s=\frac{w_{\max}-w_{\min}}{15},\qquad z_{zp}=\mathrm{clip}\Big(\mathrm{round}\Big(q_{\min}-\frac{w_{\min}}{s}\Big),q_{\min},q_{\max}\Big),\qquad q=\mathrm{clip}\Big(\mathrm{round}\Big(\frac ws+z_{zp}\Big),q_{\min},q_{\max}\Big),\qquad\hat w=s(q-z_{zp}),$$

with $z_{zp}$ stored as INT8. Activations stay BF16 and the LM head is not quantized.

**Activation quantization A4 (D.3, p.26).** Weights stay in original precision; the input of every decoder attention and MLP projection is quantized just before the matrix multiplication, with the same E2M1 values and E4M3 scales, in contiguous groups of 16 along the last dimension. The tensor-wide scale is recomputed on every forward pass and followed by one E4M3 scale per group, so it is dynamic and calibration-free. Residual states, normalization layers, embeddings, the KV cache and the LM head stay in original precision. W4A4 combines A4 with W4.

### 13. Growth at random initialization (App. E.1, Eqs. 20-21, pp.28-29)

Taking expectations in Prop. 1:

$$\mathbb E\|\Delta h^{(\ell)}\|_2^2-\mathbb E\|\Delta h^{(\ell-1)}\|_2^2=\mathbb E\|\Delta u^{(\ell)}\|_2^2+2\,\mathbb E\langle\Delta h^{(\ell-1)},\Delta u^{(\ell)}\rangle \tag{20}$$

For random-init Qwen3-32B the ratio of the left side to $\mathbb E\|\Delta u^{(\ell)}\|_2^2$ lies in $[0.9989,1.0003]$ over all 64 blocks (p.28), so errors add in quadrature:

$$\mathbb E\|\Delta h^{(L)}\|_2^2\approx\sum_{\ell=1}^{L}\mathbb E\|\Delta u^{(\ell)}\|_2^2 \tag{21}$$

Three-parameter saturation fit (p.28): $\mathbb E\|\Delta u^{(\ell)}\|_2^2\approx A\,\ell^\beta/(\tau^\beta+\ell^\beta)$ with $A=1.7154\times10^5$, $\beta=1.143$, $\tau=13.31$ (log-scale $R^2=0.99931$, original-scale $R^2=0.99956$). Summing the fit and taking the root reproduces the measured RMS hidden error with $R^2=0.999981$ and a 0.014% difference at block 64. Separate power fits: exponent 0.801 for the hidden-error norm (log-log $R^2=0.997$; standard deviation 0.0014 across per-initialization, per-sequence fits) and 0.302 for the mean relative error (log-log $R^2=0.984$). These back the main text's $\ell^{0.80}$ and $\ell^{0.30}$ (p.3). The paper presents them as descriptive fits over the 64 measured blocks, not as growth laws; an unconstrained intercept comes out negative, which would violate $\Delta h^{(0)}=0$ (pp.28-29).

Checks (mine): the range $[0.9989,1.0003]$ means the interaction is at most 0.11% of $\mathbb E\|\Delta u\|^2$ in size, inside the bound of 0.16% quoted on p.4. Summing the printed fit over $\ell=1..64$ gives $7.2046\times10^6$, root 2684.1, against the printed mean $\mathbb E\|\Delta h^{(L)}\|_2=2683.0$ (Fig. 1). With constant injection, quadrature would give $\ell^{0.5}$; the measured 0.80 reflects injection that itself grows with depth, as expected if a block's update error includes its response to an already larger input error (Sec. 4 above).

Interval slope for the pretrained model (p.29): $\bar s^{\,\mathrm{rel}}_{a:b}:=\big(\mathbb E[\|\Delta h^{(b)}\|/\|h^{(b)}\|]-\mathbb E[\|\Delta h^{(a)}\|/\|h^{(a)}\|]\big)/(b-a)$.

### 14. Remaining definitions used in the experiments

- **Output metrics (p.6).** $\Delta\mathrm{CE}:=\mathrm{CE}_{W4}-\mathrm{CE}_{BF16}$; relative value $\Delta\mathrm{CE}/\mathrm{CE}_{BF16}$; forward $D_{KL}(p\|\hat p)$. With $\pi_r$ the rank-$r$ token under the BF16 scores: $\mathrm{Flip@1}:=\Pr[\mathrm{Top}_1(\hat z)\ne\mathrm{Top}_1(z)]$ and $\mathrm{Ret@}K:=\mathbb E\big[|\mathrm{Top}_K(z)\cap\mathrm{Top}_K(\hat z)|/K\big]$.
- **Position filter (D.3, p.26; E.3, p.32).** $g_i^{\max}:=\max_{\ell\in\{0,\dots,L\}}\big|\|\hat h_i^{(\ell)}\|_2-\|h_i^{(\ell)}\|_2\big|/\|h_i^{(\ell)}\|_2$. Position $i$ is kept if $g_i^{\max}\le0.5$, and the same kept positions are used at every block. Position zero is also dropped from the recurrence analysis, because it is the only prediction conditioned on a one-token prefix (p.26).
- **Coefficient matching (E.4, p.34).** $h_c^{(\ell)}=h_c^{(\ell-1)}+\lambda^{(\ell)}u_c^{(\ell)}$ and $\hat h_c^{(\ell)}=\hat h_c^{(\ell-1)}+\lambda^{(\ell)}\hat u_c^{(\ell)}$ for blocks 36-64, with $\lambda^{(\ell)}$ chosen on the BF16 pass so that the position-averaged $\mathbb E\big(\lambda^{(\ell)}\|u_c^{(\ell)}\|/\|h_c^{(\ell)}\|\big)^2$ on GSM8K equals the C4 value at the same block, then reused on the W4 pass. Only the residual addition is rescaled.
- **Temperature replay (E.11, p.45).** $p_T=\mathrm{softmax}(z/T)$, $\hat p_T=\mathrm{softmax}(\hat z/T)$ for $T\in\{0.5,0.75,1,1.5,2\}$ on fixed score vectors; nothing upstream is recomputed.

## Algorithm

The paper has no algorithm box. The measurement procedure below is my reconstruction from Sec. 2-5 and App. D.3, E.3, E.6, E.7.

```
inputs: FP model M (BF16; FP32 for Gemma3), tokenized sequences (default 64 per dataset, 512 positions each),
        quantizer Q (default: NVFP4 RTN, Eqs. 18-19)
build M_hat: replace W by Q(W) in every attention and MLP linear projection of every block   # fake-quant (p.25)
             embeddings, norms, activations, LM head (and the MoE router) stay in original precision

# 1. Paired teacher-forced trace (Eq. 1)
for each sequence:
    h[0] = h_hat[0] = embed(x)
    for l = 1..L:
        u[l]     = F_l(h[l-1]);          h[l]     = h[l-1] + u[l]
        u_hat[l] = F_hat_l(h_hat[l-1]);  h_hat[l] = h_hat[l-1] + u_hat[l]
        dh[l] = h_hat[l] - h[l];  du[l] = u_hat[l] - u[l]            # per position
    z = W_LM Norm(h[L]);  z_hat = W_LM Norm(h_hat[L])

# 2. Position filter (D.3, E.3)
g_i = max_l | ||h_hat_i[l]|| - ||h_i[l]|| | / ||h_i[l]||;  keep position i iff g_i <= 0.5;  drop position 0

# 3. Recurrence accounting per kept position and block (Prop. 1, Thm. 1)
R2[l]      = ||dh[l]||^2 / ||h[l]||^2
T_add[l]   = (||u[l]||/||h[l]||)^2 * ((||du[l]||/||u[l]||)^2 - R2[l-1])
T_inter[l] = 2 <dh[l-1], du[l]> / ||h[l]||^2
T_align[l] = -2 <h[l-1], u[l]> / ||h[l]||^2 * R2[l-1]
average over positions within a sequence, then over sequences; cumulate over l

# 4. Source split (Eq. 22): one extra block evaluation per block
du_weight[l]   = F_hat_l(h[l-1]) - F_l(h[l-1])
du_response[l] = F_hat_l(h_hat[l-1]) - F_hat_l(h[l-1])
(alternative path: F_hat_l(h_hat) - F_l(h_hat)  and  F_l(h_hat) - F_l(h))

# 5. Interventions (Eqs. 23-24), run online on a window [a, b]
for l = 1..L:
    dh = h_mod[l-1] - h[l-1];  du = F_hat_l(h_mod[l-1]) - F_l(h[l-1])
    removal : if a <= l <= b:                 du <- ||du|| * (du - proj_dh(du)) / ||du - proj_dh(du)||
    reversal: if a <= l <= b and <dh,du> < 0: du <- -du
    h_mod[l] = h_mod[l-1] + u[l] + du

# 6. Output metrics per position: dCE, KL(p || p_hat), Flip@1, Ret@K; LM-head angles alpha, theta_k, theta_hat_k
# 7. Theory curves: Eq. 7 and Eq. 13 at each observed (alpha, theta_{pi_r}) with rho = 1; Thm. 3 expansions
```

Cost. The paper reports no runtime, memory or hardware. From the procedure (mine): everything is forward-only with no gradients; steps 1-3 need two forward passes with all block inputs and outputs kept; step 4 adds one or two block evaluations per block; step 5 runs the FP and modified streams in lockstep. Calibration cost is zero for the default RTN setting. GPTQ and AWQ in App. E.9 use 64 sequences of 512 tokens (p.41); their run time is not given.

## Experimental setup

- **Models (D.3, p.26).** Qwen3-4B, 8B, 14B, 30B-A3B and 32B; OLMo3-7B and OLMo3-32B; OLMoE-1B-7B; Gemma3-4B; Pythia-1.4B and 2.8B. Qwen3-32B is the primary model. Qwen3-30B-A3B and OLMoE are mixture-of-experts (MoE) models. Figure titles print OLMo3-32B as OLMo-3-32B. Largest block index on the plot axes: 64 for Qwen3-32B and OLMo3-32B, 48 for Qwen3-30B-A3B, 36 for Qwen3-4B and 8B, 34 for Gemma3-4B, 32 for OLMo3-7B and Pythia-2.8B, 24 for Pythia-1.4B, 16 for OLMoE (Figs. 1, 6, 9-11, 14). No depth, width or parameter count is stated in the text.
- **Precision of the reference.** BF16 for the original model and all non-quantized operations; Gemma3 uses FP32 for the original pass and all non-quantized operations (Fig. 9 caption, p.29; Fig. 25 caption, p.44).
- **Bit-widths.** Only 4-bit formats: NVFP4 everywhere, plus asymmetric INT4 with group size 128 in App. E.9. No 8, 3 or 2 bits.
- **Tensors quantized (p.2, p.25, p.26).** Default W4: the linear weights of attention and MLP projections in every Transformer block. Not quantized: embeddings, normalization layers, activations, LM head. In MoE layers every expert's gate, up and down projections are quantized, the router is not. A4: inputs of those projections. W4A4: both. The KV cache is never quantized (p.26).
- **Granularity.** NVFP4: groups of 16 along the input dimension with an E4M3 group scale and one tensor scale (p.25). INT4: groups of 128 with scale and zero-point (p.41).
- **Token-level data (D.3, p.26).** C4, WikiText-103 and a set the paper calls GSM8K text. GSM8K text joins each official test-set question with its reference solution and is scored by teacher forcing; it does not measure generated-solution accuracy. Splits for C4 and WikiText-103 are not stated.

| Experiment | Model | Data | Size | Source |
|---|---|---|---|---|
| Default token-level analyses | Qwen3-32B | C4, WikiText-103, GSM8K text | 64 randomly sampled sequences per dataset, 512 next-token positions each | p.26 |
| Cross-model recurrence (Figs. 10-11) | Qwen3-30B-A3B, Qwen3-8B, OLMo3-32B, OLMoE-1B-7B, Gemma3-4B | same three | 128 sequences per model and dataset | p.26, p.30 |
| Cross-model output and LM-head analysis (Table 3, Fig. 25) | Qwen, OLMo, Gemma families | same three | 64 complete inputs per dataset | p.43 |
| PTQ algorithm and format comparison (Figs. 6(B), 21-23) | Qwen3-4B | C4 | 8 evaluation inputs; 64 calibration sequences of 512 tokens, disjoint from them | p.26, p.41 |
| Temperature replay (Fig. 26) | Qwen3-32B | C4, GSM8K text | 8 inputs each | p.26 |
| Random init for Fig. 1 | Qwen3-32B | C4 | 10 independent initializations | p.26 |
| Random init for Fig. 5 | Qwen3-32B | three datasets | 3 fixed, seeded initializations | p.26 |
| Random init for Table 1 | six models | none | 1 instance per model | p.25 |
| Training checkpoints | OLMo3-7B Stage 1 (steps 0, 1k, 10k, 100k, 1M, final); Pythia-1.4B and 2.8B (steps 0, 10k, 50k, final 143k) | C4 for OLMo3 (Fig. 1 caption); not stated for Pythia | - | p.3, p.35 |

- **Benchmarks (D.3, p.26).** Full test splits of ARC-Challenge, ARC-Easy and MMLU; full validation splits of HellaSwag, WinoGrande and TruthfulQA. All zero-shot with no chat template. ARC and HellaSwag use character-normalized candidate likelihoods, MMLU scores answer letters, WinoGrande scores the shared suffix conditioned on each candidate, TruthfulQA reports MC1. All six are multiple-choice likelihood tasks. Error bars come from 10,000 bootstrap estimates (p.27).
- **Aggregation (D.3, pp.26-27).** Mean over positions within an input, then equal weight across inputs; error bars are one sample standard deviation across complete inputs; for random models each initialization-input pair is one sample. Fig. 4(A) uses all 512 positions of each input. Fig. 5(B) keeps ranks 1-10 individually and pools the rest into log-spaced bins, and includes a position-rank pair only if its BF16 score and its FP32-recomputed projection are both positive. Fig. 5(C) keeps all vocabulary rows. The first- and second-order curves in Fig. 5(B) evaluate Eqs. (7) and (13) at each pair's observed $\alpha$ and $\theta_{\pi_r}$ with $\rho=1$; they are not fitted (p.27).
- **Calibration and PTQ implementations (E.9, p.41).** RTN uses no data. For NVFP4, NVIDIA Model Optimizer applies GPTQ with block size 128 and Hessian dampening 0.01, or AWQ-lite with alpha step 0.1, directly to the E2M1 weights and E4M3 group scales. For asymmetric INT4, GPTQ uses the same block size and dampening with static activation ordering, and AWQ uses activation-and-weight duo scaling with 20 grid-search points.
- **Baselines and where numbers come from.** There are no competing explanations or methods to beat. Every number in the paper comes from the authors' own runs; none is copied from another paper.
- **Hardware.** Not stated.

## Results

### A. Weight error is the same for pretrained and random weights (Table 1, p.25)

Per-matrix reconstruction error under direct-cast NVFP4, mean ± SD across weight matrices; one random instance per model.

| Model | Pretrained cos(W, Q(W)) | Pretrained relative error | Random-init cos(W, Q(W)) | Random-init relative error |
|---|---|---|---|---|
| Qwen3-4B | 0.99550 ± 0.00001 | 9.49% ± 0.02% | 0.99548 ± 0.00001 | 9.51% ± 0.01% |
| Qwen3-8B | 0.99551 ± 0.00003 | 9.47% ± 0.03% | 0.99548 ± 0.00001 | 9.51% ± 0.01% |
| Qwen3-14B | 0.99551 ± 0.00004 | 9.47% ± 0.04% | 0.99548 ± 0.00001 | 9.51% ± 0.01% |
| Qwen3-32B | 0.99551 ± 0.00003 | 9.48% ± 0.04% | 0.99547 ± 0.00001 | 9.51% ± 0.01% |
| Pythia-1.4B | 0.99549 ± 0.00002 | 9.50% ± 0.02% | 0.99548 ± 0.00001 | 9.51% ± 0.01% |
| OLMo3-7B | 0.99549 ± 0.00002 | 9.50% ± 0.02% | 0.99548 ± 0.00001 | 9.51% ± 0.01% |

Readings (mine). The spread across matrices is at most 0.04 percentage points, so under absmax NVFP4 every weight matrix gets essentially the same relative perturbation, about 9.5%, or a signal-to-noise ratio of 20.4 dB. The two columns are mutually consistent with an error that is orthogonal to $W$: $1/\sqrt{1+0.095^2}=0.99552$. NVFP4 RTN therefore behaves like weight noise of one fixed relative size on every matrix, and any difference between layers or models has to come from how the network responds, which is the paper's starting point. The main text rounds the cosine to about 0.996 on p.1 and 0.9955 on p.3.

### B. Hidden-error growth, random against pretrained (Fig. 1, p.3; App. E.1, pp.28-29)

End-point labels printed in Fig. 1 (C4):

| Model | Condition | Final mean abs. error norm | Final mean relative error |
|---|---|---|---|
| Qwen3-32B | Random init. | 2683.0 | 1.109 |
| Qwen3-32B | Pretrained | 484.1 | 0.165 |
| OLMo3-7B | Stage-1 step 0 | 254.9 | 0.498 |
| OLMo3-7B | Stage 1 final | 12.6 | 0.136 |

- Ratios stated in the text (p.3): 5.5× and 6.7× for Qwen3-32B; 20.2× and 3.7× for OLMo3-7B. They match the labels (2683.0/484.1 = 5.54, 1.109/0.165 = 6.72, 254.9/12.6 = 20.2, 0.498/0.136 = 3.66; my arithmetic).
- Across pretrained models the final relative hidden error is about 0.15 and $\cos\angle(h^{(L)},\hat h^{(L)})$ about 0.98 on average (p.3).
- Random-init growth: $\mathbb E\|\Delta h^{(\ell)}\|\propto\ell^{0.80}$ and relative error $\propto\ell^{0.30}$ over 64 layers (p.3). The same fit form describes random-init Qwen3-4B, Qwen3-8B and OLMo3-7B step 0; over the four models the hidden-error exponents are 0.70-0.83, the relative-error exponents 0.20-0.33, and the recurrence-predicted final RMS errors are within 0.02% of the measured ones (p.29). Fig. 8(C) prints 0.27 (Qwen3-4B), 0.33 (Qwen3-8B) and 0.20 (OLMo3-7B step 0).
- Pretrained growth is not uniform in depth, so no global exponent is assigned. Over blocks 33-64 the mean per-block increase of the relative error is $1.46\times10^{-3}$ for pretrained Qwen3-32B against $4.45\times10^{-3}$ at random init, stated as 3.1× slower (p.29).
- Other families (Fig. 9, p.29): at the final block random initialization raises the relative hidden error by 7.9× in Qwen3-8B, 5.9× in OLMo3-32B and 4.0× in Gemma3-4B.
- Emergence in training: the interaction cosine is near zero at step 0 and broadly negative at the final checkpoint for OLMo3-7B (Fig. 1(C), p.3) and for Pythia-1.4B and 2.8B (Fig. 14, p.35). Only curves are shown, no numbers.

### C. Recurrence accounting (Sec. 3.2, pp.4-5; Fig. 2; App. E.2-E.3)

Qwen3-32B on C4:

| Quantity | Pretrained | Random init | Source |
|---|---|---|---|
| Root of mean squared final relative error | 0.178 | 1.110 | Fig. 2 |
| Interaction term of Prop. 1 against the block-update term | cancels 50.2% of the summed block-update term over layers 1-48 | at most 0.16% of the block-update term at each layer, in absolute value | p.4 |
| Cumulative $T_{\mathrm{inter}}$ against cumulative $T_{\mathrm{add}}$, layers 1-L | cancels 63.4% | - | p.4 |
| Cumulative $T_{\mathrm{align}}$ against cumulative $T_{\mathrm{add}}$ | cancels 18.4%, mostly in later blocks | - | p.4 |
| $T_{\mathrm{inter}}$ and $T_{\mathrm{align}}$ together | cancel 81.8% | their sum is 0.09% of $T_{\mathrm{add}}$ | p.5 |
| Cumulative $T_{\mathrm{inter}}$ | −0.1105 | - | p.37 |

Derived (mine): the pretrained numbers are mutually consistent. $0.1105/0.634$ gives cumulative $T_{\mathrm{add}}\approx0.174$; $0.174\times(1-0.818)=0.0317=0.178^2$, which also matches the printed total 0.0318 in Fig. 3(B). Cumulative $T_{\mathrm{align}}\approx-0.032$.

Across models. Five further pretrained models on three datasets (15 settings) all show $T_{\mathrm{add}}>0$ and $T_{\mathrm{inter}}<0$ cumulatively, with $T_{\mathrm{align}}$ giving a further reduction of varying size; the signs are unchanged across the tested filter thresholds (p.30; Figs. 10-11, pp.30-31, curves only). The macro-averaged share of $T_{\mathrm{add}}$ cancelled by $T_{\mathrm{inter}}$ is 50.4% with the default filter (Table 2, reproduced under Ablations). For Qwen3-32B the mean final relative hidden error over the three datasets is 0.245 (p.5, p.30), against 0.165 on C4 alone.

### D. Interventions (Sec. 3.3, p.5; Fig. 3(A); App. E.7, pp.38-39; Fig. 18)

| Model, window | Trajectory | Final relative error | KL | Other output metrics |
|---|---|---|---|---|
| Qwen3-32B, blocks 17-48 (Fig. 3(A), C4) | Quantized | 0.165 | 0.045 | - |
| | Counteraction removed | 0.485 | 0.628 | - |
| | Counteraction reversed | 1.387 | 7.856 | - |
| Qwen3-8B, blocks 6-23 (Fig. 18) | W4 | 0.121 (abs. 197.3) | 0.053 | ΔCE +0.04, Flip@1 10.7%, Ret@20 89.2% |
| | Removed | 0.274 (abs. 456.8) | 0.390 | ΔCE +0.26, Flip@1 27.5%, Ret@20 73.6% |
| | Reversed | 0.728 (abs. 1213.2) | 4.316 | ΔCE +3.93, Flip@1 79.1%, Ret@20 27.4% |

- Qwen3-32B: removal raises the final relative hidden error by 2.94× and reversal by 8.41× (p.5). Removal nearly eliminates cumulative $T_{\mathrm{inter}}$, raises cumulative $T_{\mathrm{add}}$ by 4.3× and the final $\mathbb E[(R^{(L)})^2]$ by 8.4× (p.38). The paper reads the rise in $T_{\mathrm{add}}$ as showing that counteraction also limits later added error, beyond its direct negative term (p.5, p.38).
- Qwen3-8B: removal raises cumulative $T_{\mathrm{add}}$ by 2.7× and the final $\mathbb E[(R^{(L)})^2]$ by 4.8× (p.39). The dataset behind Fig. 18 is not stated.
- Ratios from the labels (mine): Qwen3-8B relative error 2.26× and 6.02×; KL rises 14× and 175× for Qwen3-32B and 7.4× and 81× for Qwen3-8B.
- How far removal closes the gap to random init (mine): for Qwen3-32B the removed trajectory ends at 0.485 against 1.109 at random init, so removing counteraction in blocks 17-48 accounts for a factor 2.94 of the 6.7× gap and a factor 2.3 remains.
- Visual: in Figs. 3(A) and 18(B) the reversed curve peaks inside the intervention window and falls back to its printed final value afterwards. In Fig. 17(C) the cumulative $T_{\mathrm{add}}$ of the reversed trajectory drops to strongly negative values right after block 48 and the cumulative $T_{\mathrm{align}}$ follows later, while the cumulative $T_{\mathrm{inter}}$ stays at its high positive level. If that reading is right, the fall is dilution by later updates once $R$ is large (the bracket of $T_{\mathrm{add}}$ turns negative), not a return of counteraction.

### E. Where counteraction comes from (Sec. 5.2, pp.8-9; App. E.6, pp.36-37; Qwen3-32B, C4)

- The mean cosines between native hidden state and update, $\cos\angle(h^{(\ell-1)},u^{(\ell)})$ and $\cos\angle(\hat h^{(\ell-1)},\hat u^{(\ell)})$, are positive in 65.6% and 64.1% of the blocks. The error cosine $\cos\angle(\Delta h^{(\ell-1)},\Delta u^{(\ell)})$ is negative in 82.5% of the blocks (p.8, p.36). So the opposition is specific to errors and is not a general tendency of an update to oppose its input. As block counts (mine): 42 and 41 of 64, and 52 of 63 if the error cosine is defined from block 2 on, which leaves 11 blocks with a non-negative mean cosine. Visual, Figs. 1(C) and 6(A): those are mostly the last blocks.
- The cosine of $\Delta u_{\mathrm{response}}$ with the block-input error is negative in 83% of the blocks and the full $\Delta u$ follows it closely; the cosine of $\Delta u_{\mathrm{weight}}$ stays within 0.02 of zero at every block (p.37).
- Summed over blocks, $T_{\mathrm{inter,response}}$ accounts for 99.9% of the negative cumulative $T_{\mathrm{inter}}$ and $T_{\mathrm{inter,weight}}$ for less than 0.1% (p.9, p.37). This is directional and not a matter of size: $\mathbb E[\|\Delta u_{\mathrm{weight}}\|/\|\Delta u\|]$ is 84% of $\mathbb E[\|\Delta u_{\mathrm{response}}\|/\|\Delta u\|]$ (p.37).
- Alternative path: the weight effect at the quantized input contributes +0.0013 and the response of the original block −0.1118 to the cumulative $T_{\mathrm{inter}}=-0.1105$ (p.37).
- Reading (mine): the alternative path shows that the *full-precision* block, fed the perturbed input, supplies all of the opposition (−0.1118 of −0.1105). Counteraction is a property of how the pretrained network responds to an input perturbation; quantization only supplies the perturbation. The two paths differ by the second-order term (weight error times input error). Its cumulative contribution is about +0.001, roughly 1% of the total; this is a difference of rounded numbers, so only the order of magnitude is meaningful.

### F. The surviving error is mostly a rotation (Prop. 2; Fig. 3(B), p.5; p.6; App. E.3, p.32)

| Qwen3-32B, C4 (Fig. 3(B) labels) | Total | Angular | Length mismatch |
|---|---|---|---|
| Final decoder block | 0.0318 | 0.0305 | 0.0013 |
| LM-head input (after final Norm) | 0.0281 | 0.0267 | 0.0013 |

- The angular term is 88.9-98.7% of the squared relative hidden error across depth (p.6).
- After the final normalization the LM-head input is rotated by 12.47° on average (p.6; the mean of the three dataset values in Fig. 5(A)).
- LM-head input norm, default filter, mean over the three datasets: $\mathbb E|\rho-1|=0.0372$ and $\mathbb E(\rho-1)^2=0.00320$; unfiltered 0.0373 and 0.00324, stated as 0.31% and 1.27% higher (p.32). The main text rounds the first to 3.7% (pp.6-7).
- Derived (mine): on C4 the angular term at the LM-head input corresponds to an RMS rotation of about 9.4° ($\sqrt{0.0267}$ rad), against a mean of 8.26°. The final Norm lowers the squared relative error slightly for this model (0.0318 to 0.0281).

### G. Output metrics (Fig. 4, p.6; Table 3, p.43)

Qwen3-32B, W4 against BF16, per dataset (Fig. 4(A)):

| Metric | C4 | WikiText | GSM8K |
|---|---|---|---|
| ΔCE | +0.019 | +0.034 | +0.040 |
| Relative ΔCE | +0.7% | +1.5% | +3.3% |
| KL | 0.045 | 0.090 | 0.079 |
| Flip@1 | 10.7% | 12.7% | 8.3% |
| Ret@10 | 88.7% | 84.9% | 83.9% |
| Ret@20 | 88.9% | 84.2% | 82.5% |

Qwen3-32B zero-shot accuracy, %, mean ± SD (Fig. 4(A)):

| Model | ARC-C | ARC-E | HellaSwag | MMLU | WinoGrande | TruthfulQA MC1 |
|---|---|---|---|---|---|---|
| BF16 | 61.09 ± 1.41 | 83.42 ± 0.76 | 82.66 ± 0.38 | 80.77 ± 0.33 | 72.85 ± 1.28 | 38.80 ± 1.69 |
| W4 | 61.26 ± 1.42 | 83.33 ± 0.76 | 82.45 ± 0.38 | 80.34 ± 0.34 | 70.48 ± 1.30 | 39.17 ± 1.71 |

Other pretrained models, macro-mean over the three datasets (Table 3, p.43):

| Model | ΔCE | Relative ΔCE (%) | KL |
|---|---|---|---|
| Qwen3-30B-A3B | 0.015 | 0.57 | 0.048 |
| Qwen3-8B | 0.017 | 0.54 | 0.060 |
| OLMo3-32B | 0.006 | 0.24 | 0.019 |

One representative position per dataset (Fig. 4(B)), probability in %, BF16 then W4:

| Dataset | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Rank 5 | Rank 29 | Rank 30 |
|---|---|---|---|---|---|---|---|
| C4 | city 22.1, 18.9 | northern 9.20, 10.1 | central 7.63, 6.13 | part 7.17, 6.13 | southern 5.24, 5.76 | Autonomous 0.488, 0.223 | autonomous 0.458, 0.154 |
| WikiText-103 | July 21.2, 15.5 | November 12.9, 13.7 | April 11.4, 13.7 | February 11.4, 8.29 | March 6.90, 8.29 | till 0.026, 6.7e-03 | en dash 0.025, 2.3e-03 |
| GSM8K | turned 38.9, 44.8 | turns 12.6, 7.78 | drove 11.1, 11.3 | goes 6.76, 7.78 | drives 5.26, 3.24 | starts 0.096, 0.052 | ends 0.096, 0.036 |

- Paper's summary: accuracy falls by 0.43 points on average; Flip@1 is 8.3-12.7%; Ret@10 and Ret@20 are about 85% on average; in these three examples the average relative probability change over ranks 29-30 is 2.5-4.4× that over ranks 1-5 (p.6). My recomputation from the printed values gives 4.4 (C4), 4.1 (WikiText-103) and 2.5 (GSM8K).
- Per-benchmark differences, W4 minus BF16 (mine): +0.17, −0.09, −0.21, −0.43, −2.37, +0.37; mean −0.43. The average is dominated by WinoGrande. Its drop of 2.37 points is 1.3 times the root-sum-square of the two printed SDs (1.82); no paired test is reported.
- Qwen3-32B macro-means over the three datasets (mine): ΔCE 0.031, relative ΔCE 1.8%, KL 0.071. Among the four models with printed three-dataset output metrics, the primary model changes the most.
- ΔCE is about half of KL (mine): 0.42, 0.38 and 0.51 on the three datasets. By consequence (e) in Mathematics Sec. 11, a model whose $p$ matched the data would give equal expectations, so on average the true token's score moves up relative to the $p$-weighted mean shift. One candidate cause is the uniform shrink of consequence (a), which flattens the distribution and helps where the true token scored below the model's own expected score. The paper does not discuss the gap. In perplexity terms (mine) ΔCE of 0.019, 0.034 and 0.040 is +1.9%, +3.5% and +4.1%.
- Grid of the printed probabilities (mine): within each panel of Fig. 4(B) the log-ratios between printed probabilities are multiples of 0.0625 to the printed precision, for example $\ln(9.20/7.63)=0.187=3\times0.0625$ and $\ln(18.9/10.1)=0.627=10\times0.0625$. That is the spacing of bfloat16 between 8 and 16. Logits of both models are therefore compared at BF16 resolution, and neighbouring top tokens can tie exactly (several pairs do, in both models). Thm. 4 assumes a unique top-1 (p.24); how ties are broken for Flip@1 and Ret@K is not described.

### H. LM-head geometry (Sec. 4.2, pp.6-8; Figs. 5, 24, 25)

Mean rotation of the LM-head input and vocabulary-mean absolute change of the projection angle, as printed in Fig. 5(A) (p.7) and Fig. 25(A) (p.44). The last column is my arithmetic.

| Model | C4 | WikiText-103 | GSM8K | Rotation / projection change |
|---|---|---|---|---|
| Qwen3-32B | 8.26°, 0.109° | 12.60°, 0.158° | 16.54°, 0.209° | 75.8, 79.7, 79.1 |
| Qwen3-14B | 6.91°, 0.093° | 9.27°, 0.120° | 13.35°, 0.171° | 74.3, 77.2, 78.1 |
| Qwen3-30B-A3B | 5.80°, 0.119° | 7.84°, 0.166° | 9.94°, 0.224° | 48.7, 47.2, 44.4 |
| OLMo3-7B | 8.51°, 0.189° | 9.53°, 0.211° | 8.39°, 0.226° | 45.0, 45.2, 37.1 |
| OLMo3-32B | 6.14°, 0.151° | 9.55°, 0.216° | 11.09°, 0.234° | 40.7, 44.2, 47.4 |
| OLMoE-1B-7B | 10.13°, 0.181° | 11.38°, 0.204° | 10.58°, 0.192° | 56.0, 55.8, 55.1 |
| Gemma3-4B (FP32 base) | 20.25°, 0.364° | 21.71°, 0.391° | 19.52°, 0.358° | 55.6, 55.5, 54.5 |

- Observation 1 (p.7): for Qwen3-32B the input rotates by about 12.5° while the mean projection-angle change is about 0.159°, an attenuation of 78.6× (the ratio of the two three-dataset means, 12.47° and 0.159°). Eq. (5) predicts $1/\mu_d\approx89.7\times$, which the paper calls close (p.8). Across the six further models the rotation ranges from 5.80° to 21.71° and the projection-angle change from 0.093° to 0.391° (p.43).
- Observation 2 (p.7): the relative score change of the BF16 rank-$r$ token and the log-probability change $\mathbb E|\Delta\log p_{\pi_r}|$ both grow toward lower ranks, and both are much larger at random initialization (Fig. 5(B,C); curves only). The first- and second-order references reproduce the rank trend (p.8, p.43).
- Supporting geometry: the grouped mean of $\cos\theta_{\pi_r}$ falls from the top of the vocabulary toward lower ranks on all three datasets (Fig. 24, p.43; described as a trend of grouped means, not pointwise monotone).
- The paper's reading of the output metrics (p.8): KL stays small because it weights tokens by their original probabilities and those tokens are the best preserved; CE stays small because the probability of the ground-truth token changes little on average.
- Mine: the measured projection-angle change for Qwen3-32B is about 14% larger than the isotropic prediction (0.159° against 12.47°/89.7 = 0.139°). The prediction is compared with data only for Qwen3-32B. For the other models the paper prints no hidden size, so the check cannot be done from the PDF. [FROM MEMORY] With hidden sizes 5120 (Qwen3-14B), 2048 (Qwen3-30B-A3B, OLMoE-1B-7B), 2560 (Gemma3-4B) and, less certainly, 4096 and 5120 for OLMo3-7B and OLMo3-32B, the predicted values would be 89.7, 56.7, 56.7, 63.4, 80.2 and 89.7. The measured attenuations (ratio of the three-dataset means, as the paper computes it for Qwen3-32B: 76.9, 46.3, 55.6, 55.2, 42.2 and 44.6) would then be 0.86, 0.82, 0.98, 0.87, 0.53 and 0.50 of the prediction, i.e. the OLMo3 models would show only half the predicted attenuation. Treat this as a lead to verify, not a finding.

### I. Rare failures (Sec. 5.3, p.9; App. E.3, pp.32-33; Fig. 12)

- About 0.28% of positions are excluded by the norm-gap rule (p.9; 99.72% kept, Table 2). For Qwen3-32B on C4 the rule removes 0.08% of positions; across the 15 cross-model settings it keeps 99.20-99.97% (pp.26-27). The PTQ comparison on Qwen3-4B keeps at least 99.93% (p.41).
- Fig. 12 shows, per model, the excluded position whose $g_i^{\max}$ is closest to that model's median excluded value. All three come from GSM8K text.

| Case | $g_i^{\max}$ | Target token and context | BF16 probability of the target | W4 probability of the target | Largest other change printed |
|---|---|---|---|---|---|
| 1, Qwen3-32B | 0.896 | "5", the quotient in an arithmetic step of a solution | 99.97% | 48.58% | space token from 3.1e-03% to 13.07% |
| 2, Qwen3-8B | 0.628 | "=", inside a multiplication step | 100.00% | 99.99% | ">>" from 2.0e-04% to 9.6e-03% |
| 3, OLMo3-7B | 0.869 | " year", in a sentence about a subscription | 97.81% | 98.87% | " subscription" from 0.555% to 0.017% |

- The paper's conclusion: a large hidden-norm distortion can cause an output failure but does not always (p.9). Only case 1 loses substantial probability on the target, and even there the top-1 token is unchanged: the six printed W4 probabilities sum to 63.0%, so no unlisted token can exceed 48.58% (mine).
- Visual: in cases 1 and 2 the norm ratio leaves the band only in the last blocks; in case 3 it drifts below the band from mid-depth.

## Ablations and sensitivity

**Filter threshold (Table 2, p.32).** Values are macro-averaged over the evaluated model-dataset settings; which settings is not listed.

| Norm-gap threshold | Positions retained | Mean final relative error | Share of cumulative $T_{\mathrm{add}}$ cancelled by $T_{\mathrm{inter}}$ |
|---|---|---|---|
| Unfiltered | 100.00% | 0.148 | 30.4% |
| 1.0 | 99.92% | 0.147 | 57.7% |
| 0.5 (default) | 99.72% | 0.147 | 50.4% |
| 0.25 | 98.62% | 0.144 | 50.2% |
| 0.1 | 89.34% | 0.136 | 51.8% |

The paper's reading: the default changes the mean final error only from 0.148 to 0.147, and counteraction is less effective on the rare trajectories whose norm departs sharply, which appear to exceed what the model can regulate (p.32). Mine: the cancellation share is not monotone in the threshold. Dropping 0.08% of positions moves it from 30.4% to 57.7%, and dropping a further 0.20% moves it back to 50.4%. A ratio of sums of signed terms is dominated by a handful of positions, so the headline shares are conditional on the filter. The column header is written as an expectation of a ratio; whether it is that or a ratio of expectations is not stated.

**Decomposition path (E.6, p.37).** Both exact splits of $\Delta u$ attribute the negative interaction to the input-error response (99.9% under Eq. 22; −0.1118 of −0.1105 under the alternative).

**Second model for the intervention (E.7, p.39).** Qwen3-8B reproduces the Qwen3-32B pattern; numbers in Results D.

**Which tensor is quantized (Sec. 5.1, p.8; E.8, p.40; Qwen3-32B, C4; Figs. 6(A), 19, 20).** The blockwise cosine curve changes little between W4, A4 and W4A4 and stays negative in most blocks; cumulative $T_{\mathrm{inter}}$ is negative in all three.

| Setting | CE diff. | Rel. CE (%) | KL | Flip@1 (%) | Ret@10 (%) | Ret@20 (%) |
|---|---|---|---|---|---|---|
| W4 | 0.019 | 0.78 | 0.044 | 10.6 | 88.8 | 88.9 |
| A4 | 0.019 | 0.76 | 0.039 | 10.0 | 89.8 | 89.9 |
| W4A4 | 0.036 | 1.51 | 0.080 | 14.4 | 85.6 | 85.6 |

The paper's point: the three settings do not give the same output error although their counteraction curves are similar, because output robustness also depends on how much error each block injects and on the LM head (p.40). Mine: W4A4 is close to the sum of the two single settings (0.019 + 0.019 = 0.038 against 0.036; 0.044 + 0.039 = 0.083 against 0.080), as expected if the two error sources are roughly independent and KL is about half the variance of the score error. The W4 row differs slightly from Fig. 4(A) for C4 (KL 0.045, Flip@1 10.7%, Ret@10 88.7%) because Fig. 20 uses only the filtered positions of Fig. 19 (caption, p.40) while Fig. 4(A) uses all 512 positions (p.27).

**PTQ algorithm and weight format (Sec. 5.1, p.8; E.9, pp.41-42; Qwen3-4B, 8 C4 evaluation inputs; Figs. 6(B), 21-23).** Every recipe has negative cumulative $T_{\mathrm{inter}}$. For NVFP4 the blockwise cosine curves of GPTQ and AWQ correlate above 0.998 with the RTN curve (p.41).

| Recipe | CE diff. | Rel. CE (%) | KL | Flip@1 (%) | Ret@10 (%) | Ret@20 (%) |
|---|---|---|---|---|---|---|
| RTN NVFP4 | 0.022 | 0.63 | 0.061 | 11.8 | 88.4 | 88.5 |
| GPTQ NVFP4 | -0.006 | -0.17 | 0.036 | 8.6 | 91.4 | 91.5 |
| AWQ NVFP4 | 0.027 | 0.78 | 0.047 | 10.2 | 90.0 | 89.9 |
| RTN INT4 | 0.122 | 3.54 | 0.103 | 14.6 | 85.6 | 85.4 |
| GPTQ INT4 | 0.015 | 0.44 | 0.042 | 8.9 | 90.6 | 90.6 |
| AWQ INT4 | 0.008 | 0.23 | 0.062 | 11.8 | 88.3 | 88.3 |

The paper's reading: the interaction stays negative and its blockwise geometry changes little, while $T_{\mathrm{add}}$, final relative error and output metrics vary; a stronger cumulative $T_{\mathrm{inter}}$ does not imply better PTQ quality (p.41). Mine:

- Calibration changes how much error is injected, not how it propagates. That is the practical content of the correlation above 0.998.
- CE difference and KL rank the recipes differently. By CE difference: GPTQ NVFP4, AWQ INT4, GPTQ INT4, RTN NVFP4, AWQ NVFP4, RTN INT4. By KL: GPTQ NVFP4, GPTQ INT4, AWQ NVFP4, RTN NVFP4, AWQ INT4, RTN INT4. AWQ INT4 is second by CE difference and fifth by KL. GPTQ NVFP4 has a negative CE difference, i.e. lower CE than BF16, with KL 0.036 and 8.6% top-1 flips. A near-zero or negative log-perplexity change therefore does not mean the distribution is preserved.
- GPTQ and AWQ are calibrated on C4 and evaluated on C4 (disjoint sequences), with 8 evaluation sequences. The negative CE difference may reflect in-domain fitting. There is no out-of-domain evaluation of the calibrated recipes.
- RTN NVFP4 against RTN INT4 (0.022 against 0.122) is not a bit-matched comparison: group size 16 with an 8-bit scale against group size 128 with scale and zero-point.
- Visual, Fig. 21(A): RTN INT4 is the top relative-error curve and GPTQ NVFP4 the bottom one, the same order as their KL.

**Data domain (E.4, p.34; Qwen3-32B).** Relative error grows faster on GSM8K text than on C4 in late blocks. Over blocks 36-64 the coefficient $(\|u^{(\ell)}\|/\|h^{(\ell)}\|)^2$ of $T_{\mathrm{add}}$ is larger on GSM8K; update norms are comparable but hidden-state norms are smaller. Matching the coefficient to its C4 value lowers the final $\mathbb E[(R^{(L)})^2]$ from 0.121 to 0.062, a 48.8% reduction. Output quality is not evaluated for this oracle. Mine: 0.121 is 3.8 times the C4 value of 0.0318.

**Softmax temperature (E.11, p.45; Qwen3-32B, 8 inputs per dataset).** Rankings, Flip@1 and LM-head angles do not depend on $T>0$. Mean forward KL spans 0.0247-0.0661 on C4 and 0.1514-0.3253 on GSM8K text over $T\in\{0.5,0.75,1,1.5,2\}$; the rank trend of the log-probability change persists at every temperature (Fig. 26(C)). Visual: KL falls as $T$ rises on C4.

**Training progress (Fig. 1, p.3; E.5, p.35).** Six OLMo3-7B Stage-1 checkpoints and four Pythia checkpoints per size; counteraction strengthens with training. Curves only.

**Not varied anywhere:** bit-width below 4, group size or scale rule within a format, sequence length, number of evaluation sequences, quantizing the LM head or embeddings, attention against MLP sub-blocks, the random-initialization scheme.

## Limitations

### Stated by the authors

- The mechanisms are analysed for single next-token predictions; how they extend to multi-token generation is not studied (p.9).
- The analysis rests on aggregate statistics and does not characterize every trajectory or output change, especially at rare positions with extreme errors (p.9).
- The LM-head theory assumes a uniformly distributed rotation direction; real rotation directions need not be uniform (p.9).
- Open questions they name: whether training stochasticity produces counteraction (they point to implicit-bias analyses of SGD), and whether the findings can improve PTQ (p.9).
- Caveats stated elsewhere: positions with a large norm gap are excluded from the recurrence aggregates (p.9, p.26); the random-init fits are descriptive, not growth laws (pp.28-29); quantization is simulated and no runtime or memory is measured (p.25); GSM8K text is teacher-forced and is not solution accuracy (p.26); the coefficient-matching intervention is an oracle with no output evaluation (p.34); plotted SDs are per term and need not add up (p.27); similar counteraction curves do not imply similar output error, and a stronger cumulative interaction does not imply better PTQ quality (p.40, p.41); a large norm distortion sometimes but not always breaks the output (p.9).

### Mine

1. **Only the regime where PTQ already works.** Every experiment is at 4-bit formats (NVFP4 at about 4.5 bits per weight, INT4 with group size 128). There is no 3-bit or 2-bit run, which is where PTQ fails and where an explanation would be tested hardest. The abstract's claim of verification across quantization settings covers W4, A4, W4A4, three algorithms and two formats, all at 4 bits.
2. **Headline shares depend on the outlier filter and the depth window.** The cancellation share is 30.4% unfiltered, 57.7% at threshold 1.0 and 50.4% at the default (Table 2). The absolute-norm statistic (50.2%) is quoted over layers 1-48 only, while the relative ones are over 1-L; the 1-64 value for Prop. 1 is not given. By my count from the 82.5%, 11 of 63 blocks have a non-negative mean cosine, and visually they sit mostly at the end of the network.
3. **The decomposition is an accounting identity.** $T_{\mathrm{add}}$ contains the response magnitude and part of the norm-growth dilution (Mathematics Sec. 3 and 4), so the statement that the interaction cancels 63.4% of $T_{\mathrm{add}}$ is not a causal share. The paper's own removal experiment shows $T_{\mathrm{add}}$ rising 4.3× when the interaction is removed.
4. **The interventions are oracle constructions.** They rotate or flip the whole block-update error at fixed norm, including its response part, and need the FP model at every block. They show that the direction of $\Delta u$ matters; they do not show what a network without the mechanism would do. Removing counteraction in blocks 17-48 explains a factor 2.94 of the 6.7× gap to random init; a factor 2.3 is left unexplained (my arithmetic from Figs. 1 and 3).
5. **Random init is a blunt control.** A randomly initialized network differs from the pretrained one in every respect, and the initialization scheme is not described. There is no intermediate control, such as shuffled or spectrum-matched weights, and only one random instance per model in Table 1. The emergence during training is shown as curves for two families (OLMo3-7B and Pythia); no cancellation share is printed for any checkpoint.
6. **No test of whether quantization error is special.** The alternative decomposition suggests the FP block's response to any input perturbation produces the opposition. Gaussian weight noise of matched size, residual-stream noise, or pruning error were not tried, and the link to the cited full-precision result on layers correcting each other is not quantified.
7. **Small or mismatched samples behind some numbers.** The PTQ comparison uses 8 evaluation sequences. The temperature replay uses 8 inputs and gives a GSM8K KL of at least 0.1514 at every tested temperature including $T=1$, while the 64-input Fig. 4(A) reports 0.079 at $T=1$; the paper does not comment. Tables 2 and 3 and the tables inside Figs. 20 and 23 carry no error bars. No seed is given for sequence sampling.
8. **Unstated or inconsistent details.** The dataset behind Fig. 18 is not stated, and its W4 ΔCE for Qwen3-8B (+0.04) is more than twice the three-dataset mean for the same model in Table 3 (0.017), while its KL (0.053) is below the mean (0.060). The main text says the pretrained relative-error curve stops increasing in later layers (p.3), while App. E.1 reports a positive mean slope of $1.46\times10^{-3}$ per block over blocks 33-64 (p.29), about 0.047 of the final 0.165 (my arithmetic). The stated 3.1× slower growth is 3.05 from the printed slopes. Which settings Table 2 averages over is not listed.
9. **The headline relative error is the most favourable dataset.** 0.165 is C4; the three-dataset mean for the same model is 0.245 (p.5), and GSM8K reaches $\mathbb E[(R^{(L)})^2]=0.121$ (p.34).
10. **Output evidence is teacher-forced and multiple-choice.** No generation task, no reasoning or code benchmark, no perplexity. A top-1 flip rate of 8.3-12.7% per position is not small for generation: if flips were independent, a 20-token greedy continuation would be unchanged with probability about 0.10 at a 10.7% rate (my arithmetic). All six benchmarks score candidate likelihoods. WinoGrande falls 2.37 points.
11. **The claim that top-ranked tokens are preferentially preserved is weaker than it reads.** Under the paper's own Eq. (6) the absolute score noise is almost rank-independent, the relative-score trend follows from larger scores at higher rank, the relative score is not invariant to a logit shift, and the log-probability trend would arise from softmax normalization alone (Mathematics Sec. 11 b, c). The predicted attenuation is compared with data for one model only, where it overshoots by 14%.
12. **The output analysis assumes an FP LM head and final Norm.** Quantizing either would add score error that the theory does not cover.
13. **ΔCE understates the distribution shift.** ΔCE is about half of KL on all three datasets and is negative for GPTQ NVFP4. The gap is not discussed.
14. **Rare failures are thinly covered.** Three examples chosen by a fixed rule, all from arithmetic text. The excluded 0.28% of positions correspond to about one position in 357 (my arithmetic), which is frequent at generation lengths, and they are exactly the positions removed from the main statistics.
15. **Block-level only.** $F^{(\ell)}$ lumps attention, MLP and normalization, so the paper cannot say which component produces the response that opposes the error.
16. **Not reproducible from the PDF alone.** No code, no seeds, no hardware, no runtime, no dataset splits for C4 and WikiText-103.

## Relation to other work in this project

- **`SignalNoisePTQ.md`** is the closest note: same family (Qwen3), same question (how error moves across blocks), no method. In that note's notation the block output error splits into propagated $P_l$ (FP block on the perturbed input), source $C_l$ (quantized block on the clean input) and interaction $I_l$. Translation (mine): $C_l=\Delta u_{\mathrm{weight}}$; $P_l=\Delta h^{(\ell-1)}+[F(\hat h)-F(h)]$, the skip path plus the second bracket of this paper's alternative split; and $I_l$ is exactly the difference between this paper's two splits. That note's propagation gain $G_l$ is a ratio of energies and cannot see direction. This paper's $T_{\mathrm{inter}}$ is, up to the small second-order term, the signed cross term inside $\|P_l\|^2$, and the norm growth that enters $G_l$ through its normalization is what this paper books under $T_{\mathrm{align}}$ and partly inside $T_{\mathrm{add}}$. So this paper performs the split that note asked for in its hook 6 (error gain against signal growth): for Qwen3-32B on C4 the interaction cancels 63.4% and norm growth 18.4% of $T_{\mathrm{add}}$. It also answers part of hook 9 there: the direct weight error is uncorrelated with the inherited error under RTN (cosine within 0.02 of zero). Points of tension: that note records propagated error dominating at every depth stage for GPTQ-W3 on Qwen3 up to 14B, while here direct and response parts of $\Delta u$ have comparable norms (ratio 0.84) under NVFP4 RTN on Qwen3-32B. The quantities differ ($P_l$ includes the identity path), so this is not a contradiction. That note's summary that larger models amplify less sits beside this paper's Qwen3-32B having the largest output change of the four models with printed three-dataset metrics (different quantizer and bit-width, so again not a contradiction). Its visual remark that the gain ends above 1 at the last block matches the non-negative interaction cosine in the last blocks here.
- **`QEP.md`** (cited here on p.1 and p.16). QEP's diagnosis is that error accumulates and keeps growing through quantized layers, shown there with an unnormalized metric and only ten quantized blocks; that note already flags that exponential growth is not demonstrated and asks for normalized full-depth curves (its hook 9). This paper supplies them for NVFP4 RTN: relative error grows about as $\ell^{0.30}$ even at random init and more slowly after pretraining, and about half of the injected squared error is cancelled downstream. QEP's refit is an explicit, weight-level version of the correction that this paper finds the network already performs implicitly through its response.
- **`GPTQ.md`, `GPTQv2.md` (GPTAQ), `FirstOrderError.md`.** These notes cover within-layer compensation and the argument that calibration targets should account for accumulated upstream deviation. This paper shows that GPTQ and AWQ leave the propagation geometry untouched (correlation above 0.998 with RTN) and act on the injected error. GPTAQ is cited (p.16) but not run. GPTQ is cited under its ICLR 2023 title OPTQ (p.11).
- **`AWQ.md`.** AWQ's main language-model table, as recorded there, is in perplexity, where the methods at INT4 with group size 128 differ by a few hundredths. Here AWQ-lite on NVFP4 has a larger CE difference than RTN (0.027 against 0.022) but a smaller KL (0.047 against 0.061), and AWQ on INT4 has the smallest CE difference (0.008) with a KL above RTN NVFP4 (0.062). The two metrics disagree about AWQ. That note also records AWQ's remark that RTN is strong at group size 128; here asymmetric RTN INT4 with group size 128 is the worst recipe on Qwen3-4B (CE difference 0.122, about +13% perplexity by my arithmetic).
- **`H-Scale.md`, `FOCUS.md`, `MicroscalingFP4.md`** (NVFP4). `H-Scale.md` and `MicroscalingFP4.md` give the same 4.5 bits per weight. New here: under absmax NVFP4 every matrix has the same relative error, 9.47-9.51%, for pretrained and random weights alike (Table 1), which supports H-Scale's premise that plain weight error is the wrong target. `MicroscalingFP4.md` records weight-only quantization costing about 2% on average on Llama-3.1-8B-Instruct, and computes that weight-only error is 37% of the W4A4 loss under NVFP4 RTN; here W4 costs 0.43 points on Qwen3-32B and accounts for about half of the W4A4 change (CE difference 0.019 of 0.036, KL 0.044 of 0.080). `FOCUS.md` records RTN NVFP4 at W4A4 keeping 96.1% of FP16 on Qwen3-4B.
- **`PerturbationStudy.md`.** That study treats quantization as a perturbation and asks which perturbation shapes hurt at matched norm, with no layer-wise view. This paper adds depth: the same weight perturbation size gives 5.5× different hidden error depending on the network's response.
- **`GuidedQuant.md` and output-aware calibration.** Thm. 3 and Thm. 4 give exact relations between score error and KL or CE. The second-order form, KL about half the $p$-weighted variance of the score error (my corollary), is the quantity an output-aware objective would minimize, and it weights directions by the $p$-weighted spread of LM-head rows.
- **`EvaluatingQuantizedLLMs.md`, `TaskStratifiedScaling.md`, `BF16Tradeoffs.md`, `CalibrationOutliers.md`.** The picture recorded in those notes, that 4-bit weights cost little and (in `CalibrationOutliers.md`) that calibration content matters little at 4 bits for modern models, is consistent with this paper and gets a candidate mechanism here. None of them, and not this paper, tests the mechanism where they report failure (3 bits and below).
- **`MoEQuant.md`.** That note records MoE models losing generation-task accuracy under 4-bit per-channel RTN and GPTQ while perplexity barely moves. Here the two MoE models look like the dense ones on teacher-forced metrics (Table 3, Fig. 10), with experts quantized and the router left in FP (p.25). Teacher-forced ΔCE cannot see the failures that note describes.
- **`ReasoningPTQ.md`, `BrokenOnArrival.md`.** Ternary and uncalibrated 2-3-bit regimes where PTQ breaks; outside this paper's evidence.
- **KV-cache notes (`KIVI.md`, `KVQuant.md` and others).** The KV cache stays FP here (p.26); A4 quantizes projection inputs only.
- **Cited work not in this project** that the argument leans on: the full-precision result that Transformer layers partly cancel earlier contributions (Patrawala et al., 2025; p.8, p.16), input-dependent quantization failures (Chang et al., 2025), training dynamics and PTQ robustness (Catalan-Tatjer et al., 2026), logit-aware final-block quantization (Lee et al., 2026), end-to-end adaptive rounding (Tseng et al., 2026), and a microscaling-format benchmark (Zhang et al., 2026a) (pp.16-17). The first is the one most worth adding to the inbox.

## Open questions and research hooks

1. **Bit-width sweep.** Repeat the accounting at 3 and 2 bits (uniform INT, several group sizes; RTN and GPTQ). Track the cancellation share, the interaction-cosine curve and the share of positions with $g^{\max}>0.5$. If counteraction is a linear response, the share should hold until errors leave the linear regime and the excluded share should jump; Table 2 (30.4% unfiltered against 50.4%) hints at that.
2. **Is quantization error special?** Inject Gaussian weight noise of matched relative size (9.5% per matrix) and Gaussian residual-stream noise at one block. Compare the cosine curves with the quantization ones, and estimate $\mathrm{tr}(J_\ell)/d$ with a Hutchinson estimator against the measured Rayleigh quotient along quantization-error directions.
3. **Per-block gain model.** Measure $r_\ell$ and $c_\ell$ (Mathematics Sec. 4) from the replay $F(\hat h)-F(h)$ and test $e_\ell^2=(1+2c_\ell r_\ell+r_\ell^2)e_{\ell-1}^2+\|w_\ell\|^2$ against the measured error. If it predicts the final error, $\prod_{j>\ell}(1+2c_jr_j+r_j^2)$ is a block-sensitivity weight for mixed precision, to compare with `BAQ.md`, `AMQ.md` and hook 8 of `SignalNoisePTQ.md`.
4. **Pure-accumulation counterfactual.** Compute $\sum_\ell\Delta u^{(\ell)}_{\mathrm{weight}}$ and compare its norm with the actual $\|\Delta h^{(L)}\|$. This measures the net effect of propagation without the non-physical rotation of Eq. 23.
5. **Late blocks.** Late blocks have few or no later blocks to correct them, the interaction cosine is visually non-negative there, and on GSM8K the late $T_{\mathrm{add}}$ coefficient is large (E.4). Test whether extra bits or output-aware calibration in the last $k$ blocks buys more KL reduction per bit than the same budget in the middle.
6. **Explicit against implicit correction.** For GPTAQ and QEP, measure $\cos(\Delta h,\Delta u_{\mathrm{weight}})$ (it should turn negative by construction) and check whether the response-based interaction then weakens (substitution) or adds.
7. **KL formula.** Verify $\mathrm{KL}\approx\tfrac12\mathrm{Var}_p(\Delta z)$ per position and test $\sum_jp_j\|P_\perp(w_j-\bar w_p)\|^2$ as a per-position sensitivity. Use the $p$-weighted LM-head covariance as the metric for final-block calibration.
8. **Anisotropy of the rotation.** Compute, per model, the measured attenuation against $1/\mu_d$ with the true hidden size, and the share of the rotation direction lying in the top singular subspace of $W_{LM}$. The OLMo3 lead in Results H needs checking.
9. **Does the final Norm amplify the error?** For Gemma3-4B, Fig. 25(A) prints a rotation of 19.5-21.7°, which by Prop. 2 at equal norms means $2(1-\cos\alpha)\approx0.115$-$0.142$ at the LM-head input (my arithmetic), while the cumulative squared relative error axes for the same model in Fig. 10 have top ticks of 0.05 and 0.04 (visual: the curve ends below them). For Qwen3-32B on C4 the Norm lowers the error (0.0318 to 0.0281). Measure the error before and after the final Norm for every model.
10. **ΔCE below KL.** Decompose $\mathbb E[\Delta z_g-\mathbb E_p\Delta z]$ into the uniform-shrink part $(\rho\cos\alpha-1)(z_g-\mathbb E_pz)$ and the directional part. If the shrink dominates, a single logit scale fitted after quantization should remove it.
11. **Absolute score noise by rank.** Plot $\mathbb E|\Delta z_{\pi_r}|$ and $\mathbb E|\Delta z_{\pi_r}-\mathbb E_p\Delta z|$ by rank. If the first is flat, the preferential-preservation result reduces to softmax normalization.
12. **Generation.** Measure how far greedy and sampled continuations of BF16 and W4 agree, whether flips sit at low-margin positions as Eq. (16) requires, and how BF16 logit ties are handled.
13. **Rare failures.** Per-domain rate of $g^{\max}>0.5$, which blocks trigger the norm blow-up, and whether a proxy available without the FP model (for example the last-block update norm relative to the hidden norm) flags them. All three shown cases are arithmetic tokens.
14. **Counteraction as a predictor.** Across training checkpoints and learning-rate schedules, does the cancellation share predict PTQ degradation? Can a short noise-injection fine-tune raise it cheaply before quantization?
15. **Sub-block attribution.** Split the response into attention, MLP and normalization contributions and find which carries the opposition.
16. **Across positions and the KV cache.** Extend the recurrence along the sequence for KV-cache quantization, where an error persists over later positions.
17. **Scale.** Rerun Table 3 for Qwen3-4B, 14B and 32B with error bars to see whether output change really grows with size at 4 bits.
18. **Format matching.** Close the gap between RTN NVFP4 and RTN INT4 step by step: INT4 at group size 16 with an 8-bit scale, then the E2M1 grid.

## Reproducibility

- **Code**: none released or promised in the PDF.
- **Quantizer**: NVFP4 RTN as in Eqs. (18)-(19), group size 16, simulated by casting $Q(W)$ back to the compute dtype (p.25). The rounding mode of the E4M3 scale cast is not given.
- **Modules**: attention and MLP linear projections of every block; LM head, embeddings, norms and MoE router untouched (p.25).
- **Data**: 64 randomly sampled sequences of 512 positions from each of C4, WikiText-103 and GSM8K text (official test questions joined with reference solutions); 128 sequences for Figs. 10-11; 8 for the PTQ comparison and the temperature replay (p.26). Sampling seed and the C4 and WikiText-103 splits are not given.
- **Filter**: keep positions with $g_i^{\max}\le0.5$; drop position zero (p.26).
- **Interventions**: blocks 17-48 for Qwen3-32B, 6-23 for Qwen3-8B (p.5, p.39).
- **Calibrated baselines**: 64 C4 sequences of 512 tokens; NVIDIA Model Optimizer GPTQ (block size 128, dampening 0.01) and AWQ-lite (alpha step 0.1) for NVFP4; llmcompressor W4A16_ASYM with GPTQ (static activation ordering) and AWQ (duo scaling, 20 grid points) for INT4 (p.41). Software versions are not given.
- **Benchmarks**: six zero-shot multiple-choice tasks on full splits, no chat template, 10,000 bootstrap resamples (pp.26-27).
- **Random initialization**: 10 independent instances for Fig. 1, 3 fixed seeded instances for Fig. 5, 1 per model for Table 1 (pp.25-26). Seed values and the initialization scheme are not given.
- **Precision**: BF16 reference, FP32 for Gemma3 (p.29).
- **Hardware and runtime**: not reported.
- **Checkpoints**: model names only; no revision identifiers. OLMo3-7B Stage-1 steps 0, 1k, 10k, 100k, 1M and final (Fig. 1); Pythia steps 0, 10k, 50k and final at 143k (Fig. 14).
