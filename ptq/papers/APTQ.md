# APTQ: Attention-aware Post-Training Mixed-Precision Quantization for Large Language Models

- **PDF**: `ptq/inbox/pdf/APTQ.pdf` (title on p.1 matches the paper named in the task, arXiv 2402.14866)
- **Authors (p.1)**: Ziyi Guan (1,2,*), Hantao Huang (1,*), Yupeng Su (1), Hong Huang (1), Ngai Wong (2), Hao Yu (1); * equal contribution
- **Affiliations (p.1)**: (1) School of Microelectronics, Southern University of Science and Technology, Shen Zhen, China; (2) Department of Electrical and Electronic Engineering, University of Hong Kong, Hong Kong, China
- **Venue (p.1)**: 61st ACM/IEEE Design Automation Conference (DAC '24), June 23-27, 2024, San Francisco; ACM, 6 pages; https://doi.org/10.1145/3649329.3658498
- **arXiv stamp (p.1)**: arXiv:2402.14866v2 [cs.LG], 16 Apr 2024
- **Code**: none. No code or repository link appears on any page (pp.1-6).

## Read coverage

- 6 pages total (page count confirmed on the PDF), all read in full: main text pp.1-6, acknowledgement and the 19-entry reference list on p.6. Nothing was skimmed. **There is no appendix** and no supplementary material in this version.
- Read two ways: the page-marked text (`ptq/inbox/text/APTQ.txt`) and the rendered pages of both PDF chunks (`p001-003.pdf`, `p004-006.pdf`). Equations 1-18, Algorithm 1, Tables 1-3 and Figures 1-2 were checked on the rendered pages; the text layer was used to confirm glyphs (for example that Eq. 2 carries no square). The render is small, so a single misread sub/superscript in Eq. 4, Eq. 15 or Algorithm 1 is possible.
- Recovered completely: all table cells; all eight data labels and the four legend values of Figure 2 (p.5).
- Not recoverable: the curves of the inset plot in Figure 1 (p.3; Hessian value against block number, three series). No values are printed, so none are quoted. The small integer matrices drawn in Figure 1 are illustrations, not measurements.
- Tags: [FROM MEMORY] = not in the PDF. "(mine)" = my derivation, arithmetic or judgment. Numbers from other papers are cited to the notes in `ptq/papers/`, not to their PDFs. Notes read in full for this purpose: GPTQ, OWQ, AWQ, SliMLLM, LLM-QAT-verified, LLM-FP4. Notes read in part (the sections cited): OBC, SpQR, BiLLM, BRECQ, GuidedQuant, GPTQv2, FirstOrderError, AMQ, BAQ, Q-Palette, QuantizationSurvey, and single table lines of MagR and DuQuant.

## Core problem

GPTQ-type PTQ quantizes one linear layer at a time against its own output, $\lVert WX-\hat WX\rVert_2^2$ (Eq. 1, p.2). For the query, key, value and output projections of an attention module this ignores the matmuls and the softmax that lie between each projection and the module output; the paper calls the result sub-optimal, most of all at low bit-widths (p.1, p.2).

Claimed fix, in two parts:

1. **Attention-level reconstruction target.** For the four attention projections, measure the error at the output of the whole multi-head attention module, $\lVert F(W)-F(\hat W)\rVert_2^2$ (Eq. 5, p.3), build a Hessian from first derivatives of that output (Eq. 7-13, p.3), and plug it into the OBQ/GPTQ quantize-and-compensate update (Eq. 16-17, p.3). Feed-forward layers keep GPTQ's Hessian (p.3).
2. **Trace-based mixed precision.** Use each layer's average Hessian trace as a sensitivity score; keep high-trace layers at 4 bits and drop the rest to 2 bits, with the ratio $R$ of 4-bit weights setting the average width (Sec. 3.3, Eq. 18, p.4).

Setting: weight-only PTQ of LLaMA-7B and LLaMA-13B, motivated by edge deployment (p.1).

## Mathematics

The paper states no theorem. The method rests on four objects: the layer-wise objective, the OBQ update, a Gauss-Newton Hessian of the attention output, and the Hessian trace as a sensitivity score.

### Layer-wise baseline (Sec. 3.1, p.2)

Objective (Eq. 1):

$$\arg\min_{\hat W}\ \lVert WX-\hat WX\rVert_2^2$$

OBQ step as printed (Eq. 2-4), with $H_F=2X_FX_F^T$ and $F$ the set of not-yet-quantized weights:

$$w_q=\arg\min_{w_q}\frac{\mathrm{quant}(w_q)-w_q}{[H_F^{-1}]_{qq}} \quad (2)\qquad
\delta_F=-\frac{w_q-\mathrm{quant}(w_q)}{[H_F^{-1}]_{qq}}\cdot(H_F^{-1})_{:,q} \quad (3)$$

$$H^{-1}_{-q}=\Big(H^{-1}-\frac{1}{[H^{-1}]_{qq}}\,H^{-1}_{:,Q}\,H^{-1:}_{q}\Big)_{-p} \quad (4)$$

Eq. 2 and Eq. 4 are misprinted relative to OBQ/GPTQ (`GPTQ.md` Eq. 2-3; `OBC.md` Lemma 1). The intended forms are

$$w_q=\arg\min_{w_q}\frac{(\mathrm{quant}(w_q)-w_q)^2}{[H_F^{-1}]_{qq}},\qquad
H^{-1}_{-q}=\Big(H^{-1}-\frac{1}{[H^{-1}]_{qq}}H^{-1}_{:,q}H^{-1}_{q,:}\Big)_{-q}.$$

Step the paper skips (mine). Fix coordinate $q$ at its quantized value and choose the cheapest compensation under a quadratic model $\tfrac12\delta^TH\delta$:

$$\min_\delta\ \tfrac12\delta^TH\delta\quad\text{s.t.}\quad e_q^T\delta=\mathrm{quant}(w_q)-w_q .$$

Stationarity of the Lagrangian gives $H\delta+\lambda e_q=0$, so $\delta=-\lambda H^{-1}e_q$; the constraint gives $\lambda=(w_q-\mathrm{quant}(w_q))/[H^{-1}]_{qq}$. Hence $\delta=-\frac{w_q-\mathrm{quant}(w_q)}{[H^{-1}]_{qq}}H^{-1}_{:,q}$, which is Eq. 3, and the loss increase is $\tfrac12\lambda^2[H^{-1}]_{qq}=\tfrac12(w_q-\mathrm{quant}(w_q))^2/[H^{-1}]_{qq}$, which is why the selection rule needs the square. Two facts used later: the step holds for any symmetric positive-definite $H$, and it is unchanged when $H$ is multiplied by a constant.

### Attention-level objective and Hessian (Sec. 3.2, p.3)

$F$ now denotes the attention output as a function of the weights (the symbol is reused). Objective (Eq. 5), with $W$ fixed and $\hat W$ the variable:

$$\arg\min_{\hat W}\ \lVert F(W)-F(\hat W)\rVert_2^2$$

Hessian as printed (Eq. 6) and its truncation (Eq. 7). The paper calls the truncation the Levenberg-Marquardt approximation (citing Optimal Brain Damage, ref. [9]) and justifies it by the need for a positive-definite, invertible matrix:

$$H_{\hat W}=2\cdot\Big(F'(\hat W)\cdot F'(\hat W)^T+[F(W)-F(\hat W)]\cdot F''(\hat W)\Big) \quad (6)$$

$$H_{\hat W}=2\cdot[F'(\hat W)\cdot F'(\hat W)^T] \quad (7)$$

Filling in (mine). Vectorise: $w\in\mathbb R^p$, $f=\mathrm{vec}\,F\in\mathbb R^m$, $r(\hat w)=f(w)-f(\hat w)$, $J=\partial f/\partial\hat w\in\mathbb R^{m\times p}$, $L=r^Tr$. Then

$$\nabla L=-2J^Tr,\qquad \nabla^2L=2J^TJ-2\sum_{k=1}^m r_k\,\nabla^2f_k .$$

- With $F'=J^T$ the first term is Eq. 7. The second term carries a minus sign when the residual is written $F(W)-F(\hat W)$ as in Eq. 6. The printed plus sign is a slip with no effect, since the term is dropped.
- At $\hat w=w$ the residual is zero, so $\nabla L=0$ and $\nabla^2L=2J^TJ$ exactly. Eq. 7 is exact at the full-precision point. What is approximate is using that matrix for a finite perturbation: $L(w+\delta)\approx\delta^TJ^TJ\delta=\lVert J\delta\rVert^2$ is the linearisation $F(w+\delta)\approx F(w)+J\delta$.
- So the method treats the softmax to first order. The $F''$ term discarded by Eq. 7 is the only place where curvature of the softmax would enter.
- $J^TJ$ is positive semi-definite, and positive definite only when $J$ has full column rank. The paper mentions no dampening; GPTQ adds 1% of the mean diagonal (`GPTQ.md`, p.5 of that paper).
- Eq. 6-7 write the derivatives at $\hat W$. Whether the matrix is computed once at the full-precision weights or refreshed during the sweep is not stated.

Feed-forward layers: $F$ is a plain linear layer and $H_F=2X_FX_F^T$, the GPTQ Hessian (p.3).

### Derivatives for the four projections (p.3)

$F(W,X)=\mathrm{MultiHead}(Q,K,V)$ (Eq. 8). Each projection is differentiated with the other three held constant (p.3).

$$\frac{\partial F}{\partial W^O}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_H)^T\,\frac{\partial F}{\partial X} \quad (9)$$

$$\frac{\partial F}{\partial W^V}=M^T\,\frac{\partial F}{\partial X}\,(W^O)^T \quad (10)$$

$$M_h=\mathrm{softmax}\!\Big(\frac{QW_h^Q(W_h^K)^TK^T}{\sqrt{d_k}}\Big)V,\qquad M=[M_1,\dots,M_H] \quad (11)$$

$$\frac{\partial F}{\partial W_h^Q}=\frac{1}{\sqrt{d_k}}\,Q^T\,\frac{\partial F}{\partial N}\,\mathbb P_h^T\,KW_h^K \quad (12)$$

$$\frac{\partial F}{\partial W_h^K}=\frac{1}{\sqrt{d_k}}\,K^T\,\mathbb P_h\,\frac{\partial F}{\partial N}^{T}\,QW_h^Q \quad (13)$$

$$N_h=\frac{QW_h^Q(W_h^K)^TK^T}{\sqrt{d_k}},\qquad N=[N_1,\dots,N_H] \quad (14)$$

$$\mathbb P_h=(\dots,\ E^h_{n\times n},\ \dots)_{n\times nH} \quad (15)$$

The Hessian of each projection is obtained by inserting its derivative into Eq. 7 (p.3). Algorithm 1 line 7 writes $H^K_{\hat W}=2[\frac{\partial F}{\partial W^K}\cdot\frac{\partial F}{\partial W^K}^T]$ (p.4), and Figure 1 labels the Hessian of $W^Q$ as coming from Eq. 12 and that of $W^V$ from Eq. 10 (p.3).

What these expressions are (mine). The paper gives no shapes and does not define $Q$, $K$, $V$, $\partial F/\partial X$ or $\partial F/\partial N$. Reading Eq. 11 and 14 in a row-vector convention: inputs $Q,K,V\in\mathbb R^{n\times d}$ ($n$ tokens), $W_h^Q,W_h^K,W_h^V\in\mathbb R^{d\times d_k}$, $W^O\in\mathbb R^{Hd_k\times d}$ with head slices $W_h^O$, and

$$A_h=\mathrm{softmax}(N_h),\quad M_h=A_hV,\quad \mathrm{head}_h=M_hW_h^V,\quad F=\sum_h M_hW_h^VW_h^O .$$

For any scalar $\ell(F)$ with upstream gradient $G=\partial\ell/\partial F$, reverse-mode differentiation gives, with $C=\mathrm{Concat}(\mathrm{head}_h)$ and $a_{h,t}^T$ row $t$ of $A_h$:

$$\frac{\partial\ell}{\partial W^O}=C^TG,\qquad \frac{\partial\ell}{\partial W_h^V}=M_h^TG(W_h^O)^T,\qquad \frac{\partial\ell}{\partial A_h}=G(W_h^O)^T(W_h^V)^TV^T,$$

$$\Big[\frac{\partial\ell}{\partial N_h}\Big]_{t,:}=\Big[\frac{\partial\ell}{\partial A_h}\Big]_{t,:}\big(\mathrm{diag}(a_{h,t})-a_{h,t}a_{h,t}^T\big),$$

$$\frac{\partial\ell}{\partial W_h^Q}=\frac{1}{\sqrt{d_k}}Q^T\frac{\partial\ell}{\partial N_h}KW_h^K,\qquad \frac{\partial\ell}{\partial W_h^K}=\frac{1}{\sqrt{d_k}}K^T\Big(\frac{\partial\ell}{\partial N_h}\Big)^TQW_h^Q .$$

These coincide term by term with Eq. 9, 10, 12, 13 once $\partial F/\partial X$ is read as $G$ and $\frac{\partial F}{\partial N}\mathbb P_h^T$ as $\partial\ell/\partial N_h$. $\mathbb P_h$ is the $n\times nH$ selector with an identity block in position $h$ (Eq. 15), so $N_h=N\mathbb P_h^T$, and Eq. 9, 12 and 13 then have the shapes of $W^O$, $W_h^Q$ and $W_h^K$. In Eq. 10, with $M$ the concatenation of Eq. 11, only the per-head blocks $M_h^T\frac{\partial F}{\partial X}(W_h^O)^T$ are gradients of anything. So Eq. 9-13 are back-propagation formulas for weight-shaped gradients. Three things needed to turn them into numbers are missing from the paper:

1. The scalar being differentiated, that is the seed $\partial F/\partial X$. The gradient of the Eq. 5 loss is zero at the full-precision point, so it cannot be that loss evaluated there.
2. The softmax Jacobian $\mathrm{diag}(a)-aa^T$. It is hidden inside $\partial F/\partial N$ and never written, although softmax is the stated motivation.
3. How the result becomes the single $d_{col}\times d_{col}$ matrix that Algorithm 1 inverts and shares across all rows, and how calibration samples are aggregated. A weight-shaped gradient $G_W$ gives a matrix $2G_WG_W^T$ over the input dimension; the paper does not say that this is what is done.

### What the exact Gauss-Newton matrices look like (mine)

Single head for brevity; several heads add cross-head blocks of the same form. Let $A=\mathrm{softmax}(N)$, $M=AV$, $U=VW^VW^O$ (so $F=AU$), $q_t^T$ and $a_t^T$ the $t$-th rows of $Q$ and $A$, and $S_t=\mathrm{diag}(a_t)-a_ta_t^T$. With column-stacking $\mathrm{vec}$ and the identity $\mathrm{vec}(AXB)=(B^T\otimes A)\mathrm{vec}(X)$, the left Kronecker factor acts on the output index of the weight and the right factor on its input index.

| Projection | First-order change of $F$ | $H=2J^TJ$ |
|---|---|---|
| $W^O$ | $\Delta F=C\,\Delta W^O$, with $C=MW^V$ | $2\,I\otimes C^TC$ |
| $W^V$ | $\Delta F=M\,\Delta W^V\,W^O$ | $2\,(W^OW^{O\,T})\otimes(M^TM)$ |
| $W^Q$ | $\Delta F_{t,:}=\tfrac{1}{\sqrt{d_k}}\,q_t^T\,\Delta W^Q\,B_t$, with $B_t=(W^K)^TK^TS_tU$ | $\tfrac{2}{d_k}\sum_t (B_tB_t^T)\otimes(q_tq_t^T)$ |
| $W^K$ | $\Delta F_{t,:}^T=\tfrac{1}{\sqrt{d_k}}\,D_t^T\,\Delta W^K\,p_t$, with $p_t=(W^Q)^Tq_t$, $D_t=K^TS_tU$ | $\tfrac{2}{d_k}\sum_t (p_tp_t^T)\otimes(D_tD_t^T)$ |

Readings:

1. Output projection: the attention-level Hessian is exactly GPTQ's, because $C$ is that layer's own input. Implemented exactly, APTQ changes nothing for $W^O$.
2. Value projection: the input-side factor is the second moment of the attention-mixed inputs $M=\mathrm{softmax}(N)V$, where GPTQ uses the raw inputs ($V^TV$ in this convention). Output channels are coupled through $W^OW^{O\,T}$.
3. Query and key projections: softmax enters only through $S_t$, its Jacobian at the full-precision point. A token whose attention row is close to one-hot has $S_t\approx 0$ and drops out; GPTQ's $2Q^TQ$ counts every token equally. This token reweighting is the concrete content of attention-awareness.
4. Only $W^O$ has the form (identity over outputs) $\otimes$ (one input-side matrix) that lets all output channels (GPTQ's rows) share one inverse Hessian (the row decoupling in `OBC.md` Sec. 2.2). For $W^V$, $W^Q$, $W^K$ a shared matrix needs a further reduction, for instance summing the per-output diagonal blocks: $\bar H^V=2\lVert W^O\rVert_F^2\,M^TM$, $\bar H^Q=\tfrac{2}{d_k}\sum_t\lVert B_t\rVert_F^2\,q_tq_t^T$, $\bar H^K=\tfrac{2}{d_k}\sum_t\lVert p_t\rVert^2\,D_tD_t^T$. The paper does not say which reduction it uses, nor whether it is per head (Eq. 12-13 are per head; Algorithm 1 has one $H^K$).
5. Scale: the Eq. 3 update is invariant to $H\to cH$, so the constants $2$, $1/d_k$, $\lVert W^O\rVert_F^2$ do not affect the 4-bit step. They do multiply the trace used for bit allocation.

### Update rule (Eq. 16-17, p.3)

$$E=-\frac{w_q-\mathrm{quant}(w_q)}{([H^{-1}_{\hat W}]_{qq})} \quad (16)\qquad \delta_F=E\cdot(H^{-1}_{\hat W})_{:,q} \quad (17)$$

This is Eq. 3 with $H_F$ replaced by $H_{\hat W}$. $E$ is called the quantization error, $w_q$ the weights currently being quantized, and $\delta_F$ the update to the not-yet-quantized weights of the same layer; the same rule is applied to all four projections (p.3). By the derivation above it is the optimal one-coordinate compensation for the quadratic model with that $H$, and nothing more.

### Mixed precision (Sec. 3.3, p.4)

Sensitivity of a layer is the average trace of its Hessian; a higher trace is taken to mean more influence on the output and receives the higher bit-width (p.4). Average width, with $R$ the proportion of weights at 4 bits (Eq. 18):

$$\text{average bits}=4\times R+2\times(1-R)$$

The related-work section says the trace is computed directly from the truncated Hessian, whereas HAWQ-V2 estimates it with Hutchinson's method (p.2).

What the trace measures (mine). For the Gauss-Newton matrix, $\mathrm{tr}(H)=2\lVert J\rVert_F^2$, the summed squared sensitivity of the attention output to each weight. For a feed-forward layer, $\mathrm{tr}(2XX^T)=2\sum_t\lVert x_t\rVert^2$, the input energy, which does not depend on the weights. If rounding errors are zero-mean and independent with variance $\sigma^2$, then $\mathbb E[\delta^TH\delta]=\sigma^2\,\mathrm{tr}(H)$, and for a uniform grid $\sigma^2\approx\Delta^2/12$ with $\Delta\propto\mathrm{range}/(2^b-1)$. Demoting a layer from 4 to 2 bits multiplies $\Delta^2$ by $(15/3)^2=25$, so the predicted cost is proportional to $\mathrm{tr}(H_l)\cdot\mathrm{range}_l^2$, not to the trace alone. The paper ranks by the average trace only and states no normalisation. [FROM MEMORY] HAWQ-V2's score multiplies the average trace by the squared norm of the quantization perturbation.

### Assumptions

- Stated: the full-precision weights are fixed and only $\hat W$ moves (p.3); one projection is treated at a time with the other three constant (p.3); the second-derivative term of Eq. 6 is dropped (p.3); layers are scored independently for bit allocation (p.4).
- Required but unstated (mine): perturbations small enough for the linearisation; calibration statistics representative of test inputs; a positive-definite matrix after whatever reduction and dampening are used.

## Algorithm

Algorithm 1 (p.4), paraphrased. Values and steps that the printed box omits are flagged.

```
inputs: FP weights W, lazy block size B (no value given), quantizer quant, 4-bit ratio R
Step 1: quantize everything at 4 bits
for each linear layer:
    attention projection (k_proj is the case shown; q, v, o are said to be alike):
        G <- derivative of the attention output w.r.t. this weight   # Eq. 13 / 12 / 10 / 9
        H <- 2 G G^T                                                 # Eq. 7
    feed-forward layer:
        H <- 2 X X^T                                                 # p.3, not in the box
    for i = 0, B, 2B, ...:
        for j = i, ..., i+B-1:
            Qw[:, j]     <- quant(W[:, j])
            E[:, j-i]    <- (W[:, j] - Qw[:, j]) / [H^-1]_jj          # Eq. 16
            W[:, j:i+B]  <- W[:, j:i+B] - E[:, j-i] * H^-1[., j:i+B]  # Eq. 17
    store the layer's average Hessian trace
Step 2: mixed precision
rank layers by average Hessian trace, highest first
choose the layers that stay at 4 bits from the ranking and R
quantize with the resulting 2/4-bit assignment
output: quantized weights with scale and zero-point
```

How the printed box differs from this paraphrase and from GPTQ's Algorithm 1 (`GPTQ.md`):

- Only the key projection is spelled out (a branch on the layer name containing `self_attn.k_proj`, lines 6-10); line 11 says the Q, V and O projections get similar updates. Feed-forward layers do not appear in the box.
- The Hessian assignment (line 7) and the trace computation (line 12) sit inside both column loops. Read literally the Hessian would be rebuilt for every column. I read both as once-per-layer operations.
- No Cholesky step, although Sec. 3.1 (p.2) mentions GPTQ's Cholesky reformulation. Line 10 multiplies by a column slice of the inverse Hessian over all rows, where GPTQ uses row $j$ of the upper Cholesky factor.
- No lazy update of the columns beyond the current block. GPTQ's final line, which pushes the accumulated block error to all later columns, has no counterpart, so as printed the compensation never leaves the current $B$-column block.
- No dampening term.
- $B$ is an input without a value. The experiments state a group size of 128 (p.4); in GPTQ's usage that is the quantization group, a different parameter from the lazy block size, and the paper does not define it or say whether $B$ is also 128.
- Step 2 is prose only (lines 16-22): rank the layers by trace from highest to lowest, "starting with the previously established 4-bit quantization" (Guan et al., Algorithm 1 line 17, p.4), select layers from the traces and $R$, then apply the 2/4-bit mix.

Not specified for Step 2 (p.4):

- the unit that is ranked. Sec. 4.4 (p.5) contrasts APTQ with giving every layer of a block the same width, which implies individual linear layers;
- how $R$, defined over weights (p.4), is met when layers differ in size, and the average width actually achieved. Only nominal Eq. 18 values are reported;
- whether attention projections (module-level Hessian) and feed-forward layers ($2XX^T$) are ranked in one list. The Figure 1 inset plots an MLP series beside two attention series (p.3), which suggests they are;
- whether traces come from the full-precision model or from the sequential 4-bit pass (line 12 places the computation inside Step 1);
- whether 2-bit layers are re-quantized from the original weights with the same compensation, and whether later layers are recalibrated on the changed inputs;
- any normalisation of the trace.

Printed annotations in the Figure 1 inset (p.3): blocks 02 and 11 marked 4-bit, blocks 19 and 28 marked 2-bit, and a marker labelled APTQ:60% (drawn in the render as a dashed vertical line on the block-number axis). Visually, all three series are largest in the first blocks and close to the axis afterwards (no values printed). If traces fall with depth, ranking by trace is close to a cut by depth (mine); see the hooks below. [FROM MEMORY] LLaMA-7B has 32 blocks and LLaMA-13B 40, so $R$ = 90, 80, 70, 60 % are not whole numbers of blocks for 7B (28.8, 25.6, 22.4, 19.2); unless $R$ is only approximate, the 7B settings cannot be a pure block-level cut.

Model-level order (block by block, inputs propagated through quantized blocks, as in `GPTQ.md` p.6 of that paper) is not described. The only hint is the statement that the comparison with GPTQ uses identical configurations (p.4).

Cost: nothing is reported. No complexity, wall-clock time or peak memory appears anywhere (pp.1-6). For orientation, the GPTQ sweep costs $O(\max\{d_{row}d_{col}^2,\,d_{col}^3\})$ per layer (`GPTQ.md`, p.4 of that paper). APTQ adds gradient computation through the attention module for four matrices per block and a second quantization stage for the 2-bit layers (mine; not quantified). Calibration cost: 128 segments of 2048 tokens (p.4).

## Experimental setup

- **Models**: LLaMA-7B and LLaMA-13B, the original LLaMA family of ref. [17] (p.1, p.4; Table 2, p.6). Perplexity is reported for LLaMA-7B only (Table 1, Figure 2, Table 3).
- **Quantized tensors**: weights of linear layers only. The method text covers the attention q/k/v/o projections and the feed-forward layers (p.3; Algorithm 1, p.4). Activation and KV-cache quantization are never mentioned (pp.1-6). Whether embeddings and the output head stay in FP16 is not stated.
- **Bit-widths**: uniform 4-bit (row APTQ), and per-layer mixes of 4-bit and 2-bit named APTQ-R, with R the percentage of 4-bit weights (p.5): R = 90, 80, 75, 70, 60, 50 % for 3.8, 3.6, 3.5, 3.4, 3.2, 3.0 average bits (Table 2), plus a 2.8-bit point in Figure 2.
- **Granularity**: one bit-width per layer (p.4); group size 128 in all experiments (p.4), not defined in the paper and taken here to mean GPTQ-style quantization groups; the output is described by scale and zero-point (Algorithm 1, p.4), which implies an affine uniform grid. Symmetric or asymmetric range, clipping and any grid search are not specified.
- **Calibration**: 128 segments of 2048 tokens sampled at random from C4 (p.4), the GPTQ setting (`GPTQ.md`, p.6 of that paper).
- **Evaluation**: perplexity on C4 and WikiText-2 (p.5); zero-shot accuracy on PIQA, Hellaswag, ARC-Easy, ARC-Challenge and WinoGrande with the EleutherAI lm-evaluation-harness (p.5), cited as v0.3.0 (ref. [7], p.6). The perplexity protocol (split, number and length of evaluation segments) is not described.
- **Baselines**: perplexity: GPTQ, OWQ, LLM-QAT, PB-LLM-20% (Table 1). Zero-shot: RTN, SmoothQuant, FPQ (the LLM-FP4 method), LLM-QAT, GPTQ, PB-LLM 30% and 10% (Table 2).
- **Source of baseline numbers**: the paper says the comparison with GPTQ uses identical configurations (p.4) and that all methods are evaluated on one common platform (p.5). It does not say which rows were re-run and which were copied. The RTN row is attributed to ref. [12], the LLM-QAT paper (Table 2). My cross-checks are under Limitations.
- **Hardware**: one NVIDIA A100 with 80GB (p.4).
- **Seeds, variance, runtime**: not reported.

## Results

**Table 1 (p.5), LLaMA-7B perplexity:**

| Method | Avg bit | C4 | WikiText-2 |
|---|---|---|---|
| LLaMa-7B (FP16) | 16 | 5.22 | 5.68 |
| GPTQ | 4.0 | 5.62 | 8.14 |
| OWQ | 4.01 | 5.56 | 7.15 |
| LLM-QAT | 4.0 | 7.40 | 10.90 |
| PB-LLM-20% | 3.4 | 20.61 | 17.19 |
| APTQ | 4.0 | 5.23 | 6.45 |
| APTQ-75% | 3.5 | 5.54 | 6.54 |
| APTQ-50% | 3.0 | 6.24 | 6.76 |

**Figure 2 (p.5), LLaMA-7B C4 perplexity against the 4-bit ratio.** Every point has a printed label giving perplexity and average bits; the x-axis is the ratio of 4-bit weights. The R column is my mapping through Eq. 18.

| R (4-bit share) | 40% | 50% | 60% | 70% | 75% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|
| Average bits | 2.8 | 3.0 | 3.2 | 3.4 | 3.5 | 3.6 | 3.8 | 4.0 |
| C4 perplexity | 7.3 | 6.24 | 5.99 | 5.78 | 5.54 | 5.45 | 5.28 | 5.23 |

Reference lines in the legend: FP16 5.22, OWQ 4-bit 5.56, GPTQ 4-bit 5.62, LLM-QAT 4-bit 7.40.

**Table 2 (p.6), zero-shot accuracy, LLaMA-7B:**

| Method | Avg bit | PIQA | Hellaswag | Arc-E | Arc-C | WinoGrande | Avg |
|---|---|---|---|---|---|---|---|
| FP16 | 16 | 79.2 | 76.2 | 72.8 | 44.7 | 69.9 | 68.56 |
| RTN | 4.0 | 77.3 | 72.7 | 68.8 | 43.1 | 66.9 | 65.76 |
| SmoothQuant | 4.0 | 76.4 | 68.1 | 67.3 | 39.6 | 66.0 | 63.48 |
| FPQ | 4.0 | 77.8 | 75.0 | 72.4 | 41.7 | 69.0 | 66.60 |
| LLM-QAT | 4.0 | 78.3 | 74.0 | 70.0 | 41.7 | 69.0 | 66.60 |
| GPTQ | 4.0 | 76.0 | 69.4 | 66.9 | 43.0 | 66.7 | 64.40 |
| PB-LLM 30% | 4.1 | 78 | 74.3 | 69.0 | 42.3 | 69.7 | 66.66 |
| PB-LLM 10% | 2.7 | 67.8 | 68.1 | 58.7 | 39.6 | 67.4 | 60.32 |
| APTQ | 4.0 | 78.6 | 75.7 | 72.4 | 44.4 | 69.3 | 68.08 |
| APTQ-90% | 3.8 | 78.8 | 75.9 | 73.6 | 43.5 | 69.4 | 68.24 |
| APTQ-80% | 3.6 | 78.0 | 75.3 | 70.2 | 43.7 | 69.5 | 67.34 |
| APTQ-75% | 3.5 | 77.5 | 74.5 | 68.7 | 44.2 | 70.2 | 67.02 |
| APTQ-70% | 3.4 | 77.6 | 73.4 | 66.9 | 41.3 | 68.9 | 65.62 |
| APTQ-60% | 3.2 | 76.8 | 72.1 | 63.1 | 39.3 | 69.5 | 64.16 |
| APTQ-50% | 3.0 | 74.5 | 68.3 | 57.9 | 36.4 | 65.3 | 60.48 |

**Table 2 (p.6), zero-shot accuracy, LLaMA-13B** (PB-LLM cells are printed as dashes):

| Method | Avg bit | PIQA | Hellaswag | Arc-E | Arc-C | WinoGrande | Avg |
|---|---|---|---|---|---|---|---|
| FP16 | 16 | 80.3 | 79.0 | 74.8 | 47.9 | 72.7 | 70.94 |
| RTN | 4.0 | 79.1 | 76.8 | 72.6 | 46.5 | 70.5 | 69.10 |
| SmoothQuant | 4.0 | 77.9 | 74.2 | 76.3 | 45.5 | 69.7 | 68.72 |
| FPQ | 4.0 | 79.4 | 77.7 | 72.8 | 47.3 | 71.5 | 69.74 |
| LLM-QAT | 4.0 | 79.4 | 77.7 | 72.8 | 47.3 | 71.5 | 69.74 |
| GPTQ | 4.0 | 79.8 | 77.7 | 73.2 | 45.9 | 72.6 | 69.84 |
| APTQ | 4.0 | 79.9 | 78.8 | 73.9 | 47.0 | 72.1 | 70.34 |
| APTQ-90% | 3.8 | 79.4 | 78.8 | 73.8 | 47.8 | 72.6 | 70.48 |
| APTQ-80% | 3.6 | 79.5 | 78.2 | 72.8 | 46.5 | 72.6 | 69.92 |
| APTQ-75% | 3.5 | 79.3 | 77.6 | 71.8 | 46.1 | 73.2 | 69.60 |
| APTQ-70% | 3.4 | 78.3 | 77.5 | 71.4 | 46.3 | 72.5 | 69.20 |
| APTQ-60% | 3.2 | 78.6 | 74.2 | 69.5 | 44.2 | 69.5 | 67.20 |
| APTQ-50% | 3.0 | 74.4 | 71.2 | 64.1 | 41.0 | 68.0 | 63.74 |

**Table 3 (p.6), ablation, LLaMA-7B C4 perplexity:**

| Method | 4-bit ratio | Avg bit | Perplexity |
|---|---|---|---|
| Manual block-wise | 75% | 3.5 | 5.84 |
| APTQ-75% | 75% | 3.5 | 5.54 |
| Manual block-wise | 50% | 3.0 | 7.04 |
| APTQ-50% | 50% | 3.0 | 6.24 |

There are no appendix results; the paper has no appendix.

Derived from the tables (my arithmetic; I recomputed every row average of Table 2):

- 4 bits, LLaMA-7B (Table 1): APTQ against the GPTQ row is 5.23 vs 5.62 on C4 (-0.39) and 6.45 vs 8.14 on WikiText-2 (-1.69). APTQ against FP16 is +0.01 on C4 and +0.77 on WikiText-2.
- Zero-shot at 4 bits (Table 2): APTQ against the GPTQ row is 68.08 vs 64.40 on 7B (+3.68) and 70.34 vs 69.84 on 13B (+0.50). On 7B the GPTQ row is below the RTN row (64.40 vs 65.76).
- Average zero-shot drop from FP16 at 4.0 / 3.8 / 3.6 / 3.5 / 3.4 / 3.2 / 3.0 bits: 7B 0.48 / 0.32 / 1.22 / 1.54 / 2.94 / 4.40 / 8.08; 13B 0.60 / 0.46 / 1.02 / 1.34 / 1.74 / 3.74 / 7.20.
- Against plain 4-bit RTN, APTQ is lower from 3.4 bits down on 7B (65.62 vs 65.76) and from 3.2 bits down on 13B (67.20 vs 69.10).
- All 28 printed row averages equal the mean of their five task entries except FPQ on 7B: the entries average 67.18, the printed value is 66.60.

## Ablations and sensitivity

- **Only one ablation exists (Table 3, p.6)**: trace-based allocation against a manual scheme that gives all layers of a block the same width (p.5). APTQ is lower by 0.30 at 3.5 bits and by 0.80 at 3.0 bits, on C4 perplexity for LLaMA-7B. Which blocks the manual scheme sets to 2 bits is not stated. No WikiText-2 or zero-shot numbers are given for the ablation.
- **Sensitivity to R, C4 perplexity (Figure 2)**: the cost of each step down is +0.05 (100 to 90%), +0.17 (90 to 80%), +0.33 (80 to 70%), +0.21 (70 to 60%), +0.25 (60 to 50%), +1.06 (50 to 40%) (my arithmetic). The curve bends sharply below 3.0 bits.
- **Sensitivity to R, perplexity by dataset (Table 1)**: from 4.0 to 3.5 to 3.0 bits C4 rises by 0.31 then to 1.01 in total, WikiText-2 by 0.09 then to 0.31 in total (my arithmetic).
- **Sensitivity to R, zero-shot (Table 2)**: ARC-Easy is the most bit-sensitive task (7B: 72.4 at 4.0 bits to 57.9 at 3.0 bits, -14.5; 13B: 73.9 to 64.1, -9.8). WinoGrande is the least (7B: 69.3 to 65.3, and still 69.5 at 3.2 bits).
- **Not ablated**: the attention-level Hessian in isolation (the only evidence is the APTQ and GPTQ rows at 4 bits in Tables 1-2); which of the four projections carries the gain; the sensitivity metric (trace against anything else except the manual scheme); calibration size, source or seed; group size; block size; a 2/3/4-bit alphabet; uniform 2-bit or 3-bit; any model beyond 7B for perplexity.

## Limitations

**Stated by the authors**: none. The paper has no limitations section and no caveat on scope anywhere (pp.1-6).

**Mine, on the method:**

1. The central step is under-specified. $\partial F/\partial X$ and $\partial F/\partial N$ in Eq. 9-13 are undefined, the softmax derivative is never written, and the reduction to one shared $d_{col}\times d_{col}$ matrix is not given (p.3). With no code link, the attention-level Hessian cannot be reproduced from the PDF.
2. The treatment of softmax is first-order. Eq. 7 drops the only term that carries curvature of $F$. The abstract's wording about the nonlinear effect of attention outputs on the entire model (p.1) overstates this twice: the model is a linearisation, and the objective (Eq. 5) is the output of one attention module, not of the network.
3. For the output projection the exact attention-level Hessian is GPTQ's (see Mathematics). No per-projection ablation shows where the gain arises.
4. Feed-forward layers keep GPTQ's objective (p.3). With $d$ = 4096 and $D$ = 11008 for LLaMA-7B (`OWQ.md`, Eq. 13 of that paper), the three MLP matrices hold 135.3M of 202.4M weights per block, 66.8% (my arithmetic). The attention-aware part touches one third of the weights.
5. The trace ranking has no perturbation or range factor and no stated normalisation, compares Hessians of two different definitions (module-level for attention, $2XX^T$ for MLP), and is additive over layers. Scale constants that leave Step 1 unchanged change the trace (see Mathematics).
6. The objective uses the same input on both sides; error from already-quantized upstream layers is not modelled.

**Mine, on evaluation and baselines:**

7. **C4 protocol.** The FP16 C4 perplexity of 5.22 matches no convention recorded in this project for LLaMA-7B: 7.08 (`SpQR.md` Table 1 p.9; also `SliMLLM.md` Table 9, `MagR.md` Table 6, `DuQuant.md` Table D8), 7.34 (`OWQ.md` Table 12 p.11), 7.2 (`LLM-QAT-verified.md` Table 2 p.7). It is also below the WikiText-2 value (5.68), the reverse of the usual ordering. The split and segment count are not stated. Calibration is drawn from C4 (p.4), so C4 perplexity is not zero-shot (as `GPTQ.md` notes for GPTQ), and overlap between calibration and evaluation text cannot be ruled out from the PDF.
8. **Near-lossless only on the calibration distribution.** At 4 bits APTQ loses 0.01 on C4 and 0.77 on WikiText-2 (Table 1). In SpQR's and OWQ's own tables the C4 and WikiText-2 losses are of similar size, for GPTQ (0.35 and 0.45; 0.43 and 0.42) and for OWQ (0.33 and 0.26) (my arithmetic from the table in item 9). A 77-fold asymmetry is consistent with fitting the calibration distribution; the paper has no experiment that tests this (no third dataset, no change of calibration set). The baseline rows of APTQ's Table 1 show the same asymmetry in weaker form (GPTQ 0.40 and 2.46, OWQ 0.34 and 1.47), so part of the cause lies in the pipeline or the protocol and not only in the method.
9. **Baseline numbers do not match the baselines' own papers.** LLaMA-7B perplexity, every cell in the order WikiText-2 / C4:

   | Source | FP16 | GPTQ 4-bit | Other 4-bit rows |
   |---|---|---|---|
   | APTQ Table 1 (p.5) | 5.68 / 5.22 | 8.14 / 5.62 | OWQ 4.01: 7.15 / 5.56; LLM-QAT: 10.90 / 7.40; APTQ: 6.45 / 5.23 |
   | `SpQR.md` Table 1 (p.9) | 5.68 / 7.08 | 6.13 / 7.43 | RTN: 6.43 / 7.93 |
   | `OWQ.md` Tables 2, 12 (pp.6, 11) | 5.68 / 7.34 | 6.10 / 7.77 | OWQ 4.01: 5.94 / 7.67 |
   | `AWQ.md` Table 4 (p.7), g128 | 5.68 / - | 6.22, reordered 5.83 / - | AWQ: 5.78 / - |
   | `SliMLLM.md` Table 12 (p.20), g128, WikiText2 calibration | 5.68 / - | 5.85 / - | AWQ: 5.81 / - |
   | `LLM-QAT-verified.md` Table 2 (p.7), W4-A16-KV16 | 10.4 / 7.2 | 17.4 / 8.4 | LLM-QAT: 10.9 / 7.4 |

   - The WikiText-2 FP16 value is 5.68 in every PTQ source, so that column is comparable. APTQ's GPTQ row (8.14) is about 2 points worse than GPTQ elsewhere (5.85 to 6.22), and its OWQ row (7.15) is 1.21 worse than OWQ's own number (5.94). The nearest matches to 8.14 in these notes are 3-bit GPTQ results (8.13 in `OWQ.md` Table 2). I cannot determine the cause from the PDF.
   - **APTQ's own 4-bit WikiText-2 result (6.45) is worse than every GPTQ 4-bit number in the other four PTQ sources.** The claim of surpassing earlier methods holds only against the baseline values printed in APTQ's Table 1.
   - On C4 the baseline losses in APTQ's table (GPTQ +0.40, OWQ +0.34) agree with those papers' own losses (+0.35 to +0.43, +0.33); only the absolute level differs. So the C4 baselines look re-run under APTQ's protocol, while the WikiText-2 baselines are the anomalous ones.
   - The LLM-QAT row (WikiText-2 10.90, C4 7.40) equals LLM-QAT's own Table 2 values (10.9, 7.4), which are measured against that paper's FP16 of 10.4 and 7.2 and, for one of the two matching rows, with 8-bit activations. Placed next to APTQ's FP16 (5.68, 5.22), a loss of 0.5 and 0.2 reads as 5.22 and 2.18.
   - The PB-LLM-20% row has C4 above WikiText-2 (20.61 vs 17.19), the ordering of the standard protocol and the opposite of this table's FP16 row. Table 1 uses PB-LLM at 20% and Table 2 at 10% and 30%, without explanation.
   - Table 2: the FPQ row cannot be matched to the W4A16 FPQ row recorded in `LLM-FP4.md` (Table 1 p.7 of that paper: PIQA 77.8, HellaSwag 55.8, WinoGrande 69.9, ARC-e 74.9, ARC-c 40.4), and that table has no W4A16 block for 13B.
10. **No uniform 3-bit baseline.** At 3.0 to 3.5 average bits APTQ is compared only with 4-bit methods and PB-LLM. Uniform 3-bit numbers for LLaMA-7B on WikiText-2 from other notes: AWQ 6.35 and reordered GPTQ 6.53 at g128 (`AWQ.md` Table 4); OWQ 6.66 at 3.01 bits and 6.41 at 3.1 bits (`OWQ.md` Table 2); GPTQ 6.55, AWQ 6.46, SliM-LLM 6.40 at g128 with WikiText2 calibration (`SliMLLM.md` Table 1). APTQ-50% at 3.0 nominal bits is 6.76 and APTQ-75% at 3.5 bits is 6.54 (Table 1). These are cross-paper numbers from different pipelines and calibration sets, so not a controlled result, but they give no sign that a 2/4-bit mix beats uniform 3 bits. SpQR and SqueezeLLM are criticised in related work (p.2) and AWQ is not cited; none is compared.
11. **No seeds or variance.** Table 2 is non-monotone in ways that expose the noise level: 3.8 bits beats 4.0 bits on the average for both models (68.24 vs 68.08; 70.48 vs 70.34); APTQ-90% ARC-Easy on 7B (73.6) and APTQ-75% WinoGrande on both models (70.2, 73.2) exceed FP16 (72.8; 69.9, 72.7). Margins of a few tenths, such as APTQ-75% against OWQ on C4 (5.54 vs 5.56), cannot be read as differences.
12. **Bit accounting.** Average bits are the nominal Eq. 18 values. If group size 128 means quantization groups as in GPTQ, the per-group scale and zero-point are not counted; `AMQ.md` (Sec. 3.1 of that paper) counts 0.25 bit per weight for that setting. Embeddings and head are not discussed. The OWQ row is listed at 4.01 bits, a different accounting.
13. **Scope.** Two models of one family; perplexity on 7B only; five multiple-choice tasks; no generation task. No model size, memory, latency or energy measurement despite the edge-device motivation and the venue; hardware support for per-layer 2/4-bit kernels is not discussed.
14. **Ablation.** One table, two operating points, one metric, with an unspecified manual baseline.

**Mine, claims the tables do not support:**

15. The abstract (p.1) and conclusion (p.6) give 5.22 as APTQ's 4-bit C4 perplexity. Table 1 gives 5.23 for APTQ; 5.22 is the FP16 value.
16. Sec. 4.2 (p.5) says perplexity at 3.5 and 3.0 bits stays comparable to 4-bit GPTQ. On C4 the 3.0-bit model is 6.24 against 5.62; the statement holds on WikiText-2 only because of the 8.14 GPTQ value.
17. Sec. 4.2 (p.5) says configurations below 3 bits still beat 4-bit LLM-QAT. There is one such point (2.8 bits, 7.3 vs 7.40, Figure 2), and the LLM-QAT value comes from another protocol (item 9). By the same yardstick the manual block-wise scheme at 3.0 bits (7.04, Table 3) also beats it.
18. Sec. 4.3 (p.5) says APTQ at 3.6 or 3.5 bits beats most 4-bit models. True for 7B. For 13B at 3.5 bits (69.60) it beats two of five 4-bit rows (RTN 69.10, SmoothQuant 68.72) and loses to FPQ, LLM-QAT (69.74) and GPTQ (69.84).
19. Related work (p.2) promises better accuracy than PB-LLM at the same model size. Table 2 has no size-matched pair. Near 4 bits APTQ is ahead (68.08 at 4.0 bits vs PB-LLM 30% 66.66 at 4.1 bits, 7B); at the low end APTQ-50% at 3.0 bits (60.48) is level with PB-LLM 10% at 2.7 bits (60.32) while using more bits. Table 1 pairs APTQ-75% at 3.5 bits (C4 5.54, WikiText-2 6.54) with PB-LLM-20% at 3.4 bits (C4 20.61, WikiText-2 17.19), but the PB-LLM row appears to come from another protocol (item 9).
20. The introduction (p.1) claims an advantage over GPTQ at ultra-low bit-widths. No table contains a GPTQ row below 4 bits.

**Mine, errors in the PDF:**

21. Eq. 2 lacks the square and Eq. 4 has wrong indices (p.2); Eq. 6 has the wrong sign on the second term (p.3); the text after Eq. 13 calls $h$ the n-th head (p.3).
22. PB-LLM is described as 1-bit plus FP16 (p.2), but the listed average bits 2.7 / 3.4 / 4.1 for 10 / 20 / 30 % equal $8p+(1-p)+1$, i.e. 8-bit salient weights plus one index bit (my arithmetic); `BiLLM.md` (p.2 of that paper) also records PB-LLM's salient weights as INT8.
23. Table 2: the FPQ and LLM-QAT rows for 13B are identical in all six cells; the FPQ average on 7B (66.60) equals the LLM-QAT average and not the mean of its own entries (67.18). SmoothQuant ARC-Easy on 13B (76.3) is above FP16 (74.8).
24. PIQA is expanded as Predictive Question Answering (p.5). [FROM MEMORY] It stands for Physical Interaction: Question Answering.
25. Sec. 4.3 (p.5) introduces Table 2 as a comparison with PTQ methods on LLaMA-7B; the table includes a QAT method and 13B.

## Relation to other work in this project

- **GPTQ / OBC** (`GPTQ.md`, `OBC.md`): APTQ is GPTQ's column sweep with a different Hessian for the four attention projections and the same Hessian for MLP layers (p.3), plus a second stage for bit allocation. Calibration and hardware are GPTQ's. What it adds is a module-scope target. What it loses is the row decoupling that makes one shared inverse Hessian exact (see Mathematics); the paper does not address this.
- **QuantizationSurvey** (`QuantizationSurvey.md`, p.37 of that paper): places APTQ at module scope with BoA and TurboBoA, on the grounds that Q and K perturbations jointly change the attention probabilities that carry V errors to the output. APTQ handles this one matrix at a time with the others constant (p.3), so the joint effect is only first-order and sequential.
- **OWQ** (`OWQ.md`, Table 13, p.12 of that paper): protecting weak columns in key and query together gives 11.26, while query plus value without key gives 111.57. That is strong evidence of Q/K coupling, consistent with APTQ's premise, and a reason to doubt that treating Q and K separately is enough. APTQ's OWQ numbers contradict OWQ's own (Limitations item 9).
- **GuidedQuant** (`GuidedQuant.md`, Eq. 6-7 of that paper): replaces $X^TX$ by $X^T\mathrm{Diag}(\partial\ell/\partial z_j)^2X$, with an explicit reduction (averaging over groups of output channels) and stated cost. My exact form of APTQ's Q/K Hessian is the same kind of token-reweighted second moment, with the attention output in place of the end loss. GuidedQuant states precisely what APTQ leaves undefined.
- **BRECQ** (`BRECQ.md`, Sec. 2.2-2.4, and p.6 of that paper): the same Gauss-Newton argument at block scope with a Fisher-weighted output error. BRECQ also criticises layer-additive sensitivity for mixed precision because it ignores off-diagonal loss; APTQ's Step 2 is exactly such a ranking.
- **LLM-QAT** (`LLM-QAT-verified.md`, Table 5, p.9 of that paper): in QAT, adding attention or hidden-state matching to logit distillation made results worse (zero-shot average 63.1 to 61.1 and 34.9). APTQ reports gains from matching the attention output in PTQ. The settings differ, so this is a tension rather than a contradiction. LLM-QAT is also the source of an unmatched baseline row (item 9).
- **GPTAQ and FOEM** (`GPTQv2.md`, `FirstOrderError.md`): both modify the same OBS step, one by targeting the full-precision model's output on full-precision inputs, the other by keeping the first-order term once latent weights have drifted. APTQ keeps GPTQ's symmetric target and zero-gradient assumption; all three changes are orthogonal in form.
- **SliM-LLM** (`SliMLLM.md`): asserts that layer-wise or block-wise mixed precision of the APTQ kind does not hold up at 2 bits (p.3 of that paper) and uses group-wise N-1/N/N+1 allocation instead. It lists APTQ at 3 bits as 6.76 on WikiText-2 (its Table 1) and 6.24 on C4 (its Table 9), which are the APTQ-50% values of Table 1 here. The C4 value is below SliM-LLM's own FP16 C4 of 7.08, so the protocol mismatch of item 7 has propagated into a later paper's table.
- **AMQ, BAQ, Q-Palette** (`AMQ.md`, `BAQ.md`, `Q-Palette.md`): later bit-allocation work. AMQ searches per-layer widths in {2, 3, 4} using measured single-layer sensitivity and counts group overhead. BAQ and Q-Palette derive closed-form allocations in which bits grow with half the log of a sensitivity that includes the weight range or relative error. APTQ's rule is a two-level threshold on the trace with neither element.
- **PB-LLM / BiLLM** (`BiLLM.md`): APTQ positions 2/4-bit per-layer mixing against PB-LLM's binary plus high-precision split (p.2); its tables do not show a clear win at equal size (item 19).
- **AWQ** (`AWQ.md`): not cited. AWQ's finding that GPTQ over-fits its calibration set (Figure 8 of that paper) is relevant to item 8: APTQ's Hessian depends on the calibration data through the attention patterns as well as through the layer inputs.

## Open questions and research hooks

1. **Per-projection ablation.** Apply the attention-level Hessian to Q, K, V and O one at a time, at 4 and 2 bits. Prediction from the derivation above: no effect for O.
2. **Which part of the Hessian carries the gain?** For V compare $V^TV$ (GPTQ), $M^TM$, and $M^TM$ with $W^OW^{O\,T}$ output weighting. For Q/K compare uniform token weights with $\lVert B_t\rVert_F^2$ weights. Measure how much Hessian mass sits on tokens with unsaturated attention rows.
3. **Is the linearisation valid at 2 bits?** Plot the true $\lVert F(\hat W)-F(W)\rVert^2$ against the quadratic prediction $\delta^TJ^TJ\delta$ at 4, 3 and 2 bits. If they separate, test re-linearising at the partially quantized point or keeping the $F''$ term.
4. **Calibration fit against transfer.** Repeat Table 1 with PTB as a third test set, with calibration from WikiText-2 or the Pile, with 16 to 256 segments and with at least three seeds, for both APTQ and GPTQ. Does the 0.01 C4 gap survive when calibration and test distributions differ?
5. **Is the trace the right score?** Compare trace ranking with a depth-order cut, random choice, trace times squared quantization error, measured single-layer loss (AMQ style) and closed-form allocation (BAQ, Q-Palette) at equal measured bits. Report the rank correlation between trace and measured loss, and check whether the ranking survives normalising each trace by weight range or parameter count.
6. **Is 2/4 the right alphabet?** At 3.0 average bits compare APTQ-50% with uniform 3-bit GPTQ, AWQ and OWQ in one pipeline, and with {2, 3, 4} mixes.
7. **Joint Q/K quantization.** The scores depend on the product $W^Q(W^K)^T$. Quantize the pair with alternating sweeps, or in the reverse order, and compare with the K-first order of Algorithm 1.
8. **Wider scope.** Extend the module-level target to the MLP (gate, up, down with the SiLU product) and to the whole block, and compare with block reconstruction at equal calibration cost.
9. **Combine with asymmetric calibration and the first-order term** (GPTAQ, FOEM): does the module-level Hessian still help once upstream error is in the target?
10. **Deployment.** Report true bits per weight with group metadata, memory, and tokens per second for a per-layer 2/4-bit model on an edge target.

## Reproducibility

Given in the paper:

- Calibration: 128 random segments of 2048 tokens from C4 (p.4).
- Group size 128 (p.4); bit-widths 4 and 2; R in {100, 90, 80, 75, 70, 60, 50, 40} % (Tables 1-2, Figure 2).
- Models: LLaMA-7B and LLaMA-13B (ref. [17]).
- Zero-shot harness: EleutherAI lm-evaluation-harness, cited as v0.3.0 (ref. [7], p.6).
- Hardware: one A100 80GB (p.4).

Missing:

- Code. Seeds. Runtime and peak memory.
- Block size $B$, dampening, quantizer type (range, clipping), handling of embeddings and output head.
- Model-level order and whether inputs are propagated through quantized blocks.
- The definition of $\partial F/\partial X$ and $\partial F/\partial N$, aggregation over calibration samples, the reduction to a shared matrix, per-head or pooled Hessians, the order of the four projections and whether already-quantized siblings are used.
- Trace normalisation, the selection rule of Step 2, and the average bits actually achieved.
- Perplexity protocol (split, segment length, sample count); zero-shot task versions and metric variants.
- Which baseline rows were re-run; the specification of the manual block-wise baseline; checkpoint sources.

Judgment (mine): the uniform 4-bit result could be approximated only by choosing one's own reading of Eq. 7-13, and the mixed-precision results cannot be reproduced from the PDF because the selection rule is not specified.
