# Chapters 19-20. Activation quantization and KV-cache quantization

Status: first full draft, written from the reading notes only. No claim in this chapter was re-checked against a PDF during drafting. Citations have the form [Note name, Table/Figure/page]; the note is the file in `ptq/papers/`, and the table, figure or page is the one the note attributes to the paper. Statements marked **[inference]** are mine and are not made in any note. Flags such as [FROM MEMORY] are carried over from the notes unchanged.

Notation. A linear layer is $Y = WX$ with $W\in\mathbb{R}^{d_{out}\times d_{in}}$ and $X\in\mathbb{R}^{d_{in}\times n}$, so a column $x_t$ of $X$ is one token and a row $X_{j,:}$ is one input channel. Most of the papers write $Y = XW$ with tokens as rows; everything below is transposed into the column convention. $H = XX^\top$, $\hat W = Q(W)$, $E = W-\hat W$, and the layer objective is $\lVert WX-\hat WX\rVert_F^2 = \mathrm{tr}(EHE^\top)$. Activations are quantized by $Q_a$ with step $\Delta$ and $b$ bits, $\hat X = Q_a(X) = X + N$. "W4A8KV4" means 4-bit weights, 8-bit linear-layer inputs, 4-bit cached keys and values. For the cache, $K, V\in\mathbb{R}^{n\times d_h}$ per head with tokens as rows, as in the KV papers.

---

## 1. Motivation and the fundamental problem

### 1.1 Why quantize activations at all

Weight-only quantization reduces memory traffic. It does not reduce arithmetic. Three notes make the same argument from different measurements.

- In batched serving the dense layers are compute-bound GEMMs, and a W4A16 kernel dequantizes the weights and multiplies in FP16, so it gains nothing there [Atom-verified, Sec. 3, Fig. 4, p.4]. A one-matrix roofline puts 1 and 16 tokens in the memory-bound regime and 128 to 1024 tokens in the compute-bound one [LLM-Mixed, Fig. 2, p.2].
- On an A100 the tensor-core peaks are 312 / 624 / 1248 TOPS for FP16 / INT8 / INT4 [Atom-verified, p.2; QServe, Sec. 3.1, p.3]. With GEMM intensity of about $m$ MACs per weight element at batch $m$, W4A16 wins below $m\approx 78$ and W8A8 above it; W4A8 dominates both on paper [QServe, Sec. 3.1, Fig. 3, p.3].
- Inference has a compute-bound prompt stage and a memory-bound generation stage; W8A8 speeds up only the first and W4A16 only the second [FPTQ-verified, Sec. 3.1, Table 1, p.3-4].

So the integer product $\bar W\bar X$ has to exist, which requires both operands in a low-precision integer type.

### 1.2 Why quantize the KV cache separately

The cache is an activation that is written once and read at every later decoding step. Its size is $2\,n_{layers}\,h\,d_h\,e\,B\,l$ bytes (layers, heads, head dimension, bytes per element, batch, sequence length) [KVQuant, Sec. 2.1, p.3]. Reported magnitudes:

| Setting | Cache | Weights | Source |
|---|---|---|---|
| LLaMA-7B, 128K context | 64 GB | 12.6 GB | [KVQuant, Table 7, p.14] |
| OPT-175B FP16, B=64, L=8192 | 83.78% of memory | 11.85% | [RPTQ, Table 6, p.15] |
| OPT-175B W4A16, B=64, L=8192 | 91.95% | 3.25% | [RPTQ, Table 6, p.15] |
| LLaMA-3.1-8B, 128K, batch 2 | 88 GB | 16 GB | [CommVQ, p.1] |
| LLaMA 7B / 30B at 32k tokens | 8.00 / 24.38 GB fp16 | not given | [LLM-QAT-verified, Table 8, p.14] |

RPTQ's Table 3 appears to be computed rather than measured, and the paper does not say which [RPTQ, Compute cost]. The consequence it draws is still the key one: once weights are 4-bit, weight-only quantization of OPT-175B at B=64, L=8192 saves under 9% (2750.1 to 2505.6 GB) [RPTQ, Table 3, p.9].

Decode-time attention performs about 1 MAC per cached element and is memory-bound on cache access, so halving cache bits doubles the attention roofline; attention is over half of runtime at batch 64 [QServe, Sec. 3.1, Fig. 2a, p.3].

### 1.3 The fundamental problem

A uniform quantizer has one free scalar per group of values that share a scale. Hardware decides which groups are cheap:

- the integer GEMM can only factor scales that are constant along the summation index $j$ (Section 2.2), which rules out per-input-channel activation scales;
- a streaming cache must be quantized as tokens arrive, which rules out per-channel statistics over tokens that do not exist yet, unless they are calibrated offline or a full-precision buffer is kept.

Transformer activations violate both conveniences at once. Their dynamic range varies by orders of magnitude **across channels** (fixed outlier channels) [SmoothQuant, Sec. 3, p.3; RPTQ, Fig. 1, p.2; LLM-FP4, Fig. 2, p.5], and separately **across tokens** (a few "pivot" or "sink" tokens with massive activations) [IntactKV, Sec. 2.2, Fig. 1; PrefixQuant, Fig. 1, p.1; KVSink, Fig. 1a, p.2]. Every method in this chapter is a way of buying back one of the forbidden groupings: by moving the scale into the weights (scaling), by making the forbidden axis homogeneous (rotation, reordering), by paying for extra partial sums (groups, mixed precision), by removing the offending tokens from the tensor (prefix, sink exemption), or by abandoning scalar codes (vector quantization).

---

## 2. Mathematics from first principles

### 2.1 Quantizer and noise model

Symmetric and asymmetric $b$-bit uniform quantizers over a group $G$ of values:

$$
\Delta_{sym} = \frac{2\max_{G}|x|}{2^{b}-1}\,c,\qquad
\Delta_{asym} = \frac{\max_G x-\min_G x}{2^{b}-1}\,c,\qquad z=\Big\lfloor \frac{-\min_G x}{\Delta}\Big\rceil ,
$$

with a clipping factor $c\le 1$ [Atom-verified, Eq. 1, p.3; QServe, Eq. 2-3, p.3; PrefixQuant, Eq. 1-2, p.3]. A **static** quantizer fixes $(\Delta, z)$ offline from calibration data; a **dynamic** one recomputes them from the live tensor [SmoothQuant, p.2; PrefixQuant, p.3].

Under the usual high-resolution model the rounding error is uniform on $[-\Delta/2,\Delta/2]$, variance $\Delta^2/12$ [ZeroQuant, "Why the error falls", the note's own derivation]. Two immediate consequences:

1. **Effective levels.** If channel $j$ has maximum amplitude $m_j$ inside a group with maximum $m$, it uses $2^{b}m_j/m$ levels [SmoothQuant, Sec. 3, p.3; FPTQ-verified, Sec. 3.3.1, p.4]. At $b=8$ and a 100x outlier this is 2 to 3 levels for ordinary channels [SmoothQuant, p.3]; at $b=4$ it is below one.
2. **Noise scales with the square of the shared range.** In ZeroQuant's GPT-3-350M example a static range of about 35 against a token range of about 8 costs $(35/8)^2\approx 19\times$ in noise power for that token [ZeroQuant, Fig. 1, p.3-4; the 19x is the note's arithmetic].

### 2.2 The factorization constraint

Write $X_{jt}\approx a_{jt}\bar X_{jt}$ and $W_{ij}\approx c_{ij}\bar W_{ij}$ with integer $\bar X,\bar W$. Then

$$
Y_{it}\approx \sum_{j} c_{ij}\,a_{jt}\,\bar W_{ij}\bar X_{jt}.
$$

The kernel computes $\sum_j \bar W_{ij}\bar X_{jt}$ in integers. The scales come out of the sum if and only if $c_{ij}a_{jt}$ does not depend on $j$, i.e. $c_{ij}=c_i$ (per output channel) and $a_{jt}=a_t$ (per token):

$$
Y \approx \mathrm{diag}(c)\,\big(\bar W\bar X\big)\,\mathrm{diag}(a).
$$

This is SmoothQuant's Eq. 2 [SmoothQuant, Eq. 2, Fig. 3, p.3], ZeroQuant's fused epilogue [ZeroQuant, App. D, p.20] and LLM-FP4's Eq. 10 [LLM-FP4 / QServeCheck, Eq. 10, p.3] in our convention. A per-input-channel activation scale $a_j$ "cannot be pulled out".

If scales are piecewise constant over a partition of the input channels into groups $g=1..G$, the sum splits:

$$
Y \approx \sum_{g=1}^{G} c^{(g)}\,a^{(g)}\,\big(\bar W_{:,g}\bar X_{g,:}\big),
$$

which is RPTQ's Eq. 10 and Atom's fused GEMM [RPTQ, App. A.4, Eq. 7-10, p.14; Atom-verified, Sec. 4.2, Fig. 8, p.6]. The price is $G$ integer partial products, each rescaled in floating point before accumulation, because partial sums with different scales cannot be added as integers. That price is what QServe later measures (Section 7).

**Zero points.** With asymmetric quantizers on both sides,

$$
WX \approx c\,a\,\big(\bar W\bar X - z_X\bar W\mathbf 1 - z_W\mathbf 1^\top\bar X + z_Wz_X\big),
$$

three cross terms in addition to the low-bit product [Atom-verified, p.3, expansion by the note; RPTQ, Eq. 9]. The design responses differ: Atom makes $W$ and $X$ symmetric so only the integer GEMM survives [Atom-verified, p.3]; QUIK keeps asymmetric per-token activations and symmetric weights, so one term remains, $y=\sum_i w_i x_i + z\sum_i w_i$, with the row sums of $\hat W$ precomputed [LLM-Mixed, Eq. 1 and Algorithm 1, p.4-5]; QServe keeps an asymmetric weight zero point and moves it to the epilogue as $t_X\,(z_W\odot s_W)$ with $t_X = \mathbf 1^\top X$, where the paper substitutes the **unquantized** $X$ for $\hat X$, an approximation it does not discuss as such [QServe, Eq. 11-13, p.9].

### 2.3 What activation noise costs: a joint objective

**[inference]** None of the notes writes the layer objective with both operands quantized, so the following is my own bookkeeping, used only to organise Sections 3 and 5. With $\hat X = X+N$,

$$
WX-\hat W\hat X = EX - \hat W N .
$$

Condition on fixed $X$, $\hat W$ and steps $\Delta_t$. Assume each noise column has conditional mean zero and covariance $(\Delta_t^2/12)I$. This idealized noise model gives

$$
\mathbb{E}\,\lVert WX-\hat W\hat X\rVert_F^2 \;=\; \underbrace{\mathrm{tr}(EHE^\top)}_{\text{weight term}} \;+\; \underbrace{\lVert\hat W\rVert_F^2\sum_{t}\frac{\Delta_t^2}{12}}_{\text{activation term}} .
$$

Three things follow, all **[inference]**:

- The activation term depends on the rounded weight norm and the activation steps. A weight-only Hessian objective does not directly minimize this term, although its rounding decisions can change the norm. In Atom, adding GPTQ lowered Llama-7B WikiText-2 perplexity from 6.13 to 6.04 [Atom-verified, Table 3, p.10]. In QUIK without clipping, changing only the down-projection of LLaMA-2-70B from W4A4 to W4A8 lowered perplexity from 6.91 to 4.00, then W8A8 reached 3.87 [LLM-Mixed, Table 11, p.13]. These ablations do not isolate the noise-model terms.
- A function-preserving change of basis $WX = (WT^{-1})(TX)$ can change both factors, $\lVert Q_w(WT^{-1})\rVert_F^2$ and the steps $\Delta_t(TX)$. The transformed weights must be quantized in their new basis.
- Approximating the rounded weight norm by its dense value and using a per-token symmetric absmax quantizer, $\Delta_t\propto\lVert Tx_t\rVert_\infty$, so the term is $\propto \lVert WT^{-1}\rVert_F^2\sum_t\lVert Tx_t\rVert_\infty^2$.

### 2.4 Three function-preserving transforms

**Diagonal scaling.** $T=\mathrm{diag}(s)^{-1}$, $X' = \mathrm{diag}(s)^{-1}X$, $W'=W\mathrm{diag}(s)$ [SmoothQuant, Eq. 3, p.4; FPTQ-verified, Eq. 2, p.5]. SmoothQuant sets

$$
s_j = \frac{\max|X_{j,:}|^{\alpha}}{\max|W_{:,j}|^{1-\alpha}} ,
$$

which at $\alpha=\tfrac12$ gives $\max|X'_{j,:}| = \max|W'_{:,j}| = \sqrt{\max|X_{j,:}|\max|W_{:,j}|}$ for every $j$ [SmoothQuant, Eq. 4, p.4; balance algebra by the note]. FPTQ's logarithmic equalization drops the weights from the formula,

$$
s_j = \frac{m_j}{\log_2(2+m_j)},\qquad m_j=\max|X_{j,:}|\;\Rightarrow\;\max|X'_{j,:}| = \log_2(2+m_j),
$$

so a 67x spread in channel maxima (15 to 1000) becomes about 2.4x, while column $j$ of $W$ is multiplied by a factor that grows almost linearly in $m_j$ [FPTQ-verified, Eq. 1, p.5; worked values by the note]. LLM-FP4 restricts $s_j$ to powers of two, $s_j = 2^{b^{ori}_j}$ with $b^{ori}_j\in\{0,\dots,2^e-1\}$, so the factor is absorbed by the floating-point exponent of the weight; the correction is capped at $2^{2^e-1}$ [LLM-FP4 / QServeCheck, Eq. 14-19, p.4-6, and "Hidden assumptions"]. For attention, QServe scales keys down and queries up, $Z = (Q\Lambda)(K\Lambda^{-1})^\top$, $\lambda_i=\max|K_i|^{0.5}$, with the constraint $\lambda_i=\lambda_{i+D/2}$ so that $\Lambda$ commutes with RoPE [QServe, Eq. 7-9, p.6].

**[inference]** In the model of Section 2.3 with a static per-tensor activation quantizer, the activation term is $\propto \lVert W\mathrm{diag}(s)\rVert_F^2\,\max_j(m_j/s_j)^2$. It is invariant to a global rescaling of $s$; fixing $\max_j m_j/s_j=1$ forces $s_j\ge m_j$ and the weighted sum $\sum_j s_j^2\lVert W_{:,j}\rVert^2$ is then minimised at $s_j=m_j$, i.e. full migration ($\alpha=1$). The reason every paper stops short of that is the weight term: a per-output-channel weight step is set by $\max_j |W_{ij}|s_j$, which the outlier columns now dominate. That reading matches SmoothQuant's own description of the two extremes [SmoothQuant, p.4] and explains why the methods that migrate aggressively also give the weights input-side groups (FPTQ's group-wise weights [FPTQ-verified, p.6], RPTQ's per-cluster weight parameters [RPTQ, App. A.4]).

**Permutation.** $T=P$: $WX=(WP^\top)(PX)$. Exact, free at run time because $WP^\top$ is precomputed and $PX$ is produced by the preceding operator [RPTQ, Sec. 4.2, p.6-7; Atom-verified, Sec. 4.1, p.5]. A permutation changes nothing numerically; its value is that it makes "channels with similar range" contiguous, so that groups (Section 2.2) or a mixed-precision block are regular in memory. Constraints: the residual stream must stay in original order, and $Q$ and $K$ must share an index because their product sums over channels [RPTQ, p.7].

**Rotation.** $T=R$ orthogonal. Then $\lVert WR^\top\rVert_F=\lVert W\rVert_F$, so in Section 2.3 only $\lVert Rx_t\rVert_\infty$ changes. QuaRot uses a randomized Hadamard matrix $\tilde H = H\,\mathrm{diag}(s)$, $s\in\{\pm1\}^{d}$, fused through the pre-norm residual stream using $\mathrm{RMSNorm}(X)=\mathrm{RMSNorm}(XQ^\top)Q$ (paper's row convention), plus online Hadamards where a nonlinearity or RoPE blocks fusion [QuaRot, Eq. 1, 3-14, p.3-6]. **[inference]** each coordinate of $\tilde H x_t$ is a signed sum of the entries of $x_t$ scaled by $1/\sqrt{d}$, so its typical size is $\lVert x_t\rVert_2/\sqrt d$ instead of $\lVert x_t\rVert_\infty$: a rotation converts a per-token max into a per-token RMS. QuaRot proves no bound of this kind [QuaRot, Sec. 3.2]. What the notes do record is the limit of the idea: a rotation acts within a token, so it cannot equalise **across** tokens. In Llama-2-7B the down_proj input has max(top-1/median) token ratio 4161 before rotation and 461 after [PrefixQuant, p.5].

### 2.5 Token outliers and static ranges

Define $M_t=\max_j|X_{jt}|$ and $R_t = M_t/\mathrm{median}(M)$; token $t$ is an upper outlier if $R_t>64$ and a lower outlier if $R_t^{-1}>8$ [PrefixQuant, Eq. 3, p.4]. With a per-tensor static step set by the outlier, ordinary tokens use about $(2^b-1)/R$ levels: at $b=4$ and $R=461$ that is $15/461$, well under one level, so they round to zero; clipping instead destroys the outlier token [PrefixQuant, "Mathematics", derivation by the note]. Per-token dynamic scaling removes the sharing but still spends only 16 levels on a token whose entries span three orders of magnitude; in Llama-2-7B, 2 tokens of 2048 carry 51.7 of 54.6 total MSE under 4-bit per-token dynamic quantization at the output of the second block [PrefixQuant, Fig. 1, p.1].

PrefixQuant's answer is not a transform of $W$ at all. It prepends $o$ tokens whose text is chosen so that the outliers occur inside the prefix, computes the prefix keys and values $k',v'$ once in full precision, and evaluates

$$
\mathrm{Attention}(Q,K,V;k',v')=\mathrm{Softmax}\Big(\frac{Q\,[\,k'^{\top}\;K^{\top}]}{\sqrt d}\Big)\begin{bmatrix}v'\\V\end{bmatrix}
$$

[PrefixQuant, Eq. 4, p.5; the note reconstructed the garbled equation]. The live tensor then contains no outlier token and a static per-tensor range becomes usable.

### 2.6 Attention as an error channel

One head, one query $q$: $h = \mathrm{softmax}(qK^\top/\sqrt{d})\,V\,W^O$.

**A perturbation bound.** Let $s=\mathrm{softmax}(qK^\top/\sqrt d)$. Then $\Delta h=[\Delta s\,(V+\Delta V)+s\,\Delta V]W^O$. Using $\lVert s\rVert_2\le1$, the softmax condition-number bound $\lVert\Delta s\rVert_\infty\le n\lVert\Delta x\rVert_\infty$ and Cauchy-Schwarz row-wise,

$$
\lVert\Delta h\rVert_2\le C_1\lVert\Delta K\rVert_{2,\infty}\lVert\Delta V\rVert_F + C_2\lVert\Delta K\rVert_{2,\infty}+C_3\lVert\Delta V\rVert_F ,
$$

$C_3=\lVert W^O\rVert_2$, $C_1=\frac{n^{3/2}}{\sqrt d}C_3\lVert q\rVert_2$, $C_2=C_1\lVert V\rVert_2$ [IntactKV, Theorem 1, p.5; proof App. A, p.12]. The note's caveats matter: the bound is first-order, single-head, treats $q$ as exact, grows as $n^{3/2}$, and the key term is a max over rows, so zeroing the error on pivot rows lowers it only if a pivot row was the maximiser [IntactKV, "Reader's comments"].

**Values: error is mixed by the attention row.** $[A(V-\hat V)]_{i,:}=\sum_j A_{ij}\,e_j$ with $e_j$ the error on token $j$'s value. Attention is sparse (84.3% sparsity on Llama-2-13B), so few $j$ matter. With per-token quantization, a group spans channels inside one token. With per-channel quantization, a group spans multiple tokens in one channel, so other tokens can determine the step for an attended token [KIVI, Eq. 2, Sec. 3.2, p.4-5; stated as intuition, not proved].

**Keys: error passes through the softmax.** Keys carry fixed outlier channels [KIVI, Fig. 2, p.4; KVQuant, Fig. 2, p.4; QServe, Fig. 7]. Per-token grouping lets the outlier channel inflate the step of every channel that shares its group; per-channel grouping confines it [KIVI, Sec. 3.2, p.4].

**RoPE.** The cached key is $\tilde K_n = R^{d}_{\theta,n}K_n$, a position-dependent rotation of channel pairs by angle $n\theta_i$, $\theta_i=10000^{-2(i-1)/d}$ [KVQuant, Sec. 3.2, App. C]. **[inference]** if one channel of a pair has magnitude $M$ and its partner is small, then the two magnitudes can approach $M$ at different positions if phases cover enough of the circle. A short context or a slowly rotating pair may expose only a small arc; KVQuant's phrasing is that RoPE smears outlier-channel magnitude across the pair [KVQuant, Sec. 3.2]. Two remedies exist. Quantize $K_n$ before RoPE and apply $R^d_{\theta,n}x = x\odot\cos(n\theta)+\mathrm{rot}(x)\odot\sin(n\theta)$ after dequantization [KVQuant, Eq. 3]. Or constrain the codebook so that it commutes with RoPE: any $2\times2$ block $C=\begin{pmatrix}x&y\\-y&x\end{pmatrix}$ is a scaled rotation and satisfies $RC=CR$, so for each subspace $j$, entry $C_{j\ell}$ and two-component row mask $m_{ij\ell}$ selecting its rows, the unscaled logit is

$$
\alpha_i=\sum_{j,\ell}\big[(q_j R_{t,j})C_{j\ell}^{\top}\big] R_{i,j}^{\top}m_{ij\ell}^{\top},
$$

and the product $(q_j R_{t,j})C_{j\ell}^\top$ is computed once per query for all cached tokens [CommVQ, Eq. 7-8, 16-19, p.3-5].

**Sinks act as a bias.** Split the attention output over sink set $S$:

$$
\sum_{i\le t}p^t_iv_i=\sum_{i\notin S}p^t_iv_i+\sum_{i\in S}p^t_iv_i .
$$

For sink tokens $p^t_i$ is large and nearly constant in $t$, and $v_i$ is fixed, so the second term is approximately a per-head bias vector; its average cosine similarity across query positions is about 1.0 in almost every head of layers 2-30 of LLaMA2-7B [KVSink, Eq. 9, Fig. 6, p.7]. Error on a sink's $k_i,v_i$ therefore perturbs a term added to every later token in every sink-using head: it is coherent, not averaged [KVSink, p.7].

### 2.7 Sensitivity-weighted codebooks

With $J=\partial L/\partial A$ for cached activations $A$, a first-order expansion and independent zero-mean perturbations give

$$
\mathbb{E}\big[|L(A)-L(A+\Delta A)|^2\big]\approx\sum_iJ_i^2\,\mathbb{E}[\Delta A_i^2],
$$

so with $F_{ii}=J_i^2$ the quantizer solves $\min_Q\sum_iF_{ii}(A_i-Q(A_i))^2$. If each vector is normalised, $A_i=s_iA_{i,norm}+z_i$, then $\Delta A_i=s_i\Delta A_{i,norm}$ and the objective becomes a one-dimensional k-means with weights $F_{ii}s_i^2$ [KVQuant, App. D and Eq. 1, 4-7, p.5, 16]. Coupled Quantization uses the same diagonal Fisher but as a second-order surrogate $\Delta L\approx\tfrac12\sum_kg_k^2\delta_k^2$ and collapses it to one weight per (channel group, token) [CoupledQuantization, Eq. 6, p.7].

### 2.8 Why couple channels

For channel random variables, $H(X_1,X_2)=H(X_1)+H(X_2)-I(X_1;X_2)\le H(X_1)+H(X_2)$ [CoupledQuantization, Eq. 3, p.4-5]. Coding $c$ channels with one $b$-bit index costs $b/c$ bits per value and is k-means with $2^b$ centroids in $\mathbb{R}^c$ [CoupledQuantization, Eq. 5, p.7]. The argument is entropy-only; the paper gives no rate-distortion bound, and its estimator stops at 4 channels with 16 bins [CoupledQuantization, Sec. 3.1, Eq. 4].

Additive (CommVQ) codes take $\hat t_i=s_iC$, $s_i\in\{0,1\}^{N_c}$, $C\in\mathbb{R}^{N_c\times d}$, at $N_c/d$ bits per value; for keys the commutative constraint leaves $2N_{c'}$ free parameters for $N_{c'}^2$ centres per 2-D subspace and the rate is $R\log_2N_{c'}/g$ with $R$ residual rounds and $g$ subvectors sharing a code [CommVQ, Eq. 9-10, 18, 21, App. A.1].

### 2.9 Bit accounting

- Atom, Llama-7B: $\big((4096-128)\cdot4+128\cdot8\big)/4096+16/128=4.25$ bits [Atom-verified, footnote 1, p.6].
- KIVI with $G=32$: scale and zero-point storage per group is not accounted for in the paper [KIVI, "Compute cost"]. **[inference]** two 16-bit numbers per 32 values add 1 bit, giving 3 bits per compressed scalar for KIVI-2 before counting full-precision residuals; this agrees with other notes that list KIVI-2 at 3.00 [CommVQ, Table 1] and 3.05 to 3.17 bits [KVQuant, Tables 2-4].
- KVQuant: 1% fp16 outliers cost about 0.32 to 0.35 bits, with per-channel metadata amortised over an assumed 128K sequence [KVQuant, Table 1; App. M, p.22].
- Coupled Quantization's "1.00" excludes centroid storage (0.232% to 0.996% of model parameters at 8-bit codes) [CoupledQuantization, Table 5, p.11].

---

## 3. Historical development: what each paper added

Dates are the arXiv stamps recorded in the notes.

**Dynamic per-token ranges (ZeroQuant, June 2022).** Token-wise dynamic activation quantization plus group-wise weights, chosen precisely because both scales sit on the outer dimensions of the GEMM. On BERT-large W4/8A8 the ablation is 35.85 with neither, 66.52 with group-wise weights, 81.06 with token-wise activations [ZeroQuant, Table 9, p.10]. No calibration data.

**Per-token is not enough at LLM scale (SmoothQuant, Nov 2022).** On OPT, INT8 per-tensor and per-token activation quantization both collapse (OPT-175B 32.3 and 31.7 against FP16 71.6), while per-channel is lossless (71.4) [SmoothQuant, Table 1, p.3]. Since per-channel is not kernel-compatible, the scale is migrated into the weights. Every experiment is W8A8 [SmoothQuant, "2/3/4-bit behaviour"].

**A systematic sensitivity map (ZeroQuant-V2, Mar 2023).** RTN INT8 activations alone are catastrophic for OPT under symmetric quantization and merely bad under asymmetric: OPT-13b 3171.49 versus 15.36 average PPL, and the asymmetric loss grows with size (12.62, 15.36, 23.57, 561.35 for 6.7b to 66b); BLOOM is nearly unaffected [ZeroQuant-V2-verified, Table 2, p.4]. Giving activations block-128 scales along channels removes the W4A8 loss (OPT-66b 16.32 to 10.61) [ZeroQuant-V2-verified, Table 5, p.7]. The authors state the fine-grained scheme has no real implementation [ZeroQuant-V2-verified, p.10].

**Range heterogeneity, not only outliers (RPTQ, Apr 2023).** K-means on per-channel (min, max), reorder so that clusters are contiguous, one Min-Max $(s,z)$ per cluster. First LLM results below A8, on OPT only, with LayerNorm and softmax outputs held at 8 bits [RPTQ, Sec. 4, 5.1]. Also the first to report "KV-only" settings (W4A4KV, W4A3KV, W3A3KV); the headline "3-bit activation" refers to those [RPTQ, "2/3/4-bit behaviour"].

**Per-layer-type policies (FPTQ, Aug 2023).** Measures that input ranges differ by layer type from tens to thousands, and assigns: static per-tensor where the range is at most 15; LAE plus static per-tensor between 15 and 150; per-token dynamic above 150 (down_proj) [FPTQ-verified, Algorithm 1, Table 2, p.5-7]. W4A8 only.

**4-bit cache is where PTQ breaks (LLM-QAT; date not recorded in the sections of the note I read).** With weights and activations at 8 bits, a 4-bit KV cache drops zero-shot average to 47.4 / 53.2 / 49.6 (RTN) and 53.5 / 56.3 / 50.7 (SmoothQuant) on LLaMA 7B / 13B / 30B, against 61.6 / 65.4 / 69.7 for QAT [LLM-QAT-verified, "2/3/4-bit behaviour"; the note places these rows in the paper's Tables 1, 2, 7].

**Mixed precision with real kernels (QUIK and Atom, Oct 2023).** Both keep a small fixed set of outlier input channels at higher precision and permute them to the end. QUIK keeps 256 columns in FP16 and orders GPTQ so that its error compensation flows into those never-rounded columns; it uses per-token asymmetric dynamic activations and runs LLaMA-2 down_proj at W8A8 [LLM-Mixed, Sec. 3.2-3.3]. Atom keeps 128 channels in INT8, quantizes the rest in groups of 128 with dynamic per-group scales, symmetric, and adds a per-head asymmetric INT4 KV cache [Atom-verified, Sec. 4].

**Floating-point grids (LLM-FP4, Oct 2023).** Per-tensor search over exponent/mantissa split and clipping, plus the power-of-two per-channel pre-shift folded into the weight exponent [LLM-FP4 / QServeCheck, Sec. 4].

**The cache as its own problem (KVQuant, Jan 2024; KIVI, Feb 2024).** Both find keys should be grouped per channel and values per token. KIVI is data-free, uses fine groups ($G=32$) and keeps the most recent $R$ tokens in full precision [KIVI, Sec. 3]. KVQuant calibrates offline: per-channel key scales and outlier thresholds, pre-RoPE keys, a per-layer Fisher-weighted non-uniform codebook, 1% sparse fp16 outliers, and the first token in fp16 [KVQuant, Sec. 3.1-3.5].

**Token-specific outliers (IntactKV, Mar 2024).** Identifies [BOS] and a few early tokens as carrying outliers "over 1e3", generates their KV with the full-precision model and feeds it to the quantized model as `past_key_values`, optionally training it [IntactKV, Sec. 2.2, 3]. It is a method for weight-quantized models that happens to act on the cache.

**Rotation (QuaRot, Apr 2024).** One global randomized Hadamard removes outlier channels from every linear-layer input, so that no channel is retained at higher precision; per-token symmetric A4, group-128 asymmetric KV4 [QuaRot, Sec. 4, Stage 2].

**Below 2 bits (Coupled Quantization, May 2024).** Product-quantization-style joint codes for groups of channels, Fisher-weighted centroids, down to 1 bit per value [CoupledQuantization, Sec. 3.2].

**System co-design (QServe, May 2024).** Argues that W4A4 with per-group scales pays its dequantization on slow CUDA cores, and proposes W4A8KV4: progressive two-level weight quantization so all GEMMs are INT8 with integer-only group dequantization, SmoothAttention for keys, reordering by activation salience replacing Atom's mixed precision [QServe, Sec. 4-5].

**Static activations back in play (PrefixQuant, Oct 2024).** Prefixed outlier tokens with full-precision KV, then static per-tensor activations and per-head static KV, with block-wise fine-tuning of weights and quantizer parameters [PrefixQuant, Sec. 4].

**Commutative codebooks (CommVQ, Jun 2025).** Additive VQ at 1-2 bits with RoPE-commutative key codebooks so decoding folds into the attention product [CommVQ, Sec. 4].

**Sinks beyond the first token (KVSink, Aug 2025).** A mechanistic account of sinks (write, hold, erase across depth) and a detector that takes the top-$k$ tokens on one pre-identified channel at one layer during prefill [KVSink, Sec. 3-4, Algorithm 1].

Two notes on adjacent work are used only for single data points: OmniQuant (learned scaling and clipping; W4A4 numbers) and Outlier Suppression+ (per-token W4A4 on LLaMA). SpinQuant and DuQuant appear only through numbers that other notes report about them, plus one calibration-swap row from the DuQuant note.

---

## 4. Algorithms in consistent pseudocode

Conventions: `X` is $d_{in}\times n$ with tokens as columns; `groups(j)` partitions input channels; `q_sym`, `q_asym` are the quantizers of Section 2.1.

### Algorithm 1. Activation-quantized linear layer, general form

```
OFFLINE (per linear input site)
  stats  <- run FP model on calibration set, record per-channel and per-token ranges of X
  T      <- choose function-preserving transform:
              diag(s)^-1          # SmoothQuant: s_j = m_j^a / maxabs(W[:,j])^(1-a)
                                  # FPTQ LAE:    s_j = m_j / log2(2 + m_j)
                                  # LLM-FP4:     s_j = 2^round(.) bounded by exponent field
              P                   # RPTQ: k-means on (min_j, max_j); Atom: argsort sum_t x_jt^2
                                  # QUIK: top-k by l_inf; QServe: argsort max|X_j,:|
              R                   # QuaRot: randomized Hadamard, fused through the residual stream
  W'     <- W T^-1 ; fold T into the producer of X (LayerNorm / previous linear / online op)
  split input channels of W' into {normal groups g = 1..G} and optional {outlier block o}
  W_hat  <- weight quantizer on W' (RTN / GPTQ / learned), per output channel or per (row, group)
  if static activations: (Delta_g, z_g) <- calibrated per group (RPTQ) or per tensor (PrefixQuant-O2)

ONLINE (per forward pass)
  X' <- T X                              # produced already transformed by the preceding kernel
  for each group g:
      if dynamic: Delta_{g,t} <- c_A * range(X'[g, t])      # per token (QuaRot, QUIK, QServe)
                                                             # or per token and group (Atom)
      Xbar[g,:] <- q(X'[g,:], Delta_g, z_g, b_A)
  Y <- sum_g  scale_W[g] * scale_X[g] * INT_GEMM(Wbar[:,g], Xbar[g,:])   # G partial products
  if outlier block: Y += GEMM_high(W'[:,o], X'[o,:])        # INT8 (Atom) or FP16 (QUIK)
  add zero-point corrections that survive the chosen symmetry (Section 2.2)
```

Instantiations recorded in the notes:

| Method | Transform | Groups / exemptions | Activation range | Weights | Source |
|---|---|---|---|---|---|
| ZeroQuant | none | weight groups along output | per-token dynamic, INT8 | group-wise | [ZeroQuant, Sec. 4.1] |
| SmoothQuant-O3 | diag, $\alpha$ grid | none | per-tensor static, INT8 | per-tensor | [SmoothQuant, Table 2] |
| RPTQ | permutation | 32 clusters (R1, R4, R5), 4 per head (R2, R3); LN and softmax outputs 8-bit | per-cluster static Min-Max | GPTQ per input cluster | [RPTQ, Sec. 4-5, App. A.3-A.4] |
| FPTQ | diag (LAE) on QKV, up/gate | per-layer-type policy | static per-tensor; per-token dynamic on down_proj | group-wise 4-bit, group size unstated | [FPTQ-verified, Alg. 1] |
| QUIK | permutation | 256 FP16 columns; W8A8 down_proj | per-token asymmetric dynamic | GPTQ, error sunk into FP16 columns | [LLM-Mixed, Sec. 3] |
| Atom | permutation | 128 INT8 channels; groups of 128 | per-group dynamic symmetric, clip 0.9 | GPTQ, clip 0.85 | [Atom-verified, Sec. 4-5.1] |
| QuaRot | rotation | none (128G variant optional) | per-token symmetric, clip 0.9 | GPTQ or RTN | [QuaRot, p.7] |
| QoQ (QServe) | rotation on block inputs, diag on block outputs, SmoothAttention, permutation | none | per-token symmetric INT8 dynamic | progressive INT8 then UINT4 | [QServe, Sec. 4] |
| PrefixQuant-O2 | rotation (R1-R4) + prefix | prefix KV in FP | per-tensor static | all weights fine-tuned block-wise | [PrefixQuant, Table 1, Sec. 4.3] |

### Algorithm 2. Prefix and pivot handling

```
IntactKV:   kv_prefix <- FP_model(prefix).past_key_values      # prefix = [BOS] or system prompt
            optionally train kv_prefix on sum_l || f_l(w,x) - f_l(w_hat,x; kv_prefix) ||^2
            inference: quantized_model(input[len(prefix):], past_key_values = kv_prefix)

PrefixQuant: for each block: count tokens with R_t > 64 at down_proj input / block output
             o <- ceil(max over blocks of mean count)
             prefix <- o most frequent outlier token texts (position 0 excluded), then [BOS]
             kv_prefix <- FP_model(prefix)   # kept full precision, reused for every input
             then calibrate static quantizers on the outlier-free remainder
```

[IntactKV, Fig. 3b, Eq. 2; PrefixQuant, Sec. 4.2, footnote 1 p.5]

### Algorithm 3. Streaming scalar KV quantization

```
params: bits b; group size G; residual window R; sink budget k; offline tables (optional)

Prefill(X):
   K, V <- projections of X                      # exact tensors go on to the next layer (KIVI)
   S    <- sink set:  {0}                                        # KVQuant: first token
                      or top-k of |H[l_E][t, c]| at layer l_E    # KVSink: one channel, one layer
                      or the fixed FP prefix                     # IntactKV / PrefixQuant
   keep K[S], V[S] in fp16
   KIVI with T tokens and R > 0 keeps T mod R keys and min(T,R) values in fp16
   Keys   (pre-RoPE if calibrated per channel):
        per channel over tokens: (Delta_c, z_c) offline (KVQuant) or per block of G tokens (KIVI)
   Values: per token over channels: (Delta_t, z_t) computed online
   optional: entries outside per-vector thresholds stored sparse fp16 (CSC keys, CSR values)
   optional: non-uniform levels = per-layer LUT from weighted 1-D k-means, w = F_ii * s_i^2

Decode(token t):
   append k_t, v_t -- KIVI paper flushes R keys at once and evicts values one token at a time
   logits <- q_t . dequant(K)^T   (apply RoPE after dequant if keys are cached pre-RoPE)
   out    <- softmax(logits) . dequant(V)
```

[KIVI, Algorithm 1, App. A; KVQuant, Sec. 3.1-3.7, App. L, M, R; KVSink, Algorithm 1]

### Algorithm 4. Vector codes for the cache

```
Coupled Quantization (offline, per layer, per K/V, per head, per group of c contiguous channels):
   points <- tokens' c-vectors (keys pre-RoPE); w <- sum of squared loss gradients over the group
   C <- weighted_kmeans(points, w, k = 2^b, k-means++ init, 100 iterations)
 online: code <- argmin_m || x_group - C[m] ||_2 ; dequantize by table lookup

CommVQ:
   Values: encoder E_V and codebook C_V (N_c x d) trained by SGD on || v - E_V(v) C_V ||^2
   Keys:   R residual rounds; per 2-D subspace, centres built from N_c' matrices [[x,y],[-y,x]];
           soft-assignment EM with annealed temperature; M-step phi* = (T^T S T)^-1 T^T S m
 decode:   P <- (q R_t) C_K^T once per query;  out <- (softmax(.) S_V) C_V
```

[CoupledQuantization, Sec. 3.2, 4.3; CommVQ, Sec. 4, App. A.2]

---

## 5. Why each approach works or fails

**Per-token dynamic ranges** work when the dominant variation is across tokens and fail when it is across channels inside a token. That is the whole content of SmoothQuant's Table 1 (per-token no better than per-tensor on OPT) and of Atom's W4A4 RTN baseline, which already uses per-token activation scales and still gives 2315.52 PPL [SmoothQuant, Table 1; Atom-verified, Table 3]. They also absorb upstream scale drift, since each layer re-fits to whatever arrives; that is the Atom note's inference, not a claim in the paper [Atom-verified, "Cross-layer"].

**Diagonal migration** works at 8 bits and fails at 4. SmoothQuant W4A4 is 83.12 on Llama-2-7B and worsens with OPT size to $10^4$ and beyond [QuaRot, Table 1; RPTQ, Table 4; LLM-Mixed, Table 1]. In the terms of Section 2.4 **[inference]**: at 8 bits both operands have slack, so splitting the range between them costs little; at 4 bits neither does. FPTQ's variant survives at W4A8 because the weights get input-side groups and the hardest layer falls back to dynamic per-token [FPTQ-verified, Alg. 1, "Hidden assumptions"].

**Reordering** makes group quantization kernel-regular. RPTQ's advantage over a range-sorted uniform grouping (PEG given the same group settings) appears mainly on large models: close on OPT-6.7b (12.30 vs 12.00 WikiText2), far apart on OPT-30b (17.87 vs 11.15) [RPTQ, Table 5]. Its weak point is extreme-value statistics on few points: the per-head indices with 4 clusters (R2, R3) are the ones whose perplexity fluctuates with cluster count and calibration size [RPTQ, Sec. 5.4, App. A.5].

**Mixed-precision outlier channels** work because outlier identity is stable. With zero outliers QUIK's W4A4 is in the thousands at every OPT size, and 64 outlier columns already recover it [LLM-Mixed, Table 10]. In Atom's ablation, keeping 128 channels at FP16 takes 2315.52 to 11.34, INT8 for those channels costs 0.05, and group size 128 takes 11.39 to 6.22 [Atom-verified, Table 3]. Stability is assumed rather than tested in QUIK [LLM-Mixed, "Calibration setup"]; Atom offers one data point, that a single reorder index shared across Mixtral experts is "similar" to per-expert indices, without numbers [Atom-verified, footnote 4]. What mixed precision does not handle is a layer whose whole input is wide: QUIK needs W8A8 for LLaMA-2 down_proj, whose input is a product of two upstream outputs [LLM-Mixed, p.4, 10, Fig. 10].

**Rotation** works on channel outliers and, by construction, not on token outliers (Section 2.4). It is also not "any rotation": a random orthogonal matrix in place of the fused Hadamard gives 7.45 against 6.10 on Llama-2-7B [QuaRot, Table 8], and SpinQuant reports that among 100 random rotations the best beats the worst by 13 zero-shot points, with random Hadamards still varying by up to 6 [SpinQuant, Sec. 2.2, Fig. 4]. No note explains why Hadamard beats a Haar-like matrix [QuaRot, "Limitations"].

**Prefix tokens** work because outlier tokens are few, early, and consistent across the layers that contain them [PrefixQuant, p.5]. Static per-tensor quantization of Llama-3-8B is 141.02 PPL at W4A4KV4 without the prefix and 7.93 with it, before any fine-tuning [PrefixQuant, Table 5]. The content matters: a random prefix gives 66.51 on Llama-2-7B against 6.22 for the chosen one [PrefixQuant, Table 10]. The mechanism does not reach every site: lower-outlier ratios at o_proj inputs stay at 7.9 to 12.3 with the prefix [PrefixQuant, Figs. 9-19].

**Per-channel keys, per-token values** work for the reasons in Section 2.6. Swapping them is catastrophic: K per-token / V per-channel at 2 bits scores 2.80 CoQA on Llama-2-13B [KIVI, Table 1]; per-channel for both at 3 bits gives 223 PPL on LLaMA-7B [KVQuant, Table 9].

**A full-precision recent window** works for tasks whose answer depends on recent context, and that is most of what KIVI's 2-bit result is: fake 2-bit K-C/V-T gives GSM8K 5.76 / 12.21 on Llama-2-7B / 13B, KIVI-2 with $R=128$ gives 12.74 / 20.77 [KIVI, Table 3]. KVQuant argues the window helps recent context only, which it offers as the reason for KIVI's weaker passkey retrieval (0.68 to 0.76) [KVQuant, Sec. 4.2, Table 2].

**Sink exemption** works because sink error is a coherent bias (Section 2.6) and because sinks contaminate static calibration: excluding them cuts static per-token key MSE from 86.73 to 16.39 at 4 bits [KVSink, Table 1]. Note the measurement trap: under dynamic per-token quantization, groups containing sinks have about 20x lower MSE than normal groups (0.07 vs 1.38 at 4 bits) because sink K/V norms are tiny, so the damage is functional and invisible to MSE [KVSink, Table 1, and the note's reading]. IntactKV's Table 15 says the same thing from the other side: pivot K/V are much smoother than non-pivot (AbsMax 2.76 vs 14.28 for Llama-2-7B keys), which is why quantizing the prefix KV itself to 4 bits costs about 0.05 PPL [IntactKV, Tables 15, 16].

**Non-uniform codebooks** work only when sensitivity-weighted. Unweighted k-means is worse than the uniform grid (6.84 vs 6.23 at 3 bits on LLaMA-7B; 8.52 vs 5.95 on Llama-2-7B) [KVQuant, Table 11].

**Coupling** works increasingly well as the rate falls and is unnecessary at 4 bits, where CQ-2c8b is within 0.01 PPL of KVQuant-4b-1% [CoupledQuantization, Table 1]. At 1 bit coupling alone is not enough (uniform 8c8b 32.12) and Fisher weighting is required (8.09); the series assignment for that figure was inferred by the note [CoupledQuantization, Fig. 4].

**Commutative codebooks** work for throughput of the decode step relative to naive VQ (6.0x to 9.6x) but the paper's own estimate is still about $(R+1)/2$ times vanilla attention [CommVQ, Table 5, p.6].

---

## 6. Empirical evidence compared across papers

Read every cross-paper row with the caveat printed under its table. Models, calibration sets, granularities, exemptions and evaluation contexts differ, and several papers copy baselines from one another.

### 6.1 Static versus dynamic, per-tensor versus per-token versus per-channel

| Evidence | Setting | Numbers | Source |
|---|---|---|---|
| OPT-175B, INT8 activations, avg accuracy | per-tensor / per-token / per-channel; FP16 71.6 | 32.3 / 31.7 / 71.4 | [SmoothQuant, Table 1, p.3] |
| BLOOM-176B W8A8 after smoothing | O1, O2 (dynamic) vs O3 (static); FP16 68.2 | 68.3, 68.4 vs 67.4 | [SmoothQuant, Table 4, p.6] |
| OPT RTN W16A8, avg PPL, 6.7b / 13b / 30b / 66b | symmetric vs asymmetric per-row | 26.04 / 3171.49 / 2048.21 / 2638.09 vs 12.62 / 15.36 / 23.57 / 561.35 | [ZeroQuant-V2-verified, Table 2, p.4] |
| OPT-66b W4A8 | activation per-row vs block-128 | 16.32 vs 10.61 | [ZeroQuant-V2-verified, Table 5, p.7] |
| Llama-3-8B, rotation + grid-search init, no prefix | dynamic vs static, W4A8KV4 / W4A4KV4 | 9.08 / 11.70 vs 29.07 / 141.02 | [PrefixQuant, Table 5, p.8] |
| Same, with prefix, no fine-tuning | dynamic vs static | 6.81 / 7.53 vs 6.90 / 7.93 | [PrefixQuant, Table 5, p.8] |
| LLaMA2-7B KV RTN MSE x100, 4-bit per-token keys | dynamic vs static vs static without sinks | 1.30 vs 86.73 vs 16.39 | [KVSink, Table 1, p.6] |
| LLaMA-7B KVQuant nuq3 key scales | online vs offline; with 1% outliers | 5.91 vs 5.94; 5.75 vs 5.75 | [KVQuant, Table 14, p.21] |
| LLM-FP4 | per-token activation quantization | considered and rejected as minimal gain for the overhead, no numbers | [LLM-FP4 / QServeCheck, App. D, p.12] |

The rows are from different models and bit-widths and are not comparable with one another; each is an internal contrast. Together they say that static ranges are the distribution-shift weak point at every bit-width [SmoothQuant, p.6], and that the gap closes once the tokens or values responsible for the range are removed from the tensor (prefix, sink exclusion, sparse outliers).

### 6.2 W4A4-class results on Llama-2 (WikiText2 perplexity; FP16 5.47 / 4.88 / 3.32)

| Method | What "4-bit" includes | 7B | 13B | 70B | Source |
|---|---|---|---|---|---|
| SmoothQuant W4A4 | per-channel W, per-token A (as re-run in OmniQuant) | 83.12 | 35.88 | - | [OmniQuant, Table A23]; the same values appear in [QuaRot, Table 1], [LLM-Mixed, Table 2] and [Atom-verified, Table 4] (Atom describes its SmoothQuant baseline as a re-implementation) |
| OmniQuant W4A4 | softmax output 16-bit | 14.26 | 12.30 | - | [OmniQuant, Table A23] |
| OmniQuant W4A4, released checkpoints evaluated by Atom | same | 14.61 | 12.3 | - | [Atom-verified, Table 4] |
| QUIK-4B | 256 FP16 columns; down_proj W8A8 | 5.84 | 5.28 | 3.74 | [LLM-Mixed, Table 2] |
| QUIK, down_proj at 4 bits | 256 FP16 columns | 8.87 (Table 7) / 8.78 (Table 11) | 7.78 | 6.91 | [LLM-Mixed, Tables 7, 11]; [QuaRot, Table 1] |
| Atom | 128 INT8 channels, g128 dynamic, KV4; 4.25 effective bits on 7B | 6.03 | 5.27 | 3.68 | [Atom-verified, Table 4] |
| QuaRot W4A4KV4 | per-token A, no retained channels | 6.10 | 5.40 | 3.79 | [QuaRot, Table 1] |
| QuaRot-128G | plus weight groups of 128 | 5.93 | 5.26 | 3.61 | [QuaRot, Table 1] |
| SpinQuant W4A4KV4 (WikiText2-calibrated; as reported by PrefixQuant) | | 5.95 | 5.24 | 3.70 | [PrefixQuant, Table 2] |
| DuQuant W4A4KV4 (as reported by PrefixQuant) | | 6.20 | 5.39 | 3.77 | [PrefixQuant, Table 2] |
| PrefixQuant-O1 W4A4KV4 | dynamic A; FP prefix KV; block-wise fine-tuning of all weights | 5.93 | 5.24 | 3.62 | [PrefixQuant, Table 2] |
| PrefixQuant-O2 W4A4KV4 | static per-tensor A, per-head static KV | 6.01 | 5.32 | 3.81 | [PrefixQuant, Table 2] |

Not like-for-like. (i) QUIK's FP16 baseline for 70B is printed as 3.20, not 3.32 [LLM-Mixed, Table 2]. (ii) QUIK's and the "W4A4" baselines exclude the KV cache; Atom, QuaRot and PrefixQuant include KV4. (iii) QuaRot and Atom calibrate GPTQ on WikiText2 and evaluate on WikiText2 [QuaRot, Sec. 4 of the note; Atom-verified, Sec. 5.1]; PrefixQuant re-runs baselines on Pile except SpinQuant [PrefixQuant, App. A]. (iv) PrefixQuant trains all weights block-wise and is closer to block-wise QAT than to classical PTQ [PrefixQuant, "Hidden assumptions"]. (v) The QUIK row in QuaRot's table is the degraded all-4-bit configuration.

Calibration-set effect at this precision: QServe's paired rows for QuaRot and Atom differ only in calibration set (Pile versus WikiText2) and differ by 0.07 to 0.09 PPL on Llama-2-7B and 0.13 to 0.19 on Llama-3-8B; which row is which cannot be determined from the note's text extraction [QServe, Table 2 and "Calibration setup"]. DuQuant's own swap is smaller: WikiText2 6.28 / C4 7.90 when calibrated on WikiText2 versus 6.25 / 7.87 on C4 [DuQuant, Table E17].

### 6.3 W4A8-class results on Llama-2 (WikiText2 perplexity)

| Method | 7B | 13B | 70B | Source |
|---|---|---|---|---|
| AWQ W4A16 g128 (reference) | 5.60 | 4.97 | 3.41 | [QServe, Table 2] |
| SmoothQuant W8A8 (reference) | 5.54 | 4.95 | 3.36 | [QServe, Table 2] |
| RTN W4A8KV4 / g128 | 6.51 / 5.99 | 5.40 / 5.19 | 3.90 / 3.70 | [QServe, Table 2] |
| QoQ W4A8KV4 / g128 | 5.75 / 5.67 | 5.11 / 5.06 | 3.50 / 3.46 | [QServe, Table 2] |
| QoQ as re-run by PrefixQuant | 5.75 | 5.12 | 3.52 | [PrefixQuant, Table 3] |
| QuaRot W4A8KV4 (PrefixQuant re-run) | 5.73 | 5.07 | 3.46 | [PrefixQuant, Table 3] |
| PrefixQuant-O1 / O2 W4A8KV4 | 5.67 / 5.68 | 5.05 / 5.07 | 3.44 / 3.50 | [PrefixQuant, Table 3] |

FPTQ, the other W4A8 method, reports no perplexity at all [FPTQ-verified, "Empirical numbers"]; its W4A8 numbers are LAMBADA, MMLU and common-sense QA, where it trails GPTQ W4A16 on MMLU for every LLaMA model in its Table 4 (for example LLaMA-7B 32.02 vs 33.40, FP16 35.20) [FPTQ-verified, Table 4]. The step from A4 to A8 buys roughly 0.3 to 0.4 PPL on Llama-2-7B for the rotation family (6.10 to 5.73 for QuaRot across two different papers' runs), so the comparison is indicative only.

### 6.4 Where the activation error lives

| Finding | Numbers | Source |
|---|---|---|
| Atom cumulative ablation, Llama-7B WikiText2 | FP16 5.68; W4A4 RTN 2315.52; +128 FP16 channels 11.34; +INT8 outliers 11.39; +group 128 6.22; +clipping 6.13; +GPTQ 6.04; +KV4 6.16 | [Atom-verified, Table 3] |
| QUIK outlier count, OPT-6.7b WikiText2 | 0: about 10k; 64: 11.473; 128: 11.671; 256: 11.184; GPTQ W4A16: 11.43 | [LLM-Mixed, Table 10] |
| QUIK LLaMA2-70B, 128 to 1024 outliers | 3.80 to 3.62 (baseline 3.20) | [LLM-Mixed, Table 8] |
| QUIK down_proj precision, LLaMA2-70B | W4A4 6.91; W4A16 3.98; W4A8 4.0; W8A8 3.87 | [LLM-Mixed, Table 11] |
| Zero-outlier layers, Falcon-40B | removing outliers from 8 layers: 5.46 to 10.56 | [LLM-Mixed, Table 5] |
| QuaRot isolated components, Llama-2-7B | A4 only 5.83; KV4 only 5.51; W4 GPTQ only 5.60 (asymmetric); all together 6.10 | [QuaRot, Tables 5, 6, 7, 1] |
| OmniQuant asymmetric bits, LLaMA-7B | W4A8 5.87; W4A6 6.09; W8A4 10.27; W4A4 11.26 | [OmniQuant, Table A17, A23] |
| LLM-FP4 LLaMA-7B zero-shot avg (FP 66.3) | MinMax FP 4/4/8 64.9; 4/4/4 37.4; FPQ 4/4/4 58.1 | [LLM-FP4 / QServeCheck, Table 1] |
| LLM-QAT 7B zero-shot avg | 4-8-16 QAT 64.4; 4-4-16 QAT 37.6, SmoothQuant 46.6, QAT+SQ 49.2 | [LLM-QAT-verified, Table 6] |

Across unrelated pipelines the cliff is between A8 and A4, and at A4 the weight precision is nearly irrelevant (W8A4 10.27 against W4A4 11.26). The QuaRot note observes that the combined loss (+0.63) exceeds the sum of isolated losses (+0.53) but warns that the weight-only row uses a different quantizer symmetry, so it is not a clean decomposition [QuaRot, note on Table 5].

Sub-4-bit activations: Atom is the only source with full W3A3 results (Llama-7B 11.77, 13B 8.40, 30B 6.94, 65B 5.89 WikiText2, with baselines at $10^3$ or worse), with no component ablation and no statement of whether outliers stay INT8 or the cache INT4 [Atom-verified, Table 2, "2 vs 3 vs 4 bits"]. RPTQ's "A3" is KV-only [RPTQ]. No note contains a 2-bit linear-input activation result.

### 6.5 KV cache at 4 bits and below (WikiText2 perplexity unless stated)

| Method | Rate (bits) | LLaMA-7B | Llama-2-7B | Llama-2-13B | Source |
|---|---|---|---|---|---|
| fp16 | 16 | 5.68 | 5.12 | 4.57 | [KVQuant, Table 1] |
| int4 per-token | 4.00-4.02 | 5.98 | 5.66 | 5.01 | [KVQuant, Table 1] |
| KVQuant-4bit-1% | 4.32-4.35 | 5.69 | 5.13 | 4.58 | [KVQuant, Table 1] |
| CQ-2c8b | 4.00 | 5.70 | 5.14 | 4.59 | [CoupledQuantization, Table 1] |
| int3 per-token | 3.00-3.02 | 10.87 | 22.71 | 18.26 | [KVQuant, Table 1] |
| KVQuant-3bit-1% | 3.32-3.35 | 5.75 | 5.17 | 4.61 | [KVQuant, Table 1] |
| int2 per-token | 2.00-2.02 | 11779 | 4708 | 3943 | [KVQuant, Table 1] |
| FlexGen-2bit (gs64, authors' extension) | 2.28 | 11.09 | 25.69 | 26.83 | [KVQuant, Table 1] |
| KVQuant-2bit | 2.00-2.02 | 7.23 | 7.03 | 9.59 | [KVQuant, Table 1] |
| KVQuant-2bit, as listed in the CQ paper | 2.00-2.02 | 8.17 | 9.75 | 29.25 | [CoupledQuantization, Table 1] |
| KVQuant 2-bit, as re-run in KVSink | 2-2.02 | - | 7.46 | 16.26 | [KVSink, Table 2] |
| KVQuant-2bit-1% | 2.32-2.35 | 6.01 | 5.41 | 4.78 | [KVQuant, Table 1] |
| KVQuant-1% + KVSink-5 | 2.32-2.35 (sink storage unclear) | - | 5.44 | 4.71 | [KVSink, Table 2] |
| KVQuant 2-bit dense + KVSink-5 | 2-2.02 (same caveat) | - | 6.52 | 5.10 | [KVSink, Table 2] |
| CQ-4c8b | 2.00 | 5.97 | 5.42 | 4.81 | [CoupledQuantization, Table 1] |
| KVQuant-1b-1% (re-run by CQ authors) | 1.32-1.35 | 9.93 | 9.50 | 13.76 | [CoupledQuantization, Table 1] |
| CQ-8c8b / CQ-8c10b | 1.00 / 1.25 | 8.09 / 6.78 | 7.75 / 6.25 | 6.55 / 5.47 | [CoupledQuantization, Table 1] |

Caveats. Perplexity here is teacher-forced over each model's maximum context (2K for LLaMA, 4K for Llama-2), so the fp16 baselines (5.12 for Llama-2-7B) differ from the 2048-context 5.47 of Section 6.2 [KVQuant, App. M]. The three different values for dense 2-bit KVQuant are not reconciled by any note; the CQ caption says its rows were copied from the KVQuant paper, and the KVQuant note was written from v6 of that paper, so **[inference]** a version difference (for example with or without sink handling: the KVQuant note's Table 17 values without sink-awareness are 8.47 and 11.20 for LLaMA-7B and Llama-2-7B, which also do not match) is the likely cause. KVSink's baselines are its own re-runs with unstated calibration [KVSink, "Calibration setup"].

Key versus value sensitivity under a plain asymmetric group-128 quantizer with the rest of the model in full precision (Llama-2-7B, FP 5.47): K4V4 5.51; K4V2 5.75; K3V4 5.65; K2V4 8.06; K2V2 9.23 [QuaRot, Table 6]. Keys are the sensitive side, consistent with KIVI's error ratios (key reconstruction error ratio about 3x between groupings becomes about 4.9x in attention scores) [KIVI, Table 2].

On C4 the ordering at 2 bits flips: CQ-4c8b loses to KVQuant-2b-1% on all five models (LLaMA-7b 7.52 vs 7.38), and on all 15 zero-shot cells [CoupledQuantization, Tables 2, 3]. CQ centroids were calibrated on WikiText2 train [CoupledQuantization, "Calibration setup"].

### 6.6 Generation and long-context accuracy

| Benchmark | Model | Results | Source |
|---|---|---|---|
| GSM8K (EM) | Llama-2-7B / 13B / Mistral-7B | 16-bit 13.50 / 22.67 / 38.36; 4-bit per-token RTN 12.28 / 20.92 / 36.85; KIVI-4 13.80 / 23.65 / 37.30; KIVI-2 12.74 / 20.77 / 36.01 | [KIVI, Table 3] |
| LongBench avg (8 tasks) | Llama-2-7B / Mistral-7B | 16-bit 44.52 / 46.58; KIVI-2 44.27 / 45.85 | [KIVI, Table 4] |
| LongBench (15 tasks) | Llama-3-8B-Instruct | 45.21; KIVI-4 45.31; KIVI-2 44.37; LCC 57.00 to 50.84 at KIVI-2 | [KIVI, Table 8] |
| LongBench passage retrieval | Mistral-7B-Instruct-v0.2 | 89.33; KIVI-4 89.42; KIVI-2 80.83 | [KIVI, Table 9] |
| Passkey, 2K-32K | LLaMA-2-7B-32K | KVQuant nuq2-1% at least 0.98; KIVI-2-gs32-r128 0.68-0.76 | [KVQuant, Table 2] |
| Passkey at 32K | Llama-2-70B-32K | KVQuant nuq2-1% 0.74 | [KVQuant, Table 2] |
| LongBench avg | LLaMA-2-7B-32K | fp16 31.96; KIVI 30.04; KVQuant-3bit-1% 31.21 | [KVQuant, Table 3] |
| RULER avg | (same study) | fp16 56.40; KIVI 39.78; KVQuant-3bit-1% 53.65; KVQuant-2bit-1% 36.54 | [KVQuant, Table 4] |
| LongBench avg (8 tasks, 128K max) | LLaMA-3.1-8B-Instruct | FP16 48.05; KIVI-2 (3.00 bit) 47.62; KVQuant-2 (2.33) 45.35; CommVQ-2 (2.00) 47.98; CommVQ-1 (1.03) 44.94; KIVI-1 (2.00) 16.70 | [CommVQ, Table 1] |
| InfiniteBench avg | same | FP16 48.67; KIVI-2 42.68; CommVQ-2 42.75; CommVQ-1 36.76 | [CommVQ, Table 2] |
| InfiniteBench R.KV | same | FP16 55.20; KIVI-2 0.60; KVQuant-2 0.00; CommVQ-2 12.20; every 1-bit method 0.00 | [CommVQ, Table 2] |
| LongBench avg (10 tasks) | Llama-3.1-8B-Instruct, full W4A8KV4 g128 | BF16 38.52; QoQ 38.38 | [QServe, Table 5] |
| WikiText2 PPL at context 8192 | Llama-3-8B (FP16 5.54) | W4A4KV4: QuaRot 8.41, DuQuant 7.27, PrefixQuant-O1 6.58, O2 6.82 | [PrefixQuant, Table 11] |

Not like-for-like across rows: different LongBench subsets, different maximum lengths, different judged models, and the baselines in CommVQ's and KVQuant's tables are each paper's own re-runs. In CommVQ's Table 1 two baseline cells (KVQuant-2 and VQLLM-2 on Qasper) are far above FP16 and inflate those baselines' averages; the paper does not comment [CommVQ, Table 1 oddity].

The robust pattern is the dissociation between perplexity and retrieval. KVQuant-2bit-1% is +0.3 to +0.5 PPL yet loses about 20 RULER points with collapses on multi-key and multi-value tasks (MKey2 68.2 to 23.4) [KVQuant, Table 4]. CommVQ-2 moves perplexity on the UUID key-value data by +0.79 while the task score falls from 55.20 to 12.20 [CommVQ, Tables 6, 2]. LLM-QAT's 30B model with a 4-bit cache has near-baseline perplexity (8.2 / 8.9 for 4-8-4 RTN) and a zero-shot average of 42.5; that note offers an evaluation-path explanation only as speculation [LLM-QAT-verified, "Cross-layer"]. KIVI excludes single-step logit tasks by design because they do not exercise a compressed cache [KIVI, footnote 1, p.6].

### 6.7 Interaction with weight quantization

- KVQuant on top of SqueezeLLM weights: LLaMA-7B w4-s45 5.77 to 5.79 with nuq4-1%; w3-s45 6.13 to 6.23 with nuq3-1%. Errors roughly add; no joint calibration [KVQuant, Table 5].
- IntactKV on weight-only INT3-g128 (C4 PPL, Llama-2-7B): RTN 8.97 to 8.61; GPTQ 9.58 to 9.27; AWQ 8.31 to 8.18; OmniQuant 8.35 to 8.33 [IntactKV, Table 1]. On W4A4: QuaRot Llama-2-7B 8.30 / 6.11 to 8.12 / 5.97 (C4 / WikiText2); OmniQuant 21.40 / 14.74 to 20.01 / 13.70 [IntactKV, Table 6]. IntactKV's PPL protocol replaces the first token of each segment by [BOS], so absolute numbers do not match other papers [IntactKV, App. F].
- KIVI and Coupled Quantization claim orthogonality to weight quantization without a combined experiment [KIVI, p.8-9; CoupledQuantization, "Hidden assumptions"].

---

## 7. Computational and memory cost

### 7.1 Offline cost

| Method | Cost as reported | Source |
|---|---|---|
| Atom | about 4 h for Llama-65B, one RTX Ada 6000 | [Atom-verified, p.7] |
| QUIK | under 2 h for a 70B model, one A100 | [LLM-Mixed, p.5] |
| QuaRot | rotation 5 min + GPTQ 2 h, LLaMA2-70B, one A100 | [QuaRot, p.7] |
| PrefixQuant | prefix 0.2 / 1 min, grid init 0.7 / 12 min, fine-tuning 2.2 / 17 h (Llama-3-8B / 70B, W4A4KV4, one A100-80GB) | [PrefixQuant, Table 6] |
| KVQuant | Fisher 2.8 min on 8 A100s; per-layer calibration 4.5 / 2.7 / 1.9 min at 4 / 3 / 2 bits; at most 6 h sequentially (LLaMA-65B) | [KVQuant, Table 16] |
| Coupled Quantization | 4 to 94 min of centroid learning | [CoupledQuantization, Table 5] |
| IntactKV calibration | about 10 min (7B), under 20 min (13B); hardware unnamed | [IntactKV, p.5, 8] |
| KIVI, ZeroQuant | none | [KIVI; ZeroQuant] |
| RPTQ, FPTQ, QServe/QoQ, LLM-FP4, CommVQ, KVSink | not reported | respective notes |

### 7.2 Run-time cost of the linear layers

- Atom on RTX 4090: fused GEMM at batch 512 is 3.4x over FP16 and 1.9x over INT8; end to end at fixed memory 7.73x over FP16 and 2.53x over W8A8. Kernel ablation at batch 4096: pure INT4 about 980 TOPS, 900 with mixed precision, 770 with group dequantization. Large-batch points in its throughput figure are simulated by reusing KV caches [Atom-verified, Sec. 5.3-5.4].
- QUIK on RTX 3090: prefill at 2048 tokens up to 3.4x (LLaMA2-70B); at small input sizes it is noticeably slower than FP16 for small layers; MatMul time is flat in the outlier count once non-zero; about 70% of LLaMA2-70B linear-layer operations are INT4 and about 27% INT8. The Falcon-180B FP16 speedup is estimated from one block [LLM-Mixed, Sec. 4.2, App. H, I, Fig. 11].
- QuaRot on RTX 3090, single block: prefill speedup 1.97x to 2.16x (7B) and 3.16x to 3.33x (70B); online Hadamard adds at most 7% [QuaRot, Fig. 4, Table 16, Fig. 7].
- QServe's counter-measurement: on an A100 one CUDA-core operation costs about 50 INT4 tensor-core operations; per-group W4A4 needs INT32-to-FP32 partial-sum dequantization in the main loop; Atom W4A4 is 20-25% slower than TensorRT-LLM W4A16 or W8A8 on Llama-2-7B; dequantization overhead is 20-90% [QServe, p.1-4, Fig. 18]. QServe's absolute throughput on A100 for Llama-2-7B is 2908 tokens/s against 2334 for TRT-LLM W8A8; geomean speedup 1.68x on A100 and 2.36x on L40S [QServe, Table 4, Fig. 15].
- PrefixQuant W4A4 Llama-2-7B on RTX 3090: static O2 178 ms prefill and 93 token/s versus dynamic O1 183 ms and 91 token/s (FP16 489 ms, 43 token/s). KV quantization is excluded from this test [PrefixQuant, "Figure 6", p.8]. The static-over-dynamic speed gain is therefore about 3% in the one measurement available.

These are different GPUs, kernels and workloads. The Atom and QServe numbers in particular are not a contradiction that can be settled from the notes: Atom measures on an RTX 4090 with its own kernels, QServe measures Atom on A100 and L40S against TensorRT-LLM.

### 7.3 Run-time cost of the cache

- QServe KV attention kernel at sequence length 1024: 8-bit 0.42 ms; naive 4-bit 0.48 ms (0.88x); optimised 4-bit 0.28 ms (1.49x). Naive INT4 dequantization needs 5 ALU operations per element against an A100 roofline turning point of 9.8 Ops/Byte, so the fused kernel becomes compute-bound [QServe, Table 1, p.10].
- QuaRot 4-bit cache, 2047 cached tokens: slower than FP16 up to batch 8 (0.713 ms vs 1.163 ms at batch 1 for the 32x128 layout), faster from batch 16 [QuaRot, Table 15].
- KVQuant, A6000, microseconds at 2K / 4K / 16K: keys fp16 33.3 / 59.1 / 219.4 versus nuq4-1% 25.6 / 39.9 / 126.3; top-k for 1% outliers on a 4096-vector 0.026 ms on CPU. Kernels exist only at 4 bits [KVQuant, Tables 6, 15, 22].
- KIVI: up to 4x larger batch, 2.35x to 3.47x throughput, 2.6x lower peak memory on Llama-2-7B, A100; the gain comes from fitting a larger batch, and per-batch values exist only in a figure [KIVI, Sec. 4.2.4].
- CommVQ: 0.4 / 1.1 / 3.8 ms per layer per token at 8K / 32K / 128K against 2.4 / 9.2 / 36.6 naive; no latency against FP16 or scalar baselines; which bit-width the table uses is not stated [CommVQ, Table 5].
- Coupled Quantization: no latency, throughput or measured memory [CoupledQuantization, "Compute cost"].
- KVSink: 0.04-0.05 ms added to a 676.78 ms prefill; 20 preserved tokens add 10 MB to a 256 MB 2-bit cache on LLaMA2-7B at 4K (the note's reconstruction of a flattened table) [KVSink, Table 4].

### 7.4 Memory

KVQuant: LLaMA-7B at 128K, fp16 64.0 GB; nuq4-1% 17.3; nuq3-1% 13.3; nuq2-1% 9.3; compression 3.7x / 4.8x / 6.9x [KVQuant, Table 8, Sec. 4.1]. QUIK peak memory: LLaMA2-70B 147.1 GB to 49.1 GB at QUIK-4B, of which outliers take 4.06 GB [LLM-Mixed, Table 6]. QuaRot peak decoding memory saving 3.63x to 3.92x [QuaRot, Table 17]. CommVQ: 120K context needs 60 GB at FP16 versus 20 GB at 1 bit (from prose about a figure) [CommVQ, Fig. 3].

---

## 8. Hidden assumptions and implementation tricks

**Almost nothing labelled "A4" is uniformly 4-bit.**

- RPTQ: LayerNorm and softmax outputs at 8 bits; weights get per-input-cluster parameters, finer than plain per-channel GPTQ; 3-bit integers are cast to 4- or 8-bit types on GPUs [RPTQ, Sec. 5.1, App. A.4].
- Atom: 128 INT8 channels and a 16-bit scale per group; the attention product itself is FP16 after dequantizing the cache [Atom-verified, footnote 1, Sec. 4.4].
- QUIK: FP16 outlier columns, W8A8 down_proj/FC2, attention, softmax and normalisation in FP16 [LLM-Mixed, "Hidden assumptions"].
- QuaRot: residual stream FP16, RMSNorm FP32, queries FP16, attention dot product FP16; "all matrix multiplications in 4 bits" refers to linear layers [QuaRot, Sec. 9 of the note].
- QServe: queries never quantized; each block is FP16-in / FP16-out; "A8" applies to GEMM inputs only [QServe, "Hidden assumptions"].
- OmniQuant: softmax output at 16 bits; 4-bit softmax quantization fails [OmniQuant, notes on p.16 and "Hidden assumptions"].
- LLM-FP4: on LLaMA only fully-connected layers are quantized; "4/4/4" does not cover attention products or the cache [LLM-FP4 / QServeCheck, "Hidden assumptions"].
- PrefixQuant, IntactKV: the prefix KV is full precision, and each sequence loses 1 to 4 (PrefixQuant) positions of context; no FP-with-prefix baseline is reported [PrefixQuant, "Hidden assumptions"].
- KIVI: up to $R$ recent tokens in FP16; on short tasks an unknown share of the context sits in that window [KIVI, "Hidden assumptions"].
- KVQuant: fp16 zero-points for per-channel keys (some channels are single-signed), first token fp16, 1% sparse fp16 [KVQuant, App. G, Sec. 3.4-3.5].

**Clipping constants.** Atom uses 0.9 (activations) and 0.85 (weights) from a grid search whose objective and data are not stated [Atom-verified, p.7]. QuaRot uses 0.9 for inputs and 0.95 for the cache; in isolation the input clip moves Llama-2-7B from 5.938 (1.0) to 5.828 (0.9) and the cache clip is flat [QuaRot, Table 5].

**Granularity is half the method.** Atom's dynamic per-group scales are finer than the per-token scales of its baselines [Atom-verified, "Hidden assumptions"]. Group 128 versus per-channel weights is worth 0.17 on Llama-2-7B for QuaRot and far more for weak methods on Llama-3-8B (RTN W4A8KV4 9.50 to 7.25) [QuaRot, Table 4; QServe, Table 2]. QServe reports per-channel weights on A100 and g128 on L40S in its headline throughput, so its best-accuracy and best-throughput rows are different configurations on A100 [QServe, Table 4 note].

**QServe's protective range.** INT8 level-0 weights are restricted to $[-119,119]$ so that integer level-1 dequantization cannot overflow. The paper's printed bound is 119.5 where its own formula gives $127-\tfrac12\cdot17=118.5$; the range is still self-consistent because with $[-119,119]$ the group scale is at most 16 and $119+8=127$ [QServe, p.5 and the note's "Reader note"].

**Two different reorderings.** QServe permutes channels by activation salience for accuracy and separately lays out weights in the order threads consume them for speed; their interaction is not discussed [QServe, Sec. 4.3, 5.2.1].

**Pre- versus post-RoPE caching.** KVQuant and Coupled Quantization cache keys pre-RoPE [KVQuant, Sec. 3.2; CoupledQuantization, p.6]. QuaRot caches post-RoPE, because with its online head-wise Hadamard only the new token needs a transform at decode time [QuaRot, p.6]. QServe keeps post-RoPE keys and adds the pairing constraint to its smoothing [QServe, Eq. 9].

**KIVI pseudocode.** Key and value residual lengths may differ. Reassemble the logits in chronological order before the softmax, then split the attention weights according to the value residual length. The paper flushes before attention. The local implementation computes the current attention with the old residuals plus the new token before using compacted data on the next step [KIVI, Algorithm 1 p.12, KIVI/models/llama_kivi.py:121–144, 165–187].

**KVSink.** $k$ is a budget, not a threshold; sinks first appearing during decoding are never detected; as written the algorithm quantizes sink tokens in layers up to the emergence layer; the analysis uses group 16 and the PPL experiments group 128 [KVSink, "Hidden assumptions"].

**Calibration provenance.** QUIK takes outlier indices from 512 Pile sentences and Hessians from 128 x 2048 C4 tokens [LLM-Mixed, Sec. 4]. Atom uses 128 WikiText2 "sentences"; the sequence length is not stated ([FROM MEMORY] in the note: the GPTQ-lineage convention is 128 segments of 2048 tokens; the paper does not confirm it) [Atom-verified, Sec. 5.1]. QoQ's own calibration set, sample count and sequence length are not in the paper ([FROM MEMORY] in the note: released configs use Pile validation) [QServe, "Calibration setup"]. CommVQ gives no sample count [CommVQ]. KVSink gives none at all [KVSink].

---

## 9. Competing explanations and contradictory evidence

**1. What is the obstacle: outlier channels, range heterogeneity, or outlier tokens?** SmoothQuant: outliers persist in fixed channels, and across-token variance within a channel is small [SmoothQuant, Sec. 3]. RPTQ: the problem is different ranges across channels, of which outliers are a special case [RPTQ, abstract, Sec. 1]. IntactKV and PrefixQuant: a second kind of outlier is token-specific and hundreds of times larger than channel-wise outliers [IntactKV, p.1, 3; PrefixQuant, p.1]. These are compatible as descriptions of different sites (linear-layer inputs after a norm versus the residual stream and down_proj input), but they lead to incompatible prescriptions for static quantization, and the PrefixQuant ablation (Section 6.1) says the token effect dominates once channels have been rotated.

**2. Retain outlier channels or rotate them away?** Atom and QUIK retain; QuaRot claims no channel needs retention; QUIK's authors wrote that it was "currently not known" how a model could recover accuracy at W4A4 without outliers and 8-bit layers [LLM-Mixed, p.9; QuaRot, p.1-2]. On Llama-2-7B the published numbers are within 0.1 PPL of each other at matched grouping (Atom 6.03, QuaRot-128G 5.93) [QuaRot, Table 1]. On downstream accuracy the gap is larger and in QuaRot's favour in QServe's re-evaluation (Llama-2-7B five-task average: QuaRot 64.69, Atom 59.73, with Atom's ARC-e at 52.99 against FP16 74.58) [QServe, Table 3]. Atom's own Table 1 reports a 2.3-point average loss, but on Llama-1 with a six-task average [Atom-verified, Table 1]; the two are different models and task sets, so this is not a direct contradiction, but the ARC-e drop is not visible in Atom's averages.

**3. Is W4A4 the right target?** Atom: yes, INT4 tensor cores double INT8 throughput [Atom-verified, p.2]. QServe: the theoretical 2x is not realised on Ampere or Hopper because group dequantization runs on CUDA cores; W4A8 with integer-only dequantization is faster and more accurate [QServe, p.2, 4]. FPTQ argued for W4A8 earlier but with no kernel; reviewers treated its speed figure as speculation (reviews only; Section 11). Atom expects native microscaling-format support to remove the overhead; untested [Atom-verified, p.11].

**4. Why do per-channel values fail?** KIVI: attention is sparse and per-token grouping confines error to individual tokens, so unimportant tokens do not set the step of attended ones [KIVI, Sec. 3.2]. KVQuant: error from one value channel is localised to a single coordinate of the output and accumulates in specific residual coordinates through depth [KVQuant, App. G]. Neither is tested. KIVI's Table 2 is evidence for the phenomenon (V per-channel has lower reconstruction error, 3.73 vs 4.57, and 14x higher attention-output error) but does not discriminate between the explanations.

**5. Calibrate the cache quantizer or not?** KIVI rules out optimisation-based methods for streaming overhead and needs fine groups and a full-precision window [KIVI, p.3]. KVQuant shows offline per-channel key scales lose 0.03 PPL against online ones without outliers and nothing with 1% outliers, and that swapping WikiText2 and C4 calibration moves PPL by at most 0.02 [KVQuant, Tables 14, 21]. The KVQuant note observes that the swap table's 2-bit values match the non-sink-aware numbers, so that robustness check appears to have been run without sink handling [KVQuant, "Inconsistencies"]. Against this, learned multi-channel codebooks transfer worse out of domain (Section 6.5, C4) [CoupledQuantization, "Calibration setup"], and CommVQ's only robustness evidence is perplexity, which its own retrieval table contradicts [CommVQ, Tables 6, 2].

**6. Sparse outliers versus coupling.** Coupled Quantization argues sparse fp16 outliers are GPU-inefficient and that coupling matches them without outliers; its own C4 and zero-shot tables have KVQuant-2b-1% ahead at 2 bits [CoupledQuantization, Tables 2, 3]. KVQuant measures the sparse path at 8.1 / 11.2 / 34.2 microseconds for keys at 2K / 4K / 16K, below the dense path's 13.0 / 24.1 / 87.6 in the same kernel, on an A6000 and at 4 bits only [KVQuant, Table 22].

**7. Is first-N preservation enough?** KVQuant keeps one token; KVSink argues sinks occur at non-initial positions (tokens 0 and 14 in LLaMA2-7B for one prompt). Its own appendix shows LLaMA2-13B and the LLaMA3 family with sinks only at token 0 for that prompt, and the evidence base is one or two prompts [KVSink, Fig. 17, App. D]. IntactKV reports pivot tokens only at the very start with [BOS] always one [IntactKV, App. C.2]; PrefixQuant reports 50.0% of outlier positions at index 0 and 9.3% beyond index 40 [PrefixQuant, Fig. 4]. The gain from KVSink shrinks monotonically as more sparse fp16 outliers are kept [KVSink, Table 2].

**8. Does Hessian-based weight rounding matter once activations are quantized?** Atom: 0.09 PPL [Atom-verified, Table 3]. FPTQ: adding GPTQ after LAE hurts in five of six cells [FPTQ-verified, Table 7]. QuaRot: GPTQ versus RTN is 2.27 PPL at INT4 on Llama-2-7B and 0.35 on 70B [QuaRot, Table 9]. QUIK: W4A4 with 256 FP16 columns beats weight-only GPTQ W4A16 on OPT-6.7b (11.184 vs 11.43), which the note reads as the FP16 columns acting as an error sink, though no RTN-plus-outliers control exists [LLM-Mixed, Table 10]. ZeroQuant-V2: at W4A8 per-row, block-level distillation beats GPTQ on OPT-13b (13.07 vs 17.28), and GPTQ's W4A8 seed standard deviation on OPT-30b is 1.277 PPL [ZeroQuant-V2-verified, Tables 3, B.1]. **[inference]** these are consistent with Section 2.3 if GPTQ helps in proportion to how much of the remaining error is the weight term: large after rotation with coarse per-token A4 on a small model, small when the format already suppresses both terms, and harmful when the Hessian is collected in a basis that migration has distorted. No note tests this.

**9. Is local MSE the right objective?** Four notes record cases where lower reconstruction error means worse behaviour or the reverse: KIVI Table 2 (values); Fisher-guided centroids with higher raw error and lower perplexity [CoupledQuantization, p.8]; sink groups with the lowest MSE and the greatest functional importance [KVSink, Table 1]; LLM-QAT, where adding hidden-state matching to logit distillation takes the zero-shot average from 63.1 to 34.9 [LLM-QAT-verified, Table 5]. LLM-FP4 goes the other way and asserts, without numbers, that block-wise reconstruction and sequential calibration did not help its search [LLM-FP4 / QServeCheck, App. F].

**10. Baselines that move between papers.** RPTQ W4A4 on OPT-6.7b / 13b / 30b / 66b is 12.00 / 12.74 / 11.15 / 12.23 in its own paper (with 8-bit LayerNorm and softmax outputs) and 17.83 / 16.45 / 11.50 / 11.16 when re-run under OmniQuant's setting [RPTQ, Table 1; OmniQuant, Table A25]. QUIK's table prints 17.83 for both 6.7B and 13B [LLM-Mixed, Table 1], which **[inference]** looks like a copy slip given OmniQuant's 16.45. Atom on Llama-3-8B W4A4 is 7.57 or 7.76 in QServe's table, 7.76 in PrefixQuant's, and 22.14 in DuQuant's [QServe, Table 2; PrefixQuant, Table 2; DuQuant, Table 5]; the notes do not say what differs. SmoothQuant W4A4KV on OPT-1.3b PTB is printed as "22394" in RPTQ's table, probably a dropped decimal point [RPTQ, Table 4].

**11. Model-family reversals.** In OPT, activation error grows with size [ZeroQuant-V2-verified, Table 2]; in LLaMA-1/2, larger models are more robust at W4A4 (Atom gaps 0.48, 0.37, 0.44, 0.36) [Atom-verified, Table 2]; in Llama-3 the 70B model is far worse than 8B (QuaRot 2.86 to 6.66 against 6.14 to 8.16) [QuaRot, Table 11], and naive int4 KV on Llama-3-70B gives 14.03 against fp16 2.59 [KVQuant, Table 18]. ZeroQuant-V2 attributes the OPT trend partly to untrained LayerNorm parameters [ZeroQuant-V2-verified, footnote 1]. No note explains Llama-3.

---

## 10. Findings buried in appendices

- **SmoothQuant beats RPTQ at W4A8 on OPT-30b** (9.96 / 12.12 vs 10.22 / 12.41 on WikiText2 / PTB); RPTQ's advantage is confined to A4 [RPTQ, App. A.2, Table 4].
- **RPTQ's memory share table**: under W4A4KV the "dynamic" share rises (13.44% vs 7.99% for OPT-175b at B=64, L=8192) [RPTQ, Table 6].
- **QUIK is slower than FP16 at small sequence sizes** for small layers, and outlier count is free in run time once non-zero [LLM-Mixed, App. H, I].
- **Pre-RoPE helps only with per-channel keys**; with per-token keys it hurts (int3 14.68 pre vs 10.87 post) [KVQuant, Table 20].
- **Dense 2-bit KVQuant is erratic across model sizes** without sink handling (LLaMA 7B / 13B / 30B / 65B: 8.47 / 7.29 / 6.08 / 9.19), and 0.1% outliers is the cheapest large fix (65B 9.19 to 4.00) [KVQuant, Table 17].
- **KIVI-2 regresses on grouped-query-attention models** in ways the main text does not mention (Llama-3-8B LCC, RepoBench-P; Mistral-v0.2 passage retrieval), and $R=32$ is roughly as good as $R=128$ on most cells [KIVI, Tables 6-9].
- **2-bit keys are a cliff, 2-bit values are not** [QuaRot, Table 6, App.]; **the 4-bit cache is slower than FP16 at batch at most 8** [QuaRot, Table 15].
- **Final-layer sink tokens have unusually large query and value norms**, the opposite of the suppression seen elsewhere; unexplored [KVSink, App. E].
- **Pivot K/V are smooth**: massive activations live in the residual stream, not in the cached keys and values [IntactKV, Table 15].
- **PrefixQuant fine-tuning lowers perplexity but not always accuracy**: at W4A4KV4 the un-fine-tuned model has higher average accuracy for Llama-2-7B O1 (67.06 vs 66.74) and O2 (66.84 vs 66.37) [PrefixQuant, Table 14]. Prefix count is non-monotone on Mistral [PrefixQuant, Table 9].
- **CommVQ codebook learning "would frequently fail to optimize"** without soft assignment and temperature annealing [CommVQ, App. A.2]; its error analyses use the first layer only [CommVQ, Tables 9-11].
- **LLM-FP4's cross-layer choices** (layer-wise objective, full-precision inputs to every layer) are asserted in an appendix without data [LLM-FP4 / QServeCheck, App. F]; naive MinMax FP is within about a point of the searched formats until activations reach 4 bits [same note, Table 1 observations].
- **FPTQ's "search-free" equalization has a tunable exponent** in the appendix with unspecified per-model values [FPTQ-verified, App. A.2].
- **ZeroQuant-V2**: SmoothQuant was tried for INT4 weights and was not better, no numbers; RTN with fine-grained blocks can be catastrophic on BLOOM (BLM-7.1b W4 RTN 990.77 at block 1024 vs 15.90 per-row) [ZeroQuant-V2-verified, footnote 2, Table E.16].
- **QServe** has only an artifact appendix; accuracy reproduction is delegated to an external library [QServe, App. A].

---

## 11. Failed approaches and rejected submissions

### 11.1 Approaches that the notes record as failing

| Approach | Failure | Source |
|---|---|---|
| Per-tensor or per-token INT8 activations on OPT | about 32% accuracy vs 71.6% | [SmoothQuant, Table 1] |
| Diagonal migration alone at W4A4 | 83.12 PPL (Llama-2-7B); $10^4$ on OPT | [QuaRot, Table 1; LLM-Mixed, Table 1] |
| W4A4 with no retained channels and no rotation | PPL in the thousands at every OPT size | [LLM-Mixed, Table 10] |
| Block-wise learned scaling and clipping at W4A4 | 14.26 on Llama-2-7B; MMLU near chance on LLaMA-7B (26.93 vs FP 38.41) | [OmniQuant, Tables A23, A16] |
| Per-token dynamic W4A4 with shifting and scaling only | LLaMA-7B 14.17, or 40.32 with the last FFN layer quantized | [OutlierSuppressionPlus-Corrected, Tables 3, 10] |
| QAT for A4 | 37.6 zero-shot average at 4-4-16, below SmoothQuant PTQ (46.6) | [LLM-QAT-verified, Table 6] |
| Static per-tensor A4 after rotation, no prefix | 141.02 PPL | [PrefixQuant, Table 5] |
| Block-wise fine-tuning as a substitute for the prefix | recovers Llama-2-7B only from 333.52 to 17.63 with 0 prefix tokens | [PrefixQuant, Table 9] |
| Random prefix tokens | 66.51 (Llama-2-7B), 80.05 (Mistral) | [PrefixQuant, Table 10] |
| GPTQ on top of logarithmic equalization | worse in five of six cells | [FPTQ-verified, Table 7] |
| Gradient-learned FP format and clipping | 74.38 vs 79.88 for search (DeiT-S, 8-bit) | [LLM-FP4 / QServeCheck, App. E] |
| Integer MinMax at 4/4/8 | 39.7 on LLaMA-7B vs 64.9 for an FP grid | [LLM-FP4 / QServeCheck, Table 1] |
| Per-channel value quantization | 223 PPL (3-bit); CoQA 2.88 (2-bit) | [KVQuant, Table 9; KIVI, Table 1] |
| Per-token for both K and V at 2 bits | GSM8K 0.83 / 4.55 on Llama-2-7B / 13B | [KIVI, Table 3] |
| Ungrouped int3 cache on Llama-3 | 125 (8B), 158 (70B) | [KVQuant, Table 1] |
| Unweighted k-means codebook | worse than uniform | [KVQuant, Table 11] |
| Scalar codes at 1 bit | KVQuant-1b 321.58; even with 1% outliers 9.93 | [CoupledQuantization, Table 1] |
| 2-bit cache on a multi-query-attention model | Falcon-7B needs 4 bits | [KIVI, p.6, Table 4] |
| Any 1-bit or 2-bit scheme on exact key-value retrieval | R.KV 0.00 to 12.20 against 55.20 | [CommVQ, Table 2] |
| Naive 4-bit KV kernel on A100 | 0.86-0.90x of the 8-bit kernel | [QServe, Table 1] |
| Saturating arithmetic to fix integer dequantization overflow | costs up to 67% of throughput | [QServe, p.5] |
| LLM.int8-style runtime outlier decomposition | slower than FP16 (OPT-13B, len 256: 237.1 ms vs 152.6 ms) | [SmoothQuant, Table 11] |

Paper claims that the notes found unsupported by the paper's own tables belong here too: RPTQ's "less than 3" and "less than 1.5" perplexity-loss statements for OPT-175b [RPTQ, "Claims not supported"]; Coupled Quantization's "better or on par" at 2 bits [CoupledQuantization, Table 3 note]; CommVQ's "near-lossless" 2-bit claim against a 5.9-point InfiniteBench drop [CommVQ, "Contradictions"]; KVSink's statement that 0.1% outliers plus KVSink matches 0.5% outliers, which holds for some models only [KVSink, "Overclaim check"]; FPTQ's "maintaining the accuracy of the original model" against 2 to 3.6 point MMLU drops [FPTQ-verified, "Limitations"].

### 11.2 Rejected submissions (reviews only)

For everything in this subsection the source is the review-summary files: official reviews, meta-reviews and decisions were read; **the rebuttals and the submitted papers were not read**, so nothing here judges whether reviewers were right. Batch 2 is thinner still: ratings, the first few hundred characters of each weakness section and of the meta-review [rejected_papers/00, header; rejected_papers/01, header].

- **FPTQ** (ICLR 2024, reject; 3, 3, 6). Too close to SmoothQuant with no W4A8 SmoothQuant baseline; no real W4A8 kernel, so the speed figure is speculation; 2-3 point MMLU drops; thresholds $v_0,v_1$ heuristic [rejected_papers/00, item 2]. The paper note independently records the same gaps (no LAE-versus-SmoothQuant comparison at W4A8, no latency) [FPTQ-verified, "Limitations"].
- **PrefixQuant** (ICLR 2025, reject; 3, 3, 3). Overlap with CushionCache and QFeP; only tested at context length 2048; mechanism unclear to reviewers [rejected_papers/01, row 15]. The arXiv version read for the note (v2, Jan 2025) contains a context-8192 table and a W8A8 comparison with both of those methods [PrefixQuant, Tables 11, 13]; whether these were added in response is **[inference]**, since the rebuttal was not read.
- **LLM-QAT** (ICLR 2024, reject; 5, 5, 5, 5; later ACL Findings 2024 per the summary). Components all known; baselines only RTN and SmoothQuant; odd 4-6-16 setting; a GPTQ row that looked wrong; 4-bit gap still large [rejected_papers/00, item 6].
- **ZeroQuant-V2**, under the title "From Comprehensive Study to Low-Rank Compensation" (NeurIPS 2023, reject; 7, 5, 4, 6). Sensitivity conclusions tied to one quantizer; fine-grained quantization not new [rejected_papers/01, row 4].
- **AXE, accumulator-aware PTQ** (ICLR 2025, reject; later TMLR per the summary). Relevant because integer GEMMs accumulate in a fixed-width register; rejected for no latency or energy numbers and narrow model coverage [rejected_papers/00, item 1].
- **FlatQuant** (ICLR 2025, reject; 5, 5, 3, 5, 8). "Flatness" not tied rigorously to quantization error; online Kronecker transform overhead versus SpinQuant [rejected_papers/01, row 12]. No paper note exists, so nothing more can be said about the method.
- **SliM-LLM** (ICLR 2025, reject). The quantized model ran slower than FP16 in the authors' own table [rejected_papers/01, row 14].
- **EfficientQAT** (ICLR 2025, reject; 3, 3, 3), whose block-wise training PrefixQuant adopts: judged not novel, with weight-only versus W+A baselines called unfair [rejected_papers/01, row 11].

Pattern across both files, as the summaries state it: hardware claims without hardware numbers are the most common stated reason, and slower-than-FP16 inference is treated as fatal for mixed precision [rejected_papers/00, "Patterns"; rejected_papers/01, "What stands out"]. The summaries also caution that a reject at ICLR is a weak signal about later use; their "later published" venues are from memory and flagged for verification there.

Threads listed as found but **not read** that bear on this chapter: KVLinC, "GSR W4A4", "activation spikes in GLU LLMs", "Block Rotation for MXFP4", and the microscaling-formats PTQ paper [rejected_papers/01, "Queue"; rejected_papers/00, "Not yet read"]. No KV-cache-specific search had been run when the summaries were written [rejected_papers/00, "Not yet read"], so the absence of rejected KV-cache papers here reflects coverage, not the literature.

---

## 12. Open problems

1. **A joint objective.** No note records a method that minimises a layer or block objective over $\hat W$ and the activation quantizer together with the activation-noise term explicit. Most notes cannot even say whether GPTQ Hessians were collected with activation quantization enabled or from the quantized prefix [Atom-verified; LLM-Mixed; QuaRot; RPTQ, "Cross-layer" sections].
2. **Sub-4-bit linear-input activations.** One W3A3 result with no ablation [Atom-verified]; nothing at 2 bits. Which component breaks first is unknown.
3. **Calibration sensitivity of anything static.** No note reports seed variance for an activation or cache quantizer. Available fragments: 0.07 to 0.19 PPL from the calibration set at W4A4 [QServe, Table 2]; an 8.5-point CoLA swing between 32 and 256 samples at 4/4/4 on BERT [LLM-FP4 / QServeCheck, Table 4]; random-token calibration swinging MMLU by 1.62 points [FPTQ-verified, Table 6]; a 1.277 PPL seed standard deviation for GPTQ W4A8 on OPT-30b [ZeroQuant-V2-verified, Table B.1].
4. **Outlier identity under distribution shift.** Dynamic scales cover a magnitude shift, not a change in which channels or tokens are large [Atom-verified, "Limitations"]. Prefix methods are untested with chat templates or system prompts that already occupy the start of the sequence [PrefixQuant, "Limitations"].
5. **Evaluation.** Perplexity is a weak proxy for cache error (Section 6.6). Exact-recall tasks fail first, and no note reports a cache quantizer below 3 bits that preserves key-value retrieval. Coupled Quantization has no long-context or generation evaluation at all [CoupledQuantization, "Limitations"].
6. **Error accumulation through decoding.** KIVI passes exact tensors forward at prefill so error enters only during decoding, but no note quantifies accumulation per layer or per generated token [KIVI, "Cross-layer"]. KVSink's Algorithm 1, by contrast, uses the quantized K/V inside the prefill attention [KVSink, "Hidden assumptions"]; the two conventions have not been compared.
7. **Mixed precision across the cache.** Keys are more sensitive than values [QuaRot, Table 6], and layers differ, yet every cache method in the notes uses one bit-width for all layers and, except in QuaRot's ablation, for both K and V [KVQuant, "Limitations"].
8. **Grouped and multi-query attention.** Head-compressed caches are harder at 2 bits [KIVI, Tables 4, 8, 9]; no method in the notes targets this.
9. **Kernels below 4 bits and for vector codes.** KVQuant's kernels are 4-bit only; Coupled Quantization measures nothing; CommVQ's decode is by its own estimate several times vanilla attention [KVQuant; CoupledQuantization; CommVQ, "Compute cost"].
10. **Why Llama-3 is fragile**, both for W4A4 and for the cache (Section 9, item 11).
11. **Quantizing the residual stream**, listed as future work by QuaRot and avoided by QServe's FP16-in/FP16-out blocks [QuaRot, p.10; QServe, Fig. 11].
12. **Sinks and weight calibration.** Whether excluding sink tokens from the layer-input Hessian matters for weight PTQ is raised by the KVSink note as an open question and is not tested anywhere in the notes [KVSink, "Limitations"]. IntactKV's unexplained GPTQ repair on LLaMA-3-8B (51.69 to 13.08 C4 PPL from one full-precision [BOS] KV) points the same way [IntactKV, Table 8].
13. **What is missing from this chapter.** There are no notes for SKVQ, ZipCache, MiKV, RotateKV, CushionCache, QFeP, VQ-LLM or ZeroQuant-FP; they appear only as baselines or citations inside other notes. LLM.int8 has a note that was consulted only for one line. Statements about SpinQuant and DuQuant rest on other papers' tables plus two lines from their own notes.

---

## 13. Sources

Read coverage is quoted from each note's own "Read coverage" statement. In every case figures were available to the note-taker only as captions and extracted labels unless stated.

### Notes read in full and used

| Note | Paper | Coverage as stated in the note |
|---|---|---|
| RPTQ | RPTQ (arXiv 2304.01089v4) | all 18 pages incl. App. A.1-A.6; Figs. 4, 7 unreadable; table alignment reassembled, not checked against the rendered PDF |
| Atom-verified | Atom (arXiv 2310.19102v3) | all 14 pages; paper has no appendix; Tables 1-2 reconstructed cell by cell, verify before quoting |
| LLM-Mixed | QUIK (arXiv 2310.09259v2); filename is a nickname | all 16 pages incl. App. A-I; Tables 3, 9, 10, 14 row assignment reconstructed |
| QServe | QServe (arXiv 2405.04532v3) | all 19 pages; only an artifact appendix exists; several figure labels garbled; Table 2 gray shading lost |
| QServeCheck | LLM-FP4 (arXiv 2310.16836v1); file is NOT QServe | all 14 pages incl. App. A-F |
| LLM-FP4 | same paper as QServeCheck | all 14 pages; header and coverage read, body not re-read because QServeCheck covers the same PDF |
| FPTQ-verified | FPTQ (arXiv 2308.15987v1) | all 17 pages incl. App. A.1-A.3; several internal table inconsistencies listed in the note |
| PrefixQuant | PrefixQuant (arXiv 2410.05265v2) | all 23 pages incl. App. A-H; two table rows with missing cells |
| SmoothQuant | SmoothQuant (arXiv 2211.10438v7) | all 13 pages incl. App. A; Fig. 7 and Fig. 10 values not recovered |
| QuaRot | QuaRot (arXiv 2404.00456v2) | all 21 pages incl. App. A.1-A.10 |
| KIVI | KIVI (arXiv 2402.02750v2) | all 15 pages incl. App. A-D; Fig. 5 values not extractable |
| KVQuant | KVQuant (arXiv 2401.18079v6) | all 27 pages incl. App. A-S |
| KVSink | KVSink (arXiv 2508.04257v1) | all 27 pages incl. App. A-G; Fig. 9 curves unreadable; Table 4 mapping inferred |
| IntactKV | IntactKV (arXiv 2403.01241v2) | all 26 pages incl. App. A-J; Fig. 2 and Fig. 4 values not read |
| CoupledQuantization | Coupled Quantization (arXiv 2405.03917v1) | all 18 pages; App. A is figures only; Fig. 4 series assignment inferred |
| CommVQ | CommVQ (arXiv 2506.18879v1) | all 15 pages incl. App. A.1-A.5 |
| ZeroQuant-V2-verified | ZeroQuant-V2 (arXiv 2303.08302v3) | all 24 pages incl. App. A-E; PDF itself not opened |

### Notes read in part or searched for specific lines

| Note | Use | Coverage as stated in the note |
|---|---|---|
| ZeroQuant | lines 1-130 read: diagnosis, mathematics, algorithm, main tables | all 24 pages incl. App. A-H |
| LLM-QAT-verified | lines 120-167 read plus search hits: KV4 results, Tables 5, 6, 8 | all 15 pages incl. App. A.1-A.4; a column slip in unquoted rows is possible |
| OmniQuant | search hits only: Tables A16, A17, A23, A25, softmax exemption | all 25 pages incl. App. A1-A8 |
| OutlierSuppressionPlus-Corrected | search hits only: LLaMA per-token W4A4, Tables 3, 10 | all 18 pages incl. App. A-C |
| DuQuant | search hits only: Tables 5, E17 | all 29 pages incl. App. A-I |
| SpinQuant | search hits only: random-rotation variance (Sec. 2.2, Fig. 4) | all 24 pages, from a pypdf extraction |

Searched and not cited: ResQ, SmoothRot, LLM-int8.

### Notes that record a wrong PDF and were not used as sources

- `Atom.md`: the PDF is a Chinese-language finance thesis; no Atom content. The Atom paper is covered by `Atom-verified.md`.
- `ZeroQuantV2.md`: the PDF is a condensed-matter physics paper; no ZeroQuant-V2 content. Covered by `ZeroQuant-V2-verified.md`.
- `FPTQ.md`: the PDF is SignRound, not FPTQ. Covered by `FPTQ-verified.md`. Its SignRound content was not used here.
- `QServeCheck.md` is the reverse case: a valid note, but of LLM-FP4, not of QServe. It is cited above as "LLM-FP4 / QServeCheck".

### Review summaries

- `rejected_papers/00-quick-review-summaries.md` and `rejected_papers/01-quick-review-summaries-batch2.md`: OpenReview reviews, meta-reviews and decisions only. Rebuttals and papers were not read; batch 2 read only truncated review text.

### Not consulted

The page-marked source texts under `ptq/inbox/text/` were not opened for this draft; every derivation above comes from a note or is marked **[inference]**.
