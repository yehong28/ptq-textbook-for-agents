# FlatQuant: Flatness Matters for LLM Quantization

- **PDF**: `ptq/inbox/pdf/FlatQuant.pdf` (27 pages). The title on p.1, printed as FLATQUANT: Flatness Matters for LLM Quantization, matches the paper named in the task and the filename.
- **Authors (p.1)**: Yuxuan Sun*, Ruikang Liu*, Haoli Bai†, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, Jun Yao (* equal contribution; the footnote names Haoli Bai as correspondence author and does not define †)
- **Affiliations (p.1)**: (1) Huawei Noah's Ark Lab; (2) Shenzhen International Graduate School, Tsinghua University; (3) The Chinese University of Hong Kong. Superscripts as printed: Ruikang Liu 2, Yuening Li 3, everyone else 1.
- **Venue (p.1)**: Proceedings of the 42nd International Conference on Machine Learning, Vancouver, Canada, PMLR 267, 2025 (ICML 2025)
- **arXiv stamp (p.1)**: arXiv:2410.09426v4 [cs.CL], 10 Aug 2025
- **Code (p.1)**: https://github.com/ruikangliu/FlatQuant

## Read coverage

- 27 pages, all read. Pages 1-9 (Sections 1-5, impact statement) and pages 13-27 (Appendices A-E, Tables 4-22, Figures 8-21) in full. Pages 10-12 are references, skimmed.
- Read twice: from the page-marked text `ptq/inbox/text/FlatQuant.txt`, and from the rendered layout of all nine three-page PDF chunks (`p001-003.pdf` to `p025-027.pdf`). Every equation (1)-(7), table (1-22) and figure (1-21) was looked at on the rendered page, and the table numbers below were checked against the rendering.
- Not recoverable: plotted values that carry no printed label. That covers Figures 1 and 11-17 (channel-magnitude envelopes), 2 and 18-21 (error surfaces), 5 (speedup and PPL against factor size), 7 (flatness and MSE against epoch), and the lines of Figure 6 apart from its three printed labels. For these I give captions, printed axis ranges, printed labels, and qualitative readings marked as visual. The bar labels of Figures 4, 9 and 10 are printed and are reproduced.
- Figure 3 (p.4) has small in-figure labels that are only partly legible at the render resolution. I rely on its caption and on Section 3.2, not on those labels.
- The text layer of Figures 3 and 8 holds a stray confidentiality footer from a slide template that is not visible on the rendered page. It has no bearing on the content.
- Tags used below. **[MINE]**: my own derivation, arithmetic or judgement. **[FROM MEMORY]**: recalled, not in the PDF. A path such as `ptq/papers/QuaRot.md` means the fact comes from another note in this project and was not re-checked against that paper's PDF.

## Core problem

Setting: W4A4 PTQ of LLMs with a plain uniform integer grid, with the KV cache at 4 bits as well. With equally spaced levels the error depends on how steep and spread out the weight and activation distributions are, so the paper argues they should be made flat before quantizing (p.1). What fails according to the paper:

- **Per-channel scaling** (SmoothQuant, OmniQuant) moves outliers between activations and weights but cannot spread them over non-outlier channels, and it flattens activations at the price of steeper weights (p.1; Fig. 1a, 1c, p.3). Table 1 (p.6), LLaMA-2-7B WikiText-2 PPL: SmoothQuant 83.12, OmniQuant 14.74, AffineQuant 12.69, FP16 5.47.
- **Hadamard / orthogonal transforms** (QuaRot, SpinQuant) spread outliers but are not fitted to each linear layer (p.1). When they are fused through the norm, the pre-norm residual stream forces all blocks to share one transform (p.5). Table 1: QuaRot-RTN reaches 55.44 PPL on LLaMA-3-70B, and 35.36% average zero-shot accuracy (Table 2, p.7).
- **A full learned matrix per layer** (AffineQuant) doubles forward matmul cost and memory access and nearly doubles storage (p.4). AffineQuant therefore applies full matrices to a small fraction of layers and restricts them to be diagonally dominant (p.13, p.23).
- **Any online transform** reduces the speedup that quantization buys (p.1).
- **Token-wise error**: very large errors sit on the first tokens (pivot tokens) and error grows with depth; scaling and Hadamard do not remove them (p.3, Fig. 2).

Claimed fix: for the input of every linear layer in every block, learn an invertible matrix, a per-channel scale and clipping thresholds, by block-output MSE on 128 calibration sequences with frozen weights. Make the matrix cheap with a Kronecker product of two small matrices. Fuse transform and quantization into one GPU kernel. Headline numbers: W4A4KV4 with RTN weights is 0.94 points below FP16 on LLaMA-3-70B zero-shot QA (Table 2), with up to 2.30x prefill and 1.76x decoding speedup over FP16 on an RTX 3090 at batch 64 (Fig. 4, p.8).

The word flatness is used for two things (pp.2-3): a flat envelope of sorted channel magnitudes of weights and activations, and a flat surface of quantization error over layers and token positions. [MINE] Neither is loss-landscape sharpness.

## Mathematics

### Setting and quantizer (Sec. 2.1, p.2)

A linear layer is $Y = XW^\top$, with $W\in\mathbb{R}^{m\times n}$ and $X\in\mathbb{R}^{k\times n}$ ($k$ tokens, $n$ input channels). The $b$-bit quantizer is (Eq. 1, p.2):

$$\hat W = \mathcal{Q}_b(W) = s\cdot\Pi_{\Omega(b)}(W/s),\qquad \Omega(b)=\{0,1,\dots,2^b-1\}$$

$s$ is the step size and $\Pi$ projects onto the integer set. $\mathcal{Q}(\cdot)$ denotes a generic quantizer afterwards.

[MINE] Eq. 1 is schematic. The printed grid is unsigned and has no zero-point, while the experiments use symmetric per-channel weights, symmetric per-token activations and asymmetric group-wise KV (p.6). No quantizer formula with clipping is printed anywhere.

### Prior transformations as the paper writes them (p.2)

- Per-channel scaling: $Y = (X\,\mathrm{diag}(c)^{-1})\,(\mathrm{diag}(c)\,W^\top)$, $c\in\mathbb{R}^n$, $c_j = \max(|X_j|^{\alpha})/\max(|W_j|^{1-\alpha})$, with $\mathrm{diag}(c)W^\top$ merged offline. Outlier Suppression+ adds a shift, $(X-z)\,\mathrm{diag}(c)^{-1}$; OmniQuant learns $c$ and $z$.
- Hadamard: $H\in\{+1,-1\}^{n\times n}$ and $Y = (XH)(H^\top W^\top)$, with the transformed weight precomputed. The paper states $H^\top H = I$. [MINE] For $\pm1$ entries that needs the $1/\sqrt n$ normalisation.

### Ideal per-layer problem (Eq. 2, p.4)

$$P^* = \arg\min_{P}\ \big\|Y - \mathcal{Q}(XP)\,\mathcal{Q}(P^{-1}W^\top)\big\|_F^2$$

$P\in\mathbb{R}^{n\times n}$ is invertible. The paper attributes this formulation to AffineQuant. $P^{-1}W^\top$ is computed offline and $XP$ online. Without quantization the product is exact, $XP\,P^{-1}W^\top = XW^\top$. A separate full $P$ per layer doubles forward matmul cost and memory access and nearly doubles storage (p.4).

[MINE] The map is linear, not affine in the strict sense. No shift term appears in Eq. 2-4, and none is listed in the learnable set $\Theta$ (p.5).

### Kronecker factorisation (Eq. 3, p.4)

$P = P_1\otimes P_2$ with $P_1\in\mathbb{R}^{n_1\times n_1}$, $P_2\in\mathbb{R}^{n_2\times n_2}$ invertible and $n = n_1n_2$. The paper uses the identity $\mathrm{vec}(V)(P_1\otimes P_2) = \mathrm{vec}(P_1^\top VP_2)$ for $V\in\mathbb{R}^{n_1\times n_2}$ and rewrites Eq. 2 as

$$\mathcal{Q}(XP)\,\mathcal{Q}(P^{-1}W^\top) = \mathcal{Q}\big(P_1^\top\times_1\tilde X\times_2 P_2\big)\times\mathcal{Q}\big(P_1^{-1}\times_1\tilde W\times_2 (P_2^{-1})^\top\big)^\top$$

$\tilde X\in\mathbb{R}^{k\times n_1\times n_2}$ and $\tilde W\in\mathbb{R}^{m\times n_1\times n_2}$ are reshapes of $X$ and $W$; $\times_i$ contracts over the $i$-th axis (the token or output-channel axis being axis 0); both sides are reshaped back to matrices before the product.

Steps the paper skips [MINE]:

1. Identity. With row-major vec, $\mathrm{vec}(V)_{(i,j)} = V_{ij}$ and $(P_1\otimes P_2)_{(i,j),(k,l)} = (P_1)_{ik}(P_2)_{jl}$, so
$$[\mathrm{vec}(V)(P_1\otimes P_2)]_{(k,l)} = \sum_{i,j}V_{ij}(P_1)_{ik}(P_2)_{jl} = [P_1^\top VP_2]_{kl}.$$
Each token $x_t$, reshaped to $\tilde X_t\in\mathbb{R}^{n_1\times n_2}$, therefore maps to $P_1^\top\tilde X_tP_2$.
2. Weight side. $(P_1\otimes P_2)^{-1} = P_1^{-1}\otimes P_2^{-1}$. Column $i$ of $P^{-1}W^\top$ is $P^{-1}w_i^\top$ with $w_i$ the $i$-th row of $W$. As a row vector it is $w_iP^{-\top} = w_i(P_1^{-\top}\otimes P_2^{-\top})$, and by step 1 its reshape is $P_1^{-1}\tilde W_i(P_2^{-1})^\top$, which is the weight term of Eq. 3.
3. Cost per token. A full $P$ needs $n^2$ multiply-adds and $n^2$ parameters. The factored form needs $n_1\cdot n_1n_2 + n_1n_2\cdot n_2 = n(n_1+n_2)$ multiply-adds and $n_1^2+n_2^2$ parameters.

Savings stated by the paper (p.4): memory ratio $n^2/(n_1^2+n_2^2)\le n^2/(2n_1n_2) = n/2$, with equality at $n_1=n_2=\sqrt n$; compute saving $\sqrt n/2$ at the same point. [MINE] check: $n^2/(2n\sqrt n) = \sqrt n/2$. For $n = 4096$ that is 8,192 parameters instead of 16,777,216, and 524,288 multiply-adds per token instead of 16,777,216.

Selection rule (p.4): $(n_1^*,n_2^*) = \arg\min(n_1+n_2)$ subject to $n_1n_2=n$, $n_1\le n_2$. Stated instances: $(64,128)$ for $n=8192$ (p.4) and $64\times172$ for 11008 (App. C.6, p.21). For 4096 the rule gives $64\times64$, which is also where the paper places the speed peak (p.8).

### Scaling and clipping (p.4; Fig. 3c, p.4)

- A learnable vector $c\in\mathbb{R}^n$ is applied before the transform and is merged pairwise into the preceding LayerNorm or linear layer, so it is free at inference. For the down-projection it is merged into the up-projection weight (Fig. 3 caption; p.5).
- Learnable clipping thresholds $\alpha_w,\alpha_a\in(0,1)$, produced by sigmoids, on the weights and activations of each linear layer and on the KV cache. They are layer-specific and trained jointly with $P$ and $c$. The paper says learning them beats the grid search used in earlier work (p.4).
- Assembled forward for one linear layer [MINE, from p.2, p.4 and Fig. 3c; the paper prints no single formula]:
$$\hat Y = \mathcal{Q}_a\big(X\,\mathrm{diag}(c)^{-1}P;\ \alpha_a\big)\ \mathcal{Q}_w\big(P^{-1}\mathrm{diag}(c)\,W^\top;\ \alpha_w\big)$$
- Not printed: how $\alpha$ enters the range (presumably range $=\alpha\cdot\max|\cdot|$ per token or per output channel, as in OmniQuant's LWC), and how gradients pass through rounding (a straight-through estimator is the obvious reading). Both are my inferences.
- [MINE] For an unconstrained $P$, $\mathrm{diag}(c)^{-1}P$ is just another invertible matrix, so $c$ adds nothing to Eq. 2. It adds freedom only because $P$ is Kronecker-constrained: $n$ extra scale parameters in the original channel basis, against $n_1^2+n_2^2$ in $P$.

### Block-wise training objective (Eq. 4, p.5)

$$\min_{\Theta}\ \big\|\mathcal{F}_l(X) - \hat{\mathcal{F}}_l(X;\Theta)\big\|_F^2,\qquad \Theta=\{P, c, \alpha_a, \alpha_w\}$$

$\mathcal{F}_l$ is the full-precision block $l$ and $\hat{\mathcal{F}}_l$ its quantized version. Blocks are optimised one after another on the calibration data (pp.4-5). The pretrained weights are never updated. As printed, both terms take the same input $X$; the paper does not say whether $X$ is produced by the full-precision or the quantized prefix. Training several blocks together gave similar accuracy at higher cost (p.5, no numbers).

### Inverse of $P$ (App. B.1, pp.13-14)

- Direct inversion in FP16 leaves off-diagonal entries of $PP^{-1}$ on the order of $1\times10^{-3}$, which hurts early training. The simple remedy is FP32 training without AMP.
- Adopted: $P = U\Sigma V^\top$ with $U,V$ orthogonal and $\Sigma$ diagonal, so $P^{-1} = V\Sigma^{-1}U^\top$. Off-diagonals of $PP^{-1}$ drop to the order of $1\times10^{-6}$ at FP16, which allows AMP. $U$ and $V$ use PyTorch's Cayley orthogonal parameterisation.
- Not stated: that the decomposition is applied to $P_1$ and $P_2$ separately (it has to be, only the factors exist), any constraint on the sign or size of $\Sigma$, and the initial distribution, beyond the statement that the starting matrices are random (p.6).
- [MINE] By the mixed-product rule $(U_1\Sigma_1V_1^\top)\otimes(U_2\Sigma_2V_2^\top) = (U_1\otimes U_2)(\Sigma_1\otimes\Sigma_2)(V_1\otimes V_2)^\top$. So the singular values of $P$ are products $\sigma^{(1)}_i\sigma^{(2)}_j$ ($n_1+n_2-1$ free scales, not $n$) and both rotations are Kronecker-structured.

### Online cost model (App. B.2, pp.14-15)

Assuming hidden size $h_d$ and FFN size $h_i$ are perfect squares, with batch $b$, sequence length $s$ and $a$ heads, FLOPs per block are:

- attention $\{P_a,P_o,P_h\}$: $4bs\,h_d\sqrt{h_d} + 2bs\,h_da + 4bs\,h_d^2/a$
- FFN $\{P_{ug},P_d\}$: $4bs\,h_d\sqrt{h_d} + 4bs\,h_i\sqrt{h_i}$
- total: $8bs\,h_d\sqrt{h_d} + 2bs\,h_da + 4bs\,h_d^2/a + 4bs\,h_i\sqrt{h_i}$

Claim: 2.61% of the FP16 model's FLOPs for LLaMA-2-7B ($h_d=4096$, $h_i=11008$, $a=32$) at $s=2048$ (p.14; also p.4).

Parameters per block (p.15): $P_a$: $2(\sqrt{h_d})^2$; $P_o$: $a^2$; $P_h$: $(h_d/a)^2$; $P_{ug}$: $2(\sqrt{h_d})^2$; $P_d$: $2(\sqrt{h_i})^2$. Total $4h_d+2h_i+a^2+(h_d/a)^2$, and twice that in bytes at FP16. Claim: about 3.41MB for LLaMA-2-7B.

[MINE] How I read the terms, which the paper does not spell out. Two FLOPs per multiply-add. $P_a$ and $P_{ug}$ cost $2n\sqrt n$ multiply-adds each. For $P_o$ only an $a\times a$ cross-head factor is applied online ($a\,h_d$ multiply-adds), which fits Section 3.2's statement that $P_o$ is fused with the head-wise $P_v$: the head-wise part can then be merged into $W_v$ and $W_o$, as in QuaRot. $P_h$ is one $(h_d/a)\times(h_d/a)$ matrix per block applied to queries and keys ($2h_d^2/a$ multiply-adds).

[MINE] Checks.
- Memory: $4\cdot4096+2\cdot11008+32^2+128^2 = 55{,}808$ parameters per block; times 2 bytes times 32 blocks is 3,571,712 bytes, i.e. 3.41 MiB. Reproduces. (The 32 blocks of LLaMA-2-7B are not printed in the paper; [FROM MEMORY].)
- FLOPs: the numerator per token and block is $2{,}097{,}152+262{,}144+2{,}097{,}152+4{,}619{,}793\approx9.08\times10^6$. The paper does not give its FP16 count. With four $h_d\times h_d$ attention projections, the score and value products at $s=2048$ (not halved for causality) and all three FFN matrices of a LLaMA block, I get $4.38\times10^8$ and a ratio of 2.07%. With only two FFN matrices the denominator is $3.48\times10^8$ and the ratio 2.61%. So the printed 2.61% is reproduced by an FP16 count that leaves out one FFN matrix. Either way the overhead is small.
- $P_d$ uses $64\times172$ in practice (p.21), which costs $2\cdot11008\cdot(64+172)$ FLOPs per token, about 12% more than the perfect-square formula.

### Shared-memory conditions for the fused kernel (App. B.3, Eq. 5-7, p.15)

$m$ is the shared memory per thread block in bytes; the factor 2 is bytes per FP16 value.

Default design ($P_1$, $P_2$, the tile $\bar X$ and the intermediate result all in SRAM):
$$(n_1n_1 + 2n_1n_2)\cdot2 < m,\qquad (n_2n_2 + 2n_1n_2)\cdot2 < m$$

Corner case 1 ($n$ and $n_1$ too large): tile the non-reduction dimension of $P_1$ with size $t_{n_1}$, fuse $\bar P_1\bar XP_2$ in one kernel and quantize in a second fused kernel:
$$(t_{n_1}n_1 + n_1n_2 + t_{n_1}n_2)\cdot2 < m,\qquad (n_2n_2 + 2t_{n_1}n_2)\cdot2 < m$$

Corner case 2 ($n$ and $n_2$ too large): compute $\bar X' = \bar P_1^\top\bar X$ first, write it back to global memory, then multiply by $P_2$ and quantize on the fly, with tiling sizes $b_{n_1}$, $b_{n_2}$:
$$(n_1b_{n_1} + b_{n_1}n_2 + n_1n_2)\cdot2 < m,\qquad (n_1b_{n_2} + b_{n_2}n_2 + n_1n_2)\cdot2 < m$$

Corner cases arise for example at $n>28762$ with $n_1,n_2>128$ on an RTX 3090 (p.15). [MINE] $28762 = 146\times197$. The definitions under Eq. 7 call $b_{n_1}$ a tiling of the reduction dimension of $P_1$, while the corner-case-2 paragraph describes slicing the non-reduction dimension with shape $b_{n_1}$.

### Flatness metric (Sec. 4.4, p.9)

$d\in\mathbb{R}^N$ is the vector of per-channel magnitudes (per-channel Frobenius norm, Fig. 1 caption and App. D.1, p.24). The flat reference with the same $\ell_2$ norm is $d' = \frac{\|d\|_2}{\sqrt N}\mathbf{1}_N$, and

$$\text{flatness}(d) = \|d-d'\|_2 \quad\text{(smaller is flatter)}.$$

Figure 7 sums it over all weights and activations of a block.

[MINE] Expansion for $d\ge0$: $\|d-d'\|_2^2 = 2\|d\|_2\big(\|d\|_2 - \|d\|_1/\sqrt N\big)$. It is zero exactly when all channels are equal (Cauchy-Schwarz), and it is homogeneous of degree one, so it mixes shape and scale. A scale-free version is $1-\|d\|_1/(\sqrt N\|d\|_2)$. Consequences: values cannot be compared across tensors or blocks (the flatness axes of Fig. 7 run 20-50 for block 15 and 1000-3000 for block 31), and a transform that is not norm-preserving changes the metric by rescaling alone.

### What the paper does not contain

No theorem, lemma or bound. Flatness is defined operationally by the metric above and by Figures 1-2; the link from flatness to error is empirical (Fig. 7). Kurtosis is invoked on pp.2-3 but no kurtosis value is reported.

### Why flatness enters the error, and what a non-orthogonal $P$ adds [MINE, not in the paper]

Write $A = XP$ with rows $a_t$ and $B = WP^{-\top}$ with rows $b_i$, so $P^{-1}W^\top = B^\top$. Let $\mathcal{Q}(A) = A+E_a$ and $\mathcal{Q}(B) = B+E_w$. Then

$$\hat Y - Y = E_aB^\top + AE_w^\top + E_aE_w^\top.$$

Idealised assumptions: no clipping; symmetric absmax range per token, $r_t = \|a_t\|_\infty$, and per output channel, $r_i=\|b_i\|_\infty$; rounding errors independent, zero mean and uniform within a step $\Delta = 2r/(2^b-1)$, so variance $r^2/(3(2^b-1)^2)$; second-order term dropped. Using $\mathbb{E}\|eB^\top\|_2^2 = \sigma^2\|B\|_F^2$ for a row $e$ with i.i.d. entries of variance $\sigma^2$:

$$\mathbb{E}\|\hat Y-Y\|_F^2 \approx \frac{1}{3(2^b-1)^2}\Big[\|B\|_F^2\sum_t\|a_t\|_\infty^2 + \|A\|_F^2\sum_i\|b_i\|_\infty^2\Big].$$

Define the crest factor $\kappa(v) = \sqrt n\,\|v\|_\infty/\|v\|_2\in[1,\sqrt n]$, equal to 1 only when all $|v_j|$ are equal. Then

$$\mathbb{E}\|\hat Y-Y\|_F^2 \approx \frac{\|XP\|_F^2\,\|WP^{-\top}\|_F^2}{3n(2^b-1)^2}\,\big(\bar\kappa_a^2+\bar\kappa_w^2\big),$$

where $\bar\kappa_a^2 = \sum_t\kappa(a_t)^2\|a_t\|_2^2/\|A\|_F^2$ and $\bar\kappa_w^2$ is the same average over the rows of $B$.

Readings:

1. Flatness is the $\kappa$ factor: within one quantization group (a token's activation vector, one weight row) only the peak-to-RMS ratio matters. This is related to the paper's metric but not identical. The paper's metric measures the channel-norm profile aggregated over tokens or rows and is blind to the token axis, which is the axis a per-token quantizer cares about.
2. An orthogonal $P$ leaves $\|XP\|_F\|WP^{-\top}\|_F = \|X\|_F\|W\|_F$ unchanged and can act only through $\kappa$ (the incoherence argument of QuIP and QuaRot). A general invertible $P$ can also shrink the norm product. Since $\|AB^\top\|_*\le\|A\|_F\|B\|_F$,
$$\|XP\|_F\,\|WP^{-\top}\|_F\ \ge\ \|XW^\top\|_* = \|Y\|_*,$$
and the bound is tight. Assume $X$ has full column rank. With a thin QR $X = Q_xR_x$ and an SVD $R_xW^\top = USV^\top$, the choice $P = R_x^{-1}U\,S_n^{1/2}$ gives $\|XP\|_F^2 = \|P^{-1}W^\top\|_F^2 = \sum_is_i$ (attained when $W$ has rank $n$, approached in the limit otherwise). Right-multiplying this $P$ by any orthogonal matrix keeps both norms, so the rotation that minimises $\kappa$ is still free to choose.
3. In the paper's parameterisation $P = U\Sigma V^\top$, neither $\|XP\|_F = \|XU\Sigma\|_F$ nor $\|P^{-1}W^\top\|_F = \|\Sigma^{-1}U^\top W^\top\|_F$ depends on $V$. In this model $(U,\Sigma)$ sets the norm balance, which is SmoothQuant-style scaling carried out in a learned basis, and $V$ is a pure flattening rotation as in QuaRot or SpinQuant. FlatQuant can be read as the composition of the two families.

Caveats: the model ignores clipping (worth 0.97 to 1.39 PPL in Table 16), error-data correlation, the nonlinearities and the block-level objective.

## Algorithm

The paper has no algorithm box. Reconstructed from Sections 3.1-3.3, 4.1 and Appendix B.

Transforms per block (Sec. 3.2, p.5; Fig. 3b, p.4; App. B.2):

| Matrix | Flattens | Size | Kronecker | Applied online | Inverse goes to |
|---|---|---|---|---|---|
| $P_a$ | input of query, key and value projections (after LayerNorm) | $h_d$ | yes | yes | $W_q$, $W_k$, $W_v$ |
| $P_o$ | input of the attention output projection | $h_d$, fused with $P_v$ | yes | yes ($a^2$ parameters online by the B.2 count) | $W_o$ |
| $P_h$ | key cache, per head | $h_d/a$ | no | yes | nothing merged; it has to cancel between queries and keys [MINE] |
| $P_v$ | value cache, per head | $h_d/a$ | no | no, fused with $P_o$ | merged into weights |
| $P_{ug}$ | input of up and gate projections (after LayerNorm) | $h_d$ | yes | yes | $W_u$, $W_g$ |
| $P_d$ | input of the down projection | $h_i$ ($64\times172$ for 11008) | yes | yes | $W_d$; its scale $c$ goes into $W_u$ |

That is five online transforms per block against three Hadamard transforms in QuaRot by the paper's count (p.8). The fusion of $P_o$ with $P_v$ is credited to QuaRot and is said to cost no accuracy (p.5, no numbers). LayerNorm is kept as is rather than fused into neighbouring weights, which is what lets every block have its own transforms (p.5).

```
input : FP16 LLaMA-style model; calibration set C (128 sequences x 2048 tokens, WikiText-2);
        bit-widths (W, A, KV); weight quantizer in {RTN, GPTQ}
X <- inputs of block 1 for all sequences in C
for l = 1 .. L:                                     # one block at a time (pp.4-5)
    T <- F_l(X)                                      # full-precision block output, target of Eq. 4
    create Theta_l, random initial matrices (p.6):
        P_a, P_ug : P1 (x) P2 on h_d                 # 64 x 64 for 4096, 64 x 128 for 8192
        P_d       : P1 (x) P2 on h_i                 # 64 x 172 for 11008 (C.6)
        P_o       : on the out-projection input, fused with head-wise P_v
        P_h       : (h_d/a) x (h_d/a), on the key cache
        every matrix stored as U diag(sigma) V^T, U and V orthogonal via Cayley (B.1)
        c         : per-channel scales, merged into LayerNorm / the preceding linear
        alpha_w, alpha_a : sigmoid-bounded clipping thresholds per linear layer; also for K, V
    repeat 15 epochs, batch 4, AdamW (lr 5e-3 cosine; 5e-2 for clipping), AMP:
        for minibatch x of X:
            weights     <- Q_w( P^-1 diag(c) W^T ; alpha_w )    # per-channel symmetric
            activations <- Q_a( x diag(c)^-1 P   ; alpha_a )    # per-token symmetric
            K, V        <- Q_kv( . )                            # asymmetric, group 128
            loss <- || F_l(x) - F^_l(x; Theta_l) ||_F^2          # Eq. 4
            update Theta_l only; W stays frozen
    merge P^-1 and c into the weights and quantize them
        (RTN, or GPTQ on the same calibration data; the order relative to training is not spelled out)
    X <- inputs of block l+1                          # which stream is propagated is not stated
keep P_a, P_o, P_h, P_ug, P_d in FP16 for inference
inference: fused Triton kernel computes Q(P1^T X~ P2) for every linear input;
           CUTLASS INT4 GEMM for linear layers; FlashInfer for the quantized KV cache (p.5)
```

[FROM MEMORY] I recall the released code feeding each block the full-precision output of the previous block for both the target and the quantized branch, which agrees with Eq. 4 as printed. Unverified here.

Kernel (Sec. 3.3, p.5; App. B.3). Both the Kronecker transform and quantization are memory-bound, so they are fused. $P_1$ and $P_2$ are loaded whole into shared memory; each thread block takes one $n_1\times n_2$ tile of $\tilde X$, multiplies on both sides and quantizes on the fly; intermediates stay in shared memory until the final write. Corner-case designs cover shapes that do not fit (Eq. 6-7).

Costs given:

- Calibration data: 128 sequences of 2048 tokens. [MINE] That is 32 steps per epoch and 480 updates per block.
- LLaMA-3-8B: about 26GB of GPU memory and about 0.9 hours on one GPU (p.6); Table 4 lists 27554MiB and 0.9 hours for the default recipe.
- Calibration time, single GPU, 15 epochs, batch 4 (Table 5, p.14):

| LLaMA | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|
| weight-activation | 1.15 hours | 1.55 hours | 6.15 hours | 0.90 hours | 5.94 hours |
| weight-only | 0.67 hours | 1.01 hours | 5.00 hours | 0.70 hours | 4.89 hours |

- Online: 2.61% extra FLOPs and 3.41MB extra memory for LLaMA-2-7B (p.4; formulas above).
- Not given: GPU model used for calibration, memory for the 70B models, GPTQ time.

Details that matter:

- The cost formulas assume perfect squares, and the method needs $n$ to factor into two balanced integers.
- Activation scales are per token and dynamic; they are computed inside the fused kernel at run time.
- Only the linear-layer matmuls are INT4. The transforms themselves, LayerNorm, RoPE and attention scores stay FP16 (p.5).
- In weight-only mode only the weight-related transforms are trained (p.14). [MINE] The matching online transforms on the activations are still required for equivalence, so W4A16 FlatQuant is not overhead-free the way AWQ or GPTQ are.
- [FROM MEMORY] LLaMA-2-70B and the LLaMA-3 models use grouped-query attention, with fewer key/value heads than query heads. The paper does not discuss how $P_h$ and the $P_o$/$P_v$ fusion handle it.

## Experimental setup

- **Models.** Main: LLaMA-2 7B, 13B, 70B and LLaMA-3 8B, 70B (p.5). Appendix C.1 (p.17): LLaMA-3.1-8B-Instruct, Qwen-2.5-Instruct 7B and 32B, DeepSeek-V3-Base and DeepSeek-R1 (mixture-of-experts, 671B parameters).
- **Bit widths.** Main tables are W4A4 with a 4-bit KV cache. The captions of Tables 1-2 mention only weights and activations, but Sec. C.3 (p.18) calls the main setting joint weight-activation-KV quantization, and Tables 14-15 (p.19) show the same numbers under the label W4A4KV4. Also reported: W4A16 and W3A16 (Table 11), KV-only at 2, 3, 4 bits (Tables 12-13), W3A3KV3 (Table 14), W8A8 on selected layers (Table 19).
- **Quantized tensors.** Weights of all linear layers, inputs of all linear layers, the KV cache. Kept FP16: LayerNorm, the online transforms, RoPE, attention scores (p.5). Whether embeddings and the output head are quantized is not stated.
- **Granularity (p.6).** Weights per-channel symmetric; activations per-token symmetric; KV cache group-wise asymmetric with group size 128, the LLaMA head dimension. Learned clipping on all three (p.4).
- **Weight quantizer.** RTN or GPTQ; GPTQ uses the same calibration data as training (p.6).
- **Calibration.** 128 sequences of 2048 tokens from WikiText-2 (p.6); the split is not stated. Table 17 swaps in C4 and Pile.
- **Training.** AdamW, initial learning rate 5e-3 with cosine decay, 5e-2 for clipping thresholds, 15 epochs, batch 4, random initial matrices (p.6); AMP with the SVD inverse by default (p.14).
- **Evaluation.** WikiText-2 and C4 perplexity; six zero-shot tasks (ARC-Challenge, ARC-Easy, HellaSwag, LAMBADA, PIQA, WinoGrande) through lm-eval-harness (pp.5-6); MT-Bench judged by GPT-4o (p.17); C-Eval, MMLU and AIME2024 for DeepSeek (Table 9). Not stated: perplexity sequence length, lm-eval version, dataset splits.
- **Baselines.** SmoothQuant, OmniQuant, AffineQuant, QUIK-4B, QuaRot, SpinQuant (pp.5-6). For the QA table QuaRot and SpinQuant were re-run from their official code and released checkpoints, all methods under one lm-eval version (p.6). The source of each perplexity row of Table 1 is not stated; see Limitations for what the rows coincide with.
- **Latency baselines.** Plain INT4 and QuaRot, both run with QuaRot's official code under FlatQuant's quantization settings (C.8, p.21).
- **Hardware.** Calibration on one GPU, model not named (p.6; Table 5). All latency numbers on an RTX 3090 (p.7).
- **Seeds and repeats.** None reported. No variance anywhere.

## Results

Perplexity: lower is better. Accuracy in percent. FlatQuant rows are W4A4KV4 unless noted.

### Table 1 (p.6): WikiText-2 and C4 perplexity, LLaMA-2 and LLaMA-3

| Method | W quant | Wiki 2-7B | Wiki 2-13B | Wiki 2-70B | Wiki 3-8B | Wiki 3-70B | C4 2-7B | C4 2-13B | C4 2-70B | C4 3-8B | C4 3-70B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | - | 5.47 | 4.88 | 3.32 | 6.14 | 2.86 | 7.26 | 6.73 | 5.71 | 9.45 | 7.17 |
| SmoothQuant | RTN | 83.12 | 35.88 | 26.01 | 210.19 | 9.60 | 77.27 | 43.19 | 34.61 | 187.93 | 16.90 |
| OmniQuant | RTN | 14.74 | 12.28 | - | - | - | 21.40 | 16.24 | - | - | - |
| AffineQuant | RTN | 12.69 | 11.45 | - | - | - | 15.76 | 13.97 | - | - | - |
| QuaRot | RTN | 8.56 | 6.10 | 4.14 | 10.60 | 55.44 | 11.86 | 8.67 | 6.42 | 17.19 | 79.48 |
| SpinQuant | RTN | 6.14 | 5.44 | 3.82 | 7.96 | 7.58 | 9.19 | 8.11 | 6.26 | 13.45 | 15.39 |
| FlatQuant | RTN | 5.79 | 5.12 | 3.55 | 6.98 | 3.78 | 7.79 | 7.09 | 5.91 | 11.13 | 7.86 |
| QUIK-4B | GPTQ | 8.87 | 7.78 | 6.91 | - | - | - | - | - | - | - |
| QuaRot | GPTQ | 6.10 | 5.40 | 3.79 | 8.16 | 6.60 | 8.32 | 7.54 | 6.12 | 13.38 | 12.87 |
| SpinQuant | GPTQ | 5.96 | 5.24 | 3.70 | 7.39 | 6.21 | 8.28 | 7.48 | 6.07 | 12.19 | 12.82 |
| FlatQuant | GPTQ | 5.78 | 5.11 | 3.54 | 6.90 | 3.77 | 7.86 | 7.11 | 5.92 | 11.21 | 7.93 |

[MINE] derived:
- FlatQuant-RTN minus FP16, in the column order above: WikiText-2 +0.32, +0.24, +0.23, +0.84, +0.92; C4 +0.53, +0.36, +0.20, +1.68, +0.69. The paper quotes the 0.23 and the 0.84 (p.6). In relative terms LLaMA-3-70B is the worst case on WikiText-2 (2.86 to 3.78, +32%) although its accuracy drop is the second smallest.
- GPTQ on top of FlatQuant: WikiText-2 improves by 0.01 on four models and by 0.08 on LLaMA-3-8B. C4 gets worse on all five (+0.07, +0.02, +0.01, +0.08, +0.07). GPTQ is calibrated on WikiText-2.

### Table 2 (p.7): zero-shot QA accuracy

| Model | Method | W quant | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| 2-7B | FP16 | - | 46.16 | 74.54 | 75.98 | 73.92 | 79.05 | 69.06 | 69.79 |
| 2-7B | QuaRot | RTN | 36.60 | 61.41 | 65.07 | 48.06 | 72.20 | 63.06 | 57.73 |
| 2-7B | SpinQuant | RTN | 39.42 | 65.32 | 71.45 | 66.16 | 75.30 | 63.46 | 63.52 |
| 2-7B | FlatQuant | RTN | 43.26 | 72.05 | 73.64 | 72.04 | 77.26 | 69.53 | 67.96 |
| 2-7B | QuaRot | GPTQ | 42.32 | 68.35 | 72.53 | 65.40 | 76.33 | 65.11 | 65.01 |
| 2-7B | SpinQuant | GPTQ | 41.72 | 69.28 | 72.90 | 71.28 | 76.17 | 66.06 | 66.23 |
| 2-7B | FlatQuant | GPTQ | 43.00 | 71.21 | 73.31 | 72.06 | 77.53 | 67.72 | 67.47 |
| 2-13B | FP16 | - | 49.15 | 77.44 | 79.39 | 76.73 | 80.47 | 72.14 | 72.55 |
| 2-13B | QuaRot | RTN | 42.83 | 69.95 | 73.54 | 65.62 | 77.69 | 67.88 | 66.25 |
| 2-13B | SpinQuant | RTN | 43.69 | 72.43 | 75.52 | 72.42 | 78.40 | 68.90 | 68.56 |
| 2-13B | FlatQuant | RTN | 48.04 | 76.64 | 77.59 | 76.60 | 79.38 | 70.24 | 71.42 |
| 2-13B | QuaRot | GPTQ | 45.48 | 73.27 | 76.03 | 69.01 | 79.05 | 70.64 | 68.91 |
| 2-13B | SpinQuant | GPTQ | 49.15 | 77.19 | 76.86 | 73.86 | 78.67 | 69.85 | 70.93 |
| 2-13B | FlatQuant | GPTQ | 48.38 | 76.94 | 77.88 | 76.40 | 79.65 | 70.56 | 71.64 |
| 2-70B | FP16 | - | 57.17 | 81.02 | 83.81 | 79.60 | 82.70 | 77.98 | 77.05 |
| 2-70B | QuaRot | RTN | 52.22 | 76.60 | 79.96 | 74.61 | 81.12 | 76.32 | 73.47 |
| 2-70B | SpinQuant | RTN | 55.03 | 79.17 | 81.76 | 78.87 | 81.45 | 74.27 | 75.09 |
| 2-70B | FlatQuant | RTN | 56.14 | 80.30 | 83.01 | 79.60 | 82.75 | 77.90 | 76.62 |
| 2-70B | QuaRot | GPTQ | 55.46 | 79.76 | 81.58 | 79.35 | 81.83 | 76.09 | 75.68 |
| 2-70B | SpinQuant | GPTQ | 55.38 | 79.04 | 82.57 | 78.75 | 82.37 | 78.22 | 76.06 |
| 2-70B | FlatQuant | GPTQ | 56.40 | 80.09 | 82.91 | 80.01 | 82.92 | 76.87 | 76.53 |
| 3-8B | FP16 | - | 53.50 | 77.57 | 79.12 | 75.51 | 80.74 | 72.93 | 73.23 |
| 3-8B | QuaRot | RTN | 38.65 | 66.54 | 68.82 | 57.20 | 71.82 | 65.04 | 61.34 |
| 3-8B | SpinQuant | RTN | 45.73 | 71.38 | 74.07 | 67.67 | 76.66 | 66.38 | 66.98 |
| 3-8B | FlatQuant | RTN | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |
| 3-8B | QuaRot | GPTQ | 45.73 | 70.83 | 72.97 | 62.70 | 75.35 | 67.17 | 65.79 |
| 3-8B | SpinQuant | GPTQ | 47.27 | 74.20 | 74.55 | 70.29 | 77.37 | 68.51 | 68.70 |
| 3-8B | FlatQuant | GPTQ | 50.51 | 75.88 | 76.49 | 73.20 | 79.00 | 72.93 | 71.33 |
| 3-70B | FP16 | - | 64.25 | 85.94 | 84.93 | 79.37 | 84.44 | 80.74 | 79.95 |
| 3-70B | QuaRot | RTN | 22.18 | 34.30 | 32.15 | 13.35 | 57.67 | 52.49 | 35.36 |
| 3-70B | SpinQuant | RTN | 44.03 | 69.07 | 74.57 | 63.34 | 76.99 | 65.98 | 65.66 |
| 3-70B | FlatQuant | RTN | 62.12 | 84.97 | 83.95 | 78.73 | 84.28 | 80.03 | 79.01 |
| 3-70B | QuaRot | GPTQ | 49.49 | 74.37 | 77.22 | 71.69 | 78.89 | 71.03 | 70.45 |
| 3-70B | SpinQuant | GPTQ | 51.96 | 77.40 | 77.29 | 71.90 | 79.33 | 72.06 | 71.66 |
| 3-70B | FlatQuant | GPTQ | 61.95 | 84.47 | 83.87 | 77.99 | 83.95 | 79.24 | 78.58 |

[MINE] derived:
- FlatQuant-RTN drop from FP16: 1.83, 1.13, 0.43, 2.00, 0.94 (2-7B, 2-13B, 2-70B, 3-8B, 3-70B). The paper quotes the last two (p.6). FlatQuant-GPTQ on LLaMA-3-70B drops 1.37, so the under-1-point claim holds for the RTN variant only.
- GPTQ minus RTN for FlatQuant: -0.49, +0.22, -0.09, +0.10, -0.43. RTN is ahead on three of five models.
- FlatQuant-RTN minus the best baseline (SpinQuant-GPTQ): 1.73, 0.49, 0.56, 2.53, 7.35.
- QuaRot's RTN-to-GPTQ gap is 7.28, 2.66, 2.21, 4.45, 35.09. The paper's statement of an average gap above 4% (p.6) is true of the mean but not of 2-13B and 2-70B.
- Some quantized cells are at or above FP16: 2-7B Winogrande 69.53 against 69.06, 2-70B PIQA 82.75 against 82.70, 2-70B LAMBADA 79.60 equal. That gives a floor for the noise at task level.

### Other architectures (App. C.1, p.17)

Table 7, LLaMA-3.1-8B-Instruct (weight quantizer per row not stated):

| | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 7.22 | 11.38 | 55.20 | 79.67 | 79.20 | 73.14 | 81.12 | 73.80 | 73.69 |
| QuaRot | 9.25 | 15.13 | 45.39 | 73.15 | 73.45 | 66.41 | 76.01 | 66.61 | 66.84 |
| FlatQuant | 7.97 | 12.99 | 52.90 | 79.25 | 76.68 | 70.79 | 79.49 | 73.09 | 72.03 |

Table 8, Qwen-2.5-Instruct:

| Model | Method | W quant | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7B | FP16 | - | 8.36 | 14.37 | 51.37 | 75.80 | 79.57 | 67.61 | 80.20 | 69.93 | 70.75 |
| 7B | FlatQuant | RTN | 8.46 | 13.94 | 51.71 | 77.69 | 78.42 | 57.46 | 76.93 | 69.53 | 68.62 |
| 32B | FP16 | - | 5.32 | 10.45 | 58.62 | 77.02 | 85.25 | 75.14 | 81.39 | 73.16 | 75.10 |
| 32B | QuaRot | RTN | 6.95 | 12.17 | 52.13 | 74.37 | 80.41 | 68.37 | 78.45 | 67.72 | 70.24 |
| 32B | QuaRot | GPTQ | 6.54 | 11.65 | 56.06 | 76.52 | 81.83 | 71.26 | 78.78 | 69.06 | 72.25 |
| 32B | FlatQuant | RTN | 5.80 | 10.86 | 58.62 | 78.58 | 83.72 | 75.26 | 80.74 | 72.45 | 74.89 |

[MINE] On Qwen-2.5-7B the quantized C4 perplexity (13.94) is below FP16 (14.37), LAMBADA falls 10.15 points, and the average falls 2.13, more than on LLaMA-3-8B. There is no baseline row for the 7B model. The 32B drop is 0.21, as the text says.

Table 9, DeepSeek (baseline is FP8, not FP16):

| Model | Quantization | C-Eval | MMLU | AIME2024 |
|---|---|---|---|---|
| DeepSeek V3-Base | FP8 | 90.10 | 87.10 | - |
| DeepSeek V3-Base | FlatQuant-W4A4 | 89.59 | 86.32 | - |
| DeepSeek R1 | FP8 | - | - | 79.8 |
| DeepSeek R1 | FlatQuant-W4A4 | - | - | 73.3 |

[MINE] R1 loses 6.5 points on AIME2024. [FROM MEMORY] AIME 2024 has 30 problems, so 73.3 is 22 of 30 and the loss is about two problems. No calibration, KV or hardware detail is given for these models, and no competing method.

### MT-Bench (Table 10, p.18): LLaMA-3.1-8B-Instruct, GPT-4o judge

| Method | Writing | Roleplay | Reasoning | Math | Coding | Extraction | STEM | Humanities | Avg |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 8.17 | 8.10 | 5.05 | 7.00 | 6.10 | 8.67 | 8.50 | 8.91 | 7.60 |
| QuaRot | 7.20 | 6.90 | 3.90 | 5.30 | 4.05 | 6.70 | 6.05 | 7.80 | 5.99 |
| FlatQuant | 7.95 | 7.35 | 4.70 | 7.20 | 4.80 | 7.60 | 7.20 | 8.70 | 6.94 |

The text identifies the QuaRot row as QuaRot with GPTQ (p.17). [MINE] FlatQuant is below FP16 in seven of eight categories, with the largest gaps in coding (-1.30), STEM (-1.30) and extraction (-1.07).

### Weight-only (Table 11, p.18): LLaMA-3-8B perplexity

| Method | Wiki W4A16 | Wiki W3A16 | C4 W4A16 | C4 W3A16 |
|---|---|---|---|---|
| FP16 | 6.14 | | 9.45 | |
| RTN | 8.70 | 2.2E3 | 14.00 | 5.6E3 |
| GPTQ | 7.00 | 13.00 | 11.80 | 45.90 |
| GPTQ-g128 | 6.50 | 8.20 | 10.40 | 13.70 |
| AWQ | 7.10 | 12.80 | 10.10 | 16.80 |
| QuIP | 6.50 | 7.50 | 11.10 | 11.30 |
| FlatQuant-RTN | 6.54 | 7.78 | 10.17 | 12.64 |
| FlatQuant-GPTQ | 6.48 | 7.52 | 10.28 | 12.91 |

Weights are per-channel symmetric for FlatQuant (p.18). The source and settings of the baseline rows are not stated.

### KV cache only (Tables 12-13, pp.18-19)

Table 12, LLaMA-3-8B, weights and activations in high precision, asymmetric group-128 KV:

| K bits | V bits | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 16 | 6.14 | 9.45 | 53.50 | 77.57 | 79.12 | 75.51 | 80.74 | 72.93 | 73.23 |
| 4 | 4 | 6.20 | 9.56 | 52.82 | 78.20 | 79.13 | 75.32 | 80.47 | 72.77 | 73.12 |
| 4 | 3 | 6.25 | 9.66 | 52.90 | 77.65 | 79.00 | 75.10 | 80.79 | 73.48 | 73.15 |
| 4 | 2 | 6.60 | 10.33 | 49.32 | 74.37 | 77.88 | 72.77 | 79.22 | 72.69 | 71.04 |
| 3 | 4 | 6.35 | 9.91 | 52.05 | 77.95 | 78.41 | 73.94 | 79.71 | 73.48 | 72.59 |
| 3 | 3 | 6.41 | 10.03 | 52.47 | 76.85 | 78.25 | 74.02 | 79.98 | 72.61 | 72.36 |
| 3 | 2 | 6.84 | 10.83 | 47.44 | 73.91 | 77.18 | 70.37 | 78.73 | 71.19 | 69.80 |
| 2 | 4 | 7.70 | 13.36 | 49.15 | 74.62 | 74.74 | 63.65 | 77.58 | 68.67 | 68.07 |
| 2 | 3 | 7.79 | 13.44 | 46.67 | 71.63 | 74.17 | 63.05 | 77.48 | 68.51 | 66.92 |
| 2 | 2 | 8.93 | 16.13 | 42.92 | 68.60 | 71.54 | 55.58 | 75.30 | 64.40 | 63.06 |

Keys are more sensitive than values (p.18): K2V4 gives 68.07 while K4V2 gives 71.04.

Table 13, WikiText-2 perplexity:

| Method | K bits | V bits | LLaMA-2-7B | LLaMA-2-13B |
|---|---|---|---|---|
| FP16 | 16 | 16 | 5.47 | 4.88 |
| QuaRot | 4 | 4 | 5.51 | 4.91 |
| QuaRot | 3 | 3 | 5.68 | 5.02 |
| QuaRot | 2 | 2 | 9.23 | 7.07 |
| FlatQuant | 4 | 4 | 5.50 | 4.91 |
| FlatQuant | 3 | 3 | 5.61 | 5.00 |
| FlatQuant | 2 | 2 | 6.66 | 5.69 |

The QuaRot rows equal QuaRot's own Table 6 (`ptq/papers/QuaRot.md`).

### 3 bits (Table 14, p.19): LLaMA-3-8B

| Setting | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 6.14 | 9.45 | 53.50 | 77.57 | 79.12 | 75.51 | 80.74 | 72.93 | 73.23 |
| QuaRot-W4A4KV4 | 8.16 | 13.38 | 45.73 | 70.83 | 72.97 | 62.70 | 75.35 | 67.17 | 65.79 |
| FlatQuant-W4A4KV4 | 6.98 | 11.13 | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |
| QuaRot-W3A3KV3 | 686.54 | 630.89 | 25.34 | 28.41 | 28.07 | 0.78 | 50.71 | 48.70 | 30.33 |
| FlatQuant-W3A3KV3 | 10.82 | 19.03 | 35.41 | 63.26 | 65.30 | 52.49 | 73.56 | 60.69 | 58.45 |

[MINE] The W4A4KV4 rows are the QuaRot-GPTQ and FlatQuant-RTN rows of Tables 1-2. The weight quantizer of the 3-bit rows is not stated. At 3 bits FlatQuant is 14.78 points below FP16 and C4 perplexity doubles. The authors themselves say 4 bits remains the better operating point (p.19).

### Transforms trained once at W4A4KV4, reused elsewhere (Table 15, p.19): LLaMA-3-8B

| W4 | A4 | KV4 | WikiText-2 PPL | C4 PPL | QA Acc |
|---|---|---|---|---|---|
| - | - | - | 6.14 | 9.45 | 73.23 |
| Y | - | - | 6.56 | 10.25 | 72.92 |
| - | Y | - | 6.49 | 10.13 | 72.20 |
| - | - | Y | 6.23 | 9.61 | 73.43 |
| Y | Y | Y | 6.98 | 11.13 | 71.23 |

[MINE] Compare with transforms trained for the target setting: W4A16 6.54 / 10.17 (Table 11) and K4V4 6.20 / 9.56 / 73.12 (Table 12). The table also decomposes the joint loss. WikiText-2: +0.42 (W) +0.35 (A) +0.09 (KV) = 0.86 against 0.84 jointly. C4: 0.80 + 0.68 + 0.16 = 1.64 against 1.68. Perplexity loss is close to additive, and weights and activations contribute about equally at 4 bits. Accuracy is not additive (-0.31, -1.03, +0.20 against -2.00).

### Inference speed (Sec. 4.3 p.7-8; App. C.8 pp.21-23)

All on an RTX 3090. Speedups are relative to FP16. Figure 4 (p.8) shows the batch 1, 16, 32, 64 subset of Figures 9-10 (p.22). Labels are printed on the bars; I read the bar-to-series assignment from the rendered figures, and it agrees with the numbers quoted in the text.

Prefill, LLaMA-2-7B, 2048 tokens (Fig. 9):

| Batch | INT4 | QuaRot | FlatQuant w/o kernel fusion | FlatQuant w/ kernel fusion |
|---|---|---|---|---|
| 1 | 2.17x | 1.97x | 1.94x | 2.12x |
| 2 | 2.21x | 1.99x | 1.99x | 2.16x |
| 4 | 2.25x | 2.04x | 2.02x | 2.21x |
| 8 | 2.28x | 2.05x | 2.07x | 2.23x |
| 16 | 2.32x | 2.08x | 2.10x | 2.27x |
| 32 | 2.35x | 2.09x | 2.11x | 2.28x |
| 64 | 2.37x | 2.11x | 2.11x | 2.30x |

Decoding, LLaMA-2-7B, 256 tokens after a 2048-token prefill (Fig. 10):

| Batch | INT4 | QuaRot | FlatQuant w/o kernel fusion | FlatQuant w/ kernel fusion |
|---|---|---|---|---|
| 1 | 0.81x | 0.70x | 0.64x | 0.71x |
| 2 | 0.78x | 0.66x | 0.63x | 0.69x |
| 4 | 0.82x | 0.74x | 0.68x | 0.73x |
| 8 | 0.97x | 0.83x | 0.77x | 0.83x |
| 16 | 1.18x | 1.01x | 1.05x | 1.05x |
| 32 | 1.50x | 1.38x | 1.38x | 1.43x |
| 64 | 1.83x | 1.75x | 1.76x | 1.76x |

The paper notes that below batch 16 both plain INT4 and FlatQuant decode slower than FP16, and that FlatQuant is 0.07x behind plain INT4 at batch 64 in both stages (p.22). Fig. 10 shows QuaRot below 1x at batch 8 and under as well.

Table 21 (p.23), prefill, LLaMA-3-8B, batch 1:

| Prefill length | INT4 | QuaRot | FlatQuant |
|---|---|---|---|
| 2048 | 2.16x | 1.97x | 2.12x |
| 4096 | 2.06x | 1.90x | 2.04x |
| 8192 | 1.94x | 1.79x | 1.92x |
| 16384 | 1.83x | 1.72x | 1.80x |

Table 22 (p.23), decoding, LLaMA-3-8B, batch 64:

| KV cache length | INT4 | QuaRot | FlatQuant |
|---|---|---|---|
| 256 | 1.38x | 1.09x | 1.24x |
| 512 | 1.62x | 1.38x | 1.56x |
| 1024 | 1.70x | 1.61x | 1.63x |
| 2048 | 1.78x | 1.72x | 1.76x |

Table 20 (p.21), peak memory for decoding one token on a single Transformer layer of LLaMA-2-7B, batch 1:

| Sequence length | FP16 (GB) | INT4 (GB) | FlatQuant (GB) | Saving factor |
|---|---|---|---|---|
| 256 | 0.393 | 0.110 | 0.110 | 3.58x |
| 512 | 0.399 | 0.112 | 0.112 | 3.56x |
| 1024 | 0.411 | 0.118 | 0.118 | 3.48x |
| 2048 | 0.434 | 0.130 | 0.130 | 3.35x |

Table 6 (p.16), the online transform alone, with and without kernel fusion; sequence length 2048 for prefill and 1 for decoding; all shapes use the default kernel design:

| Hidden dim | Batch | Prefill ms, no fusion | Decode ms, no fusion | Prefill ms, fused | Decode ms, fused | Prefill speedup | Decode speedup |
|---|---|---|---|---|---|---|---|
| 4096 | 1 | 0.1956 | 0.0184 | 0.0625 | 0.0082 | 3.13x | 2.25x |
| 4096 | 2 | 0.3809 | 0.0195 | 0.1116 | 0.0072 | 3.41x | 2.71x |
| 4096 | 4 | 0.7199 | 0.0212 | 0.2120 | 0.0082 | 3.40x | 2.59x |
| 4096 | 8 | 1.4019 | 0.0236 | 0.4188 | 0.0082 | 3.35x | 2.88x |
| 4096 | 16 | 2.7628 | 0.0307 | 0.8417 | 0.0073 | 3.28x | 4.20x |
| 4096 | 32 | 5.5101 | 0.0317 | 1.7091 | 0.0082 | 3.22x | 3.87x |
| 4096 | 64 | 10.9752 | 0.0328 | 3.4898 | 0.0082 | 3.14x | 4.00x |
| 5120 | 1 | 0.2519 | 0.0195 | 0.1321 | 0.0113 | 1.91x | 1.73x |
| 5120 | 2 | 0.4915 | 0.0205 | 0.2570 | 0.0113 | 1.91x | 1.82x |
| 5120 | 4 | 0.9073 | 0.0225 | 0.5161 | 0.0113 | 1.76x | 2.00x |
| 5120 | 8 | 1.7582 | 0.0266 | 1.0363 | 0.0113 | 1.70x | 2.36x |
| 5120 | 16 | 3.4748 | 0.0338 | 2.0480 | 0.0121 | 1.70x | 2.80x |
| 5120 | 32 | 6.9079 | 0.0358 | 4.1313 | 0.0123 | 1.67x | 2.92x |
| 5120 | 64 | 13.8619 | 0.0379 | 8.2033 | 0.0123 | 1.69x | 3.08x |
| 8192 | 1 | 0.3845 | 0.0195 | 0.1608 | 0.0132 | 2.39x | 1.48x |
| 8192 | 2 | 0.7393 | 0.0205 | 0.3092 | 0.0132 | 2.39x | 1.55x |
| 8192 | 4 | 1.4433 | 0.0205 | 0.6257 | 0.0123 | 2.31x | 1.67x |
| 8192 | 8 | 2.8529 | 0.0215 | 1.2411 | 0.0133 | 2.30x | 1.62x |
| 8192 | 16 | 5.6668 | 0.0225 | 2.4904 | 0.0133 | 2.28x | 1.69x |
| 8192 | 32 | 11.3183 | 0.0246 | 4.9418 | 0.0133 | 2.29x | 1.85x |
| 8192 | 64 | 22.6714 | 0.0297 | 9.8459 | 0.0143 | 2.30x | 2.07x |
| 11008 | 1 | 0.6154 | 0.0215 | 0.3830 | 0.0173 | 1.61x | 1.24x |
| 11008 | 2 | 1.2032 | 0.0225 | 0.7547 | 0.0173 | 1.59x | 1.30x |
| 11008 | 4 | 2.3654 | 0.0223 | 1.5032 | 0.0164 | 1.57x | 1.36x |
| 11008 | 8 | 4.7570 | 0.0236 | 2.9983 | 0.0174 | 1.59x | 1.35x |
| 11008 | 16 | 9.4536 | 0.0256 | 6.0099 | 0.0184 | 1.57x | 1.39x |
| 11008 | 32 | 18.9102 | 0.0287 | 12.0444 | 0.0195 | 1.57x | 1.47x |
| 11008 | 64 | 38.2700 | 0.0379 | 24.0000 | 0.0248 | 1.59x | 1.53x |
| 13824 | 1 | 0.7260 | 0.0225 | 0.4444 | 0.0184 | 1.63x | 1.22x |
| 13824 | 2 | 1.4203 | 0.0236 | 0.8653 | 0.0184 | 1.64x | 1.28x |
| 13824 | 4 | 2.8088 | 0.0246 | 1.7254 | 0.0184 | 1.63x | 1.33x |
| 13824 | 8 | 5.6228 | 0.0247 | 3.4273 | 0.0195 | 1.64x | 1.27x |
| 13824 | 16 | 11.2297 | 0.0266 | 6.8726 | 0.0195 | 1.63x | 1.37x |
| 13824 | 32 | 22.4302 | 0.0319 | 13.7216 | 0.0205 | 1.63x | 1.56x |
| 13824 | 64 | 45.4374 | 0.0471 | 27.4698 | 0.0275 | 1.65x | 1.72x |
| 14336 | 1 | 0.6932 | 0.0215 | 0.4178 | 0.0184 | 1.66x | 1.17x |
| 14336 | 2 | 1.3466 | 0.0225 | 0.8233 | 0.0184 | 1.64x | 1.22x |
| 14336 | 4 | 2.6557 | 0.0236 | 1.6507 | 0.0184 | 1.61x | 1.28x |
| 14336 | 8 | 5.2910 | 0.0246 | 3.2922 | 0.0195 | 1.61x | 1.26x |
| 14336 | 16 | 10.5185 | 0.0257 | 6.5966 | 0.0195 | 1.59x | 1.32x |
| 14336 | 32 | 20.9249 | 0.0317 | 13.0601 | 0.0205 | 1.60x | 1.55x |
| 14336 | 64 | 42.7981 | 0.0461 | 25.9308 | 0.0266 | 1.65x | 1.73x |

Both corner-case designs, tested at hidden size 28762, give about 2.3x (p.16). [MINE] Fusion speeds up the transform itself by 1.57x to 3.41x in prefill and 1.17x to 4.20x in decoding (range of Table 6); end to end it moves the batch-64 prefill speedup from 2.11x to 2.30x and leaves batch-64 decoding at 1.76x (Fig. 9-10).

Figure 6 (p.8), prefill speedup of LLaMA-2-7B at batch 64 as transforms are added in the order $P_h$, $P_o$, $P_d$, $P_a$, $P_{ug}$. Printed labels: 0.07x, 0.26x, 0.26x. Text (p.8): FlatQuant's five transforms cost 0.07x in total against 0.26x for QuaRot's three; $P_d$ costs 0.04x against QuaRot's 0.17x; $P_o$ costs 0.01x against 0.1x; $P_a$ and $P_{ug}$ under 0.01x. Visual: the second 0.26x label belongs to FlatQuant without kernel fusion, which matches 2.11x in Fig. 9.

### Figures without printed values

- Figures 1 and 11-17 (pp.3, 24-26): sorted channel magnitudes of weights and inputs under no transform, scaling, Hadamard and FlatQuant, for $W_o$/$X_o$ of layer 10 and $W_g$/$X_g$ of layer 30 on all five LLaMA models, plus $W_q$, $W_k$, $W_v$, $W_d$ and their inputs of layer 30 on LLaMA-3-8B and 70B. Activations were collected on C4 samples (p.24). Visual: FlatQuant's envelope is the closest to horizontal in the panels I could judge. In the $W_g$ panels its envelope sits above the original and Hadamard envelopes while in the $X_g$ panels it sits below, so the learned map is not norm-preserving and shifts magnitude from activations to weights. Figures 16-17 are not referenced in the text, which cites Figures 11-15.
- Figures 2 and 18-21 (pp.3, 27): error surfaces over layer and token position, averaged over 128 C4 samples, for scaling, Hadamard, FlatQuant, and a stacked view of ratios to FlatQuant. The scaling variant applies SmoothQuant-style scaling only to the inputs of the attention and feed-forward modules; the Hadamard variant is FlatQuant's own architecture with the learned matrix replaced by a fixed Hadamard (p.24). Printed z-axis ranges on LLaMA-3-8B: 0-2.0, 0-1.0, 0-0.20, and 0-25 for the ratio view (ranges, not data). The paper's reading: errors peak at the first tokens, grow with depth, and are lowest for FlatQuant, then Hadamard, then scaling (p.3). Exactly which tensor's MSE is plotted, and whether it is accumulated through quantized earlier blocks, is not defined.

## Ablations and sensitivity

### Components (Table 16, p.20; Table 3, p.8 is the LT subset): LLaMA-3-8B

LT = learnable transformation, PS = per-channel scaling, LCT = learnable clipping thresholds.

| LT | PS | LCT | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| - | - | - | 1266.60 | 936.41 | 25.26 | 28.62 | 27.04 | 1.26 | 51.80 | 51.93 | 30.99 |
| - | Y | - | NaN | NaN | 22.70 | 25.08 | 25.04 | 0.00 | 49.51 | 49.57 | 28.65 |
| - | - | Y | 1149.08 | 1490.08 | 22.95 | 29.29 | 27.35 | 0.60 | 52.99 | 50.83 | 30.67 |
| - | Y | Y | 8197.96 | 4654.07 | 25.43 | 25.72 | 25.96 | 0.02 | 50.49 | 48.86 | 29.41 |
| Y | - | - | 8.50 | 13.51 | 44.97 | 71.38 | 73.17 | 67.05 | 76.88 | 67.48 | 66.82 |
| Y | Y | - | 7.95 | 12.74 | 44.20 | 71.89 | 74.21 | 68.72 | 77.15 | 66.30 | 67.08 |
| Y | - | Y | 7.11 | 11.47 | 49.32 | 76.14 | 76.30 | 72.17 | 78.89 | 71.51 | 70.72 |
| Y | Y | Y | 6.98 | 11.13 | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |

[MINE]
- Without the matrix nothing works: scaling and clipping, alone or together, stay near chance.
- Marginal effects on WikiText-2: PS is worth 0.55 after LT and 0.13 after LT+LCT. LCT is worth 1.39 after LT and 0.97 after LT+PS. Learned clipping is the second largest contributor, well ahead of scaling.
- Without learned clipping (LT+PS: 7.95 / 12.74 / 67.08) FlatQuant is level with the SpinQuant-RTN row of Tables 1-2 on WikiText-2 and on accuracy (7.96 and 66.98) and ahead on C4 (13.45). The clipping used in that baseline row is not stated, so this is indicative only.

### Where and how to clip (Table 18, p.20): LLaMA-3-8B

| Variant | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 6.14 | 9.45 | 53.50 | 77.57 | 79.12 | 75.51 | 80.74 | 72.93 | 73.23 |
| w/o LCT | 7.95 | 12.74 | 44.20 | 71.89 | 74.21 | 68.72 | 77.15 | 66.30 | 67.08 |
| LCT before transformation | 7.37 | 11.86 | 48.72 | 76.18 | 75.11 | 66.65 | 77.91 | 67.17 | 68.62 |
| QuaRot-style fixed threshold | 7.25 | 11.62 | 48.21 | 75.29 | 75.66 | 71.32 | 78.73 | 70.01 | 69.87 |
| LCT after transformation | 6.98 | 11.13 | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |

The fixed thresholds are 0.9 for activations and 0.95 for KV values (p.20). [MINE] Fixed thresholds recover 0.70 of the 0.97 PPL that learned thresholds recover. With QuaRot-style thresholds on FlatQuant's matrices the result is 7.25, against 10.60 for QuaRot-RTN in Table 1, so replacing the Hadamard by the learned matrix is the larger effect against QuaRot.

### Training recipe (Table 4, p.14): LLaMA-3-8B

| Precision | Inverse | WikiText-2 PPL | C4 PPL | QA Acc | Memory | Time |
|---|---|---|---|---|---|---|
| FP32 | direct | 6.95 | 11.04 | 71.35 | 35384MiB | 2.2 hours |
| FP32 | SVD | 9.96 | 11.07 | 71.24 | 35360MiB | 2.2 hours |
| AMP | direct | 7.00 | 11.17 | 70.57 | 27624MiB | 0.9 hours |
| AMP | SVD | 6.98 | 11.13 | 71.23 | 27554MiB | 0.9 hours |

The paper adds that AMP can produce numerical errors on some models or at very low bit-widths, where FP32 becomes necessary (p.14). [MINE] The 9.96 is very likely a typo: C4 perplexity and accuracy in the same row match the other recipes.

### Calibration set (Table 17, p.20): LLaMA-3-8B

| Calibration set | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| WikiText2 | 6.98 | 11.13 | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |
| C4 | 7.04 | 11.05 | 50.34 | 75.38 | 76.74 | 73.28 | 78.67 | 71.82 | 71.04 |
| Pile | 7.04 | 11.08 | 51.11 | 77.36 | 76.63 | 72.37 | 78.94 | 70.56 | 71.16 |

[MINE] In-domain calibration is best on each perplexity set, by 0.06 (WikiText-2) and 0.08 (C4). Single tasks move more than the average: Winogrande spans 2.13 points and ARC-E 1.98. One model, one draw per set.

### Mixed precision (Table 19, p.21): LLaMA-3-8B, W8A8 on selected layers

| Setting | WikiText-2 | C4 | ARC-C | ARC-E | HellaSwag | LAMBADA | PIQA | Winogrande | Avg |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 6.14 | 9.45 | 53.50 | 77.57 | 79.12 | 75.51 | 80.74 | 72.93 | 73.23 |
| FlatQuant | 6.98 | 11.13 | 50.00 | 75.80 | 76.80 | 72.91 | 79.16 | 72.69 | 71.23 |
| + down_proj 8 bits | 6.73 | 10.62 | 50.00 | 77.78 | 77.49 | 73.96 | 79.54 | 70.56 | 71.55 |
| + Top5 8 bits | 6.80 | 10.82 | 49.23 | 76.56 | 76.54 | 73.51 | 79.71 | 73.95 | 71.58 |
| + Top5 and down_proj 8 bits | 6.61 | 10.43 | 51.11 | 77.74 | 77.47 | 74.69 | 79.92 | 72.14 | 72.18 |

Layer importance follows SqueezeLLM (p.21). Which five layers are chosen is not listed, and the speed of the mixed configuration is not measured.

### Kronecker factor size (Fig. 5, p.8; App. C.6, p.21)

LLaMA-2-7B, hidden size 4096 split as $n_1\times n_2$ with $n_1$ from 1 to 2048; $n_1 = 1$ is a full-size matrix; the FFN size stays $64\times172$. Perplexity is measured with only the last block quantized and trained. Speed is measured without the fused kernel, using plain PyTorch matmuls. No values are printed. Paper's reading (p.8): size has a large effect on speed and little on perplexity, with the speed peak at $64\times64$. Visual: the perplexity curve stays in a narrow band well inside its 5.40-5.65 axis; the speedup curve is highest in the middle, a little lower at the full-size end, and falls steeply at the largest sizes.

### Flatness during training (Fig. 7, p.9)

LLaMA-3-8B, blocks 7, 15, 23, 31, 15 epochs. Visual: both the flatness metric and the block MSE fall quickly and level off. Printed axis ranges: flatness 40-100, 20-50, 60-140, 1000-3000; MSE 0.004-0.009, 0.0075-0.0200, 0.015-0.035, 0.3-0.7.

### Stated without numbers

- Multi-block training: similar accuracy, higher cost (p.5).
- Fusing $P_o$ with $P_v$: no accuracy loss (p.5).
- Robust to initialisation (p.6).

### Not ablated

Number of calibration samples, sequence length, epochs, learning rates, seeds, the accuracy contribution of each of the five transforms, a full-size matrix on a whole model, and the perplexity of the fixed-Hadamard variant that Figures 2 and 18-21 use.

## Limitations

### Stated by the authors

- Appendix E (p.24): the potential of 4-bit quantization is not fully explored; how to choose the calibration set is open; only INT4 was studied, and newer formats such as MXFP4 were not.
- AMP can fail numerically on some models or at very low bit-widths (p.14).
- Decoding is slower than FP16 below batch 16 (p.22), and a small gap to plain INT4 remains (p.7).
- At 3 bits the degradation is large enough that 4 bits is recommended (p.19).
- Some shapes do not fit shared memory and need the corner-case kernels (p.15).

### Mine [MINE]

Baselines and comparability:

1. **Provenance of Table 1 is mixed and unstated.** By `ptq/papers/DuQuant.md` (DuQuant Tables 1, 5, D7), the SmoothQuant and AffineQuant rows agree cell for cell with DuQuant's tables (all ten SmoothQuant cells and all four AffineQuant cells, to the precision DuQuant prints). In those tables the FP16 C4 reference is 6.97 / 6.46 / 5.52 / 8.88 / 6.9, not FlatQuant's 7.26 / 6.73 / 5.71 / 9.45 / 7.17, so those rows come from a different C4 protocol and from those papers' own W4A4 setting, not from FlatQuant's W4A4KV4 pipeline. The QUIK-4B row and the LLaMA-2 QuaRot-GPTQ WikiText-2 cells equal QuaRot's own Table 1 (`ptq/papers/QuaRot.md`). The OmniQuant row (14.74 / 12.28, C4 21.40 / 16.24) matches neither OmniQuant's own tables (14.26 / 12.30, C4 18.02 / 14.55, `ptq/papers/OmniQuant.md`) nor DuQuant's copy of them; its source is unknown. None of this changes the ordering, since these rows are far behind.
2. **The LLaMA-3-70B baselines are unstable across papers, and the headline rests on them.** SpinQuant on LLaMA-3-70B W4A4KV4 is 7.58 (RTN) and 6.21 (GPTQ) here. SpinQuant's own Table 5 reports 4.1 and 5.5 (`ptq/papers/SpinQuant.md`); ResQ's reproduction reports 6.2 (`ptq/papers/ResQ.md`). QuaRot-GPTQ is 6.60 here, 6.66 in QuaRot's paper, 20.2 in SpinQuant's paper, 6.82 in PrefixQuant's and 5.7 in ResQ's. Against SpinQuant's self-reported 4.1, FlatQuant's 3.78 is still lower, but by 0.3 PPL, not 3.8. The accuracy averages cannot be cross-checked because SpinQuant uses eight tasks and FlatQuant six.
3. **The abstract's figure** "surpassing SpinQuant by 7.5%" (p.1) is not in Table 2. The nearest pair is FlatQuant-RTN against SpinQuant-GPTQ, 79.01 - 71.66 = 7.35; the other pairings give 6.92 and 13.35.
4. **No seeds, repeats or error bars**, although the matrices start from random values. Robustness to initialisation is asserted (p.6). The margins over SpinQuant-GPTQ on LLaMA-2-13B and 2-70B are 0.49 and 0.56 points.
5. **Missing contemporaries.** No comparison with DuQuant or PrefixQuant, both available before this version. Self-reported W4A4KV4 WikiText-2 values for PrefixQuant-O1 are 5.93 / 5.24 / 3.62 / 7.26 / 4.16 (`ptq/papers/PrefixQuant.md`), calibrated on Pile with weights fine-tuned; FlatQuant-RTN is 5.79 / 5.12 / 3.55 / 6.98 / 3.78, calibrated on WikiText-2.

Calibration and evaluation:

6. **Calibration and perplexity test share a corpus.** Transforms are trained by gradient descent for 15 epochs on WikiText-2 and scored on WikiText-2, with splits unstated. Table 17 shows the in-domain advantage is 0.06 PPL on LLaMA-3-8B, which bounds the leak for that model only.
7. **GPTQ's gain looks like calibration-domain fitting.** With GPTQ, WikiText-2 improves on all five models and C4 worsens on all five (Table 1).
8. **Evaluation is perplexity plus six zero-shot accuracy tasks.** Generation is tested only on MT-Bench for one 8B model with one judge, and on AIME2024 for R1.

What the 4-bit label covers:

9. The captions of Tables 1-2 omit the KV cache; the setting is W4A4KV4 (p.18, Tables 14-15).
10. Attention scores, LayerNorm, RoPE and all online transforms are FP16 (p.5). The residual stream is not quantized either, since quantizers sit only at linear-layer inputs and at the KV cache (Fig. 3b). The transforms are FP16 matmuls inside what is described as INT4 inference.

Claims the tables do not support, and internal inconsistencies:

11. **Ablation text (p.9)** credits LCT with 0.84 PPL. That number is 7.95 - 7.11, the difference between the LT+PS row and the LT+LCT row. The marginal effect of LCT is 1.39 or 0.97 depending on the starting row (Table 16).
12. **AMP saving (p.14)** is described as halving time and memory. Table 4 gives 2.2 to 0.9 hours (-59%) but 35360-35384MiB to 27554-27624MiB (-22%). The 1.28x memory factor quoted two sentences later is the one consistent with the table.
13. **Weight-only text (p.18)** says FlatQuant beats RTN, GPTQ and AWQ and slightly beats GPTQ-g128. In Table 11 AWQ is ahead on C4 at W4A16 (10.10 against 10.17) and GPTQ-g128 is ahead of FlatQuant-RTN on WikiText-2 at W4A16 (6.50 against 6.54). QuIP is ahead of FlatQuant-RTN in three of four cells. All baseline entries end in a zero second decimal, which suggests they were copied from a one-decimal source. [FROM MEMORY] The GPTQ-g128 and QuIP rows equal the LLaMA-3-8B values I recall from the LLaMA-3 empirical study by Huang et al. that the paper cites on p.6; unverified.
14. **MT-Bench text (p.17)** says FlatQuant trails FP16 in coding and STEM and matches it on math. It trails in seven of eight categories and is above FP16 on math (7.20 against 7.00). The FP16 average is printed as 7.60; the eight category scores average 7.56.
15. **DeepSeek (p.17)** is described as maintaining strong performance; R1 loses 6.5 points on AIME2024.
16. **Extreme low-bit (p.19)** says most ability is kept at 3 bits; the average falls from 73.23 to 58.45.
17. **Speed against QuaRot (p.7).** The clear advantage is in prefill (2.30x against 2.11x at batch 64). In decoding at batch 64 FlatQuant is 1.76x, QuaRot 1.75x, and fused equals un-fused; at batch 4 QuaRot is ahead (0.74x against 0.73x).
18. **Training time against SpinQuant (p.14)** is claimed lower without numbers. SpinQuant self-reports 25 min, 30 min, about 3.5 h and 30 min for LLaMA-2 7B, 13B, 70B and LLaMA-3 8B (`ptq/papers/SpinQuant.md`, hardware unstated), all shorter than Table 5. ResQ's reproduction on A100s gives 1h37m, 3h42m and 1h41m for 7B, 13B and 8B with four GPUs (`ptq/papers/ResQ.md`), which would support the claim. QuaRot needs no training at all.
19. **Figure 5 text (p.8)** says speed drops quickly once $n_2$ exceeds 64. With $n_1$ on the axis, as the caption says, the steep drop is where $n_1$ exceeds 64. The operation count $n(n_1+n_2)$ is symmetric in the two factors, but the measured curve is not, so the FLOP model does not explain the right-hand side.
20. **FLOP share.** The printed 2.61% is reproduced only by an FP16 count with two FFN matrices; with three it is 2.07% (see Mathematics).
21. **Consistency claim (p.6)** holds for averages and perplexity. Single cells go the other way, for example LLaMA-2-13B ARC-C, where SpinQuant-GPTQ has 49.15 against 48.04.

The flatness argument:

22. **Correlational.** The objective is block MSE (Eq. 4) and contains no flatness term. Figure 7 shows two quantities falling together during training. There is no intervention, no case of equal MSE with different flatness, and no cross-method flatness number.
23. **The metric is scale-dependent**, and the learned map is not norm-preserving (visible in the $W_g$ and $X_g$ panels). Part of what the metric records can be rescaling.
24. **Clipping carries much of the gain** (0.97 to 1.39 PPL), and it is not a flatness mechanism.
25. **The most informative control is missing.** The fixed-Hadamard-in-FlatQuant variant is used for the error-surface figures only. Without its perplexity one cannot separate per-block placement after LayerNorm, learning, and non-orthogonality.

Kronecker structure:

26. **Evidence that the factorisation is lossless** is Figure 5: one block quantized, one model, no printed values. The comparison with AffineQuant in C.9 (p.23) leans on it. No full-size matrix is run on a whole model.

Speed and deployment:

27. One GPU model, mostly one 7B network. No tokens per second and no whole-model memory (Table 20 is a single layer). The paper does not say whether latency is whole-model or per block. A batch of 64 at 2048 tokens would need 64 GiB of FP16 KV cache for all 32 layers of a 7B model (my arithmetic), more than a 24GB card holds, so the benchmark is presumably per block, as in QuaRot's code.
28. The online overhead in weight-only mode is not measured, nor is the speed of the mixed-precision setting.
29. FlatQuant needs five FP16 online transforms per block and a custom kernel. QuaRot avoids the two on the residual stream (the counterparts of $P_a$ and $P_{ug}$) by fusing a single rotation into the weights.

Scope:

30. Error propagation: Eq. 4 feeds the same $X$ to both branches, so as printed it does not train a block to absorb error from earlier quantized blocks, yet the paper credits the method with controlling propagation (p.3).
31. No sub-4-bit weight or activation result besides W3A16 and W3A3KV3 on one model.
32. The DeepSeek results give no procedure for mixture-of-experts layers.

## Relation to other work in this project

- **SmoothQuant** (`ptq/papers/SmoothQuant.md`). FlatQuant keeps diagonal scaling as one learnable component and shows that at W4A4KV4 it is useless on its own (Table 16: NaN or chance without the matrix).
- **OmniQuant** (`ptq/papers/OmniQuant.md`). Same recipe: frozen weights, block-wise output MSE, AdamW, 128 WikiText-2 sequences of 2048 tokens. FlatQuant keeps a learnable diagonal scale, drops OmniQuant's shift, adds a Kronecker-structured matrix on top, adds learned clipping on activations and KV (OmniQuant's LWC is weight-only), and covers the down-projection input, which OmniQuant's LET skips and which DuQuant and PrefixQuant identify as the site of the largest outliers. The price is that the transform can no longer be merged and runs online. OmniQuant's Algorithm 1 feeds the quantized stream into the quantized block; FlatQuant's Eq. 4 as printed does not. OmniQuant's own W4A4 LLaMA-2-7B result is 14.26; FlatQuant reports 5.79.
- **AffineQuant** (no note in this project). FlatQuant's nearest ancestor. As described on pp.13 and 23, AffineQuant learns full-size, diagonally dominant matrices on a few layers; FlatQuant removes the dominance constraint and the size limit through the Kronecker form and the SVD parameterisation.
- **QuaRot** (`ptq/papers/QuaRot.md`). FlatQuant reuses QuaRot's quantizer conventions (per-channel symmetric weights, per-token symmetric activations, asymmetric group-128 KV), its INT4 and KV kernels, its value/output fusion idea and its benchmark code. It differs by keeping the norm un-fused, so that each block gets its own learned, non-orthogonal transform, at the cost of five online transforms and hours of calibration; QuaRot rotates LLaMA-2-70B in 5 minutes. QuaRot's Table 8 already showed the choice of rotation matters (random orthogonal 7.45 against Hadamard 6.10 on LLaMA-2-7B); FlatQuant pushes the same lever further. QuaRot's fixed 0.9 / 0.95 clipping reappears as the baseline of Table 18.
- **SpinQuant** (`ptq/papers/SpinQuant.md`). Both learn transforms. SpinQuant learns orthogonal matrices (one global, one per layer) against end-to-end cross-entropy on 800 samples and merges them, keeping two fixed online Hadamards in its stronger variant; FlatQuant learns non-orthogonal matrices per block against local MSE on 128 samples and applies them online. SpinQuant found that learning rotations with weight quantization in the loop and then running GPTQ is worse than leaving weight error to GPTQ. FlatQuant trains with RTN weights in the loop and then finds GPTQ adds nothing reliable. The two observations agree: once the transform has absorbed weight error, second-order compensation is redundant. SpinQuant reports seed variance of several points for random rotations; FlatQuant reports none.
- **GPTQ and AWQ** (`ptq/papers/GPTQ.md`, `ptq/papers/AWQ.md`). FlatQuant-RTN is level with FlatQuant-GPTQ, and GPTQ's small gain is confined to the calibration corpus. That fits AWQ's argument that reconstruction against a small calibration set overfits it. In weight-only mode FlatQuant does not dominate: AWQ wins one cell and QuIP three (Table 11).
- **DuQuant** (`ptq/papers/DuQuant.md`). Another route to spreading outliers (block-diagonal rotations plus a zigzag permutation, built greedily without gradients, in 50 to 270 seconds for LLaMA-2 7B to 70B). DuQuant reports 6.28 (6.08 with LWC) on LLaMA-2-7B and 8.56 (8.06) on LLaMA-3-8B at W4A4. FlatQuant reports 5.79 and 6.98 but does not run DuQuant, and the protocols differ (see Limitations 1).
- **PrefixQuant and IntactKV** (`ptq/papers/PrefixQuant.md`, `ptq/papers/IntactKV.md`). These attack token-wise outliers directly with a full-precision prefix. PrefixQuant reports that after a Hadamard rotation the outlier tokens are still hundreds of times larger than the median. FlatQuant claims lower error at pivot tokens from the learned matrix alone (Fig. 2c) but gives no token-level number, and it keeps per-token dynamic scales, which already isolate an outlier token from the rest.
- **KV-cache work** (`ptq/papers/QuaRot.md`; related notes `ptq/papers/KVQuant.md`, `ptq/papers/KIVI.md`). Table 12 shows keys to be more sensitive than values, which the paper says agrees with KVQuant, KIVI and QuaRot (p.18); QuaRot's Table 6 shows the same pattern. Table 13 improves on QuaRot's 2-bit KV result (6.66 against 9.23 on LLaMA-2-7B) with trained head-wise matrices and clipping in place of fixed Hadamards.
- **FP4 formats** (`ptq/papers/MicroscalingFP4.md`, `ptq/papers/FOCUS.md`). MicroscalingFP4 finds that Hadamard rotation makes RTN worse on NVFP4, where 16-element groups already isolate outliers, and FOCUS classes FlatQuant among methods built for uniform integer grids. FlatQuant's own limitation section leaves MXFP4 open. Whether a learned non-orthogonal matrix helps there is untested.
- **MoE quantization** (`ptq/papers/MoEQuant.md`, `ptq/papers/EAQuant.md`). FlatQuant gives DeepSeek-V3 and R1 numbers without describing how experts are calibrated. MoEQuant's point about rarely routed experts seeing few calibration tokens applies directly.
- **Survey** (`ptq/papers/QuantizationSurvey.md`). The survey's W4A4 table carries FlatQuant's GPTQ row (5.78 / 5.11 / 3.54 / 6.90 / 3.77) next to OSTQuant, BASE-Q and PrefixQuant, which FlatQuant itself does not compare against.

What this paper adds: a way to afford a learned non-orthogonal matrix on every linear input (Kronecker form, SVD parameterisation, fused kernel), evidence that with such transforms plus learned clipping RTN is enough at W4A4KV4, and, by its own claim (p.2), the first accuracy drop of at most one point for RTN W4A4 on LLaMA-3-70B. What it contradicts: the working assumptions that GPTQ is needed on top of a transform, and that transforms must be orthogonal and merged.

## Open questions and research hooks

1. **Is flatness the cause or a by-product?** Add the flatness metric, or a crest-factor penalty, to Eq. 4 and check whether perplexity improves at equal block MSE. Build pairs of transforms with equal block MSE and different flatness by right-multiplying with different orthogonal matrices, and compare end-to-end perplexity. Report a scale-free flatness and per-token crest factors for QuaRot, SpinQuant and FlatQuant on the same layers.
2. **Norm balance against rotation.** Per layer, measure $\|X\|_F\|W\|_F/\|XW^\top\|_*$ (the headroom that a non-orthogonal transform has and a rotation lacks in my noise model) and the value $\|XP\|_F\|WP^{-\top}\|_F$ reached by the learned $P$. Try the closed form $P = R_x^{-1}US^{1/2}$ followed by a Hadamard as a training-free initialisation or substitute, and compare with FlatQuant after 0, 1 and 15 epochs.
3. **The missing control.** Report perplexity for FlatQuant's architecture with a fixed Hadamard, with and without learned clipping, and for a learned orthogonal variant ($\Sigma = I$). This separates placement, learning and non-orthogonality.
4. **Kronecker expressiveness at full scale.** On a 1B-3B model, run a full-size matrix in every block against the Kronecker form, and against sums of two Kronecker terms and block-diagonal matrices at equal parameter count.
5. **Error propagation.** Train Eq. 4 with quantized-stream inputs (OmniQuant style) against full-precision inputs, and with windows of 2-4 blocks. Plot Fig. 2-style error by depth for each.
6. **Variance.** Five seeds times three calibration draws on LLaMA-3-8B and LLaMA-2-13B, enough to put error bars on the 0.5-point margins.
7. **GPTQ interaction.** Run GPTQ with a calibration set different from the one used for the transforms, and repeat with Pile or C4 for both, to test whether the WikiText-2 gain and C4 loss are a calibration-domain effect.
8. **Clipping.** Learned thresholds are worth 0.97 PPL and fixed ones recover 0.70 of it. Find out which of the activation, weight and KV thresholds matters, dump the learned values, and test whether one global threshold per tensor type is enough.
9. **Below 4 bits.** Repeat the Table 15 decomposition at 3 bits (W3 only, A3 only, KV3 only) and combine it with the mixed precision of Table 19 to find the cheapest repair for the 14.78-point loss.
10. **Token-wise outliers.** Measure PrefixQuant's token-to-median ratio before and after the learned matrix. Test static per-tensor activation quantization, which PrefixQuant says needs a prefix. Combine FlatQuant with a full-precision prefix.
11. **FP4 and microscaling formats.** Run the learned matrix under MXFP4 and NVFP4 grids, and test matrices restricted to block-diagonal form with block size equal to the format's group size.
12. **Transfer of transforms.** Table 15 shows transfer across which tensors are quantized. Test transfer across bit-widths (train at 4, deploy at 3 or 6), across calibration domains, and from a base model to its instruction-tuned variant.
13. **Calibration size.** With roughly 56 thousand online-transform parameters per block (B.2 count) against 262,144 calibration tokens, how few sequences suffice, and does sequence length matter?
14. **Small-batch decoding.** Profile why every INT4 variant is below 1x under batch 16: per-token dynamic scales, KV dequantization, or the transforms. Test static activation scales.
15. **MoE and reasoning models.** Check expert coverage under 128 calibration sequences, and evaluate on long reasoning traces, where R1 already loses 6.5 points on AIME2024.
16. **Conditioning.** Report $\sigma_{\max}/\sigma_{\min}$ of the learned factors. An ill-conditioned $P$ inflates the merged weights and amplifies FP16 round-off in the online transform; a condition-number penalty is a cheap test.

## Reproducibility

- **Code**: https://github.com/ruikangliu/FlatQuant (p.1). Not inspected for this note.
- **Hyperparameters given**: AdamW; learning rate 5e-3 with cosine decay; 5e-2 for clipping thresholds; 15 epochs; batch 4; 128 sequences of 2048 tokens from WikiText-2; random initial matrices (p.6); SVD parameterisation with Cayley orthogonal factors and AMP (p.14); Kronecker sizes by the argmin rule, with 64x128 for 8192 and 64x172 for 11008 stated (pp.4, 21); per-channel symmetric weights, per-token symmetric activations, asymmetric group-128 KV (p.6).
- **Runtime given**: Table 5 (0.67 to 6.15 hours on one GPU); about 26GB for LLaMA-3-8B (p.6); FP32 training 2.2 hours and 35360-35384MiB (Table 4).
- **Not given**: seeds; the GPU used for calibration; dataset splits; perplexity sequence length; lm-eval version; initial distribution of the matrices; the gradient estimator for rounding; the exact clipping formula and its granularity; whether block inputs come from the full-precision or quantized stream; when GPTQ is applied relative to training; which five layers are labelled Top5 in Table 19; the whole DeepSeek pipeline; MT-Bench judging settings; the source of the baseline rows of Tables 1 and 11; whether latency is whole-model or per block.
- **Hardware for latency**: RTX 3090 (p.7), baselines from QuaRot's official code (p.21).
