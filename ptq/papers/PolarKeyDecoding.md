# PolarQuant: Leveraging Polar Transformation for Key Cache Quantization and Decoding Acceleration

- **Title check (p.1)**: the heading above is the title exactly as printed on p.1. The assigned title, `ptq/inbox/text/2502.00527/index.md` and the PDF's embedded metadata title all carry one extra word (*... for Efficient Key Cache Quantization ...*). It is the same paper: the p.1 margin stamp reads arXiv:2502.00527. [FROM MEMORY] A different paper uses the same method name, *PolarQuant: Quantizing KV Caches with Polar Transformation* (Han, Kacham, Karbasi, Mirrokni, Zandieh; arXiv 2502.02617, ID not re-checked), built on random preconditioning and recursive polar coordinates, not on RoPE pairs. Keep the two apart when citing.
- **PDF**: `ptq/inbox/pdf/PolarKeyDecoding.pdf` (17 pages, count confirmed with pypdf)
- **Authors (p.1)**: Songhao Wu*, Ang Lv*, Xiao Feng, Yufei Zhang, Xun Zhang, Guojun Yin†, Wei Lin, Rui Yan† (* equal contribution, † corresponding authors; the first author's work was done during an internship at Meituan, p.1 footnote)
- **Affiliations (p.1)**: (1) Gaoling School of Artificial Intelligence, Renmin University of China; (2) ShanghaiTech University; (3) Meituan. As printed, Wu, Lv and Yan carry marker 1, the other five carry marker 2, and nobody carries 3. The e-mail block puts Feng at shanghaitech.edu.cn and Y. Zhang, X. Zhang, Yin and Lin at meituan.com, so the markers on those four look like a typesetting slip.
- **Venue (p.1 footer)**: 39th Conference on Neural Information Processing Systems (NeurIPS 2025)
- **arXiv stamp (p.1 margin)**: arXiv:2502.00527v2 [cs.LG], 5 Jun 2026
- **Code (p.1, abstract)**: https://github.com/ericshwu/PolarQuant
- **Funding (p.11)**: Meituan (Agentic system X Program); Renmin University project No. RUC24QSDL015
- **Scope note for this project**: KV-cache quantization, keys only. Weights and every other activation stay in full precision. There is no calibration set, nothing is trained, and there is no perplexity result.

## Read coverage

- 17 pages. Pages 1-10 (Sections 1-6, Tables 1-8, Figures 1-3) read in full. Page 11 acknowledgments read in full. Reference list pp.11-14 skimmed; I checked the entries the text leans on ([5], [11]-[13], [15], [18]-[20], [24], [32], [34], [35]). Pages 15-17 (Appendices A-E, Figure 4, Table 9) read in full.
- Read both ways for every page: the page-marked text `ptq/inbox/text/PolarKeyDecoding.txt`, and all six rendered chunks under `ptq/inbox/text/2502.00527/` (p001-003 through p016-017). Every equation, table, the code listing and all four figures were seen as typeset. `ptq/inbox/pdf/PolarKeyDecoding.pdf` itself was opened only for the page count and metadata title.
- The text extraction drops the rounding brackets in the quantizer formulas. I read them from the rendered pages and confirmed them from the embedded math-font codes: the baseline formulas on p.4 use round-to-nearest, the PolarQuant formulas on p.5 use floor.
- Not recoverable: data values in Figure 1(a), Figure 1(b), Figure 2 and Figure 3. They are plots without data labels; only axis ticks, legends and panel titles are legible. The colour shading of cells in Tables 1 and 3 is visible but not transcribed.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic, code check, simulation or criticism. Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs.

## Core problem

What fails without the method, as the paper frames it:

1. With long contexts the KV cache can need more memory than the weights and becomes the dominant memory cost (p.2).
2. Keys are harder to quantize than values because a few channels have large magnitude across all tokens (p.2; Figure 1(a), p.2, Llama-3.1-8B-Instruct layer 0 head 0). A per-token min-max range is stretched by those channels.
3. Two earlier answers are cited. KIVI shares scale and zero-point along the channel dimension (p.2, p.4). KVQuant blames RoPE for mixing the magnitude of a channel pair and quantizes keys before RoPE, which means RoPE has to be re-applied to dequantized keys at every decoding step; the paper calls this a potential overhead and does not measure it (p.2).

Claimed fix (pp.2-3, Sec. 3): RoPE rotates channels in pairs. Treat each pair as a 2-D vector and store a quantized radius and a quantized angle of the post-RoPE key. Rotation keeps the radius, so the radius has the regular magnitudes that KVQuant saw before RoPE (p.3), while the stored key is already rotated and needs no RoPE at decode time. Because a quantized pair takes one of finitely many states, the query-key product is read from a small table built once per query instead of being computed by dequantize-then-multiply (Sec. 3.3, p.6).

Claims: accuracy close to full precision together with faster decoding (abstract, p.1), and a speedup of up to 3.18x in long-context generation (p.3; Table 4, p.9). The conclusion is more modest about accuracy: "comparable to previous works under 4-bit precision while achieving superior efficiency" (Sec. 6, p.10).

[mine] In the paper's own Table 1 the failure in point 2 belongs to token-wise key quantization only (Int-N and the ZipCache variant collapse on Qwen-2.5-1.5B). Channel-wise KIVI-4 already avoids it and scores 0.12 above PolarQuant44 on that model. What PolarQuant adds over KIVI is therefore the decode path and a better score in the 3-bit class on the two Llama models, not a rescue from outliers.

## Mathematics

The paper has no theorem, no optimisation objective and no error bound. It has one numbered equation (Eq. 1); all other formulas are unnumbered definitions, cited here by section and page.

### Notation and RoPE (Sec. 2, pp.3-4)

Attention input $\mathbf{X}\in\mathbb{R}^{L\times D}$ ($L$ tokens, hidden size $D$). Per head, with $\mathbf{W}_*\in\mathbb{R}^{D\times d}$ (p.3):

$$\tilde{\mathbf{Q}}=\mathbf{X}\mathbf{W}_Q,\qquad \tilde{\mathbf{K}}=\mathbf{X}\mathbf{W}_K,\qquad \mathbf{V}=\mathbf{X}\mathbf{W}_V$$

RoPE at position $m$ (Eq. 1, p.3), with $b$ the RoPE base:

$$\mathbf{R}_{m,\Phi}=\mathrm{blockdiag}\big(\mathbf{r}_{m,\phi_1},\dots,\mathbf{r}_{m,\phi_{d/2}}\big),\qquad \mathbf{r}_{m,\phi_i}=\begin{bmatrix}\cos(m\phi_i)&-\sin(m\phi_i)\\ \sin(m\phi_i)&\cos(m\phi_i)\end{bmatrix},\qquad \phi_i=b^{-2i/d}$$

Relative-position identity for a query at $m$ and a key at $n<m$ (unnumbered, p.3):

$$(\tilde{\mathbf{Q}}_m\mathbf{R}_{m,\Phi})(\tilde{\mathbf{K}}_n\mathbf{R}_{n,\Phi})^{\top}=\tilde{\mathbf{Q}}_m\mathbf{R}_{m-n,\Phi}\tilde{\mathbf{K}}_n^{\top}$$

[mine] The skipped step: the left side is $\tilde{\mathbf Q}_m\mathbf R_{m,\Phi}\mathbf R_{n,\Phi}^{\top}\tilde{\mathbf K}_n^{\top}$, and for planar rotations $\mathbf r_{n,\phi}^{\top}=\mathbf r_{-n,\phi}$ and $\mathbf r_{m,\phi}\mathbf r_{-n,\phi}=\mathbf r_{m-n,\phi}$, block by block.

The cache stores the rotated key $\mathbf{K}_n=\tilde{\mathbf{K}}_n\mathbf{R}_{n,\Phi}$ and $\mathbf{V}_n$ (p.4). Implementation remark (footnote 5, p.4): common code rotates channels $i$ and $i+d/2$ together, not $i$ and $i+1$; the paper's formulas use the adjacent pairing $(2j,2j+1)$ of Eq. 1.

### Baseline quantizers (Sec. 2, p.4; Sec. 3.3, p.6)

Token-wise, used for values, $b$ bits (here $b$ is a bit-width, not the RoPE base):

$$Q(\mathbf{V}_n[j])=\mathrm{Clamp}\!\left(\left\lfloor\frac{\mathbf{V}_n[j]-z_n}{s_n}\right\rceil,0,2^b-1\right),\qquad z_n=\min(\mathbf{V}_n[:]),\quad s_n=\frac{\max(\mathbf{V}_n[:])-\min(\mathbf{V}_n[:])}{2^b-1}$$

Channel-wise, the form attributed to KIVI and KVQuant for keys:

$$Q(\mathbf{K}_n[j])=\mathrm{Clamp}\!\left(\left\lfloor\frac{\mathbf{K}_n[j]-z_{[:]}[j]}{s_{[:]}[j]}\right\rceil,0,2^b-1\right),\qquad z_{[:]}[j]=\min(\mathbf{K}_{[:]}[j]),\quad s_j=\frac{\max(\mathbf{K}_{[:]}[j])-\min(\mathbf{K}_{[:]}[j])}{2^b-1}$$

The colon runs over channels in the first formula and over token positions in the second; Clamp restricts to integers in the given range (p.4). Conventional decoding dequantizes and then multiplies (Sec. 3.3, p.6):

$$\widetilde{\mathbf{K}}_n[j]=Q(\mathbf{K}_n[j])\cdot s_{[:]}[j]+z_{[:]}[j],\qquad \text{logits}=\mathbf{Q}_m\cdot\widetilde{\mathbf{K}}_{[:]}$$

### Polar transform and the PolarQuant quantizer (Sec. 3.2, p.5)

For pair $j$, $0\le j<d/2$, of the cached key at position $n$:

$$\rho_n[j]=\sqrt{\mathbf{K}_n[2j]^2+\mathbf{K}_n[2j+1]^2},\qquad \theta_n[j]=\mathrm{atan2}\big(\mathbf{K}_n[2j+1],\mathbf{K}_n[2j]\big)+\pi,\quad \theta_n[j]\in(0,2\pi)$$

Group-wise asymmetric quantization with group size $g$, $r$ bits for the radius and $t$ bits for the angle. As printed:

$$Q(\rho_n[j])=\mathrm{Clamp}\!\left(\left\lfloor\frac{\rho_n[j]-z_{\rho[:]}[j]}{s_{\rho[:]}[j]}\right\rfloor,0,2^r-1\right),\qquad Q(\theta_n[j])=\mathrm{Clamp}\!\left(\left\lfloor\frac{\theta_n[j]-z_{\rho[:]}[j]}{s_{\theta[:]}[j]}\right\rfloor,0,2^t-1\right)$$

$$s_{\rho[:]}[j]=\frac{\max(\rho_{[:]}[j])-\min(\rho_{[:]}[j])}{2^r},\qquad z_{\rho[:]}[j]=\frac{\max(\rho_{[:]}[j])-\min(\rho_{[:]}[j])}{2^r}$$

$$s_{\theta[:]}[j]=\frac{\max(\theta_{[:]}[j])-\min(\theta_{[:]}[j])}{2^t},\qquad z_{\theta[:]}[j]=\frac{\max(\theta_{[:]}[j])-\min(\theta_{[:]}[j])}{2^t}$$

Reconstruction at the centre of the cell (p.5; repeated in App. A, p.15):

$$\big[\widetilde{\mathbf{K}}_n[2j],\ \widetilde{\mathbf{K}}_n[2j+1]\big]=\big[\tilde\rho_n[j]\cos\tilde\theta_n[j],\ \tilde\rho_n[j]\sin\tilde\theta_n[j]\big]$$

$$\tilde\rho_n[j]=\Big(Q(\rho_n[j])+\tfrac12\Big)\,s_{\rho[:]}[j]+z_{\rho[:]}[j],\qquad \tilde\theta_n[j]=\Big(Q(\theta_n[j])+\tfrac12\Big)\,s_{\theta[:]}[j]+z_{\theta[:]}[j]$$

The plane is cut into $2^{r+t}$ cells, $2^r$ radii by $2^t$ angles, and each sub-vector is replaced by the centre of its cell (p.5). Figure 1(c) (p.2) draws the case $r=2$, $t=3$.

Three things differ from the baseline formulas on p.4 and are easy to miss: floor instead of round-to-nearest, divisor $2^r$ instead of $2^r-1$, and the $+\tfrac12$ in the reconstruction. Together they define a uniform quantizer with $2^r$ equal cells over $[\min,\max]$ that reconstructs at cell centres.

### Errors in the printed formulas [mine]

1. The zero-points are printed with the same expression as the scales. They must be the group minima, $z_\rho=\min\rho$ and $z_\theta=\min\theta$: the baseline definition on p.4 uses the minimum, the reconstruction only makes sense with it, and the Figure 4 listing names the corresponding arguments `rmn` and `tmn`.
2. The angle quantizer subtracts $z_{\rho}$; it should subtract $z_{\theta}$.
3. The $+\pi$ in $\theta$ is never undone. Since $\cos(\varphi+\pi)=-\cos\varphi$ and $\sin(\varphi+\pi)=-\sin\varphi$, the printed reconstruction returns $-\mathbf{K}$, not $\mathbf{K}$, even with infinite bits. I checked numerically: $(0.6,-0.8)$ comes back as $(-0.6,0.8)$. A working implementation has to subtract $\pi$ before the cosine and sine, or store $\min\theta-\pi$ as the zero-point. The Figure 4 listing takes cosine and sine of the dequantized angle directly, so its correctness depends on what `tmn` holds; the PDF does not say.
4. atan2 returns values in $(-\pi,\pi]$, so $\theta\in(0,2\pi]$, not the open interval printed.
5. p.3 says the cells come from $2^r$ angles and $2^t$ radii; p.5 and Figure 1(c) have it the other way round ($2^r$ radii, $2^t$ angles), which is the definition used everywhere else.
6. Symbols are reused: $b$ is the RoPE base (p.3) and a bit-width (p.4); $r$ is the radius bit-width, and p.5 once uses $r$ for the radial coordinate itself.

Corrected quantizer, for $x\in\{\rho,\theta\}$ with $B\in\{r,t\}$ bits and min/max taken over the $g$ tokens of one group for one pair [mine]:

$$z_x=\min_n x_n,\qquad s_x=\frac{\max_n x_n-\min_n x_n}{2^{B}},\qquad c_n=\mathrm{Clamp}\big(\lfloor (x_n-z_x)/s_x\rfloor,0,2^{B}-1\big),\qquad \tilde x_n=(c_n+\tfrac12)\,s_x+z_x$$

Then $|x_n-\tilde x_n|\le s_x/2$ for every element of the group; the maximum itself lands on index $2^B$ and is clamped into the last cell. The baseline's worst case is $(\max-\min)/(2(2^b-1))$, so the cell-centre form is smaller by the factor $(2^b-1)/2^b$: 15/16 at 4 bits, 7/8 at 3 bits. A group with constant radius gives $s_\rho=0$ and a division by zero; the paper does not mention a guard.

### What the polar code keeps from the pre-RoPE key [mine]

Write $\tilde{\mathbf k}_{n,j}\in\mathbb{R}^2$ for pair $j$ of the pre-RoPE key and $\mathbf k_{n,j}=\tilde{\mathbf k}_{n,j}\,\mathbf r_{n,\phi_j}$ for the cached one. A rotation is an isometry, so

$$\rho_n[j]=\lVert\tilde{\mathbf k}_{n,j}\rVert,\qquad \theta_n[j]=\tilde\theta_n[j]\mp n\phi_j \pmod{2\pi}$$

with the sign set by the row or column convention. The radius code is exactly what a pre-RoPE polar quantizer would produce. That is the precise content of the p.3 statement that the sub-vectors inherit the pre-RoPE magnitude pattern. The angle is the pre-RoPE angle plus a position-dependent shift, so the angle code sees the full RoPE rotation and inherits no such regularity.

Inside one group of $g$ consecutive tokens the shift alone sweeps $g\phi_j$, which is at least a full turn when $g\phi_j\ge 2\pi$, that is when $2j/d\le \ln(g/2\pi)/\ln b$. With $g=128$ this covers about 33% of the pairs at $b=10{,}000$, 23% at $b=500{,}000$ and 22% at $b=1{,}000{,}000$ (bases from App. B.2, p.16). For those pairs the group range of $\theta$ is the whole circle whatever the content, so $s_\theta=2\pi/2^t$ exactly: cells of 22.5 degrees at $t=4$ and 45 degrees at $t=3$. The paper also never discusses wrap-around: a tight angular cluster that straddles the atan2 branch cut gets a min-max range near $2\pi$ as well.

### Error of one sub-vector [mine]

By the law of cosines,

$$\lVert\mathbf k-\widetilde{\mathbf k}\rVert^2=(\rho-\tilde\rho)^2+4\rho\tilde\rho\,\sin^2\!\Big(\frac{\theta-\tilde\theta}{2}\Big)\ \le\ \frac{s_\rho^2}{4}+4\rho\tilde\rho\,\sin^2\!\Big(\frac{s_\theta}{4}\Big)$$

With errors uniform in their cells and small angles, $\mathbb{E}\lVert\mathbf k-\widetilde{\mathbf k}\rVert^2\approx s_\rho^2/12+\rho^2 s_\theta^2/12$. The radial term scales with the spread of radii in the group, which is small when magnitudes are consistent; this is the effect Figure 2 (p.4) illustrates. The tangential term scales with the radius itself: an outlier pair pays about $\rho\,s_\theta/\sqrt{12}$ RMS however stable its radius is. Figure 2 shows only the radius range and says nothing about the angle. For the attention logit, with query sub-vectors $\mathbf q_j$: $|\delta_n|=\big|\sum_j \mathbf q_j\cdot(\mathbf k_{n,j}-\widetilde{\mathbf k}_{n,j})\big|\le\sum_j\lVert\mathbf q_j\rVert\,\lVert\mathbf k_{n,j}-\widetilde{\mathbf k}_{n,j}\rVert$.

### Equal-bit check on the paper's own picture [mine]

The motivating picture is a ring: stable radius, angles all around the circle (Figure 1(b), p.2). For that ideal case I compared the two codes at equal bits per pair. Closed forms under a uniform-error model: per-channel Cartesian min-max over $[-\rho,\rho]$ with $b$ bits per coordinate gives RMS error $\approx 0.8165\,\rho/(2^b-1)$; polar with exact radius and $t$ angle bits over the full circle gives $\approx 1.8138\,\rho/2^t$. A simulation on the unit ring (400,000 uniform angles; not from the paper) gives:

| Code | RMS error / radius |
|---|---|
| Cartesian 2+2 bits | 0.2450 |
| Cartesian 3+3 bits | 0.1091 |
| Cartesian 4+4 bits | 0.0521 |
| Polar, angle 2 bits | 0.4463 |
| Polar, angle 3 bits | 0.2260 |
| Polar, angle 4 bits | 0.1133 |
| Polar, angle 5 bits | 0.0567 |
| Polar, angle 6 bits | 0.0283 |

Reading: on a ring, the angular error of PolarQuant44 alone is about 2.2 times the error of a 4-bit per-channel Cartesian code with the same 8 bits per pair (0.1133 against 0.0521), and the radius bits buy nothing. PolarQuant33 is about 2.1 times a true 3-bit Cartesian code (0.2260 against 0.1091) and roughly level with the 2-bit Cartesian code that sits inside KIVI-2 (0.2260 against 0.2450). Five angle bits are needed to match 4-bit Cartesian (0.0567 against 0.0521). This fits two facts in the paper: $(r3,t5)$ is the best 4.25-bit split in Table 6, and PolarQuant33 beats KIVI-2 on the two Llama models (Table 1) but is never compared with a real 3-bit channel-wise code. Caveat: this is an idealised case. On slowly rotating pairs both codes see narrow group ranges and the comparison changes. The paper prints no measured quantization error for any method, so its p.3 statement that PolarQuant reduces quantization error rests on downstream scores alone.

### Decoding identity (Sec. 3.3, p.6; App. A, p.15)

$$\text{product}_{2j,2j+1}=\mathbf{Q}[2j]\cdot\widetilde{\mathbf{K}}_n[2j]+\mathbf{Q}[2j+1]\cdot\widetilde{\mathbf{K}}_n[2j+1],\qquad \text{logit}_n=\sum_{0\le j<d/2}\text{product}_{2j,2j+1}$$

The printed subscripts are $\mathbf{Q}_n$ and, in one term, $\widetilde{\mathbf{K}}_t$; I read the query as the current query $\mathbf{Q}_m$ and both key terms as position $n$.

[mine] Substituting the reconstruction gives the factorisation that the Figure 4 listing actually computes:

$$\text{product}_{2j,2j+1}=R_j\big[Q(\rho_n[j])\big]\cdot A_j\big[Q(\theta_n[j])\big],\qquad A_j[c]=\mathbf{Q}[2j]\cos\tilde\theta(c)+\mathbf{Q}[2j+1]\sin\tilde\theta(c),\quad R_j[c]=(c+\tfrac12)s_\rho+z_\rho$$

with $\tilde\theta(c)=(c+\tfrac12)s_\theta+z_\theta$. $A_j$ has $2^t$ entries and $R_j$ has $2^r$. The text speaks of a finite set of $2^{r+t}$ states (p.6); the listing never builds a table of that size. It builds the $2^t$-entry angle table, gathers by the angle code, gathers the radius by the radius code, multiplies and sums.

### Bit accounting (App. B.1, p.16)

- PolarQuant with $(r,t)$: $(r+t)/2$ bits per key element plus $32/g$ for group parameters. [mine] The $32/g$ follows from four 16-bit constants per group and pair (two scales, two zero-points), 64 bits over $2g$ elements.
- KIVI-N: 16+16 bits of parameters per channel per group, $32/g$ per element: 1 bit at $g=32$, 0.25 at $g=128$.
- Int-N: 16-bit zero-point and 16-bit scale per token, $32/d$ per element, 0.25 at $d=128$. ZipCache-N is given the same 0.25.
- QJL: stated as 3.13 bits for its 3-bit setting, with no derivation.
- Residual or buffer tokens kept in full precision are excluded from all bit counts, and their number is not given for any method.

Resulting labels in the tables: PolarQuant44 4.25, PolarQuant33 3.25, KIVI-4 ($g=128$) 4.25, KIVI-2 ($g=32$) 3.00, Int-4 and ZipCache-4 4.25, Int-3 and ZipCache-3 3.25, QJL 3.13 (Table 1, p.7).

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 3.2 (p.5), Sec. 3.3 (p.6), App. A and Figure 4 (p.15), with the zero-point reading from the Mathematics section.

```
params: r, t  (bits for radius and angle), g (tokens per group), d (head dimension)
stored per layer and KV head: one (r+t)-bit code per pair per token,
                              four 16-bit constants per (group, pair)

ENCODE one group of g post-RoPE keys K (g x d)                      # Sec. 3.2, p.5
  for each pair j in 0 .. d/2-1:               # (2j, 2j+1) in the paper; (i, i+d/2) in common code, fn. 5 p.4
      rho[n]   = sqrt(K[n,2j]^2 + K[n,2j+1]^2)
      theta[n] = atan2(K[n,2j+1], K[n,2j]) + pi
      z_rho = min_n rho ;    s_rho = (max_n rho - min_n rho) / 2^r
      z_th  = min_n theta ;  s_th  = (max_n theta - min_n theta) / 2^t
      c_rho[n] = clamp(floor((rho[n]   - z_rho) / s_rho), 0, 2^r - 1)
      c_th[n]  = clamp(floor((theta[n] - z_th ) / s_th ), 0, 2^t - 1)

DECODE one step, query q, for each query head and each group        # Sec. 3.3 p.6; App. A, Fig. 4 p.15
  for each pair j:
      for c in 0 .. 2^t-1:  A[c,j] = q[2j]*cos((c+1/2)*s_th + z_th) + q[2j+1]*sin((c+1/2)*s_th + z_th)
      for c in 0 .. 2^r-1:  R[c,j] = (c+1/2)*s_rho + z_rho
  for each token n in the group:
      logit[n] = sum_j  R[c_rho[n,j], j] * A[c_th[n,j], j]
```

Not specified in the PDF: when a group is encoded (how many recent tokens stay in full precision), how prefill is handled, how the last partial group is treated, and how the $+\pi$ offset is undone. The production path is a fused Triton kernel that reproduces the listing (p.6, p.15); its source is not in the PDF.

Cost and memory:

- Memory: $(r+t)/2+32/g$ bits per key element, excluding the full-precision buffer (p.16).
- Calibration cost: none. No data, no search, no training anywhere in the paper.
- Decode arithmetic [mine]: the angle table costs $2^t\cdot d/2$ two-term products per query head and group, against $g\cdot d$ multiply-adds for an exact product over the group, a ratio of $2^t/g$: 12.5% at $t=4$ and 6.25% at $t=3$ for $g=128$. After that each token needs $d/2$ multiplies, $d/2$ adds and $d$ table reads, against $d$ multiply-adds for a full-precision product and about $2d$ for dequantize-then-multiply. So the arithmetic saving over full precision is bounded near 2x, and one multiply per pair remains; the decode is not a pure lookup.
- [mine] The listing recomputes cosine and sine of the cell centres on every call. They depend only on the group and pair and could be stored at encode time; whether the kernel does this is not stated.
- [mine] Tables are per query head. With grouped-query attention (32 query heads on 8 key/value heads, p.8) each stored key head needs four tables per step.
- Encode cost (square root, atan2, group min/max) is not reported separately.
- Measured cost: Table 4, under Results.

Check of the Figure 4 listing [mine]: transcribed and run under PyTorch 2.8.0 with index tensors of the shapes given in its comments, it stops with a shape error at the first gather, because an index of shape (B, N, G, D) is unsqueezed and then expanded to the 4-D table shape. With a plain gather along the code axis it matches dequantize-then-multiply to about 2e-5 in float32. The listing is illustrative, not runnable as printed.

## Experimental setup

- **Models (Table 1 p.7; App. B.2 p.16)**: Qwen-2.5-1.5B-Instruct (context up to 131,072; RoPE base 1,000,000), Llama-2-7B-Chat (context 4096; base 10,000), Llama-3.1-8B-Instruct (context up to 131,072; base 500,000). Reasoning models: DeepSeek-R1-Distill-Qwen-1.5B and DeepSeek-R1-Distill-Llama-8B (Table 3, p.8). The text cites DeepSeek-R1 as [20], which in the reference list is a different paper (p.12).
- **What is quantized**: the post-RoPE key cache only. The value cache stays in full precision in Tables 1-3, 5, 6 (p.6). Values are quantized token-wise as in KIVI at 4 or 2 bits only in Table 7 (p.10) and in the dagger rows of Table 4 (2 bits, p.9). Weights and other activations are never quantized.
- **Bit widths**: keys at 4.25 bits ($r=t=4$) and 3.25 bits ($r=t=3$); splits $(5,3)$, $(3,5)$, $(4,2)$, $(2,4)$ in Table 6 (p.10).
- **Granularity**: one scale and zero-point for the radius and one for the angle, per channel pair, per group of $g$ tokens; $g=128$ for the group-wise methods (p.6), ablated at 32/64/128/256 (Table 5, p.9). Exception: the 3-bit KIVI row is KIVI-2 with $g=32$ (p.16), which contradicts the blanket $g=128$ statement on p.6.
- **Calibration data**: none. Scales and zero-points are computed online from the keys being cached.
- **Baselines (App. B.1, p.16)**: Int-N (token-wise N-bit); ZipCache-N (each key channel divided by the square root of its maximum magnitude, then token-wise N-bit); KIVI-N (channel-wise keys, token-wise values); QJL. All are run by the authors inside one HuggingFace Transformers codebase (p.6); no number is said to be copied from another paper. KIVI's official implementation is said to lack a 3-bit mode (p.16). QJL is missing for Qwen2.5 because its official kernel is incompatible (Table 1 caption). KVQuant, the method the introduction argues against, is not a baseline in any table.
- **Benchmarks**: LongBench, eight datasets in three groups: single-document QA (NtrvQA, Qasper, MF-en), multi-document QA (2Wiki, Hotpot, Musique), code completion (Lcc, RepoBench) (Table 1, p.7). Per-dataset metrics, truncation lengths and prompt templates are not stated. GSM8K, 5-shot chain of thought, accuracy (Table 2, p.7). Reasoning: AIME24, AIME25, MATH, GPQA, exact match, run through the Lighteval framework with its default generation configuration (Table 3 p.8; App. B.3 p.16); which MATH and GPQA subsets is not stated.
- **Efficiency setup (Sec. 4.2, pp.8-9)**: Llama-3.1-8B-Instruct configuration, 32 query heads of dimension 128 and 8 key/value heads. Kernel latency: wall-clock time summed over 10K iterations, batch sizes 1/4/8 in Figure 3, batch size 8 in Table 4. Throughput: the largest batch size that the Hugging Face implementation supports at 32K tokens (the number is not printed), input length 256 tokens, generation lengths 4K/8K/16K/32K.
- **Hardware**: not stated anywhere. No GPU model, count or software versions. The largest printed memory figure is 51.79 GB (Table 4).
- **Seeds, repeats, variance**: none reported.
- **Labels**: the unquantized baseline is `Bf16` in the accuracy tables and `Fp16` in the efficiency table and Figure 3.

## Results

Method subscripts give $(r,t)$: PolarQuant44 is $r=t=4$, PolarQuant33 is $r=t=3$. Table 1 typesets ZipCache with a subscript; I write ZipCache-4 and ZipCache-3 throughout, as Tables 2 and 3 do. Parentheses in the Avg. column are the paper's printed differences from the unquantized model.

### Table 1 (p.7): LongBench

Qwen-2.5-1.5B-Instruct (128K):

| Method | Bits | NtrvQA | Qasper | MF-en | 2Wiki | Hotpot | Musique | Lcc | RepoBench | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Bf16 | 16 | 19.44 | 37.22 | 49.69 | 32.68 | 41.57 | 23.99 | 41.86 | 48.55 | 38.88 |
| Int-4 | 4.25 | 5.11 | 8.80 | 10.60 | 11.99 | 5.90 | 32.82 | 24.65 | 22.57 | 15.30 (-23.58) |
| ZipCache-4 | 4.25 | 4.35 | 8.52 | 12.07 | 14.14 | 17.04 | 7.57 | 23.68 | 21.48 | 13.61 (-25.27) |
| KIVI-4 | 4.25 | 19.89 | 36.52 | 49.83 | 32.18 | 41.51 | 22.89 | 40.69 | 48.72 | 36.53 (-2.35) |
| PolarQuant44 | 4.25 | 19.34 | 36.48 | 50.80 | 32.80 | 43.25 | 23.25 | 38.62 | 46.76 | 36.41 (-2.47) |
| Int-3 | 3.25 | 3.37 | 6.96 | 8.31 | 9.53 | 10.79 | 3.64 | 22.32 | 20.69 | 10.70 (-28.18) |
| ZipCache-3 | 3.25 | 5.28 | 7.81 | 9.38 | 10.30 | 12.66 | 6.36 | 26.53 | 22.72 | 12.63 (-26.25) |
| QJL | 3.13 | N.A | | | | | | | | |
| KIVI-2 | 3.00 | 18.39 | 36.07 | 47.94 | 32.51 | 42.09 | 23.33 | 39.50 | 45.31 | 35.64 (-3.24) |
| PolarQuant33 | 3.25 | 19.09 | 35.60 | 49.47 | 32.16 | 43.47 | 23.02 | 35.77 | 44.16 | 35.34 (-3.54) |

Llama-2-7B-Chat (4K):

| Method | Bits | NtrvQA | Qasper | MF-en | 2Wiki | Hotpot | Musique | Lcc | RepoBench | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Bf16 | 16 | 18.95 | 21.14 | 37.70 | 30.64 | 27.81 | 6.94 | 58.30 | 52.17 | 31.71 |
| Int-4 | 4.25 | 18.24 | 21.79 | 37.56 | 29.80 | 26.24 | 8.83 | 57.95 | 52.70 | 31.64 (-0.07) |
| ZipCache-4 | 4.25 | 19.53 | 19.80 | 36.35 | 31.47 | 26.35 | 8.23 | 58.91 | 51.80 | 31.55 (-0.16) |
| KIVI-4 | 4.25 | 18.38 | 21.16 | 37.19 | 31.67 | 26.90 | 7.85 | 58.32 | 51.99 | 31.68 (-0.03) |
| PolarQuant44 | 4.25 | 18.40 | 21.37 | 35.05 | 30.18 | 27.92 | 8.59 | 58.82 | 51.95 | 31.54 (-0.17) |
| Int-3 | 3.25 | 16.51 | 21.41 | 36.59 | 29.34 | 27.59 | 9.74 | 57.75 | 51.42 | 31.29 (-0.42) |
| ZipCache-3 | 3.25 | 18.73 | 20.11 | 34.32 | 28.50 | 26.53 | 8.39 | 57.51 | 51.42 | 30.69 (-1.02) |
| QJL | 3.13 | 19.13 | 20.51 | 35.93 | 30.74 | 25.60 | 5.79 | 57.79 | 50.92 | 30.80 (-0.91) |
| KIVI-2 | 3.00 | 18.79 | 20.46 | 35.51 | 27.52 | 26.36 | 8.12 | 56.82 | 50.26 | 30.48 (-1.23) |
| PolarQuant33 | 3.25 | 19.75 | 18.26 | 35.47 | 31.15 | 26.60 | 7.68 | 58.26 | 52.41 | 31.20 (-0.51) |

Llama-3.1-8B-Instruct (128K):

| Method | Bits | NtrvQA | Qasper | MF-en | 2Wiki | Hotpot | Musique | Lcc | RepoBench | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Bf16 | 16 | 31.38 | 46.65 | 56.81 | 49.46 | 57.85 | 32.63 | 62.88 | 56.43 | 49.26 |
| Int-4 | 4.25 | 31.76 | 45.49 | 56.47 | 49.52 | 57.67 | 32.82 | 63.17 | 55.46 | 49.05 (-0.21) |
| ZipCache-4 | 4.25 | 32.26 | 45.97 | 56.77 | 49.50 | 58.67 | 33.03 | 63.41 | 55.97 | 49.45 (+0.19) |
| KIVI-4 | 4.25 | 31.23 | 47.15 | 57.14 | 49.14 | 58.05 | 32.67 | 63.05 | 56.45 | 49.36 (+0.10) |
| PolarQuant44 | 4.25 | 31.36 | 46.78 | 56.72 | 49.47 | 58.54 | 32.23 | 63.28 | 56.73 | 49.39 (+0.13) |
| Int-3 | 3.25 | 29.66 | 45.07 | 55.15 | 49.79 | 58.31 | 32.73 | 60.56 | 54.80 | 48.26 (-1.00) |
| ZipCache-3 | 3.25 | 31.98 | 44.70 | 55.61 | 49.16 | 58.33 | 31.53 | 61.93 | 54.19 | 48.43 (-0.83) |
| QJL | 3.13 | 32.41 | 44.75 | 56.18 | 48.50 | 57.34 | 32.07 | 61.66 | 55.99 | 48.61 (-0.65) |
| KIVI-2 | 3.00 | 31.90 | 45.39 | 54.96 | 49.88 | 58.08 | 32.25 | 62.03 | 54.93 | 48.68 (-0.58) |
| PolarQuant33 | 3.25 | 32.49 | 46.72 | 56.56 | 49.96 | 58.33 | 32.20 | 63.45 | 56.54 | 49.53 (+0.27) |

Paper's reading (p.6): token-wise methods collapse on Qwen, whose attention bias creates extreme channel outliers (footnote 6); KIVI-4 and PolarQuant keep the drop within 10%; on Llama-3.1 PolarQuant33 is the only 3-bit method above the unquantized score; averaged over all settings PolarQuant preserves performance best.

Checks [mine]:

- I recomputed every Avg. as the mean of the eight task columns. All 26 quantized rows that have scores and the two Llama Bf16 rows reproduce to within 0.005. The Qwen Bf16 row does not: its eight scores sum to 295.00, mean 36.88, while 38.88 is printed, and all Qwen differences are taken from 38.88. Either a task score or the average is misprinted. Against 36.88 the four channel-wise drops would be 0.35, 0.47, 1.24 and 1.54 instead of 2.35, 2.47, 3.24 and 3.54.
- Qwen Int-4 has Musique 32.82, above the unquantized 23.99, in a row where every other task collapses; the same value 32.82 is the Int-4 Musique score of Llama-3.1. Possibly a copy slip; the row's printed average is consistent with it.
- PolarQuant against KIVI over the six settings, from the printed differences: mean -1.05 against -1.22. PolarQuant is ahead in three (Llama-3.1 at 4 bits by 0.03, Llama-2 at 3 bits by 0.72, Llama-3.1 at 3 bits by 0.85) and behind in three (Qwen at 4 bits by 0.12, Llama-2 at 4 bits by 0.14, Qwen at 3 bits by 0.30). By class: at 4.25 bits KIVI-4 averages -0.76 and PolarQuant44 -0.84; in the 3-bit class KIVI-2 averages -1.68 and PolarQuant33 -1.26. The overall lead comes only from the 3-bit class on the two Llama models, where the opponent is a 2-bit code.
- PolarQuant44 is not the best 4.25-bit method on any model: KIVI-4 leads on Qwen and on Llama-2 (where PolarQuant44 is last of four), ZipCache-4 leads on Llama-3.1.
- On Llama-3.1 the order is PolarQuant33 (49.53) > PolarQuant44 (49.39) > Bf16 (49.26). Fewer bits scoring higher than more bits and than full precision puts the run-to-run noise of this average at a few tenths, which is the size of every gap among the channel-wise methods.

### Table 2 (p.7): 5-shot CoT GSM8K, accuracy (bits)

| Model | Bf16 | Int-4 | ZipCache-4 | KIVI-4 | PolarQuant44 |
|---|---|---|---|---|---|
| Llama-2-7B-Chat | 20.92 (16) | 19.79 (4.25) | 23.12 (4.25) | 21.61 (4.25) | 22.61 (4.25) |
| Llama-3.1-8B-Instruct | 78.85 (16) | 76.35 (4.25) | 78.70 (4.25) | 78.32 (4.25) | 78.77 (4.25) |

[mine] ZipCache-4 is best on Llama-2 and three of the four quantized rows beat the unquantized model there, so differences of one to two points are noise. On Llama-3.1 PolarQuant44 leads ZipCache-4 by 0.07. No 3-bit and no Qwen results are given for GSM8K.

### Table 3 (p.8): DeepSeek-R1-Distill reasoning models, exact match

| Model | Method | AIME24 | AIME25 | AIME avg | MATH | GPQA | Overall |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B | Bf16 | 36.67 | 23.33 | 30.00 | 85.20 | 39.90 | 51.70 |
| Qwen-1.5B | ZipCache-4 | N.A | | | | | |
| Qwen-1.5B | KIVI-4 | 20.00 | 23.33 | 21.67 | 80.40 | 33.84 | 45.30 (-6.40) |
| Qwen-1.5B | PolarQuant44 | 30.00 | 20.00 | 25.00 | 80.20 | 37.88 | 47.69 (-3.31) |
| Llama-8B | Bf16 | 50.00 | 36.67 | 43.33 | 91.20 | 51.52 | 62.01 |
| Llama-8B | ZipCache-4 | 43.33 | 43.33 | 43.33 | 91.60 | 48.48 | 61.13 (-0.88) |
| Llama-8B | KIVI-4 | 43.33 | 33.33 | 38.33 | 89.80 | 51.01 | 59.71 (-2.30) |
| Llama-8B | PolarQuant44 | 60.00 | 36.67 | 48.33 | 89.00 | 50.00 | 62.44 (+0.43) |

ZipCache on the Qwen model is omitted by the authors because it collapses (caption). The paper reads this table as a substantial improvement over the baselines (p.8).

Checks [mine]:

- Overall is the mean of AIME avg, MATH and GPQA; this reproduces every printed value to within 0.01.
- The printed difference for PolarQuant44 on the Qwen model is -3.31, but 51.70 - 47.69 = 4.01. The other four differences are consistent.
- All AIME entries are multiples of 3.33, which fits sets of 30 problems [FROM MEMORY: an AIME year has 30 problems]. Then 60.00 against 50.00 or 43.33 is 18 against 15 or 13 problems, and 30.00 against 20.00 is 9 against 6, from a single run.
- PolarQuant44 is the lowest quantized method on MATH for both models (80.20; 89.00) and below KIVI-4 on GPQA for the Llama model. Its lead on the Llama model comes from AIME24 (60.00 against 43.33 for both baselines), where it also beats the unquantized model by three problems; on AIME25 it is behind ZipCache-4.

### Table 4 (p.9): kernel latency, throughput and memory, Llama-3.1-8B-Instruct configuration

Query-key multiplication latency, batch size 8, header `Latency (s)`, time summed over 10K iterations (p.8). Parentheses are speedups against Fp16.

| Operation | 4K | 8K | 32K | 128K |
|---|---|---|---|---|
| Fp16 | 0.22 | 0.42 | 1.58 | 6.22 |
| KIVI-4 | 0.41 (0.54x) | 0.82 (0.51x) | 3.19 (0.50x) | N.A |
| PolarQuant44 | 0.24 (0.92x) | 0.42 (1.00x) | 1.49 (1.06x) | 5.79 (1.07x) |
| KIVI-2 | 0.32 (0.69x) | 0.61 (0.69x) | 2.35 (0.67x) | N.A |
| PolarQuant33 | 0.18 (1.22x) | 0.30 (1.40x) | 1.03 (1.53x) | 3.97 (1.57x) |

End-to-end generation, header `TP. (token/s) / Mem. (GB)`, columns are generation lengths with a 256-token input (p.9). Dagger rows add 2-bit value quantization.

| Configuration | 4K | 8K | 16K | 32K |
|---|---|---|---|---|
| Fp16 | 119.1 / 20.78 | 84.5 / 25.21 | 53.6 / 34.07 | 15.3 / 51.79 |
| KIVI-4 | 129.0 (1.09x) / 19.03 | 96.9 (1.15x) / 21.88 | 65.1 (1.21x) / 27.59 | 39.0 (2.54x) / 38.96 |
| PolarQuant44 | 138.8 (1.17x) / 19.04 | 108.5 (1.28x) / 21.90 | 75.9 (1.42x) / 27.61 | 46.8 (3.05x) / 39.06 |
| KIVI-2 | 133.2 (1.12x) / 18.89 | 99.9 (1.18x) / 21.55 | 67.7 (1.26x) / 26.91 | 40.5 (2.64x) / 37.62 |
| PolarQuant33 | 144.8 (1.22x) / 19.04 | 111.1 (1.31x) / 21.90 | 78.6 (1.46x) / 27.61 | 48.7 (3.18x) / 39.06 |
| KIVI-4 † | 129.0 (1.09x) / 17.08 | 115.8 (1.37x) / 17.99 | 90.8 (1.69x) / 19.92 | 30.13 (1.97x) / 23.60 |
| PolarQuant44 † | 144.1 (1.21x) / 17.06 | 128.0 (1.51x) / 17.97 | 111.6 (2.08x) / 19.81 | 46.86 (3.06x) / 23.46 |

Paper's reading (pp.8-9): kernel up to 2.7x faster than KIVI and 1.6x faster than the Fp16 Torch implementation; throughput up to 3.18x.

Checks [mine]:

- The printed speedups match the printed values to rounding (largest deviation 0.01).
- The 3.18x is PolarQuant33 at 32K against Fp16. In that column Fp16 falls from 53.6 to 15.3 token/s for one doubling of length, a 3.5x drop, where the earlier doublings cost 1.41x and 1.58x; KIVI-2 gets 2.64x in the same cell. The headline is mostly the Fp16 cliff at 51.79 GB, which the paper does not explain. Against KIVI at the same label, PolarQuant is 1.08x, 1.12x, 1.17x, 1.20x faster (44 against KIVI-4) and 1.09x, 1.11x, 1.16x, 1.20x (33 against KIVI-2) at 4K to 32K.
- Kernel latency at matched labels: KIVI-4 over PolarQuant44 is 1.71x, 1.95x, 2.14x; KIVI-2 over PolarQuant33 is 1.78x, 2.03x, 2.28x. The 2.7x in the text matches only the cross-bit pair KIVI-4 over PolarQuant33 at 8K (0.82/0.30 = 2.73), and that pair is 3.10 at 32K, so 2.7 is not a maximum of anything in Table 4. It may come from another batch size in Figure 3.
- PolarQuant44 is at parity with Fp16 in the kernel (0.92x to 1.07x). Only the 3-bit variant is clearly faster.
- PolarQuant33 and PolarQuant44 print identical memory in all four columns (19.04, 21.90, 27.61, 39.06), and PolarQuant33 uses more than KIVI-2 (39.06 against 37.62 at 32K). From Fp16 and KIVI-4 the slope at 32K is (51.79 - 38.96)/(16 - 4.25) = 1.09 GB per bit, which predicts 37.6 GB for KIVI-2 at 3.00 bits (printed 37.62) and 37.9 GB for a code stored at 3.25 bits. So the benchmarked PolarQuant33 occupies the 4.25-bit footprint; the 3.25 bits of Table 1 are an accounting figure that the measured memory does not show.
- KIVI-4 with value quantization is slower at 32K than without it (30.13 against 39.0) though faster at 8K and 16K. No repeats are reported.
- KIVI has no kernel latency at 128K (`N.A`) and no reason is given.

### Figures

- Figure 1 (p.2): (a) key magnitudes over channel and token for Llama-3.1-8B-Instruct layer 0 head 0, with a few high channels; (b) the paired dimensions as points in the plane, forming rings; (c) the cell layout for $r=2$, $t=3$. No values printed.
- Figure 2 (p.4): top, the two channels of a pair across tokens with a wide range; bottom, the norm of the pair with a narrow range. No values printed.
- Figure 3 (p.8): kernel latency against context length (4k to 128k) for batch sizes 1, 4 and 8; five curves (Fp16, KIVI4, KIVI2, PolarQuant44, PolarQuant33). The y-axis is labelled `Latency (ms)` with ticks to 1.6 (batch 1) and to 6 (batch 4 and 8). No values printed, none inferred.
- Figure 4 (p.15): the PyTorch listing discussed under Algorithm.

### Appendix results

Table 9 (App. D, p.17): LongBench average, Llama-3.1-8B-Instruct, KIVI quantizer with group size 128; (Kb, Vc) means b-bit keys and c-bit values.

| (K16, V16) | (K16, V4) | (K16, V2) | (K2, V16) |
|---|---|---|---|
| 49.26 | 49.54 | 49.30 | 47.73 |

Values tolerate 2 bits; keys at 2 bits lose 1.53. [mine] Table 1's KIVI-2 at $g=32$ scores 48.68, so finer groups recover about 0.95 of that loss at the price of 0.75 bits of parameters.

App. C (p.16), NTK RoPE scaling: Llama-2-7B-Chat extended from 4096 to 8192 tokens with dynamic RoPE updates; PolarQuant averages 32.44 on LongBench against 32.15 for Bf16. The $(r,t)$ setting is not printed, there is no per-task table and no baseline quantizer.

## Ablations and sensitivity

All on Llama-3.1-8B-Instruct, LongBench average.

**Group size (Table 5, p.9)**, score (bits):

| Method | g=32 | g=64 | g=128 | g=256 |
|---|---|---|---|---|
| KIVI-4 | 49.48 (5.00) | 49.47 (4.50) | 49.36 (4.25) | 49.52 (4.13) |
| PolarQuant44 | 49.50 (5.00) | 49.33 (4.50) | 49.39 (4.25) | 49.58 (4.13) |

No trend for either method; the spread is 0.16 for KIVI-4 and 0.25 for PolarQuant44, and $g=256$ is the best cell for both. The paper picks $g=128$ as a balance of accuracy and parameter overhead (p.9). [mine] By this table $g=256$ is at least as good and cheaper; the choice of 128 is not supported by it. Only the 4-bit setting is ablated.

**Bit split between radius and angle (Table 6, p.10):**

| Bits | Split | Score | Bits | Split | Score |
|---|---|---|---|---|---|
| 4.25 | (r5, t3) | 49.41 | 3.25 | (r4, t2) | 47.66 |
| 4.25 | (r4, t4) | 49.39 | 3.25 | (r3, t3) | 49.53 |
| 4.25 | (r3, t5) | 49.51 | 3.25 | (r2, t4) | 49.00 |

Paper's observations (p.10): the angle is the more sensitive part and fewer than 3 angle bits costs a lot; a balanced split works well. [mine] One configuration has fewer than 3 angle bits, so the first observation rests on a single cell (47.66, about the same as 2-bit KIVI keys at $g=128$ in Table 9, 47.73). Two radius bits cost 0.53 against the balanced split. At 4.25 bits the three splits lie within 0.12, with $(r3,t5)$ nominally best.

**RoPE configuration (p.9; App. B.2 and C, p.16):** the paper argues insensitivity to the RoPE base from the three models of Table 1 (bases 10,000, 500,000, 1,000,000) and to RoPE variants from the NTK experiment above. [mine] The three models differ in everything else as well, so this is not a controlled test of the base.

**With value quantization (Table 7, p.10)**, PolarQuant44, token-wise values as in KIVI:

| Value bits | NtrvQA | Qasper | MF-en | 2Wiki | Hotpot | Musique | Lcc | RepoBench | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 31.36 | 46.78 | 56.72 | 49.47 | 58.54 | 32.23 | 63.28 | 56.73 | 49.39 |
| 4 | 31.67 | 46.51 | 56.48 | 49.74 | 58.48 | 32.41 | 63.50 | 56.59 | 49.42 (+0.03) |
| 2 | 31.26 | 46.69 | 57.59 | 47.88 | 58.51 | 32.98 | 63.24 | 55.95 | 49.26 (-0.13) |

**With token eviction, SnapKV (Table 8, p.10):**

| Setting | NtrvQA | Qasper | MF-en | 2Wiki | Hotpot | Musique | Lcc | RepoBench | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Full KV | 31.36 | 46.78 | 56.72 | 49.47 | 58.54 | 32.23 | 63.28 | 56.73 | 49.39 |
| SnapKV: 4096 | 31.31 | 46.51 | 57.03 | 49.71 | 57.99 | 32.79 | 62.90 | 55.75 | 49.25 (-0.14) |
| with PolarQuant | 31.21 | 46.38 | 56.45 | 49.38 | 58.05 | 31.99 | 62.90 | 55.75 | 49.01 (-0.38) |
| SnapKV: 1024 | 31.51 | 43.45 | 56.14 | 49.61 | 57.78 | 32.01 | 62.45 | 56.00 | 48.62 (-0.77) |
| with PolarQuant | 31.27 | 42.61 | 55.18 | 48.60 | 57.49 | 31.12 | 61.54 | 54.57 | 47.80 (-1.59) |

[mine] The `Full KV` row is digit for digit the PolarQuant44 row of Table 1, not the Bf16 row (49.26), and all differences are taken from 49.39. Which PolarQuant setting is combined with SnapKV, and what 4096 and 1024 count, is not stated. Adding PolarQuant costs a further 0.24 at 4096 and 0.82 at 1024; at 1024 that is more than SnapKV's own loss (0.77), which the text describes as no significant degradation. Lcc and RepoBench are identical with and without PolarQuant at 4096.

**Key against value sensitivity:** Table 9 above.

## Limitations

### Stated by the authors

- Only decoder-only Transformers with RoPE are covered; other position encodings or attention mechanisms are an open question (App. E, p.17; also footnote 3, p.2).
- More recent backbones, with Qwen3 cited as the example, were not tried for lack of time and compute (App. E, p.17).
- Combination with mixed-precision KV quantization is left to future work (p.10).

### Mine

Unmatched or missing baselines:

1. **KVQuant is absent.** The method is motivated as keeping the benefit of pre-RoPE quantization without its decode overhead (p.2), yet no table contains KVQuant, a pre-RoPE channel-wise quantizer, or a measurement of the RoPE-recomputation overhead.
2. **The 3-bit comparison is not bit-matched.** KIVI-2 with $g=32$ is a 2-bit code plus 1 bit of parameters (3.00 bits); PolarQuant33 is a 3-bit code plus 0.25 (3.25 bits). A channel-wise 3-bit code at $g=128$ (3.25 bits) is the matched baseline and is missing; the reason given is that KIVI's official code has no 3-bit mode (p.16). All of PolarQuant's average lead over KIVI comes from this class.
3. **The ZipCache baseline is a token-wise key quantizer at uniform bits** (p.16). Its collapse on Qwen says token-wise key quantization fails there, which Int-N already shows.
4. **Fused kernel against unfused baselines.** PolarQuant runs in a custom Triton kernel; Fp16 is a Torch implementation (p.8) and KIVI is dequantize-then-multiply. No fused KIVI kernel is timed, so the kernel gain mixes the algorithm with the engineering.

Statistics:

5. No seeds, repeats or confidence intervals anywhere. The noise floor visible in the tables (lower-bit rows above higher-bit rows and above full precision in Tables 1, 2, 5, 9) is a few tenths on LongBench and one to two points on GSM8K, the same size as the gaps between channel-wise methods.
6. The reasoning result rests on AIME, one run, with a score granularity of 3.33 points per problem (30 problems per set, see the Table 3 checks).

Evaluation scope:

7. No perplexity, no key reconstruction error, no attention-logit error. This is the opposite of perplexity-only evaluation, but it leaves the central claim, that polar coordinates reduce quantization error (p.3), without any direct measurement. My ring calculation suggests the opposite at equal bits for fast-rotating pairs.
8. Eight LongBench datasets, QA and code only. No summarisation, retrieval, passkey or RULER-style test.
9. Figure 1 shows one layer and one head of one model. There is no statistic on how many pairs, layers or heads show the ring pattern, or on which RoPE frequencies carry the outliers.
10. Calibration and test leakage cannot occur: nothing is calibrated.

Overhead and efficiency reporting:

11. Hardware and throughput batch size are not stated, so Table 4 cannot be reproduced or normalised.
12. The 3.18x headline depends on the Fp16 throughput cliff at 32K; against KIVI at the same label the end-to-end gain is 1.08x to 1.20x in the rows without value quantization (my ratios from Table 4).
13. Measured memory for the 3-bit variant equals the 4-bit variant, so the 3.25-bit figure is not realised in the benchmarked implementation.
14. Bit counts exclude the full-precision buffer, whose length is not given (p.16); at short contexts the true average is higher.
15. A time breakdown is announced (p.6, p.8) but only total kernel latency and end-to-end throughput are reported; encode cost and table-build cost are not separated.
16. In the main tables only keys are compressed. [mine] With 16-bit values the cache averages (4.25+16)/2 = 10.1 bits per element, a 1.58x reduction of the KV cache; total memory at 32K falls from 51.79 to 39.06 GB (Table 4).

Claims the tables do not support, and internal inconsistencies:

17. Best overall preservation (p.6) holds by 0.17 points on a six-setting mean without variance, and not at 4.25 bits, where KIVI-4 is ahead on average.
18. Substantial improvement on reasoning models (p.8) rests mainly on AIME24, plus GPQA on the Qwen model, from a single run; PolarQuant is the worst quantized method on MATH in both models.
19. Qwen Bf16 average 38.88 against a column mean of 36.88 (Table 1); the printed -3.31 against a computed -4.01 (Table 3); `Full KV` in Table 8 being the PolarQuant44 row.
20. Table 4 gives latency in seconds summed over 10K iterations; Figure 3 labels the same benchmark in milliseconds with an axis that reaches 6 at batch size 8, where Table 4 prints 6.22 for Fp16 at 128K. The two unit labels do not fit together.
21. The 2.7x kernel speedup over KIVI is not the maximum of any pairing in Table 4.
22. The printed quantizer has wrong zero-points, a wrong symbol in the angle formula and an un-undone $\pi$ offset; the Figure 4 listing does not run with its stated shapes. The method has to be taken from the released code, not from the PDF.
23. The blanket $g=128$ statement (p.6) against KIVI-2 at $g=32$ (p.16); the choice of $g=128$ against Table 5, where $g=256$ is as good.
24. The angle-bit sensitivity claim rests on one configuration (Table 6).

## Relation to other work in this project

- **KVQuant (`KVQuant.md`).** The direct ancestor. That note records per-channel keys at 3 bits going from 7.05 to 6.23 perplexity when quantized before RoPE (its Table 10), and pre-RoPE being worse for per-token keys (its Table 20). PolarQuant claims to keep the pre-RoPE benefit without re-applying RoPE (p.2) but never compares against KVQuant or reports perplexity. [mine] By the isometry argument above, only the radial half of the benefit carries over; the angle still absorbs the position-dependent rotation. The KVQuant note also records its 4-bit key kernel as faster than fp16 (126.3 against 219.4 microseconds at 16K, its Tables 6 and 22, on an A6000); per that note's pseudocode the kernel applies RoPE after dequantization, though I have not re-checked that the timing includes it. PolarQuant's premise that pre-RoPE quantization carries a decode overhead is therefore asserted, not shown; the two papers' timings use different hardware and harnesses and cannot be compared directly. KVQuant also keeps the first token in fp16; PolarQuant has no attention-sink handling.
- **KIVI (`KIVI.md`).** Same skeleton: channel-wise scale and zero-point over groups of tokens, plus a full-precision residual window. PolarQuant keeps the grouping and its $32/g$ overhead and changes only the code inside a group, from two scalars per pair to a radius and an angle. The KIVI note records that $G=128$ hurt KIVI-2 on GSM8K for Llama-2-13B (20.77 / 21.00 / 17.29 for $G$ = 32 / 64 / 128, its Table 5). PolarQuant's Table 5 finds no group-size effect, but only at 4 bits and on LongBench; the 3-bit setting, where it would matter, is not ablated. The KIVI note's Llama-3-8B-Instruct LongBench averages (15 tasks: baseline 45.21, KIVI-2 44.37, KIVI-4 45.31) show the same pattern as here: 4-bit lossless, 2-bit codes losing under one point.
- **ZipCache (`ZipCacheKV.md`).** That note records ZipCache's layout as channel-wise for keys and channel-separable token-wise for values, with 4-bit or 2-bit tokens chosen by saliency. The baseline called ZipCache here applies the channel-separable token-wise quantizer to keys at one uniform bit-width (p.16). Its collapse on Qwen is therefore not evidence about ZipCache as published.
- **QJL (`QJL.md`).** The only baseline here that is not a min-max scalar quantizer. PolarQuant33 is ahead on both Llama models (31.20 against 30.80; 49.53 against 48.61) at 3.25 against 3.13 bits; there is no Qwen result. The QJL note observes that per-block constants should be counted in the bit budget; PolarQuant does count them (32/g) but excludes the full-precision buffer.
- **CommVQ (`CommVQ.md`).** Uses the same structural fact, RoPE as 2x2 rotations. CommVQ trains codebook entries of the form that commutes with those rotations, that is complex numbers, so decoding folds into the attention product, at 1 to 2 bits. [mine] PolarQuant codes the modulus and argument of the same complex number on a uniform grid with no training, at 3 to 4 bits. They are the learned and the data-free end of one idea, and both are limited to RoPE models.
- **Coupled Quantization (`CoupledQuantization.md`).** CQ-2c8b couples two contiguous channels under an 8-bit learned codebook on pre-RoPE keys. PolarQuant44 also spends 8 bits on two channels, but as a fixed 16-by-16 polar grid on RoPE pairs, post-RoPE and without calibration. The CQ note finds that coupling buys little at 4 bits and more as bits fall; PolarQuant's tables agree (parity with KIVI-4, gains only in the 3-bit class). No direct comparison exists.
- **KVTuner (`KVTuner.md`).** That note records Qwen2.5-7B-Instruct collapsing on GSM8K with per-token 4-bit keys and staying broken with the KIVI quantizer (0.1043). PolarQuant's Qwen evidence is the 1.5B model, where channel-wise quantization is already fine, so whether the polar code helps on the model where channel-wise KIVI-4 fails is untested. Both papers agree that keys are more sensitive than values (Table 9 here).
- **BF16Tradeoffs (`BF16Tradeoffs.md`).** That note records an AIME24 standard deviation of about 6.4 points for DeepSeek-R1-Distill-Llama-8B at BF16 under a 20-sample protocol. PolarQuant's AIME24 gaps on that model (60.00 against 50.00 and 43.33, that is 10.0 and 16.7 points) come from one run with no sampling protocol stated, so they are about 1.6 and 2.6 of those standard deviations [mine].
- **Rotation-based weight PTQ (`QuaRot.md`).** The paper lists QuaRot among mixed-precision methods to combine with (p.10). The project notes (`QJL.md`) describe QuaRot's cache handling as a head-wise Hadamard rotation of keys and queries after RoPE, followed by a scalar quantizer. [mine] That rotation mixes all channels of a head and destroys the pair structure this method needs, so the two answers to key outliers are alternatives, not layers.

What this paper adds to the set: the polar view of a RoPE pair, a quantizer whose radius code is invariant to RoPE, and a table-based query-key product that needs no RoPE at decode time and no calibration. What it contradicts: nothing by measurement. Its implicit claim that a post-RoPE code can stand in for pre-RoPE quantization is not tested against KVQuant, and its efficiency premise sits uneasily with the timings recorded in the KVQuant note.

## Open questions and research hooks

1. **Measure the error.** For each layer and head, compute key reconstruction error and attention-logit error for a channel-wise $b$-bit code (post- and pre-RoPE) and for PolarQuant at equal bits. Prediction from the ring model: on pairs with $g\phi_j\ge2\pi$ the polar code is about 2x worse in RMS at $(4,4)$ and matches at $(3,5)$.
2. **Matched 3-bit baseline.** Run channel-wise 3-bit keys at $g=128$ (3.25 bits) and KVQuant at 3 bits against PolarQuant33 on the Table 1 models.
3. **Angle bits by frequency.** Give fast-rotating pairs more angle bits and slow pairs fewer, or let the number of angle levels grow with the radius ring so that arc length per cell is constant. Test against uniform $(r,t)$ at equal average bits.
4. **Circular range for the angle.** Replace min-max over $[0,2\pi)$ by the shortest arc that contains the group's angles. Count how many (group, pair) cells have range above $\pi$ before and after, and the change in logit error.
5. **Pre-RoPE angle with a modular table.** Quantize the pre-RoPE angle on a global grid of $2^T$ levels and round $n\phi_j$ to the same grid, so the post-RoPE angle index is an integer sum modulo $2^T$ and one table of $2^T$ entries per pair serves all positions. Does this recover the pre-RoPE benefit for the angle without recomputing RoPE?
6. **Non-uniform radius levels.** The radius is non-negative and skewed on outlier pairs; test logarithmic or k-means radius levels at $r=2$ and $r=3$, where Table 6 shows a loss of 0.53 at $r=2$.
7. **Where are the outlier pairs?** Histogram outlier magnitude against RoPE pair index for the three models. If outliers sit on slow pairs the angle range is narrow and the method is at its best; if on fast pairs the tangential error dominates.
8. **Qwen2.5-7B.** The KVTuner note reports channel-wise KIVI-4 failing there. Does the polar code survive?
9. **Kernel attribution.** Time a fused Triton dequantize-and-multiply kernel for KIVI on the same hardware; separate table-build, gather and encode time; pack 6-bit codes and re-measure memory for the 3-bit variant.
10. **Harder tasks and variance.** RULER or passkey retrieval, LongBench summarisation, and AIME with repeated sampling, to see whether any gap survives noise.
11. **Models without RoPE.** With no natural pairing, choose pairs by channel correlation or learn them, and test whether the radius of such pairs is still stable.
12. **Stacking.** Weight quantization (4-bit weights) plus PolarQuant keys plus 2-bit values: do the errors add, as the KVQuant note records for its own combination?

## Reproducibility

- **Code**: https://github.com/ericshwu/PolarQuant (p.1). The PDF defers implementation detail to it three times (p.6, p.15, p.16). Not inspected here.
- **Given**: models and their context lengths and RoPE bases (p.16); $g=128$ (p.6); $(r,t)$ settings (Tables 1, 6); baseline definitions and bit accounting (p.16); benchmark names; kernel benchmark as 10K iterations at batch sizes 1, 4, 8 (p.8); throughput protocol with 256 input tokens and 4K to 32K generated tokens (p.9); Lighteval with default generation configuration for reasoning models (p.16); KIVI-2 at $g=32$ (p.16); HuggingFace Transformers as the common codebase (p.6).
- **Missing**: hardware and software versions; seeds and number of runs; the residual or buffer length for every method; how and when groups are encoded during prefill and generation; the treatment of the $\pi$ offset and of zero-range groups; LongBench metrics, truncation lengths and prompts; GSM8K prompt and decoding settings; MATH and GPQA subsets; throughput batch size; the $(r,t)$ setting in Table 8 and App. C; the meaning of the SnapKV numbers 4096 and 1024; the reason for `N.A` in KIVI's 128K latency; the Triton kernel itself; any quantization-time or encode-time measurement.
- **Runtime**: only Table 4 and Figure 3. No quantization-time cost is reported; there is no offline stage.
- **Faithful re-implementation needs the repository**, because the printed formulas contain the errors listed under Mathematics and the printed listing does not run with its stated shapes.
