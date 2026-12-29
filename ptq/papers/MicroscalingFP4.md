# Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization

- **PDF**: `ptq/inbox/pdf/MicroscalingFP4.pdf`. The title printed on p.1 is the one above; it matches the paper named in the task.
- **Authors (p.1)**: Vage Egiazarian\*, Andrei Panferov\*, Denis Kuznedelev\*, Shubhra Pandit, Alexandre Marques, Mark Kurtz, Saleh Ashkboos, Torsten Hoefler, Roberto L. Castro\*, Eldar Kurtić, Dan Alistarh† (\* equal contributions; † correspondence, dan.alistarh@ist.ac.at)
- **Affiliations (p.1)**: Institute of Science and Technology Austria (Egiazarian, Panferov); Yandex Research (Kuznedelev); Red Hat AI (Pandit, Marques, Kurtz); ETH Zürich (Ashkboos, Hoefler); Institute of Science and Technology Austria & Red Hat AI (Castro, Kurtić, Alistarh)
- **Venue (p.1, running header on every page)**: conference paper at ICLR 2026
- **arXiv stamp (p.1 margin)**: arXiv:2509.23202v3 [cs.LG], 3 Mar 2026
- **Code (p.11, Reproducibility Statement)**: the statement points to an FP-Quant repository (quantization and evaluation), a QuTLASS implementation (kernels) and a Hugging Face collection of MR-GPTQ models, as hyperlinks with no printed URLs. The link targets stored in the PDF are https://github.com/IST-DASLab/FP-Quant, https://github.com/IST-DASLab/qutlass and https://huggingface.co/collections/ISTA-DASLab/mr-gptq-68dcde4b1e4b572ded89dbf3. I read these from the PDF's link annotations, not from printed text, and paired each with its anchor by name.

## Read coverage

- 35 pages, all read in full, from the page-marked text and from the rendered three-page PDF chunks (all twelve chunks opened): main text pp.1-10, reproducibility statement and acknowledgments p.11, references pp.11-15, Appendices A-K pp.16-35.
- Tables 1-14, Eq. 1-4 of App. H, all lemmas and the printed cell values of the heat-maps in Fig. 13a/b (repeated as Fig. 15/16) were checked on the rendered pages. Tables 1-10, 13-14 and the heat-map numbers below were generated mechanically from the text dump (no retyping) and compared with the rendered pages; Tables 11-12 were typed and then checked against the dump.
- Not recoverable (no printed values): Fig. 2 histograms (only the four kurtosis values are printed), Fig. 3 and Fig. 10 (MSE curves, axis ticks only), Fig. 4, Fig. 5, 6, 11, 12 (throughput and speedup curves and bars), Fig. 7 (bars), Fig. 8-9 (per-layer scale-format curves), the box plots in Fig. 13c/d, 14, 17. For these I use only captions and prose.
- The right panel of Fig. 11 is absent from the text extraction and was seen only on the rendered page.
- There is no proof of Lemma 2 anywhere in the PDF.
- Paper prose is paraphrased throughout; numbers, labels and formulas are as printed. Passages marked my arithmetic, my derivation, my check or mine are things I computed or inferred and are not in the paper. [FROM MEMORY] appears once, in the section on related notes.

## Core problem

NVIDIA Blackwell GPUs multiply matrices natively in two 4-bit microscaling block floating-point formats (p.2): MXFP4 (32 FP4 elements share one 8-bit power-of-two scale, 4.25 bits per element) and NVFP4 (16 FP4 elements share one 8-bit E4M3 scale, plus a per-tensor FP32 scale, 4.5 bits per element). AMD GPUs are expected to support MXFP4 (p.2). Vendors claim these formats are more accurate than INT4 (p.2), but W4A4 PTQ accuracy of LLMs in them had not been measured.

What fails (abstract p.1, p.2, Table 1 p.9):

1. Methods built for integer grids and large groups do not transfer. On NVFP4, QuaRot and SpinQuant end up below plain round-to-nearest, and a Hadamard rotation makes RTN worse. The paper's explanation is that with 16-element groups absmax scaling already isolates outliers, and Gaussianised data suits the FP4 grid less well than native heavy-tailed data at that group size.
2. MXFP4 loses about 10% relative accuracy (p.2; in Table 1, Llama-3.1-8B-Instruct, RTN recovers 87.83%), attributed to rounding the group scale to a power of two (abstract).

Claimed fix: **MR-GPTQ** (Micro-Rotated GPTQ, pp.7-8). GPTQ is run on weights rotated by a block-diagonal Hadamard whose block size equals the format's group size, with MSE-fitted scales and a static activation ordering that leaves the runtime layout untouched. Rotated activations are produced online by a fused rotate-and-quantize kernel (QuTLASS), so the rotation costs almost nothing at inference. A separate re-fit of the MXFP4 scale grid (App. H) is proposed as a format change.

The authors' own verdict, in the abstract (p.1): "FP4 is not an automatic upgrade over INT4".

## Mathematics

### 1. Formats (Sec. 2, pp.2-3; Fig. 1 p.3)

A microscaling block floating-point (MFP) format is a triple $(G, E, S)$: group size, element representation, scale representation (p.2). ExMy means x exponent bits and y mantissa bits. FP4 is E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit, giving 7 positive values $\{0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0\}$ plus zero and the negatives (p.3).

- MXFP4 $= (G{=}32,\ E{=}\mathrm{FP4},\ S{=}\mathrm{E8M0})$: scale is a power of two; 4.25 bits per element (pp.2-3).
- NVFP4 $= (G{=}16,\ E{=}\mathrm{FP4},\ S{=}\mathrm{E4M3})$, plus one FP32 (E8M23) scale per tensor (Fig. 1); 4.5 bits per element (pp.2-3).
- Hypothetical NVINT4 and MXINT4 (App. D, p.23): same $G$ and $S$, with a symmetric 15-level integer element grid $\{-7,\dots,+7\}$, sized to match FP4's level count.

My arithmetic for the bit counts, stated without derivation in the paper: $4 + 8/32 = 4.25$ and $4 + 8/16 = 4.5$. The INT4 baseline of Table 1 uses group size 32 with FP16 scales (p.8), $4 + 16/32 = 4.5$, which is why the paper says it matches NVFP4's average bit-width.

NVFP4 reconstruction with tensor scale $s_T$ and group scale $s_G$ (p.7):

$$\hat X_i = s_T\, s_G\; Q\!\left(\frac{X_i}{s_T\, s_G}\right)$$

### 2. Error model (Sec. 3, pp.4-5)

**Definition 1 (p.4).** Native weights and activations: $W\sim\mathrm{Laplace}(0,b)$, $f_W(w)=\frac{1}{2b}e^{-|w|/b}$, $\mathrm{Var}(W)=2b^2$; unit variance, so $b=1/\sqrt2$. $Z=|W|\sim\mathrm{Exp}(\lambda)$ with $\lambda=1/b=\sqrt2$, $f_Z(z)=\lambda e^{-\lambda z}$, $F_Z(z)=1-e^{-\lambda z}$. Hadamard-rotated tensors: $V\sim\mathcal N(0,1)$, $|V|$ half-normal with $f_Z(z)=\sqrt{2/\pi}\,e^{-z^2/2}$, $F_Z(z)=\mathrm{erf}(z/\sqrt2)$.

Empirical support is Fig. 2 (p.4), Llama-3.1-8B-Instruct, with printed kurtosis: native activations 8.75, rotated activations 0.02, native weights 1.47, rotated weights 0.05. If these are excess kurtosis (the rotated values near 0 suggest so), a Laplace has 3: weights are lighter-tailed than the model and activations heavier (mine).

**Quantization model (p.4).** i.i.d. blocks $X=(X_1,\dots,X_G)$, $G\ge2$, $\mathrm{Var}(X_i)=1$, $Z_i=|X_i|$. Grid $\mathcal Q$ finite, symmetric around 0, containing 0 and 1; $\mathcal Q^+=\mathcal Q\cap[0,1]$, $q_{\min}=\min(\mathcal Q^+\setminus\{0\})$. (The paper prints $\mathcal Q\subset[0,1]$, which cannot be symmetric around 0; the intended set lies in $[-1,1]$.) RTN, ties have probability 0. The scale itself is not quantized in the analysis; that assumption is removed only numerically, in Sec. 3.2.

**Definition 2 (p.4).** $s:=\max_{1\le i\le G}|X_i|$, $U_i:=X_i/s\in[-1,1]$, $\hat U_i:=\mathrm{RTN}_{\mathcal Q}(U_i)$, $\hat X_i:=s\,\hat U_i$.

**Definition 3 (p.4).** Per-element $\mathrm{MSE}(G):=\mathbb E[(X_1-\hat X_1)^2]$. Top-element $\mathrm{MSE}_{top}(G):=\mathbb E[(X_{I_\star}-\hat X_{I_\star})^2]$ with $I_\star=\arg\max_i|X_i|$.

**Remark 1 (p.4).** Dead-zone half-width $\delta:=q_{\min}/2$: if $|U_i|<\delta$ then $\hat U_i=0$.

My derivation of constants the paper leaves implicit: E2M1 divided by its largest value 6 gives $\mathcal Q^+=\{0,\tfrac1{12},\tfrac16,\tfrac14,\tfrac13,\tfrac12,\tfrac23,1\}$, so $q_{\min}=1/12$ and $\delta=1/24\approx0.042$. The 15-level INT4 grid of App. D gives $q_{\min}=1/7$, $\delta=1/14\approx0.071$.

**Lemma 1, top-element MSE (pp.4-5; proof App. E, pp.23-24).** Take $x\in\mathbb R^G$ i.i.d. $\mathcal N(0,1)$, apply a Hadamard rotation, quantize in the rotated domain ($y\to\hat y$), reconstruct $\hat x=\frac{1}{\sqrt G}H^\top\hat y$. With $\varepsilon_y=\hat y-y$ and $\varepsilon_x=\hat x-x=\frac1{\sqrt G}H^\top\varepsilon_y$:

$$\mathrm{MSE}_{top}(G)=\mathbb E\big[(\varepsilon_x)^2_{I_\star}\big]=\frac1G\,\mathbb E\|\varepsilon_y\|_2^2=\mathrm{MSE}(G).$$

Proof steps (p.24): (i) $U=H/\sqrt G$ is orthogonal, so $\|\varepsilon_x\|_2=\|\varepsilon_y\|_2$, which is the second equality; (ii) the proof invokes, as a standard assumption of quantization analysis, that $\varepsilon_y$ is statistically independent of the signal $y$, hence $\varepsilon_x$ is independent of $x$ and of $I_\star$; (iii) $P(I_\star=i)=1/G$ by symmetry; (iv) total expectation gives $\mathrm{MSE}_{top}=\sum_i\mathbb E[(\varepsilon_x)_i^2]\cdot\frac1G=\frac1G\mathbb E\|\varepsilon_x\|_2^2$. Step (ii) is assumed, not derived: with absmax scaling $\varepsilon_y$ is a deterministic function of $y$.

**Remark 2, outlier preservation (p.5).** Without rotation $\mathrm{MSE}_{top}(G)=0$, because absmax scaling maps the top element to $\pm1\in\mathcal Q$. This holds for an unquantized scale; the quantized scale is handled in Sec. 3.2.

**Asymptotics (p.5).** For any fixed grid with $\delta>0$ and both models, $\lim_{G\to\infty}\mathrm{MSE}(G)=\mathrm{Var}(X_1)=1$: the block maximum $M$ diverges, $|U_1|=|X_1|/M\to0$ in probability, and the dominant part of the error becomes $\mathbb E[X_1^2\mathbf 1\{|U_1|<\delta\}]\to1$. The preserved mass is defined as

$$\mathcal R(G):=1-\mathrm{MSE}(G)=\mathbb E\big[X_1^2\,\mathbf 1\{|U_1|\ge\delta\}\big].$$

As printed. The second equality drops the rounding error of elements that survive the dead zone, so it is an approximation (mine).

**Lemma 2, rates (p.5).** For $\delta=q_{\min}/2\in(0,\tfrac12)$:

$$\mathcal R_L(G)=\Theta\big((\log G)^2\,G^{-\delta}\big)\ \text{(Laplace)},\qquad \mathcal R_N(G)=\Theta\big(\sqrt{\log G}\;G^{-\delta^2}\big)\ \text{(Normal)}.$$

The paper attributes this to a calculation it does not show; there is no proof in the main text or in App. E.

My derivation, to leading order, treating $M$ as independent of $X_1$ and replacing it by its typical value:

- Laplace. For a threshold $t$, $\mathbb E[Z^2\mathbf 1\{Z\ge t\}]=\int_t^\infty z^2\lambda e^{-\lambda z}\,dz=e^{-\lambda t}\big(t^2+\tfrac{2t}{\lambda}+\tfrac{2}{\lambda^2}\big)$. The maximum of $G$ exponentials is $M=(\ln G+\Gamma)/\lambda$ with $\Gamma$ asymptotically Gumbel. Setting $t=\delta M$ gives $e^{-\lambda t}=G^{-\delta}e^{-\delta\Gamma}$, so $\mathcal R_L(G)\approx\frac{G^{-\delta}}{\lambda^2}\,\mathbb E\big[e^{-\delta\Gamma}\big(\delta^2(\ln G+\Gamma)^2+2\delta(\ln G+\Gamma)+2\big)\big]=\Theta\big((\log G)^2G^{-\delta}\big)$.
- Normal. $\mathbb E[Z^2\mathbf 1\{Z\ge t\}]=2\big(t\varphi(t)+1-\Phi(t)\big)\approx2t\varphi(t)$ for large $t$. With $M\approx\sqrt{2\ln G}$, $t=\delta\sqrt{2\ln G}$ and $\varphi(t)=G^{-\delta^2}/\sqrt{2\pi}$: $\mathcal R_N(G)\approx\frac{2\delta}{\sqrt\pi}\sqrt{\ln G}\;G^{-\delta^2}$. Using the second-order form $M^2\approx2\ln G-\ln\ln G-\ln\pi$ multiplies this by $(\pi\ln G)^{\delta^2/2}$; that does not affect the argument, but I cannot check it against the authors' calculation.

**Discussion (p.5).** Since $0<\delta^2<\delta<1$, the paper argues that for small $G$ the Laplace MSE is the lower of the two, while for large enough $G$ the Normal rate dominates and $\mathrm{MSE}_N(G)<\mathrm{MSE}_L(G)$. Predicted crossover: transforms hurt at small group sizes and help at larger ones.

Regime caveat (my arithmetic). With $\delta=1/24$ the $(\ln G)^2$ term of the Laplace bracket exceeds the other two only when $\delta\ln G>1+\sqrt3$, i.e. $G\gtrsim e^{65}$, and the Normal tail approximation needs $\delta\sqrt{2\ln G}\gtrsim1$, i.e. $\ln G\gtrsim288$. So the $\Theta$ rates describe a limit far from $G=16$ or 32, and the small-$G$ half of the crossover claim is a heuristic reading of the polylog factors, not a consequence of the lemma. The crossover itself does appear in the model at practical $G$; see my numerical check in subsection 4.

### 3. Relative metrics and the quantized scale (Sec. 3.2, pp.5-6; App. E, pp.24-25)

**Definition 4 (p.5).** With $I_\star$ the top group element:

$$\mathrm{MSE}^{rel}(G):=\mathbb E\!\left[\frac{\sum_{i=1}^G(X_i-\hat X_i)^2}{\sum_{i=1}^GX_i^2}\right],\qquad \mathrm{MSE}^{rel}_{top}(G):=\mathbb E\!\left[\frac{(X_{I_\star}-\hat X_{I_\star})^2}{X_{I_\star}^2}\right].$$

Motivation: real tensors are not unit variance and absolute errors are dominated by high-variance groups (p.5). The paper cites Malinovskii et al. [39] for a linear dependence between $\mathrm{MSE}^{rel}$ and end-to-end accuracy decline (p.5).

**Lemma 3, outliers MAPE (p.24).** Let $\mathcal X$ be a mixture of $\mathcal X_{base}$ and $\mathcal X_{outliers}$ with portions $1-p$ and $p$ such that (1) $\min(|\mathcal X_{outliers}|)>\max(|\mathcal X_{base}|)$; (2) $\mathrm{MSE}^{rel}_{top}(X\sim\mathcal X\mid X_{I_\star}\sim\mathcal X_{outliers})=\mathrm{MSE}^{rel}_{top}(X\sim\mathcal X\mid X_{I_\star}\sim\mathcal X_{base})$; (3) $p\cdot G\ll\mathrm{MSE}^{rel}_{top}(\mathcal X)$. Then, up to $O(pG)$,

$$\mathbb E_{X\sim\mathcal X}\!\left[\frac{\sum_{i=1}^G\lambda_{X_i\sim\mathcal X_{outliers}}\cdot\frac{(X_i-\hat X_i)^2}{X_i^2}}{\sum_{i=1}^G\lambda_{X_i\sim\mathcal X_{outliers}}}\right]\approx\mathrm{MSE}^{rel}_{top}(X\sim\mathcal X).$$

$\lambda$ is not defined; from the proof it is the indicator that $X_i$ was drawn from the outlier component. Proof (p.25): condition on $X_{I_\star}\sim\mathcal X_{outliers}$, split off the top element, bound the remaining outlier terms by $O(pG)$, then apply Assumption 2. The paper's justification of the assumptions (p.25): (1) holds for outliers defined by an absolute threshold; (2) holds for floating-point quantization because relative accuracy is constant; (3) holds because outliers are typically about 0.1% of elements (citing [12]).

My remark on Assumption 3. With $p=0.1\%$ and $G=16$ or 32, $pG=0.016$ or $0.032$. My evaluation of Lemma 4's leading term below gives $\mathrm{MSE}^{rel}_{top}\approx0.010$ when the top value is limited by E2M1 and $\approx0.00065$ when it is limited by E4M3, and the bottom row of Fig. 3 is drawn on an axis whose printed ticks are 0.000 and 0.005. So $pG$ is not small against $\mathrm{MSE}^{rel}_{top}$ for the paper's own $p$ and $G$. The proof's structure actually yields a relative correction of order $pG$ (a second outlier lands in the group with probability about $pG$ and perturbs a quantity of size $\mathrm{MSE}^{rel}$), which is all that is needed; the additive $O(pG)$ and Assumption 3 look mis-stated.

**Lemma 4, consistency of $\mathrm{MSE}^{rel}_{top}$ for smooth distributions (p.25).** Let $Q$ be power-of-two translation invariant, $Q(x\cdot2^k)=2^k\,Q(x)$ for all $x\in\mathbb R_+$, $k\in\mathbb Z$. Assume (1) $\mathrm{supp}\,\mathcal X\subset[2^a,2^b]$ for integers $a<b$; (2) $|f_{\mathcal X}(x)-f_{\mathcal X}(y)|\le\alpha$ for all $x\in\mathrm{supp}\,\mathcal X$, $y\in[x/\sqrt2,\,x\sqrt2]$; (3) $\frac{(x-Q(x))^2}{x^2}\le\mathrm{MSE}^{rel}_{\max}$. Then

$$\mathbb E_{x\sim\mathcal X}\!\left[\frac{(x-Q(x))^2}{x^2}\right]=\int_1^2\frac{(x-Q(x))^2}{x^2}\,dx+O\big((2^b-2^a)\,\mathrm{MSE}^{rel}_{\max}\cdot\alpha\big).$$

Proof (p.25): split the expectation over dyadic intervals $[2^i,2^{i+1}]$ and write $f_{\mathcal X}(x)=f_{\mathcal X}(2^i)+(f_{\mathcal X}(x)-f_{\mathcal X}(2^i))$. The first part gives $\int_1^2\frac{(x-Q(x))^2}{x^2}dx\cdot\sum_{i=a}^{b-1}2^if_{\mathcal X}(2^i)$; the second is bounded by $(2^b-2^a)\,\mathrm{MSE}^{rel}_{\max}\,O(\alpha)$; replacing $\sum_i2^if_{\mathcal X}(2^i)$ by $\int f_{\mathcal X}=1$ is said to cost a further $O(\alpha)$.

Step filled in (mine): with $g(x)=(x-Q(x))^2/x^2$ and $g(2^iu)=g(u)$, the substitution $x=2^iu$ gives $\int_{2^i}^{2^{i+1}}g(x)\,dx=2^i\int_1^2g(u)\,du$.

My remark. The error term is small only if $\alpha(2^b-2^a)\ll1$. A density that integrates to 1 over a support of length at most $2^b-2^a$ has typical height about $1/(2^b-2^a)$, so the condition says the density changes by much less than its own height across every octave: close to uniform in linear scale. A log-uniform density ($f\propto1/x$) already violates it. The paper's only support for Assumption 2 is that the scale distributions plotted in Fig. 4 look smooth (p.25).

My evaluation of the leading term for a binary floating grid with $M$ mantissa bits (levels $1+j\,2^{-M}$ on $[1,2]$), by numerical integration: $M=0$: 0.0383; $M=1$: 0.0102; $M=2$: 0.0026; $M=3$: 0.00065. Each extra mantissa bit divides it by about 4. The $M=0$ value checks by hand: $\int_1^{1.5}\frac{(x-1)^2}{x^2}dx+\int_{1.5}^2\frac{(2-x)^2}{x^2}dx=0.0224+0.0159$.

**What the quantized scale does (p.6).** Fig. 4 (p.5) is cited as showing that E4M3's dynamic range covers the observed shared scales of weights and activations (Llama 1B, 3B, 8B). When scales fall inside the range of $S$ they are normal floats with relative error (a) bounded by $2^{-M}$ and (b) invariant to power-of-two shifts, so for absmax without rotation $\mathrm{MSE}^{rel}_{top}$ depends neither on scale magnitude nor on $G$ (Lemma 4). Three observations:

1. MXFP4: E8M0 is coarser than E2M1, so the top value inherits E2M1's relative error, regardless of $G$.
2. NVFP4: E4M3 is finer than E2M1, so the top value is in effect stored at E4M3 precision, regardless of $G$.
3. With a Hadamard transform the top element's error is spread over the group (Lemma 1): better than pure E2M1, worse than pure E4M3. For heavy tails $X^2_{I_\star}$ grows faster than $\mathrm{MSE}(G)$, so the relative top error falls with $G$, but not enough to beat E4M3 at practical group sizes.

Mechanism made explicit (mine). With absmax, $X_{I_\star}=\pm s$ and $\hat X_{I_\star}=\pm\hat s\,Q_E(s/\hat s)$. For NVFP4, $s/\hat s$ is within a few percent of 1 and rounds to the top level, so $\hat X_{I_\star}=\pm\hat s$ and the relative error is the E4M3 rounding error of $s$ ($M=3$: about 0.00065). For MXFP4, $\hat s$ is a power of two and $\hat s\,Q_{\mathrm{E2M1}}(s/\hat s)$ is $s$ rounded to a one-mantissa-bit float ($M=1$: about 0.010), about 16 times larger.

Summary given by the paper (p.6): MXFP4 has higher RTN MSE and worse outlier preservation but lower memory and compute cost, and should benefit from Hadamard normalisation; NVFP4 has lower MSE from the smaller group and from top-value preservation, and may not benefit from normalising transforms.

### 4. My numerical check of the Sec. 3.1 model (not in the paper)

Monte Carlo of exactly Definitions 1-3 (unit-variance Laplace blocks, unquantized absmax scale, RTN), 3.2M elements per cell, means of four seeds that agree to within 0.0001. Rotated means the Laplace block multiplied by a normalised $G\times G$ Hadamard matrix, quantized, and rotated back. Values are $\mathrm{MSE}(G)$; the dead-zone share is from one seed.

| G | FP4 grid, native | FP4 grid, rotated | dead-zone share of FP4 native MSE | INT4 grid, native | INT4 grid, rotated |
|---|---|---|---|---|---|
| 8 | 0.0060 | 0.0075 | 5.5% | 0.0066 | 0.0047 |
| 16 | 0.0083 | 0.0091 | 6.8% | 0.0102 | 0.0067 |
| 32 | 0.0105 | 0.0103 | 8.5% | 0.0147 | 0.0089 |
| 64 | 0.0126 | 0.0112 | 10.6% | 0.0198 | 0.0112 |
| 128 | 0.0146 | 0.0118 | 12.8% | 0.0257 | 0.0134 |

What this shows:

- The predicted crossover is real in the model and sits between $G=16$ and $G=32$ for the FP4 grid: rotation costs 9% at $G=16$ and gains about 2.5% at $G=32$. That matches the paper's finding that rotation hurts NVFP4 and helps MXFP4 under RTN.
- For the INT4 grid rotation helps at every $G$ tested (34% lower at $G=16$), which matches the paper's NVINT4 result (App. D, p.23). At $G=16$ the ordering is rotated INT4 < native FP4 < rotated FP4 < native INT4, i.e. micro-rotated NVINT4 is best, as the paper concludes.
- The dead-zone term $\mathbb E[X^2\mathbf 1\{|U|<\delta\}]$, the only thing Lemma 2 tracks, is 5 to 13% of the native error and 2 to 4% of the Normal-model error at these $G$. The rest is in-range rounding error. In-range error favours the Laplace input up to $G=32$ and the Normal input beyond; the dead-zone term always favours Normal. Both contribute to the crossover.
- After rotation, the error on the original top coordinate is 1% to 12% above the per-element MSE for $G=8$ to 128 (0.0093 vs 0.0091 at $G=16$) on the FP4 grid, and equal within noise on the INT4 grid. Lemma 1's independence assumption is therefore approximate for heavy-tailed inputs on a non-uniform grid. The relative top-element error after rotation is 0.0017 at $G=16$ and 0.0014 at $G=32$, between the E4M3-limited 0.00065 and the E2M1-limited 0.010, consistent with observation 3 above.

### 5. GPTQ and the MR-GPTQ ingredients (Sec. 4, pp.6-7)

GPTQ objective for a layer with weights $W$ and calibration inputs $X$ (p.6):

$$\min_{\hat W}\ \|X\hat W-XW\|_2^2,$$

solved column by column on a fixed grid with OBQ-style error feedback. Complexity $O(d_{row}\cdot d_{col}^3)$ for OBQ versus $O(\max\{d_{row}\cdot d_{col}^2,\ d_{col}^3\})$ for GPTQ, for a $d_{row}\times d_{col}$ weight (pp.6-7).

Ingredient 1, MSE-optimised grid (p.7), solved per tensor over its $k$ groups by alternating optimisation over block scales and the tensor scale:

$$\min_{s_T,\,s_{G_1},\dots,s_{G_k}}\ \sum_i\big\|\hat X_i-X_i\big\|_2^2,\qquad \hat X_i=s_T\,s_G\,Q\!\left(\frac{X_i}{s_T s_G}\right).$$

Ingredient 3, fused online rotation (p.7), with $H_k$ a block-diagonal Hadamard transform with $k\times k$ blocks, $k$ a power of two:

$$Q(WH_k)\;Q(XH_k)^\top.$$

My derivation of why this is function-preserving before quantization: for a normalised Hadamard block, $H_kH_k^\top=I$, so $(WH_k)(XH_k)^\top=WH_kH_k^\top X^\top=WX^\top$. The GPTQ Hessian in the rotated basis is $H_k^\top X^\top XH_k=(XH_k)^\top(XH_k)$, i.e. it must be accumulated from rotated inputs (the paper does not say this, nor whether quantized or full-precision rotated inputs are used). When $k=G$ the rotation mixes only elements inside one quantization group, so it preserves each group's $\ell_2$ norm and changes only its shape and maximum; when $k>G$ (the `Had128` rows) it mixes across groups.

Notation mismatch in the paper: the GPTQ objective puts $X$ on the left ($X\hat W$), the rotation identity puts $W$ on the left ($WX^\top$).

### 6. MXFP scale fitting, MXFP4† (App. H, p.27)

The standard E8M0 scale with the 4/3 rescaling of [52] (Eq. 1):

$$s_{\mathrm{E8M0}}=(4/3)\cdot2^{\,\mathrm{clamp}(\mathrm{round}(\log_2s),\,-128,\,127)}.\tag{1}$$

Fit the grid to the tensor's smallest and largest scales $s_{\min},s_{\max}$ (Eq. 2, as printed):

$$s_{\mathrm{E8M0}}=2^{\,(\log_2s_{\max}-\log_2s_{\min})\;\mathrm{clamp}\left(\mathrm{round}\left(255\cdot\frac{\log_2s-\log_2s_{\min}}{\log_2s_{\max}-\log_2s_{\min}}\right),\,0,\,255\right)+\log_2s_{\min}}.\tag{2}$$

The paper describes the effect as replacing the exponent step by a fractional value $\alpha\in(0,1)$ and rescaling (Eq. 3), and writes the product of an activation scale and a weight scale as (Eq. 4, as printed):

$$s=2^{\alpha q+\beta},\tag{3}$$

$$s_As_W=2^{\alpha_Aq_A+\beta_A}\,2^{\alpha_Wq_W+\beta_W}=2^{\alpha_Aq_A+\beta_A+\alpha_Bq_B+\beta_B}.\tag{4}$$

The stated constraint is that the two $\alpha$ values of a layer must be equal, so that multiplying scales reduces to adding exponents (p.27).

My reading. Eq. 2 as printed lacks a division by 255: to map $s_{\max}$ to itself and to agree with Eq. 3 it needs $\alpha=(\log_2s_{\max}-\log_2s_{\min})/255$, $\beta=\log_2s_{\min}$, $q\in\{0,\dots,255\}$. The sentence before Eq. 2 maps the extremes to $-128$ and $127$ while the formula clamps to $[0,255]$, and Eq. 4 switches subscript $W$ to $B$. The motivating text also cites representable extremes $2^{-127}$ and $2^{128}$ against a clamp to $[-128,127]$. Substantively, MXFP4† is a geometric scale grid with ratio $2^\alpha<2$ between adjacent codes: a fractional-exponent scale, no longer a power-of-two E8M0 scale. The paper does not say whether Blackwell's MXFP4 path can execute it, or whether Table 11 was produced with real kernels.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 4.1 (p.7), Sec. 4.2 (pp.7-8) and Sec. 5 (p.8); lines marked `# ?` are not specified in the PDF.

```
input: FP16 model; calibration set = 1024 sequences from FineWeb (p.8);
       format F: NVFP4 (G=16, S=E4M3, tensor scale FP32) or MXFP4 (G=32, S=E8M0);
       rotation block size k (power of two): k = G in the main tables, 128 in Had128 rows;
       Hessian damping lambda = 1e-2 (stated for the GPTQ baseline, p.8)

for each linear layer, weight W (d_out x d_in), calibration inputs X (n x d_in):
    # Ingredient 3: micro-rotation, exact in full precision
    W' <- W H_k                         # fused into the stored weights offline
    X' <- X H_k                         # at run time: fused online kernel
    # Ingredient 1: fix grid and scales first, in the ORIGINAL column order
    split every row of W' into consecutive groups of G input dimensions
    NVFP4 : (s_T, {s_G}) <- alternating minimisation of sum ||W'_hat - W'||^2
            over block scales, then tensor scale        # ? search grid, iterations, init
    MXFP4 + rotation : one fixed scale setting for all layers   # ? value not given
    # Ingredient 2: static activation ordering
    Hess <- X'^T X' (+ damping)         # ? FP or quantized inputs; ? sequential calibration
    pi   <- argsort(diag(Hess), descending)
    permute columns of W' by pi, each column keeping the scale of its original group
    GPTQ: for each column in permuted order: round to the fixed FP4 grid of its group,
          propagate the error to the remaining columns through Hess^-1
    inverse-permute the columns         # runtime group layout is the original one
    store FP4 codes and scales

run time, per linear layer (QuTLASS, Sec. 4.2):
    one fused kernel: X' <- quantize_F(X H_k)   # rotation + scale computation + RTN
                                                # (Abs-Max or MSE) as a custom epilogue
    Triton kernel: hardware-mandated rearrangement of scale factors for tcgen05.mma
    FP4 x FP4 matmul via CUTLASS or FlashInfer backend
```

How the three ingredients are motivated (p.7):

- MSE grid: reported to improve NVFP4 without rotations consistently; for MXFP4 with rotations the authors found that one fixed value is stable across layers, and that is what the implementation uses. The value is not given.
- Static ordering: the usual act-order (called dynamic in the paper) shuffles columns before the grid and scales are computed, so the runtime must re-shuffle; the paper puts the resulting end-to-end slowdown at 10-20%. The static version fixes grid and scales on the original groups, shuffles only for the GPTQ pass and shuffles back. The paper claims accuracy gains similar to dynamic act-order at no runtime cost.
- Rotation at group level: a bet that the higher per-group MSE that rotation causes on NVFP4 is recovered by scale optimisation plus GPTQ's updates, giving one rotated format for both NVFP4 and MXFP4.

Three strategies are named (p.7): (1) plain GPTQ on the NVFP4 grid with absmax scales; (2) MR-GPTQ-MXFP4, GPTQ on the MXFP4 grid over rotated weights and activations; (3) MR-GPTQ-NVFP4, GPTQ on an MSE-optimised NVFP4 grid over rotated weights and activations.

Cost:

- Complexity: only GPTQ's $O(\max\{d_{row}d_{col}^2,d_{col}^3\})$ is given (p.7). The cost of the scale search and of rotating the weights is not stated.
- Calibration: 1024 FineWeb sequences (p.8). Sequence length is not stated.
- Quantization wall-clock time and memory: not reported.
- Run-time rotation: kernels support block-diagonal $k\times k$ matrices with $k\in\{16,32,64,128\}$; for $k<256$ a dense transform is still memory-bound, so an arbitrary rotation costs about the same as a Hadamard (p.8). Overhead is shown only as ideal versus actual curves (Fig. 5, Fig. 11).

## Experimental setup

- **Models.** Simulated (PyTorch) study on Llama-3.1-8B-Instruct (Table 1, p.9). Real-kernel study via vLLM (App. B, p.16): Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct, Llama-3.3-70B-Instruct, Qwen-3-8B, Qwen-3-14B, Qwen-3-32B. Qwen thinking mode is turned off because long reasoning chains hurt GSM8k and MMLU-CoT (p.16). The App. K table captions name the model as Llama-3-8B.
- **Bit widths and formats.** W4A4 is the focus; W4A16 is a control (p.8). Formats: INT4 (group 32, FP16 scales, p.8), NVFP4, MXFP4, hypothetical NVINT4 and MXINT4. INT8 and FP8 rows appear in Tables 1, 3, 4, 5 with no description of granularity or calibration.
- **Which tensors.** Weights and input activations of all linear layers (p.8). KV cache and attention matmuls are not mentioned. Whether embeddings or the LM head count as linear layers is not stated.
- **Granularity.** Fixed by the format: 16 or 32 consecutive elements per scale. The axis along which groups run is not stated; the rotation $WH_k$, $XH_k$ and a column shuffle that keeps the original group layout imply the input dimension (mine).
- **Calibration.** GPTQ and MR-GPTQ: 1024 sequences from FineWeb, damping $\lambda=10^{-2}$; plain GPTQ uses absmax scales and the default column order (p.8). SpinQuant rotations are trained on the same 1024 sequences (p.8). SmoothQuant uses a tuned $\alpha=0.6$ (p.8); what it was tuned on is not stated. Activations are quantized by RTN (stated for GPTQ, MR-GPTQ and QuaRot, p.8).
- **Baselines and where their numbers come from.** RTN, RTN + HT (Hadamard sized to the quantization group, which the text gives as 32, p.8), SmoothQuant, QuaRot (with RTN after rotation), SpinQuant, GPTQ, MR-GPTQ; weight-only RTN, GPTQ, AWQ, RTN + HT. All are presented as the authors' own implementations (p.8); no numbers are stated to be copied from other papers.
- **QAT (p.9).** Balanced Generalized Jensen-Shannon Divergence loss between quantized and frozen unquantized token distributions, on 92,995 samples (10%) of the Tülu 3 instructions dataset. No optimiser, schedule or cost given.
- **Evaluation.** Subset of Open LLM Leaderboard V1 (p.8): GSM8K, MMLU (reported as MMLU-CoT in Tables 1 and 5), WinoGrande, HellaSwag; the paper says the harness's other tasks do not separate the top methods. App. I and J add PlatinumBench [53] (14 tasks). App. K uses piqa, winogrande, hellaswag, arc-easy, arc-challenge from LM Evaluation Harness (p.33). No perplexity anywhere.
- **Simulated versus real.** Table 1 is simulated quantization (p.8). Tables 3-10 come from the QuTLASS vLLM integration (p.16), except NVINT4/MXINT4, which are simulated (p.10) and labelled hypothetical in the Table 10 caption.
- **Variance.** Five seeds; about 0.3 average points for NVFP4 and about 1 point for INT4 (p.8). App. J varies the seed of GPTQ calibration sampling on Llama-3.1-8B-Instruct with real kernels (p.28).
- **Hardware.** Kernels target NVIDIA Blackwell compute capabilities SM100 [44] and SM120 [46] (pp.7-8); measurements on B200 and RTX 5090 (p.10, p.26). Hardware used for quantization is not stated.

## Results

The Recovery % column is not defined in the paper. From the numbers it is the quantized average divided by the FP16 average (my check: 74.73 / 78.93 = 94.68 against the printed 94.67). In all tables below, **bold** reproduces the paper's bolding and a dash (–) is an empty cell in the paper.

### Table 1 (p.9): Llama-3.1-8B-Instruct, W4A4, simulated

| Format | Method | MMLU-CoT | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| Baseline | FP16 | 72.76 | 85.06 | 80.01 | 77.90 | **78.93** | **100** |
| INT8 | RTN | 72.50 | 84.80 | 80.20 | 77.40 | **78.73** | **99.74** |
| INT8 | GPTQ | 72.40 | 84.40 | 80.00 | 77.30 | **78.53** | **99.48** |
| FP8 | RTN | 72.40 | 84.70 | 79.80 | 77.70 | **78.65** | **99.64** |
| FP8 | GPTQ | 71.80 | 84.50 | 79.90 | 78.10 | **78.58** | **99.55** |
| INT4 | RTN | 65.96 | 74.68 | 77.62 | 74.19 | 73.11 | 92.63 |
| INT4 | RTN+HT | 68.30 | 79.61 | 77.60 | 73.48 | **74.75** | **94.71** |
| INT4 | GPTQ | 66.36 | 76.65 | 77.38 | 72.48 | 73.21 | 92.75 |
| NVFP4 | RTN | 68.26 | 78.39 | 78.15 | 74.11 | 74.73 | 94.67 |
| NVFP4 | RTN + HT | 67.41 | 78.01 | 77.31 | 73.48 | 74.05 | 93.82 |
| NVFP4 | QuaRot | 66.50 | 77.40 | 77.25 | 75.14 | 74.10 | 93.80 |
| NVFP4 | SpinQuant | 66.50 | 76.10 | 76.96 | 75.32 | 73.70 | 93.40 |
| NVFP4 | SmoothQuant | 68.90 | 79.50 | 79.50 | 74.70 | **75.70** | **95.90** |
| NVFP4 | GPTQ | 68.85 | 82.60 | 78.26 | 74.51 | **75.72** | **95.92** |
| NVFP4 | MR-GPTQ | 69.12 | 80.80 | 78.17 | 75.24 | **75.84** | **96.08** |
| MXFP4 | RTN | 62.21 | 67.85 | 73.99 | 73.24 | 69.32 | 87.83 |
| MXFP4 | RTN + HT | 62.38 | 72.48 | 75.29 | 71.67 | 70.45 | 89.26 |
| MXFP4 | SmoothQuant | 63.93 | 68.54 | 75.10 | 73.56 | 70.30 | 89.06 |
| MXFP4 | QuaRot | 49.86 | 56.94 | 73.50 | 71.43 | 62.90 | 79.70 |
| MXFP4 | SpinQuant | 61.80 | 68.16 | 74.87 | 72.93 | 69.40 | 88.00 |
| MXFP4 | GPTQ | 63.49 | 68.46 | 76.01 | 74.51 | 70.62 | 89.47 |
| MXFP4 | MR-GPTQ | 67.19 | 75.70 | 76.91 | 74.80 | **73.65** | **93.31** |
| NVINT4 | RTN | 68.56 | 78.17 | 78.64 | 75.14 | 75.13 | 95.18 |
| NVINT4 | RTN + HT | 68.59 | 81.73 | 78.38 | 74.27 | 75.74 | 95.96 |
| NVINT4 | GPTQ | 68.69 | 81.58 | 77.59 | 73.40 | 75.32 | 95.42 |
| NVINT4 | MR-GPTQ | 69.71 | 82.26 | 79.14 | 75.53 | **76.66** | **97.12** |
| MXINT4 | RTN | 55.06 | 56.79 | 72.06 | 68.27 | 63.05 | 79.87 |
| MXINT4 | RTN + HT | 58.44 | 61.64 | 73.94 | 71.19 | 66.30 | 84.00 |
| MXINT4 | GPTQ | 61.22 | 67.70 | 75.04 | 71.67 | 68.91 | 87.30 |
| MXINT4 | MR-GPTQ | 65.48 | 74.83 | 76.63 | 73.09 | **72.51** | **91.86** |

Per the caption and p.8, bold marks the top methods of each format within variance, taken as within 2 standard deviations of the best aggregate.

The paper's reading (pp.8-9): (1) no format is lossless; the lowest drop is NVFP4 with SmoothQuant, GPTQ or MR-GPTQ, which are within variance of each other. (2) NVFP4 is best, INT4 second with higher variance, MXFP4 clearly last but helped most by MR-GPTQ. (3) RTN is strong for INT4 with rotation and for NVFP4 without; the Hadamard transform helps INT4 and MXFP4 (group 32) and hurts NVFP4 RTN (group 16); GPTQ and SmoothQuant give consistent but moderate gains on all three formats.

My checks on Table 1:

- NVFP4 GPTQ: the four printed task scores average 76.06, not the printed 75.72. With 76.06 the recovery would be 96.36% and plain GPTQ would rank above MR-GPTQ (75.84 / 96.08). The printed recovery 95.92 is consistent with 75.72, so one task score is probably misprinted; a GSM8k of 81.26 would reproduce 75.72 exactly. Every other row is consistent to rounding.
- QuaRot (93.80) and SpinQuant (93.40) are below un-rotated RTN (94.67) on NVFP4. On MXFP4 QuaRot is the worst row (79.70) and SpinQuant (88.00) ties RTN (87.83).
- NVINT4 with MR-GPTQ (97.12) is the best 4-bit row in the table, above every NVFP4 row.
- The INT4 bolding does not follow the stated rule: with a standard deviation of about 1 point, RTN (73.11) and GPTQ (73.21) are within 2 standard deviations of RTN+HT (74.75) but are not bold.
- The NVFP4 RTN + HT row: the text gives the rotation size as the group size, 32, while NVFP4's group is 16 and Table 10 uses 16. Which was used here is unclear.

### Table 2 (App. A, p.16): Llama-3.1-8B-Instruct, weight-only

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| FP16 | - | 72.80 | 85.10 | 80.00 | 78.90 | 79.70 | – |
| INT4 | RTN | 69.38 | 81.80 | 79.41 | 77.90 | **77.12** | **97.71** |
| INT4 | RTN+Had | 70.27 | 82.56 | 79.18 | 76.64 | **77.16** | **97.76** |
| INT4 | GPTQ | 70.25 | 80.52 | 79.01 | 76.64 | **76.60** | **97.05** |
| NVFP4 | RTN | 70.64 | 82.26 | 79.24 | 77.35 | **77.37** | **98.02** |
| NVFP4 | RTN+Had | 69.26 | 80.82 | 78.52 | 77.03 | 76.41 | 96.80 |
| NVFP4 | GPTQ | 70.52 | 82.49 | 79.35 | 76.95 | **77.33** | **97.96** |
| NVFP4 | AWQ | 70.57 | 82.71 | 79.30 | 77.03 | **77.40** | **98.06** |
| MXFP | RTN | 68.23 | 80.36 | 77.26 | 75.93 | 75.44 | 95.58 |
| MXFP | RTN+Had | 66.24 | 77.56 | 77.34 | 74.11 | 73.81 | 93.51 |
| MXFP | GPTQ | 68.79 | 81.43 | 78.40 | 76.88 | **76.37** | **96.76** |
| MXFP | AWQ | 68.16 | 78.70 | 78.56 | 75.30 | 75.18 | 95.25 |

Paper's reading (p.16): INT4 and NVFP4 perform similarly, MXFP loses much more, and even weight-only costs about 2% on average.

My checks: the FP16 row is inconsistent. Its printed task scores average 79.20, the printed Avg. is 79.70, WinoGrande is 78.90 here against 77.90 in Tables 1 and 5, and every Recovery % in the table is computed against 78.93 (Table 1's FP16 average). Read the recoveries, not the FP16 row. AWQ equals RTN on NVFP4 (98.06 vs 98.02) and is below RTN on MXFP (95.25 vs 95.58). Rotation lowers weight-only recovery on both FP4 formats (NVFP4 98.02 to 96.80, MXFP 95.58 to 93.51) and is neutral on INT4 (97.71 to 97.76).

### Table 10 (App. B, p.21): per-model recoveries, real kernels (NVFP4, MXFP4) and hypothetical formats (NVINT4, MXINT4)

| Format | Method | HT | Llama3 1B | Llama3 3B | Llama3 8B | Llama3 70B | Qwen3 8B | Qwen3 14B | Qwen3 32B |
|---|---|---|---|---|---|---|---|---|---|
| NVFP4 | RTN | – | 83.9 | 94.4 | 94.8 | 98.6 | 98.9 | 98.5 | 99.8 |
| NVFP4 | RTN | 16 | 80.9 | 91.0 | 93.8 | 98.5 | 96.0 | 98.1 | 98.1 |
| NVFP4 | GPTQ | – | 85.7 | 95.5 | 95.7 | 99.1 | 98.1 | 98.7 | 99.5 |
| NVFP4 | MR-GPTQ | 16 | 87.3 | 93.7 | 95.8 | 98.3 | 97.4 | 98.9 | 98.3 |
| NVFP4 | QAT | – | 86.1 | 96.6 | 95.4 | – | 97.8 | – | – |
| NVFP4 | QAT | 16 | 87.1 | 95.3 | 96.5 | – | 98.8 | – | – |
| MXFP4 | RTN | – | 67.7 | 87.2 | 88.1 | 96.8 | 93.7 | 96.3 | 91.8 |
| MXFP4 | RTN | 32 | 74.4 | 86.1 | 89.3 | 97.8 | 93.6 | 96.0 | 98.7 |
| MXFP4 | GPTQ | – | 68.4 | 87.0 | 89.7 | 97.9 | 94.1 | 96.2 | 96.7 |
| MXFP4 | MR-GPTQ | 32 | 79.8 | 92.7 | 93.3 | 98.4 | 95.2 | 97.3 | 95.6 |
| MXFP4 | QAT | – | 68.2 | 90.1 | 92.3 | – | 97.0 | – | – |
| MXFP4 | QAT | 32 | 84.5 | 94.1 | 95.4 | – | 98.4 | – | – |
| NVINT4 | RTN | – | 81.6 | 94.3 | 95.2 | – | 96.3 | 98.1 | – |
| NVINT4 | RTN | 16 | 85.2 | 92.5 | 96.0 | – | 98.1 | 99.2 | – |
| NVINT4 | GPTQ | – | 84.2 | 92.5 | 95.4 | – | – | – | – |
| NVINT4 | MR-GPTQ | 16 | 87.4 | 96.3 | 97.1 | – | – | – | – |
| MXINT4 | RTN | – | 59.4 | 76.7 | 79.9 | – | 83.9 | 92.4 | – |
| MXINT4 | RTN | 32 | 58.7 | 79.1 | 84.0 | – | 89.7 | 94.9 | – |
| MXINT4 | GPTQ | – | 66.7 | 78.5 | 87.3 | – | – | – | – |
| MXINT4 | MR-GPTQ | 32 | 72.6 | 91.2 | 91.9 | – | – | – | – |

The MR-GPTQ rows with HT 16 or 32 are the `GPTQ+Had16` / `GPTQ+Had32` rows of Tables 3-9 (all 14 entries agree to within 0.05; my check).

Paper's reading (p.9): real-kernel results for Llama-3.1-8B track simulation, a little lower, within 0.2-0.3%; smaller models and the Llama family recover less; Qwen3 can exceed 99% in NVFP4; for NVFP4 plain GPTQ has the highest average recovery, with RTN and MR-GPTQ competitive and QAT of very limited benefit; for MXFP4 MR-GPTQ is the best PTQ method and QAT narrows the gap to full precision further.

My arithmetic on Table 10 (mean recovery over the 7 models):

| Format | RTN | RTN + HT | GPTQ | MR-GPTQ |
|---|---|---|---|---|
| NVFP4 | 95.56 | 93.77 | 96.04 | 95.67 |
| MXFP4 | 88.80 | 90.84 | 90.00 | 93.19 |

- NVFP4: MR-GPTQ beats plain GPTQ on 3 of 7 models (differences +1.6, −1.8, +0.1, −0.8, −0.7, +0.2, −1.2 in table order) and beats plain RTN on 3 of 7 (+3.4, −0.7, +1.0, −0.3, −1.5, +0.4, −1.5). RTN + HT16 is below RTN on all 7 (−3.0, −3.4, −1.0, −0.1, −2.9, −0.4, −1.7).
- MXFP4: MR-GPTQ beats GPTQ on 6 of 7 (+11.4, +5.7, +3.6, +0.5, +1.1, +1.1, −1.1) and RTN + HT32 on 6 of 7; the exception is Qwen3-32B, where RTN + HT32 (98.7) beats MR-GPTQ (95.6) and GPTQ (96.7).
- MXFP4 MR-GPTQ minus NVFP4 MR-GPTQ: −7.5, −1.0, −2.5, +0.1, −2.2, −1.6, −2.7 (mean −2.5). Against the best NVFP4 PTQ method on average (GPTQ): −5.9, −2.8, −2.4, −0.7, −2.9, −1.4, −3.9 (mean −2.9).
- QAT exists for 4 models only (Llama 1B, 3B, 8B; Qwen3 8B). Means over those four: NVFP4 QAT 93.98, QAT+HT16 94.42, GPTQ 93.75, MR-GPTQ 93.55; MXFP4 QAT 86.90, QAT+HT32 93.10, MR-GPTQ 90.25. Un-rotated QAT on MXFP4 is below MR-GPTQ on 3 of the 4 models; only QAT with rotation is above it on all 4.
- Fig. 7 (p.10) plots averages over Llama 1B, 3B, 8B with no printed values. My means of the corresponding Table 10 entries, without and with HT: NVFP4 RTN 91.03 and 88.57, GPTQ 92.30 and MR-GPTQ 92.27; MXFP4 RTN 81.00 and 83.27, GPTQ 81.70 and MR-GPTQ 88.60; NVINT4 RTN 90.37 and 91.23, GPTQ 90.70 and MR-GPTQ 93.60; MXINT4 RTN 72.00 and 73.93, GPTQ 77.50 and MR-GPTQ 85.23.

### Tables 3-9 (App. B, pp.17-20): per-task results per model, W4A4

**Table 3 (p.17), Llama-3.2-1B-Instruct**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 46.20 | 46.32 | 59.78 | 61.56 | 53.47 | – |
| INT8 | RTN | 45.90 | 44.20 | 59.80 | 61.30 | **52.80** | **99.55** |
| INT8 | GPTQ | 45.40 | 44.90 | 59.60 | 60.10 | **52.50** | **98.99** |
| FP8 | RTN | 46.10 | 44.70 | 59.50 | 59.50 | **52.50** | **98.99** |
| FP8 | GPTQ | 45.80 | 45.00 | 59.10 | 60.60 | **52.63** | **99.22** |
| NVFP | RTN | 36.08 | 31.39 | 54.77 | 57.22 | 44.87 | 83.91 |
| NVFP | RTN+Had16 | 32.80 | 25.02 | 56.24 | 59.04 | 43.28 | 80.94 |
| NVFP | RTN+Had128 | 38.28 | 29.95 | 54.27 | 58.41 | 45.23 | 84.59 |
| NVFP | GPTQ | 37.79 | 29.80 | 55.48 | 60.22 | 45.82 | 85.71 |
| NVFP | GPTQ+Had16 | 38.99 | 32.98 | 56.66 | 58.17 | **46.70** | **87.35** |
| NVFP | GPTQ+Had128 | 35.47 | 31.16 | 57.02 | 59.19 | 45.71 | 85.50 |
| NVFP | QAT | 27.85 | 38.51 | 57.52 | 60.30 | 46.05 | 86.12 |
| NVFP | QAT+Had16 | 32.72 | 37.60 | 57.53 | 58.41 | **46.57** | **87.09** |
| MXFP | RTN | 30.46 | 11.83 | 48.28 | 54.22 | 36.20 | 67.70 |
| MXFP | RTN+Had32 | 30.89 | 19.41 | 51.64 | 57.22 | 39.79 | 74.42 |
| MXFP | RTN+Had128 | 34.48 | 25.55 | 53.98 | 58.01 | 43.01 | 80.44 |
| MXFP | GPTQ | 26.84 | 13.50 | 49.29 | 56.75 | 36.60 | 68.45 |
| MXFP | GPTQ+Had32 | 29.44 | 27.60 | 54.89 | 58.72 | 42.66 | 79.80 |
| MXFP | GPTQ+Had128 | 35.68 | 28.13 | 54.60 | 58.72 | 44.28 | 82.83 |
| MXFP | QAT | 15.60 | 20.32 | 53.34 | 56.51 | 36.44 | 68.16 |
| MXFP | QAT+Had32 | 28.12 | 36.85 | 57.04 | 58.80 | **45.20** | **84.55** |
| NVINT4 | RTN | 37.33 | 26.08 | 52.62 | 58.56 | 43.65 | 81.64 |
| NVINT4 | RTN+Had16 | 33.41 | 32.52 | 57.12 | 59.19 | 45.56 | 85.21 |
| NVINT4 | GPTQ | 37.15 | 27.60 | 55.94 | 59.35 | 45.01 | 84.19 |
| NVINT4 | MR-GPTQ | 36.69 | 33.36 | 57.95 | 58.96 | **46.74** | **87.42** |
| MXINT4 | RTN | 21.85 | 4.55 | 45.07 | 55.49 | 31.74 | 59.37 |
| MXINT4 | RTN+Had32 | 13.17 | 9.48 | 48.91 | 53.99 | 31.39 | 58.71 |
| MXINT4 | GPTQ | 23.42 | 13.27 | 50.02 | 55.88 | 35.65 | 66.67 |
| MXINT4 | MR-GPTQ | 21.81 | 23.12 | 54.96 | 55.41 | **38.83** | **72.62** |

**Table 4 (p.18), Llama-3.2-3B-Instruct**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 64.43 | 78.01 | 73.42 | 70.09 | 71.49 | – |
| INT8 | RTN | 64.00 | 77.70 | 73.30 | 69.60 | **71.15** | **99.47** |
| INT8 | GPTQ | 64.00 | 77.90 | 73.40 | 69.90 | **71.30** | **99.67** |
| FP8 | RTN | 63.40 | 77.70 | 73.00 | 69.70 | **70.95** | **99.19** |
| FP8 | GPTQ | 64.10 | 77.80 | 73.00 | 69.90 | **71.20** | **99.54** |
| NVFP | RTN | 60.62 | 70.43 | 70.99 | 68.03 | 67.52 | 94.45 |
| NVFP | RTN+Had16 | 59.91 | 64.82 | 69.77 | 65.59 | 65.02 | 90.96 |
| NVFP | RTN+Had128 | 54.34 | 67.48 | 69.69 | 66.93 | 64.61 | 90.38 |
| NVFP | GPTQ | 61.76 | 70.36 | 71.07 | 69.93 | 68.28 | 95.51 |
| NVFP | GPTQ+Had16 | 60.26 | 68.76 | 71.05 | 67.80 | 66.97 | 93.68 |
| NVFP | GPTQ+Had128 | 60.19 | 70.89 | 70.97 | 68.19 | 67.56 | 94.51 |
| NVFP | MicroQAT+Had16 | 60.66 | 69.98 | 70.55 | 67.01 | 67.05 | 93.79 |
| NVFP | QAT | 62.06 | 75.06 | 71.27 | 67.96 | **69.09** | **96.64** |
| NVFP | QAT+Had16 | 62.03 | 72.93 | 70.95 | 66.46 | 68.09 | 95.25 |
| MXFP | RTN | 56.81 | 60.80 | 67.30 | 64.56 | 62.37 | 87.24 |
| MXFP | RTN+Had32 | 55.58 | 57.77 | 68.56 | 64.33 | 61.56 | 86.11 |
| MXFP | RTN+Had128 | 55.95 | 60.80 | 67.57 | 64.88 | 62.30 | 87.15 |
| MXFP | GPTQ | 57.68 | 62.32 | 63.87 | 64.88 | 62.19 | 86.99 |
| MXFP | GPTQ+Had32 | 59.79 | 68.92 | 69.50 | 66.85 | 66.27 | 92.69 |
| MXFP | GPTQ+Had128 | 59.56 | 67.78 | 70.08 | 68.03 | 66.36 | 92.83 |
| MXFP | MicroQAT+Had32 | 59.49 | 65.66 | 69.05 | 67.32 | 65.38 | 91.46 |
| MXFP | QAT | 56.17 | 64.90 | 69.51 | 67.17 | 64.44 | 90.14 |
| MXFP | QAT+Had32 | 59.83 | 72.48 | 70.27 | 66.54 | **67.28** | **94.11** |
| NVINT4 | RTN | 60.22 | 71.65 | 70.92 | 66.77 | 67.39 | 94.27 |
| NVINT4 | RTN + HT | 56.75 | 71.95 | 69.24 | 66.61 | 66.14 | 92.52 |
| NVINT4 | GPTQ | 60.5 | 71.42 | 27.01 | 51.07 | 52.50 | 73.44 |
| NVINT4 | MR-GPTQ | 60.8 | 72.25 | 71.74 | 70.48 | **68.82** | **96.27** |
| MXINT4 | RTN | 46.03 | 47.54 | 64.21 | 61.56 | 54.84 | 76.71 |
| MXINT4 | RTN + HT | 50.55 | 51.33 | 64.61 | 59.83 | 56.58 | 79.15 |
| MXINT4 | GPTQ | 53.48 | 60.73 | 51.44 | 58.80 | 56.11 | 78.49 |
| MXINT4 | MR-GPTQ | 57.73 | 67.48 | 68.92 | 66.69 | **65.21** | **91.21** |

**Table 5 (p.19), Llama-3.1-8B-Instruct**

| Format | Quantization | MMLU-CoT | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 72.80 | 85.10 | 80.00 | 77.90 | 78.90 | – |
| INT8 | RTN | 72.50 | 84.80 | 80.20 | 77.40 | **78.73** | **99.74** |
| INT8 | GPTQ | 72.40 | 84.40 | 80.00 | 77.30 | **78.53** | **99.48** |
| FP8 | RTN | 72.40 | 84.70 | 79.80 | 77.70 | **78.65** | **99.64** |
| FP8 | GPTQ | 71.80 | 84.50 | 79.90 | 78.10 | **78.58** | **99.55** |
| NVFP | RTN | 68.70 | 78.70 | 78.40 | 73.40 | 74.80 | 94.80 |
| NVFP | RTN+Had | 67.00 | 77.40 | 77.30 | 74.40 | 74.00 | 93.80 |
| NVFP | RTN+Had128 | 66.60 | 77.00 | 77.50 | 75.50 | 74.10 | 93.90 |
| NVFP | GPTQ | 68.60 | 79.60 | 78.70 | 75.50 | 75.60 | 95.70 |
| NVFP | GPTQ+Had | 69.40 | 79.60 | 78.40 | 75.10 | 75.60 | 95.80 |
| NVFP | GPTQ+Had128 | 68.90 | 79.50 | 78.30 | 73.60 | 75.10 | 95.10 |
| NVFP | QAT | 68.20 | 79.80 | 78.90 | 74.40 | 75.30 | 95.40 |
| NVFP | QAT+Had | 68.90 | 81.60 | 79.00 | 75.10 | **76.10** | **96.50** |
| MXFP | RTN | 62.20 | 69.50 | 73.80 | 72.60 | 69.50 | 88.10 |
| MXFP | RTN+Had | 62.60 | 71.80 | 75.20 | 72.30 | 70.50 | 89.30 |
| MXFP | RTN+Had128 | 64.50 | 72.70 | 76.00 | 73.30 | 71.60 | 90.70 |
| MXFP | GPTQ | 63.74 | 70.20 | 75.52 | 7364 | 70.78 | 89.66 |
| MXFP | GPTQ+Had | 67.20 | 77.50 | 77.00 | 73.10 | 73.70 | 93.30 |
| MXFP | GPTQ+Had128 | 66.80 | 78.30 | 76.90 | 74.90 | 74.20 | 94.00 |
| MXFP | QAT | 65.00 | 76.00 | 77.60 | 72.90 | 72.90 | 92.30 |
| MXFP | QAT+Had | 67.60 | 80.30 | 78.30 | 74.90 | **75.30** | **95.40** |
| NVINT4 | RTN | 68.56 | 78.17 | 78.64 | 75.14 | 75.13 | 95.18 |
| NVINT4 | RTN + HT | 68.59 | 81.73 | 78.38 | 74.27 | 75.74 | 95.96 |
| NVINT4 | GPTQ | 68.69 | 81.58 | 77.59 | 73.40 | 75.32 | 95.42 |
| NVINT4 | MR-GPTQ | 69.71 | 82.26 | 79.14 | 75.53 | **76.66** | **97.12** |
| MXINT4 | RTN | 55.06 | 56.79 | 72.06 | 68.27 | 63.05 | 79.87 |
| MXINT4 | RTN + HT | 58.44 | 61.64 | 73.94 | 71.19 | 66.30 | 84.00 |
| MXINT4 | GPTQ | 61.22 | 67.70 | 75.04 | 71.67 | 68.91 | 87.30 |
| MXINT4 | MR-GPTQ | 65.48 | 74.83 | 76.63 | 73.09 | **72.51** | **91.86** |

**Table 6 (p.19), Llama-3.3-70B-Instruct**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 86.55 | 95.07 | 86.22 | 84.93 | 88.19 | – |
| NVFP | RTN | 85.50 | 93.48 | 85.63 | 83.27 | 86.97 | 98.61 |
| NVFP | RTN+Had16 | 85.02 | 93.63 | 84.97 | 83.82 | 86.86 | 98.49 |
| NVFP | RTN+Had128 | 85.24 | 91.81 | 84.91 | 83.35 | 86.33 | 97.89 |
| NVFP | GPTQ | 85.54 | 94.09 | 85.49 | 84.37 | 87.37 | 99.07 |
| NVFP | GPTQ+Had16 | 85.58 | 93.40 | 85.45 | 82.40 | 86.71 | 98.32 |
| NVFP | GPTQ+Had128 | 85.59 | 94.16 | 85.56 | 84.77 | **87.52** | **99.24** |
| MXFP | RTN | 83.42 | 92.65 | 83.93 | 81.45 | 85.36 | 96.79 |
| MXFP | RTN+Had32 | 83.86 | 93.56 | 84.13 | 83.58 | 86.28 | 97.83 |
| MXFP | RTN+Had128 | 84.37 | 94.47 | 84.22 | 82.40 | 86.37 | 97.93 |
| MXFP | GPTQ | 83.77 | 94.47 | 84.41 | 82.64 | 86.32 | 97.88 |
| MXFP | GPTQ+Had32 | 84.82 | 94.54 | 84.66 | 83.11 | 86.78 | 98.40 |
| MXFP | GPTQ+Had128 | 84.90 | 93.90 | 84.80 | 83.80 | **86.86** | **98.48** |

**Table 7 (p.20), Qwen-8B**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 72.98 | 90.90 | 75.52 | 70.56 | 77.49 | – |
| NVFP | RTN | 70.78 | 90.30 | 74.63 | 70.72 | **76.61** | **98.86** |
| NVFP | RTN+Had16 | 70.19 | 86.35 | 73.02 | 68.11 | 74.42 | 96.04 |
| NVFP | RTN+Had128 | 69.09 | 86.66 | 73.47 | 67.96 | 74.30 | 95.88 |
| NVFP | GPTQ | 70.90 | 88.17 | 75.01 | 70.09 | 76.04 | 98.13 |
| NVFP | GPTQ+Had16 | 71.06 | 88.32 | 74.58 | 68.03 | 75.50 | 97.43 |
| NVFP | GPTQ+Had128 | 70.45 | 87.41 | 74.25 | 68.90 | 75.25 | 97.11 |
| NVFP | QAT | 70.94 | 89.08 | 74.67 | 68.51 | 75.80 | 97.82 |
| NVFP | QAT+Had16 | 71.34 | 89.23 | 75.24 | 70.40 | **76.55** | **98.79** |
| MXFP | RTN | 67.69 | 84.23 | 71.24 | 67.40 | 72.64 | 93.74 |
| MXFP | RTN+Had32 | 67.57 | 83.78 | 71.32 | 67.32 | 72.50 | 93.56 |
| MXFP | RTN+Had128 | 67.27 | 81.58 | 71.41 | 66.38 | 71.66 | 92.48 |
| MXFP | GPTQ | 68.01 | 84.23 | 71.65 | 67.80 | 72.92 | 94.11 |
| MXFP | GPTQ+Had32 | 69.13 | 84.84 | 73.17 | 68.03 | 73.79 | 95.23 |
| MXFP | GPTQ+Had128 | 69.53 | 86.43 | 73.55 | 65.75 | 73.82 | 95.26 |
| MXFP | QAT | 69.45 | 87.34 | 74.03 | 69.85 | 75.17 | 97.00 |
| MXFP | QAT+Had32 | 70.35 | 89.61 | 74.61 | 70.56 | **76.28** | **98.44** |

**Table 8 (p.20), Qwen-14B**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 77.18 | 91.96 | 79.84 | 74.27 | 80.81 | – |
| NVFP | RTN | 75.73 | 91.28 | 78.36 | 73.16 | 79.63 | 98.54 |
| NVFP | RTN+Had16 | 74.98 | 92.04 | 77.76 | 72.38 | 79.29 | 98.12 |
| NVFP | RTN+Had128 | 74.46 | 91.13 | 77.60 | 71.98 | 78.79 | 97.50 |
| NVFP | GPTQ | 74.88 | 91.28 | 78.40 | 74.51 | 79.77 | 98.71 |
| NVFP | GPTQ+Had16 | 75.49 | 91.43 | 78.38 | 74.51 | **79.95** | **98.94** |
| NVFP | GPTQ+Had128 | 75.10 | 90.52 | 78.30 | 72.77 | 79.17 | 97.97 |
| MXFP | RTN | 72.92 | 90.22 | 76.68 | 71.51 | 77.83 | 96.31 |
| MXFP | RTN+Had32 | 73.19 | 89.54 | 75.95 | 71.67 | 77.59 | 96.01 |
| MXFP | RTN+Had128 | 73.17 | 85.60 | 76.80 | 72.14 | 76.93 | 95.19 |
| MXFP | GPTQ | 72.57 | 89.54 | 76.50 | 72.45 | 77.77 | 96.23 |
| MXFP | GPTQ+Had32 | 74.36 | 89.92 | 77.64 | 72.53 | **78.61** | **97.28** |
| MXFP | GPTQ+Had128 | 74.11 | 89.92 | 77.77 | 71.11 | 78.23 | 96.80 |

**Table 9 (p.20), Qwen-32B**

| Format | Quantization | MMLU | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
|---|---|---|---|---|---|---|---|
| - | FP16 | 80.81 | 92.04 | 83.97 | 76.56 | 83.35 | – |
| NVFP | RTN | 79.85 | 94.24 | 83.27 | 75.22 | **83.15** | **99.76** |
| NVFP | RTN+Had16 | 78.90 | 89.23 | 82.60 | 76.48 | 81.80 | 98.15 |
| NVFP | RTN+Had128 | 78.49 | 89.69 | 82.47 | 75.37 | 81.51 | 97.79 |
| NVFP | GPTQ | 79.54 | 92.87 | 83.24 | 75.93 | **82.90** | **99.46** |
| NVFP | GPTQ+Had16 | 78.60 | 90.90 | 82.93 | 75.14 | 81.89 | 98.26 |
| NVFP | GPTQ+Had128 | 79.11 | 90.52 | 83.15 | 76.09 | 82.22 | 98.65 |
| MXFP | RTN | 77.07 | 72.33 | 81.52 | 75.22 | 76.54 | 91.83 |
| MXFP | RTN+Had32 | 78.22 | 93.03 | 81.76 | 75.93 | **82.24** | **98.67** |
| MXFP | RTN+Had128 | 78.36 | 88.10 | 81.66 | 75.30 | 80.86 | 97.01 |
| MXFP | GPTQ | 77.01 | 88.55 | 81.79 | 74.90 | 80.56 | 96.66 |
| MXFP | GPTQ+Had32 | 78.46 | 82.41 | 82.72 | 75.06 | 79.66 | 95.58 |
| MXFP | GPTQ+Had128 | 78.90 | 90.90 | 82.29 | 75.22 | **81.83** | **98.18** |

My checks on Tables 3-9:

- Table 3: the INT8/FP8 recoveries (99.55, 98.99, 98.99, 99.22) imply an FP16 average of 53.04, not the 53.47 printed in the same table. Table 4's INT8/FP8 rows imply 71.53 against 71.49. Those rows seem to come from a different evaluation run.
- Table 4: NVINT4 GPTQ has HellaSwag 27.01 and WinoGrande 51.07 (about chance), recovery 73.44, while Table 10 lists 92.5 for the same cell, the value of the RTN + HT row. MXINT4 GPTQ HellaSwag is 51.44 against 64.21 for RTN. Neither collapse is discussed. The rows `MicroQAT+Had16` and `MicroQAT+Had32` appear only in this table and are never defined.
- Table 5: the entry printed as `7364` is a misprint for 73.64 (it reproduces the printed average 70.78). The NVINT4 and MXINT4 rows are identical to Table 1's simulated rows. The FP16, INT8 and FP8 rows repeat Table 1 with FP16 rounded to one decimal.
- Rotation size, my arithmetic over the 7 models (mean recovery): NVFP `GPTQ+Had16` 95.68, `GPTQ+Had128` 95.44, plain GPTQ 96.04; MXFP `GPTQ+Had32` 93.18, `GPTQ+Had128` 94.05, plain GPTQ 90.00; NVFP `RTN+Had16` 93.79, `RTN+Had128` 93.99, plain RTN 95.56; MXFP `RTN+Had32` 90.84, `RTN+Had128` 91.56, plain RTN 88.82. For MXFP, block 128 beats block 32 under GPTQ on 6 of 7 models (all but Qwen-14B). For NVFP, block 16 beats block 128 under GPTQ on 4 of 7. On NVFP, `RTN+Had128` beats plain RTN only for the 1B model and `GPTQ+Had128` beats plain GPTQ only for the 70B model.
- Qwen-32B MXFP swings on GSM8k alone: 72.33 (RTN), 93.03 (`RTN+Had32`), 88.10 (`RTN+Had128`), 88.55 (GPTQ), 82.41 (`GPTQ+Had32`), 90.90 (`GPTQ+Had128`), while each of the other three tasks moves by less than 2 points across the six rows. No seed variance is available for this model.
- Best row against best row per model: MXFP is below NVFP on every model, by 2.80, 2.53, 1.10, 0.76, 0.42, 1.66, 1.09 points (table order) counting QAT rows, and by 4.52, 2.68, 1.80, 0.76, 3.60, 1.66, 1.09 counting PTQ rows only.

### Table 11 (App. H, p.27): MXFP4† scale fitting, per-model recoveries

| Method | Format | Llama3 (8B) | Qwen3 (8B) |
|---|---|---|---|
| RTN | MXFP4 | 87.8 | 93.7 |
| RTN | MXFP4† | 94.3 (+6.5) | 96.3 (+2.6) |
| RTN | NVFP4 | 94.7 | 98.9 |
| RTN + HT | MXFP4 | 89.2 | 93.6 |
| RTN + HT | MXFP4† | 93.9 (+4.7) | 96.3 (+2.7) |
| RTN + HT | NVFP4 | 93.8 | 96.0 |
| GPTQ | MXFP4 | 89.5 | 94.1 |
| GPTQ | MXFP4† | 95.2 (+5.7) | 92.3 (-1.8) |
| GPTQ | NVFP4 | 95.7 | 98.1 |
| MR-GPTQ | MXFP4 | 93.6 | 95.2 |
| MR-GPTQ | MXFP4† | 94.9 (+1.3) | 98.5 (+3.3) |
| MR-GPTQ | NVFP4 | 95.8 | 97.4 |

Paper's reading (p.27): the modified format improves substantially on vanilla MXFP4 in almost every setting and comes close to NVFP4, at 4.25 rather than 4.5 bits. Notes (mine): the one regression is GPTQ on Qwen3 (−1.8), unexplained. MXFP4† is at or above NVFP4 in 3 of 8 cells (RTN + HT on both models, MR-GPTQ on Qwen3). The Llama MXFP4 column agrees with Table 1 for RTN, RTN + HT and GPTQ but shows 93.6 for MR-GPTQ against 93.31 (Table 1) and 93.3 (Table 10).

### Table 12 (App. J, p.32) and Fig. 13/15/16 (pp.28, 30): component ablation with seeds, Llama-3.1-8B-Instruct, real kernels

Variants: transform (Ident, or Hadamard with block 16/32/128), scale rule (MSE = the paper's, MinMax = default), ordering (ActOrder = static activation ordering, DefOrder = original order) (p.28). Averages and standard deviations over five seeds (Fig. 14 caption, p.29).

| Format | Method | Standard Bench % | STD | Platinum Bench % | STD |
|---|---|---|---|---|---|
| NVFP | Had16+MinMax+ActOrder | 95.88 | 0.332 | 93.77 | 1.680 |
| NVFP | Had16+MSE+ActOrder | 96.33 | 0.163 | 96.57 | 0.746 |
| NVFP | Had128+MinMax+ActOrder | 95.52 | 0.416 | 93.42 | 1.618 |
| NVFP | Had128+MSE+ActOrder | 96.11 | 0.347 | 93.95 | 1.143 |
| NVFP | Ident+MinMax+ActOrder | 95.84 | 0.487 | 93.27 | 1.263 |
| NVFP | Ident+MSE+ActOrder | 96.18 | 0.589 | 93.51 | 1.304 |
| NVFP | Ident+MinMax+DefOrder | 96.06 | 0.655 | 94.20 | 1.358 |
| NVFP | Ident+MSE+DefOrder | 96.38 | 0.441 | 94.01 | 1.053 |
| MXFP | Had32+MinMax+ActOrder | 92.79 | 0.554 | 91.73 | 1.183 |
| MXFP | Had32+MSE+ActOrder | 93.78 | 0.445 | 90.51 | 2.294 |
| MXFP | Had128+MinMax+ActOrder | 93.42 | 0.416 | 92.32 | 1.128 |
| MXFP | Had128+MSE+ActOrder | 93.63 | 0.817 | 91.86 | 0.743 |
| MXFP | Ident+MinMax+ActOrder | 89.78 | 0.570 | 85.93 | 1.459 |
| MXFP | Ident+MSE+ActOrder | 90.54 | 0.330 | 85.26 | 1.112 |
| MXFP | Ident+MinMax+DefOrder | 89.16 | 0.372 | 84.85 | 1.95 |
| MXFP | Ident+MSE+DefOrder | 90.02 | 0.387 | 85.21 | 0.798 |

Platinum Bench per-task mean recovery, NVFP4 (Fig. 13a p.28 = Fig. 16 p.30), rows in the figure's order:

| Variant | SingleOp | SingleQ | MultiArith | SVAMP | GSM8K | MMLU-Math | BBH-LogicalDeduction-3Obj | BBH-ObjectCounting | BBH-Navigate | TabFact | HotpotQA | SQuAD | DROP | Winograd-WSC | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Had16-MSE+ActOrder | 100.1 | 99.6 | 96.9 | 95.2 | 98.6 | 90.5 | 92.4 | 91.6 | 95.3 | 97.1 | 102.3 | 99.4 | 101.6 | 91.3 | 96.6 |
| Ident-MinMax+DefOrder | 99.9 | 99.8 | 97.0 | 95.9 | 97.3 | 83.7 | 92.8 | 91.1 | 92.5 | 84.6 | 99.1 | 97.4 | 97.6 | 90.0 | 94.2 |
| Ident-MSE+DefOrder | 99.7 | 99.4 | 96.8 | 95.2 | 97.6 | 85.9 | 96.3 | 84.7 | 95.9 | 78.6 | 101.1 | 96.6 | 95.6 | 92.8 | 94.0 |
| Had128-MSE+ActOrder | 100.4 | 99.4 | 96.9 | 98.3 | 98.3 | 86.4 | 89.0 | 86.1 | 96.1 | 85.2 | 95.9 | 96.0 | 94.6 | 92.6 | 94.0 |
| Had16-MinMax+ActOrder | 99.9 | 98.6 | 97.3 | 96.8 | 98.2 | 85.6 | 94.1 | 85.0 | 97.7 | 75.2 | 96.9 | 101.8 | 96.9 | 88.8 | 93.8 |
| Ident-MSE+ActOrder | 100.1 | 99.3 | 97.6 | 95.7 | 97.0 | 89.1 | 95.0 | 82.2 | 92.3 | 83.3 | 96.2 | 96.3 | 92.5 | 92.8 | 93.5 |
| Had128-MinMax+ActOrder | 100.8 | 99.6 | 96.9 | 96.2 | 97.4 | 86.4 | 92.8 | 83.0 | 96.4 | 75.4 | 97.1 | 97.1 | 95.5 | 93.4 | 93.4 |
| Ident-MinMax+ActOrder | 100.2 | 99.8 | 97.6 | 95.9 | 96.8 | 83.8 | 94.2 | 83.4 | 91.8 | 85.5 | 95.7 | 97.2 | 92.3 | 91.6 | 93.3 |

Platinum Bench per-task mean recovery, MXFP4 (Fig. 13b p.28 = Fig. 15 p.30):

| Variant | SingleOp | SingleQ | MultiArith | SVAMP | GSM8K | MMLU-Math | BBH-LogicalDeduction-3Obj | BBH-ObjectCounting | BBH-Navigate | TabFact | HotpotQA | SQuAD | DROP | Winograd-WSC | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Had128-MinMax+ActOrder | 99.0 | 99.2 | 96.6 | 95.2 | 93.9 | 76.4 | 90.0 | 86.5 | 91.7 | 92.3 | 95.7 | 93.5 | 93.2 | 89.2 | 92.3 |
| Had128-MSE+ActOrder | 99.0 | 98.0 | 97.3 | 93.9 | 93.5 | 75.3 | 88.1 | 79.6 | 91.3 | 86.2 | 99.7 | 100.2 | 95.3 | 91.8 | 92.1 |
| Had32-MinMax+ActOrder | 99.9 | 98.8 | 96.4 | 92.9 | 92.2 | 74.3 | 91.4 | 77.8 | 89.7 | 90.3 | 98.6 | 95.5 | 97.4 | 89.1 | 91.7 |
| Had32-MSE+ActOrder | 99.7 | 98.5 | 96.1 | 95.2 | 93.1 | 76.5 | 91.5 | 76.1 | 88.3 | 78.5 | 95.0 | 95.3 | 94.0 | 90.6 | 90.6 |
| Ident-MinMax+ActOrder | 97.9 | 98.0 | 94.6 | 92.4 | 89.7 | 67.0 | 82.3 | 73.2 | 86.0 | 67.4 | 90.4 | 93.5 | 85.2 | 85.4 | 85.9 |
| Ident-MSE+ActOrder | 98.9 | 97.0 | 95.1 | 92.0 | 87.6 | 67.2 | 84.4 | 65.9 | 83.2 | 62.0 | 92.1 | 92.2 | 87.8 | 88.3 | 85.3 |
| Ident-MSE+DefOrder | 96.0 | 98.6 | 94.6 | 91.6 | 85.8 | 65.3 | 83.0 | 70.7 | 84.5 | 71.7 | 91.7 | 86.8 | 87.3 | 85.3 | 85.2 |
| Ident-MinMax+DefOrder | 98.4 | 97.2 | 94.7 | 92.0 | 87.4 | 66.4 | 79.1 | 69.7 | 88.5 | 66.8 | 91.2 | 88.3 | 84.5 | 83.8 | 84.9 |

Paper's reading (p.28): on NVFP4 the full MR-GPTQ variant (Had16, MSE, ActOrder) is described as statistically significantly ahead, with all other NVFP4 variants within variance of each other; more than 4 points separate the top NVFP4 (96.6%) and top MXFP4 (92.3%) recoveries; on MXFP4 the gap between rotated and un-rotated variants is very large, the larger rotation (128 rather than 32) is judged clearly helpful, and for NVFP4 a rotation size equal to the group size is judged best.

My checks: the heat-map row means agree with the printed Average column to rounding and with Table 12 to within 0.02, except two MXFP rows where Table 12 is lower than the heat-map (Had128+MSE+ActOrder 91.86 vs 92.09; Had32+MSE+ActOrder 90.51 vs 90.60). In Table 12 the values 93.42 and 0.416 both occur in each of the two Had128+MinMax+ActOrder rows (NVFP: Standard STD 0.416 and Platinum 93.42; MXFP: Standard 93.42 with STD 0.416); possibly a coincidence.

### Tables 13-14 (App. K, pp.34-35): transform type and size, Llama-3-8B, 5-task average

Average of piqa, winogrande, hellaswag, arc-easy, arc-challenge (p.33). Only the Avg column is reproduced here; the per-task columns are in the PDF and I verified that every printed Avg equals the mean of its five task scores. FP16 = 0.7274 in both tables. The column headed Weight Quant is RTN or GPTQ; whether activations are quantized is not stated.

Table 13 (p.34), NVFP4. Identity transform: RTN 0.708, GPTQ 0.7124.

| Transform | Quantizer | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| DCT | RTN | 0.693 | 0.6905 | 0.6897 | 0.6957 | 0.7059 |
| DCT | GPTQ | 0.7029 | 0.6922 | 0.7116 | 0.7001 | 0.7074 |
| DST | RTN | 0.692 | 0.6903 | 0.7028 | 0.7013 | 0.6923 |
| DST | GPTQ | 0.6991 | 0.7075 | 0.705 | 0.7062 | 0.6971 |
| Hadamard | RTN | 0.6963 | 0.7017 | 0.6948 | 0.7072 | 0.7031 |
| Hadamard | GPTQ | 0.7056 | 0.7116 | 0.7059 | 0.7146 | 0.7102 |
| GSR | RTN | 0.6988 | 0.7024 | 0.702 | 0.703 | 0.6904 |
| GSR | GPTQ | 0.7033 | 0.7081 | 0.7094 | 0.7097 | 0.7137 |

Table 14 (p.35), MXFP4. Identity transform: RTN 0.6778, GPTQ 0.6841.

| Transform | Quantizer | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| DCT | RTN | 0.6787 | 0.6688 | 0.6782 | 0.6488 | 0.6707 |
| DCT | GPTQ | 0.6902 | 0.6751 | 0.6941 | 0.6908 | 0.6926 |
| DST | RTN | 0.6809 | 0.678 | 0.673 | 0.6675 | 0.6809 |
| DST | GPTQ | 0.6902 | 0.6917 | 0.6825 | 0.6912 | 0.6945 |
| Hadamard | RTN | 0.675 | 0.6936 | 0.6889 | 0.6851 | 0.6805 |
| Hadamard | GPTQ | 0.6923 | 0.6944 | 0.7027 | 0.697 | 0.6969 |
| GSR | RTN | 0.6796 | 0.6921 | 0.6833 | 0.6835 | 0.6781 |
| GSR | GPTQ | 0.6971 | 0.7028 | 0.6962 | 0.6941 | 0.6968 |

App. K's own conclusion (p.33): rotations give a small improvement over identity for MXFP and a minor degradation for NVFP with RTN, and transform sizes perform about the same. The bullet list on p.33 names Identity, DCT, Hadamard and GSR; the tables also contain DST.

My arithmetic: on NVFP4, none of the 20 transform configurations beats identity with RTN and 2 of 20 do with GPTQ (Hadamard-128 0.7146, GSR-256 0.7137); the group-matched Hadamard-16 is below identity for both (0.6963, 0.7056). On MXFP4, 14 of 20 beat identity with RTN and 18 of 20 with GPTQ; the best RTN row is the group-matched Hadamard-32 (0.6936), the best GPTQ rows are GSR-32 (0.7028) and Hadamard-64 (0.7027), with Hadamard-32 at 0.6944. Averaged over sizes, Hadamard and GSR are the two best families in both tables (GPTQ: 0.7096 and 0.7088 on NVFP4, 0.6967 and 0.6974 on MXFP4; DCT and DST are 0.7028 and 0.7030, 0.6886 and 0.6900). Table 14 has a misprint `0.d923` (DST-128 GPTQ, arc-challenge; the printed Avg implies about 0.4924), and its DST-16 RTN and DST-256 RTN rows are identical in all six entries.

### Scale-format study (App. C, pp.22-23; Fig. 8-9)

8-bit scale formats at a fixed group size of 16, measured as $\mathrm{MSE}^{rel}$ of weights and activations of the 15th block of Llama-3.1-8B-Instruct, per layer type (q, k, v, o, gate, up, down projections): EeMm with $e+m=7$, plus E8M0 (with the 4/3 factor of [52]) and INT8, against FP16 scales. Printed conclusions (p.23): E4M3 and E8M0 raise $\mathrm{MSE}^{rel}$ by 10% and 40% on average; formats with larger mantissa (E1M6 to E3M4) and INT8 are close to unquantized scales; activations behave similarly except `down_proj`, which is more heavy-tailed. E4M3's range is $[-448, 448]$ and its sign bit is never used, since a scale is non-negative (p.22). Curve values are not printed.

### Kernel and inference performance (pp.10, 26-27)

- Fig. 5 (p.10): one linear layer taken from Llama-3.3-70B, FlashInfer backend, plot title `Shape: 57344x8192 (OUTxIN)`, TFLOPs/s on B200 against batch size 1 to 8192. The ideal curves are measured matmul throughput without quantization-related overhead; the actual curves include Hadamards, quantization and scale computation.
- Text (p.10): layer-wise speedups up to about 3.6× on B200 (against a stated ceiling of 4×) and about 6× on RTX 5090 (ceiling 8×); MXFP4 has up to about 15% higher throughput than NVFP4 on B200. The introduction adds that the MXFP4 kernel can exceed the throughput of an ideal NVFP4 matmul (p.2).
- Fig. 6 (p.10): vLLM, Llama-3.3-70B, MXFP4, one B200, plot label `Prompt/Decode 32/128`, batch 32 to 8192; end-to-end speedup up to 2.2× over BF16, and close to 4× on an RTX 5090.
- Fig. 11 (App. F, p.26), RTX 5090. Left: one layer of an MXFP4-quantized Qwen3-32B, title `MXFP4 - Weight Shape: 51200x5120 (OUTxIN)`, curves torch BF16, Ideal W4A4 (no quant), Actual W4A4+Had32, Actual W4A4+Had128. Right (rendered page only): title `Qwen3-8B End-to-End Prefill Speedup MXFP4 vs. BF16 on RTX5090`, sequence lengths 32, 64, 128, batch 1 to 64, Transformers library. This is the source of the RTX 5090 end-to-end figure.
- Fig. 12 (App. G, p.26): Llama-3.3-70B-Instruct, one B200, vLLM; BF16, FP8, MR-NVFP4, MR-MXFP4 and weight-only (WO) NVFP4. Text: at large batch MR-MXFP4 reaches about 15,000 tok/s, 2.2× BF16 and 1.3× FP8 (p.26); at small batch the W4A4 kernels give little or no gain over BF16 and FP8; a weight-only micro-rotated FP4 scheme has about 20% lower latency than FP8 at small batch (pp.26-27).
- Dynamic act-order is said to cost 10-20% end to end (p.7); no measurement is shown.

## Ablations and sensitivity

All differences below are my arithmetic on the printed tables.

**Ingredient by ingredient (Table 12).** Recovery-point differences, Standard bench / Platinum bench:

| Comparison | NVFP | MXFP |
|---|---|---|
| MSE minus MinMax, rotated, group-size block | +0.45 / +2.80 | +0.99 / −1.22 |
| MSE minus MinMax, rotated, block 128 | +0.59 / +0.53 | +0.21 / −0.46 |
| MSE minus MinMax, Ident + ActOrder | +0.34 / +0.24 | +0.76 / −0.67 |
| MSE minus MinMax, Ident + DefOrder | +0.32 / −0.19 | +0.86 / +0.36 |
| ActOrder minus DefOrder, Ident + MinMax | −0.22 / −0.93 | +0.62 / +1.08 |
| ActOrder minus DefOrder, Ident + MSE | −0.20 / −0.50 | +0.52 / +0.05 |
| Group-size rotation minus Ident, MinMax + ActOrder | +0.04 / +0.50 | +3.01 / +5.80 |
| Group-size rotation minus Ident, MSE + ActOrder | +0.15 / +3.06 | +3.24 / +5.25 |
| Block-128 rotation minus Ident, MinMax + ActOrder | −0.32 / +0.15 | +3.64 / +6.39 |
| Block-128 rotation minus Ident, MSE + ActOrder | −0.07 / +0.44 | +3.09 / +6.60 |

- Rotation is the only ingredient with a large, consistent effect, and only on MXFP4 (+3 to +6.6 points).
- MSE scales help on the Standard bench in all 8 pairs (by 0.2 to 1.0) but lower MXFP Platinum recovery in 3 of 4 pairs.
- Static ActOrder is tested only with the identity transform. It is negative for NVFP in all 4 comparisons and positive for MXFP in all 4; all are within about one standard deviation. There are no rotated + DefOrder rows and no dynamic act-order rows.
- On the Standard bench the best NVFP configuration is plain GPTQ with MSE scales and no rotation or reordering (Ident+MSE+DefOrder, 96.38 ± 0.441), 0.05 above full MR-GPTQ (96.33 ± 0.163). On Platinum, full MR-GPTQ (96.57 ± 0.746) is 2.37 above the runner-up (94.20 ± 1.358); a Welch t on the printed means and standard deviations with n = 5 gives t ≈ 3.4, p ≈ 0.013. The paper reports no test.
- For MXFP on Platinum, Had128+MinMax versus Had32+MinMax differ by 0.59 (t ≈ 0.8) and Had128+MSE versus Had32+MSE by 1.35 (t ≈ 1.3). On the Standard bench the top MXFP row is Had32+MSE (93.78).
- PlatinumBench is presented as the less noisy benchmark (p.9, p.28), but its seed standard deviation is larger than the Standard bench's in 15 of the 16 rows of Table 12. Its spread between variants is also larger.

**Rotation size across models (Tables 3-9).** See the means under Tables 3-9: block 128 beats the group-size block for MXFP GPTQ on 6 of 7 models; the group-size block beats 128 for NVFP GPTQ on 4 of 7; for MXFP RTN, 128 wins on all four Llama models and 32 on all three Qwen models.

**Transform type (App. K).** Hadamard and GSR ahead of DCT and DST; sizes roughly equivalent; no variance reported for these tables.

**Scale format (App. C).** E4M3 +10% and E8M0 +40% $\mathrm{MSE}^{rel}$ over FP16 scales at group 16; more mantissa bits or INT8 are near-lossless. Only layer-level error, no end-to-end accuracy.

**Scale re-fit (App. H, Table 11).** MXFP4† recovers +1.3 to +6.5 points in 7 of 8 cells and loses 1.8 in one.

**Element type (App. D; Tables 1, 3-5, 10).** NVINT4 with MR-GPTQ is above NVFP4 with MR-GPTQ on Llama 1B, 3B, 8B (87.4, 96.3, 97.1 against 87.3, 93.7, 95.8). MXINT4 is below MXFP4 everywhere (MR-GPTQ 72.6, 91.2, 91.9 against 79.8, 92.7, 93.3). NVINT4/MXINT4 with GPTQ or MR-GPTQ exist only for the three small Llama models; RTN rows exist for Qwen3 8B and 14B as well.

**Weight versus activation error (Tables 1 and 2).** Share of the W4A4 recovery loss that weight-only quantization already incurs: INT4 RTN 31%, INT4 GPTQ 41%, NVFP4 RTN 37%, NVFP4 GPTQ 50%, MXFP4 RTN 36%, MXFP4 GPTQ 31%; with rotation, 42% (INT4), 52% (NVFP4), 60% (MXFP4). On MXFP4, rotation lowers weight-only recovery by 2.07 and raises W4A4 recovery by 1.43, so its W4A4 benefit comes from the activation side.

**Seeds.** Five seeds of calibration sampling on one model (App. J). No seed variance for any other model, for Table 1's individual rows, or for Tables 13-14.

**PTQ versus QAT.** See the 4-model means under Table 10.

## Limitations

### Stated by the authors

- No format is lossless and microscaling alone does not restore accuracy (p.8); even weight-only quantization costs about 2% (p.16).
- The analysis in Sec. 3.1 does not quantize the scale and assumes normalised values (p.4).
- Lemma 1's proof rests on an assumed independence of quantization error and signal (p.24).
- The standard evaluation harness has trouble separating method variants, which the authors attribute to evaluation noise (pp.27-28).
- The kernels were not optimised for small batches and give little or no gain there; weight-only quantization is preferable in that regime (p.26).
- NVINT4 and MXINT4 are not in the OCP standard and are evaluated only in simulation (p.10); Table 10 labels them hypothetical.
- MXFP4† requires the weight and activation tensors of a layer to share the same exponent step $\alpha$ (p.27).
- Qwen3 is evaluated with thinking mode off (p.16).
- There is no limitations section.

### Mine

Claims the tables do not support, or support only partly:

- The abstract's claim that MR-GPTQ matches or outperforms state-of-the-art accuracy. On NVFP4, plain GPTQ is ahead on 4 of 7 models and on the 7-model mean (96.04 vs 95.67), and plain RTN beats MR-GPTQ on 4 of 7 (Table 10). Its Table 1 lead over GPTQ (75.84 vs 75.72) is inside the stated 0.3 standard deviation and rests on a GPTQ row whose printed scores average 76.06.
- The introduction's claim that MR-GPTQ brings MXFP4 within 1-2% of NVFP4 (p.2). Table 10 gaps to NVFP4 MR-GPTQ are 7.5, 1.0, 2.5, −0.1, 2.2, 1.6, 2.7; three of seven are within 2 points.
- The abstract's claim that NVFP4's small group size provably neutralises outlier mitigation. Lemma 2 has no proof in the PDF, is asymptotic in $G$, and its regime is far from $G=16$; Lemma 1 uses an independence assumption. The small-$G$ direction is argued, not proven. (The effect itself is supported empirically: RTN + HT16 is below RTN on all 7 models, and my Monte Carlo of the model reproduces it.)
- The main-text summary of App. K, that a Hadamard matched to the group size is best on average (p.8). Not true for NVFP4 in Table 13, and App. K itself concludes that sizes perform about the same (p.33). Tables 3-9 favour block 128 for MXFP4 GPTQ.
- The claim that static act-order matches the gains of dynamic act-order (p.7). No dynamic act-order result is reported, and Table 12 shows no gain from ActOrder on NVFP4.
- The statement that error splits roughly evenly between weight and activation quantization (p.8). True for NVFP4 GPTQ (50%); for RTN and for MXFP4 GPTQ the weight share is 31 to 37%.
- The statement that weight-only results closely follow the W4A4 findings (p.8). For MXFP4 the sign of the rotation effect flips between Table 2 and Table 1.
- The statement that real-kernel accuracies are slightly lower than simulation (p.9). Several are higher (NVFP RTN 94.80 vs 94.67; MXFP RTN 88.10 vs 87.83; MXFP GPTQ 89.66 vs 89.47).
- The statement that larger rotations clearly help MXFP4 (p.28). On Platinum the differences are about one standard deviation; on the Standard bench the best MXFP row uses block 32.
- The abstract's 4× end-to-end speedup on RTX 5090 is a prefill speedup of Qwen3-8B under the Transformers library (Fig. 11 right), while the B200 figure is Llama-3.3-70B in vLLM with a 32/128 prompt/decode split. The abstract names FP16 as the baseline; the figures use BF16. The stated ceilings of 4× and 8× are not explained.

Unmatched or weak baselines:

- QuaRot is run with RTN weights only, and the weight quantizer under SpinQuant is not stated; QuaRot + GPTQ on FP4 is missing, so the conclusion that global rotations do not help is established against RTN only.
- SmoothQuant's $\alpha=0.6$ was selected as the best value in the authors' experiments, on unspecified data, possibly the evaluation tasks.
- INT4 has no SmoothQuant, QuaRot, SpinQuant or MR-GPTQ rows; AWQ appears only weight-only.
- SmoothQuant ties the best NVFP4 result yet is not combined with GPTQ or MR-GPTQ.
- QAT uses 92,995 instruction samples against 1024 calibration sequences for PTQ, and exists for 4 of 7 models. Whether the Tülu 3 data overlaps the evaluation task distributions is not discussed.
- INT8/FP8 rows are undocumented and, in Tables 3 and 4, computed against a different FP16 average.
- Table 10 mixes real-kernel rows (NVFP4, MXFP4) with simulated rows (NVINT4, MXINT4).

Evaluation scope:

- Accuracy on four leaderboard tasks plus PlatinumBench only; no perplexity, no long-form generation, no code tasks.
- Seeds and variance only for Llama-3.1-8B; rankings on other models are single runs, and one of them (Qwen-32B MXFP) moves by 20 GSM8k points between methods.
- KV cache and attention matmuls are not quantized or discussed; nothing below 4 bits.
- No calibration ablation (dataset, number of sequences, sequence length).

Unreported cost:

- No quantization time or memory for GPTQ, MR-GPTQ, the scale search or QAT.
- Inference overhead of rotation plus quantization is shown only as curves; the only printed figures are the headline speedups.
- MXFP4† has no throughput number and no statement of hardware support.

Theory:

- The Laplace model is fitted to aggregate histograms (Fig. 2); printed kurtosis is 1.47 for weights and 8.75 for activations, so neither matches a Laplace closely.
- Lemma 3's Assumption 3 fails for the paper's own $p$ and $G$ as printed; Lemma 4 needs a density that is nearly flat per octave.
- The dead-zone quantity that Lemma 2 analyses is about 5 to 13% of the modelled error at practical $G$ (my Monte Carlo).

Internal inconsistencies and misprints (all checked on the rendered pages):

- Table 1 NVFP4 GPTQ average; Table 2 FP16 row; Table 3 and 4 INT8/FP8 recoveries; Table 4 NVINT4 GPTQ (73.44) against Table 10 (92.5); Table 5 `7364`; Table 14 `0.d923` and a duplicated DST row; Table 12 against the Fig. 13b averages for two MXFP rows; Table 11 MXFP4 MR-GPTQ 93.6 against 93.31 and 93.3.
- p.10 cites Tables 1 and 7 and Figure 7 for the NVINT4 claim; Table 7 (Qwen-8B) has no NVINT4 rows.
- p.8 gives the RTN + HT rotation size as 32 for all formats.
- The Qwen-3 models are cited as [55], which is the Qwen2.5 technical report (p.14).
- App. H: Eq. 2 lacks the division by 255, the text and the clamp disagree on the code range, and Eq. 4 switches subscripts.
- MicroQAT (Table 4) is undefined; App. K's list omits DST.
- The word variance on p.8 appears to mean standard deviation.

## Relation to other work in this project

- **LLM-FP4** (`LLM-FP4.md`). That paper quantizes to FP4 formats (E2M1 among them) with one real-valued scale per tensor for activations and per channel for weights, plus a per-channel power-of-two shift; its note records naive MinMax FP4 at W4A4 collapsing to chance on LLaMA-7B (37.4 average) and the full method reaching 58.1 against 66.3 in full precision. Here plain RTN in NVFP4 keeps 94.67% recovery on Llama-3.1-8B (Table 1), and the same blocks with integer elements (NVINT4 RTN) keep 95.18%. Models and tasks differ, so the numbers are not comparable, but together the two papers say the gain at A4 comes from block-level scales, not from the FP element type. This paper's NVINT4 result contradicts the reading that FP4 elements are intrinsically better than INT4.
- **BF16 trade-offs** (`BF16Tradeoffs.md`, same group). That study excluded W4A4 for lack of framework support; this paper supplies the kernels and the vLLM integration. Its W4A16 INT4 GPTQ (group 128, MSE clipping) recovered 98.72% of Leaderboard V1 on Llama-3.1-8B; here weight-only NVFP4 and INT4 group-32 recover 97 to 98% on a 4-task subset and W4A4 NVFP4 about 96%. The recovery metric is the same ratio.
- **GPTQ** (`GPTQ.md`) and **GPTQ as Babai** (`2507.18553-gptq-babai.md`). MR-GPTQ keeps GPTQ's objective and damping. Its static ordering is exactly the setting analysed in the Babai note: per-coordinate scales fixed before any update, then a permutation, which commutes with the diagonal scale. That note records the authors' remark that MXFP4/NVFP4 with absmax scales are effectively clipping-free so their error bound applies; the bound is derived for a uniform lattice, and FP4 levels are not uniform, so whether it transfers is open (mine). The Babai note also reports that act-order shrinks the bound's trace for Q/K/V and gate/up layers but barely for O and down layers; Table 12 here shows no measurable accuracy gain from ActOrder on NVFP4. The act-order heuristic is not in the GPTQ note; it comes from the released GPTQ code [FROM MEMORY].
- **QuaRot** (`QuaRot.md`) and **SpinQuant** (`SpinQuant.md`). Both make a global rotation the key to INT4 W4A4 with per-token activation scales. Here both fall below un-rotated RTN on NVFP4 and QuaRot collapses on MXFP4 (Table 1). This contradicts the expectation that rotation always helps A4, though only for small-group formats and only with RTN weights under the rotation. QuaRot's own group-size table (smaller weight groups help after rotation, on an integer grid) agrees with my model check: the INT4 grid gains from rotation at every $G$, the FP4 grid only above $G\approx16$.
- **DuQuant** (`DuQuant.md`). The closest structural precedent: block-diagonal rotations applied online to every linear input, with larger blocks monotonically better up to 128 and about 9% runtime overhead in that note. MR-GPTQ uses fixed Hadamard blocks tied to the group size, fuses rotate and quantize in one kernel, and finds larger blocks are not uniformly better (worse than group-size blocks for NVFP4 GPTQ on 4 of 7 models, better for MXFP4 GPTQ on 6 of 7). DuQuant quantizes per channel and per token, the large-group regime where this paper's crossover argument predicts rotation should help.
- **SmoothQuant** (`SmoothQuant.md`). Reported elsewhere in the project as collapsing at integer W4A4; here, with 16-element groups, it ties the best NVFP4 result (95.90). Channel-scale migration is competitive again once groups are small.
- **AWQ** (`AWQ.md`). The AWQ note already shows AWQ, GPTQ and RTN within about 0.05 perplexity at INT4 group 128. At groups of 16 and 32 the same holds: AWQ 98.06 vs RTN 98.02 on NVFP4, and AWQ below RTN on MXFP (Table 2).
- **QuIP** (`2307.13304-quip.md`). Incoherence processing by rotation is treated there as a general preprocessing step for weights. Table 2 here shows rotation lowering weight-only recovery on both FP4 formats.
- **QServe** (`QServe.md`) and **Atom** (`Atom-verified.md`). QServe's note records that W4A4 with per-group scales was slow on earlier GPUs because dequantization sat in the GEMM main loop. Native FP4 tensor-core support removes that argument on Blackwell. Atom reorders channels at run time at a claimed cost below 0.5%; this paper puts dynamic act-order at 10-20% and avoids it.
- **KV-cache work** (`KVQuant.md`, `QuaRot.md`). Not comparable: the KV cache is left alone here.

## Open questions and research hooks

1. **A non-asymptotic rule for when to rotate.** Write $\mathrm{MSE}(G)$ for absmax block scaling as in-range rounding plus dead-zone terms using order statistics of the block maximum, for a given element grid and tail weight. Check it against Fig. 3 and against end-to-end recovery. My Monte Carlo already gives the FP4 crossover between 16 and 32 and a gain at every group size for INT4; the open part is real tensors with a quantized scale.
2. **Per-layer rotation choice.** Rotation hurts weight-only quantization on both formats (Table 2) and helps MXFP4 only once activations are quantized. Weights (kurtosis 1.47) and activations (8.75) want different treatment but must share $H_k$. Test choosing rotate or not, and the block size, per layer from measured activation kurtosis.
3. **An element grid designed for rotated data.** After rotation the data are Gaussian (kurtosis 0.02 and 0.05, Fig. 2), so a fixed 15-level grid optimal for the absmax-normalised Gaussian at $G=16$ can be computed once. NVINT4 with rotation already beats NVFP4; test whether a Lloyd-Max style grid beats both in simulation.
4. **Scale format.** App. C says E4M3 costs 10% and E8M0 40% in $\mathrm{MSE}^{rel}$ while E3M4 and INT8 scales are near-lossless, and E4M3 wastes its sign bit. Measure end-to-end recovery for an unsigned 8-bit scale with more mantissa bits at $G=16$ and $G=32$, including whether its range still covers the scales in Fig. 4.
5. **MXFP4† under GPTQ.** Explain the −1.8 on Qwen3-8B (Table 11): is the fitted scale grid fixed before or after error propagation, and how are $s_{\min}$, $s_{\max}$ set for activations at run time? Measure the throughput cost of a fractional-exponent scale.
6. **Fill the missing ablation cells.** Had16+DefOrder and Had32+DefOrder, dynamic act-order (accuracy and the claimed 10-20% slowdown), with seeds, on at least one more model. As printed, static ActOrder has no demonstrated benefit on NVFP4.
7. **Scale objective aligned with output error.** MSE scales help the Standard bench and hurt MXFP on Platinum. Replace weight-space MSE by a Hessian-weighted criterion and see whether the two benchmarks then agree.
8. **Variance on larger models.** Repeat the five-seed protocol on Qwen3-32B and Llama-3.3-70B, where single runs move by several recovery points on GSM8k alone.
9. **GPTQ on integer microscaling at 3B.** Reproduce the HellaSwag collapse of NVINT4 and MXINT4 GPTQ in Table 4 and decide between a broken run and an instability of un-rotated GPTQ on these grids; reconcile with Table 10.
10. **Stronger rotation baselines.** QuaRot + GPTQ and SpinQuant + GPTQ in NVFP4 and MXFP4, to test whether the negative result for global rotations survives a better weight quantizer.
11. **SmoothQuant plus (MR-)GPTQ on NVFP4.** SmoothQuant alone ties the best row; test additivity.
12. **KV cache and attention matmuls in NVFP4/MXFP4.** Untested here; needed for a full W4A4KV4 comparison with QuaRot-style pipelines.
13. **Error concentration on outliers after rotation.** In my Monte Carlo the original top coordinate carries up to 12% more error than average on the FP4 grid. Check on real activations whether a per-group gain correction removes it.
14. **Small-batch deployment.** The paper recommends weight-only micro-rotated FP4 at small batch (p.26), but Table 2 shows rotation lowers weight-only accuracy. Measure which weight-only configuration is actually best per format.

## Reproducibility

- **Code and models (p.11).** FP-Quant repository for quantization and evaluation, QuTLASS for kernels, a Hugging Face collection of MR-GPTQ models (URLs in the header). QuTLASS is described as v1.0, built on NVIDIA CUTLASS, with SM100 and SM120 implementations (p.7).
- **Stated hyperparameters.** 1024 FineWeb calibration sequences for GPTQ and for SpinQuant; Hessian damping $\lambda=10^{-2}$; absmax scales and default column order for plain GPTQ; SmoothQuant $\alpha=0.6$; INT4 baseline with group 32 and FP16 scales (all p.8). Rotation block equal to the group size (16 for NVFP4, 32 for MXFP4) or 128 (Tables 3-10). QAT on 92,995 Tülu 3 samples with a balanced generalized JSD loss (p.9). Kernel block sizes $k\in\{16,32,64,128\}$ (p.8).
- **Seeds.** Five seeds of calibration sampling for the variance study (p.8, p.28, Fig. 14 caption). Seed values are not given. Whether main-table entries are single runs or seed means is not stated.
- **Not stated.** Calibration sequence length; GPTQ block size; whether layer inputs for calibration are full-precision or quantized and whether calibration is sequential; the scale-search grid, iteration count and initialisation; the fixed scale setting used for rotated MXFP4; the activation scale rule per table row; which layers count as linear layers; QAT optimiser, schedule and duration; evaluation harness versions, few-shot settings and decoding parameters; vLLM version; model revisions.
- **Runtime.** No quantization time, memory or hardware is reported. Inference performance is given as plots plus the headline factors listed above.
- **My verification scripts** (table arithmetic and the Monte Carlo of Sec. 3.1) are not part of this repository; the numbers they produced are given above and are reproducible from the printed tables and Definitions 1-3.
