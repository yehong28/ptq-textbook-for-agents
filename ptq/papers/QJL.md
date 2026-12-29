# QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead

- **Title check (p.1)**: the title printed on page 1 is "QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead". It matches the assigned paper and the filename.
- **PDF**: `ptq/inbox/pdf/QJL.pdf` (13 pages)
- **Authors and affiliations (p.1)**: Amir Zandieh (Independent Researcher); Majid Daliri (New York University); Insu Han (Adobe Research; a footnote says the work was done while at Yale University)
- **Venue or status (p.1)**: no venue is printed. The title block carries only the date July 19, 2024, so this version is a preprint. [FROM MEMORY] the paper later appeared at AAAI 2025; not stated in this PDF.
- **arXiv stamp (p.1 margin)**: arXiv:2406.03482v2 [cs.LG], 18 Jul 2024
- **Code (p.1, abstract)**: https://github.com/amirzandieh/QJL

## Read coverage

- 13 pages total. Pages 1-10 (abstract, Sections 1-4, Tables 1-2) and the Figure 3 block at the top of p.11 were read in full. The reference list (39 entries, pp.10-13) was skimmed. [verifier] The verification pass read all 13 pages in full, the 39 reference entries included.
- This version has no appendix, no conclusion, no limitations section and no separate related-work section. The body ends on p.10 with the paragraph that discusses Table 2 and goes straight to the references.
- Read both ways: the page-marked text `ptq/inbox/text/QJL.txt`, and all five rendered chunks under `ptq/inbox/text/2406.03482/` (p001-003 through p013-013), which carry the original page layout; `ptq/inbox/pdf/QJL.pdf` itself was not opened separately. Every equation, Algorithm 1, both tables and all three figures were seen as typeset.
- Not printed: the plotted values in Figure 2 (3-D surface plots, p.9) and Figure 3 (timing curves, p.11). Neither figure prints values, so the first pass gave only axis ticks and the qualitative order of the curves.
- [verifier] The Figure 3 values are not lost. The three panels sit in the PDF chunk as vector drawings, so every marker has exact coordinates, and the tick marks of the same drawing turn those coordinates into data values. The four time ticks of each panel lie exactly on a straight line. The eight markers of each series are exactly one octave apart, with the "2k" and "8k" ticks (and "1k" in panel c) exactly on markers and the "32k" and "64k" ticks 2.4% to the left of the last two, which is what 32,000 and 64,000 are against 32,768 and 65,536. The paper prints no timing number to cross-check against; the recovered values agree with the curves as rendered at high magnification. They are labelled "recovered" below: read from the figure, not printed by the authors. Figure 2 is also a vector drawing, but of a projected 3-D surface; its values were not recovered, and the only readings added for it are by eye.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic, simulation or criticism. [verifier] = added or changed by the independent verification pass (see the Verification log at the end). Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs.

## Core problem

Scope first: this paper quantizes only the KV cache (activations stored between decode steps). Weights stay FP16 or BF16, no other activation is quantized, and no calibration set is used. Its use for a weight-PTQ project is a data-oblivious quantizer that comes with a proof instead of a calibration recipe, an explicit argument about what scales and zero-points cost in storage, and one KV comparison at 3 bits per number against KIVI (also 3 bits) and KVQuant (4.3 bits, p.9) [verifier: bit-widths of the baselines added].

What fails without the method, as the paper frames it:

1. The KV cache grows with sequence length and has to be loaded for every generated token, which gives low arithmetic intensity and leaves GPU cores idle (pp.1-2, p.4).
2. Existing KV quantizers group the data into blocks, channel-wise or token-wise, and store at least a scale and a zero point per block in full precision. The paper puts this overhead at about 1 or 2 extra bits per quantized number, depending on block size (abstract p.1; p.2). [mine] The arithmetic is not printed: two FP16 constants are 32 bits per block, which is 1 bit per number at block size 32 and 2 bits at block size 16.

The claimed fix (pp.1-3): multiply each key by a random Gaussian matrix and keep only the sign bits, plus the key's norm. The query gets the same projection but is not quantized. The resulting inner-product estimate is unbiased (Lemma 3.2), concentrates like a JL estimate (Lemma 3.5), and gives attention scores within a factor 1 ± 3ε (Theorem 3.6). Nothing is grouped, so no per-block constants are stored; the quantizer does not depend on the data and needs no tuning (p.3). Values use ordinary per-token quantization, as in KIVI and KVQuant (p.3, p.8). Headline claims: 3 bits per floating-point number (FPN), more than fivefold less cache memory, no accuracy drop, faster runtime (abstract p.1; p.3).

## Mathematics

### Setting (Sec. 2, p.4)

$q_i,k_i,v_i\in\mathbb R^d$ are the query, key and value embeddings of token $i$, and $n$ is the number of tokens so far. The formulas model one attention computation with no $1/\sqrt d$ factor, no mask and no positional encoding. Attention output (Eq. 1) and scores (Eq. 2):

$$o_n=\sum_{i\in[n]}\mathrm{Score}(i)\,v_i$$

$$\mathrm{Score}:=\mathrm{softmax}\big([\langle q_n,k_1\rangle,\langle q_n,k_2\rangle,\dots,\langle q_n,k_n\rangle]\big)$$

Computing Eq. 2 exactly costs $O(nd)$ (p.4).

### Definition 3.1: quantizer and estimator (pp.4-5)

$S\in\mathbb R^{m\times d}$ has i.i.d. $\mathcal N(0,1)$ entries. Quantizer (Eq. 3) and inner-product estimator (Eq. 4), both p.5:

$$\mathcal H_S(k):=\mathrm{sign}(Sk)\in\{-1,+1\}^m$$

$$\mathrm{Prod}_{\mathrm{QJL}}(q,k):=\frac{\sqrt{\pi/2}}{m}\,\lVert k\rVert_2\,\big\langle Sq,\ \mathcal H_S(k)\big\rangle$$

The estimator is asymmetric: the key is projected and reduced to signs, the query is projected and kept in full precision. The paper's reason (p.5): quantizing both sides gives an unbiased estimate of the angle between the vectors [ref. 6, Charikar], and taking a cosine of an angle estimate is biased. [mine] The identity behind that remark is not printed: for $\theta=\angle(q,k)$, $\mathbb E[\mathrm{sign}(s^\top q)\,\mathrm{sign}(s^\top k)]=1-2\theta/\pi$, so the two-sided sign product is unbiased for $1-2\theta/\pi$ and any nonlinear map of it to $\cos\theta$ is biased by Jensen.

### Lemma 3.2: unbiasedness (p.5)

$$\mathbb E_S\big[\mathrm{Prod}_{\mathrm{QJL}}(q,k)\big]=\langle q,k\rangle\qquad\text{for all }q,k\in\mathbb R^d$$

Proof, following p.5 with the skipped steps filled in.

1. Let $s_1,\dots,s_m$ be the rows of $S$ and $q^{\perp k}:=q-\frac{\langle q,k\rangle}{\lVert k\rVert_2^2}\,k$. Using $t\cdot\mathrm{sign}(t)=\lvert t\rvert$:

$$\mathrm{Prod}_{\mathrm{QJL}}(q,k)=\frac{\sqrt{\pi/2}}{m}\sum_{i\in[m]}\Big(\frac{\langle q,k\rangle}{\lVert k\rVert_2}\,\lvert s_i^\top k\rvert+\lVert k\rVert_2\;s_i^\top q^{\perp k}\;\mathrm{sign}(s_i^\top k)\Big)$$

2. The rows are identically distributed, so

$$\mathbb E_S[\mathrm{Prod}_{\mathrm{QJL}}]=\sqrt{\pi/2}\,\Big(\frac{\langle q,k\rangle}{\lVert k\rVert_2}\,\mathbb E\lvert s_1^\top k\rvert+\lVert k\rVert_2\,\mathbb E\big[s_1^\top q^{\perp k}\,\mathrm{sign}(s_1^\top k)\big]\Big)$$

3. Put $x:=s_1^\top k$ and $y:=s_1^\top q^{\perp k}$. Fact 3.3 (p.5): if a vector has i.i.d. $\mathcal N(0,\sigma^2)$ entries, its image under a matrix $A$ is $\mathcal N(0,\sigma^2AA^\top)$. [mine] The application is not written out: take $A$ with rows $k^\top$ and $(q^{\perp k})^\top$. Then $(x,y)$ is jointly Gaussian with off-diagonal covariance $\langle k,q^{\perp k}\rangle=0$, so $x$ and $y$ are independent and $\mathbb E[y\,\mathrm{sign}(x)]=\mathbb E[y]\,\mathbb E[\mathrm{sign}(x)]=0$.

4. $x\sim\mathcal N(0,\lVert k\rVert_2^2)$. Fact 3.4 (p.6): for $x\sim\mathcal N(0,\sigma^2)$ and integer $\ell$,

$$\mathbb E\lvert x\rvert^\ell=\sigma^\ell\,2^{\ell/2}\,\Gamma\big(\tfrac{\ell+1}{2}\big)\big/\sqrt\pi$$

[mine] At $\ell=1$ this is $\mathbb E\lvert x\rvert=\lVert k\rVert_2\sqrt{2/\pi}$, so $\mathbb E_S[\mathrm{Prod}_{\mathrm{QJL}}]=\sqrt{\pi/2}\cdot\frac{\langle q,k\rangle}{\lVert k\rVert_2}\cdot\lVert k\rVert_2\sqrt{2/\pi}=\langle q,k\rangle$.

What each ingredient does [mine]: $\sqrt{\pi/2}$ undoes $\mathbb E\lvert\mathcal N(0,1)\rvert=\sqrt{2/\pi}$; the stored norm restores the scale that the sign discards; leaving the query unquantized makes the cross term vanish exactly instead of approximately. Assumptions: each row is $\mathcal N(0,I_d)$ and $S$ is independent of $q$ and $k$. Independence between rows is not needed here.

### Lemma 3.5: concentration (p.6)

Statement as printed: if $m\ge\frac43\cdot\frac{1+\varepsilon}{\varepsilon^2}\log\frac2\delta$ then

$$\Pr_S\big[\,\lvert\mathrm{Prod}_{\mathrm{QJL}}(q,k)-\langle q,k\rangle\rvert>\varepsilon\,\lVert q\rVert_2\lVert k\rVert_2\,\big]\le\delta$$

Proof as printed (p.6):

1. $\mathrm{Prod}_{\mathrm{QJL}}=\frac1m\sum_i z_i$ with i.i.d. terms $z_i:=\sqrt{\pi/2}\,\lVert k\rVert_2\;s_i^\top q\;\mathrm{sign}(s_i^\top k)$.
2. Moments (Eq. 5), from Fact 3.4 with $\sigma=\lVert q\rVert_2$ and $\lvert\mathrm{sign}\rvert=1$:

$$\mathbb E\lvert z_i\rvert^\ell=\big(\sqrt{\pi/2}\,\lVert k\rVert_2\big)^\ell\,\mathbb E\lvert s_i^\top q\rvert^\ell=\big(\sqrt\pi\,\lVert k\rVert_2\lVert q\rVert_2\big)^\ell\cdot\frac{\Gamma((\ell+1)/2)}{\sqrt\pi}$$

3. Moment growth:

$$\mathbb E\lvert z_i\rvert^\ell=\mathbb E\lvert z_i\rvert^2\cdot\big(\sqrt\pi\,\lVert k\rVert_2\lVert q\rVert_2\big)^{\ell-2}\cdot\frac{\Gamma((\ell+1)/2)}{\Gamma(3/2)}\ \le\ \mathbb E\lvert z_i\rvert^2\cdot\Big(\frac23\lVert k\rVert_2\lVert q\rVert_2\Big)^{\ell-2}\cdot\frac{\ell!}{2}$$

4. Bernstein's inequality (the paper points to Corollary 2.11 of its ref. 5), as printed:

$$\Pr_S\big[\lvert\mathrm{Prod}_{\mathrm{QJL}}-\langle q,k\rangle\rvert>t\big]\le2\exp\Big(\frac34\cdot\frac{m\,t^2}{\lVert k\rVert_2^2\lVert q\rVert_2^2+\lVert k\rVert_2\lVert q\rVert_2\,t}\Big)$$

5. With $t=\varepsilon\lVert q\rVert_2\lVert k\rVert_2$ this becomes $2\exp\big(\frac34\cdot\frac{m\varepsilon^2}{1+\varepsilon}\big)$, which gives the stated $m$.

My checks of this proof [mine]. Write $a:=\lVert q\rVert_2\lVert k\rVert_2$ and $c:=\cos\angle(q,k)$.

- **Sign typo.** Both exponentials on p.6 are printed without a minus sign. They must be negative; as printed the bound exceeds 1.
- **Second moment and exact variance.** Eq. 5 at $\ell=2$ gives $\mathbb E z_i^2=\frac\pi2a^2$ (since $\Gamma(3/2)=\sqrt\pi/2$). With Lemma 3.2 this gives, for i.i.d. rows, a formula the paper never prints:

$$\mathrm{Var}\big[\mathrm{Prod}_{\mathrm{QJL}}(q,k)\big]=\frac{\frac\pi2\lVert q\rVert_2^2\lVert k\rVert_2^2-\langle q,k\rangle^2}{m}=\frac{(\pi/2-c^2)\,a^2}{m}$$

- **Step 3 holds for every $\ell\ge2$.** The ratio of the two sides, $\rho(\ell)=\big(\tfrac{3\sqrt\pi}{2}\big)^{\ell-2}\cdot\frac{2\,\Gamma((\ell+1)/2)}{\Gamma(3/2)\,\ell!}$, satisfies $\rho(2)=\rho(3)=1$ and $\rho(\ell+2)/\rho(\ell)=\frac{9\pi/8}{\ell+2}\le0.884$. So $2/3$ is the smallest constant that works; it is tight at $\ell=3$.
- **The constant in step 4 does not follow from steps 2-3.** [FROM MEMORY] Bernstein's inequality in the moment form of Boucheron, Lugosi and Massart (Theorem 2.10 and Corollary 2.11 of their book; the paper's ref. 5 is the 2003 lecture notes of Boucheron, Lugosi and Bousquet): if $\sum_i\mathbb EX_i^2\le v$ and $\sum_i\mathbb E(X_i)_+^\ell\le\frac{\ell!}{2}v\,c_B^{\ell-2}$ for $\ell\ge3$, then $\Pr[\sum_i(X_i-\mathbb EX_i)\ge t]\le\exp\big(-\frac{t^2}{2(v+c_Bt)}\big)$. Here $v=m\cdot\frac\pi2a^2$, $c_B=\frac23a$, and the mean deviating by $t$ is the sum deviating by $mt$, so

$$\Pr_S\big[\lvert\mathrm{Prod}_{\mathrm{QJL}}-\langle q,k\rangle\rvert>t\big]\le2\exp\Big(-\frac{m\,t^2}{\pi a^2+\frac43a\,t}\Big)$$

  The printed bound, with its sign corrected, is $2\exp\big(-\frac{mt^2}{\frac43a^2+\frac43at}\big)$: it has $\frac43$ where the paper's own second moment gives $\pi$. The sketch size that actually follows is

$$m\ \ge\ \frac{\pi+\frac43\varepsilon}{\varepsilon^2}\,\ln\frac2\delta$$

  so the leading constant is $\pi\approx3.14$, not $\frac43$; a factor $3\pi/4\approx2.36$ at small $\varepsilon$.
- **The printed lemma is false for near-orthogonal pairs, not just loose.** If $\langle q,k\rangle=0$, then $s_i^\top q$ is independent of $\mathrm{sign}(s_i^\top k)$, so every $z_i$ is exactly $\mathcal N(0,\frac\pi2a^2)$ and the failure probability is exactly $\mathrm{erfc}(\varepsilon\sqrt{m/\pi})$. For $\varepsilon=0.1$, $\delta=0.01$ the lemma asks for $m=778$ (reading $\log$ as the natural logarithm, which is what inverting the exponential requires), and the exact failure probability is $0.026>\delta$. The displayed tail bound of step 5 is violated whatever the base of the logarithm: at $m=778$, $\varepsilon=0.1$ it claims $2e^{-5.30}=0.0099$ against the exact $0.026$. A Monte Carlo check is in the table at the end of this section.
- **Comparison with the unquantized JL estimate.** For $\frac1m\langle Sq,Sk\rangle$ the variance is $(1+c^2)a^2/m$ (Isserlis). The ratio QJL/JL is $(\pi/2-c^2)/(1+c^2)$: 1.57 at $c=0$, 1 at $\lvert c\rvert=0.534$, 0.29 at $\lvert c\rvert=1$. The paper says (p.6) that its constants are even smaller than those of the unquantized transform and that the sign bit therefore costs no accuracy. That holds only for well-aligned pairs, and there the gain comes from storing $\lVert k\rVert_2$ exactly, which plain JL does not do. For near-orthogonal pairs the sign bit costs a factor $\pi/2$ in variance.

### Theorem 3.6: attention scores (p.7)

Algorithm 1 stores $\tilde k_i=\mathrm{sign}(Sk_i)\in\{-1,+1\}^m$ and $\nu_i=\lVert k_i\rVert_2$. Statement as printed: if $\max_{i\in[n]}\lVert k_i\rVert_2\le r$, $\lVert q_n\rVert_2\le r$ and $m\ge2r^2\varepsilon^{-2}\log n$, then with probability $1-\frac{1}{\mathrm{poly}(n)}$, simultaneously for all $i\in[n]$,

$$\big\lvert\widetilde{\mathrm{Score}}(i)-\mathrm{Score}(i)\big\rvert\le3\varepsilon\cdot\mathrm{Score}(i)$$

Proof as printed (p.7): the estimate on line 6 of Algorithm 1 equals $\mathrm{Prod}_{\mathrm{QJL}}(q_n,k_j)$. By Lemma 3.5, with probability at least $1-1/n^{3/(2+2\varepsilon)}$,

$$\big\lvert\widetilde{qK}(j)-\langle q_n,k_j\rangle\big\rvert\le\frac{\varepsilon}{r^2}\,\lVert q_n\rVert_2\lVert k_j\rVert_2\le\varepsilon$$

A union bound over $j\in[n]$ and the softmax give $\widetilde{\mathrm{Score}}(i)\in e^{\pm2\varepsilon}\,\mathrm{Score}(i)\subseteq(1\pm3\varepsilon)\,\mathrm{Score}(i)$.

Steps filled in and checked [mine]:

- **Softmax step.** If every logit moves by at most $\varepsilon$, the numerator $e^{x_i}$ and the denominator $\sum_je^{x_j}$ each change by a factor in $e^{\pm\varepsilon}$, so the ratio changes by a factor in $e^{\pm2\varepsilon}$. $e^{-2\varepsilon}\ge1-3\varepsilon$ always; $e^{2\varepsilon}\le1+3\varepsilon$ needs $\varepsilon\le0.38$ ($e^{0.76}=2.138\le2.14$, $e^{0.78}=2.181>2.17$). The range of $\varepsilon$ is not stated.
- **The $r$-dependence does not match the proof.** The proof uses Lemma 3.5 at relative accuracy $\varepsilon'=\varepsilon/r^2$. With $m=2r^2\varepsilon^{-2}\log n$, the lemma's exponent is $\frac34\cdot\frac{m\varepsilon'^2}{1+\varepsilon'}=\frac{3\log n}{2(r^2+\varepsilon)}$, so the per-key failure probability is $2n^{-3/(2r^2+2\varepsilon)}$. The printed $1/n^{3/(2+2\varepsilon)}$ is the $r=1$ value with the factor 2 dropped. After the union bound the failure probability is $2n^{1-3/(2r^2+2\varepsilon)}$, which tends to zero only if $r^2+\varepsilon<3/2$. For $r>1$ the sketch size has to scale as $r^4$, that is as $(\lVert q\rVert\lVert k\rVert)^2$: with the lemma as printed, $m\ge\frac43(1+\varepsilon/r^2)\,r^4\varepsilon^{-2}\log(2/\delta)$; with the corrected constant, $m\ge(\pi r^4\varepsilon^{-2}+\frac43r^2\varepsilon^{-1})\ln(2/\delta)$. Here $\delta$ is the failure probability per key, to be taken of order $n^{-2}$ so that the union bound over $n$ keys still vanishes.
- **How fast the probability improves.** Even at $r=1$ the bound is $2n^{-(1-2\varepsilon)/(2+2\varepsilon)}$: it needs $\varepsilon<1/2$ and is never better than about $n^{-1/2}$.
- **What proportionality to the norms means.** The paper says the distortion of the scores is directly proportional to the embedding norms and cites this theorem (p.8). Precisely: the additive error of logit $j$ has standard deviation $\lVert q_n\rVert\lVert k_j\rVert\sqrt{(\pi/2-c_j^2)/m}$, proportional to the product of the two norms, and the multiplicative error of a score is the exponential of about twice the largest logit error.

The paper's reading of the theorem (p.8): for constant norms, about $\varepsilon^{-2}\log n$ bits per key suffice, independent of the embedding dimension and logarithmic in the sequence length. $r$ is treated as a constant; no value of $r$ is reported for any model or layer.

### Value cache (Sec. 3.2, p.8)

No equation. Each token's value entries are normalized and rounded to a few-bit integer, following KIVI and KVQuant. The bit-width, the normalization (min-max or other), any grouping and the storage of the normalization constants are not stated.

### Consequences not printed in the paper [mine]

**QJL as an unbiased dequantizer.** Define $\hat k:=\frac{\sqrt{\pi/2}}{m}\lVert k\rVert_2\,S^\top\mathrm{sign}(Sk)$. Then $\mathrm{Prod}_{\mathrm{QJL}}(q,k)=\langle q,\hat k\rangle$, and for i.i.d. Gaussian rows

$$\mathbb E[\hat k]=k,\qquad\mathrm{Cov}(\hat k)=\frac1m\Big(\frac\pi2\lVert k\rVert_2^2\,I-kk^\top\Big),\qquad\frac{\mathbb E\lVert\hat k-k\rVert_2^2}{\lVert k\rVert_2^2}=\frac{\frac\pi2d-1}{m}$$

(per-row term $w=\sqrt{\pi/2}\,\lVert k\rVert\,s\,\mathrm{sign}(s^\top k)$ has $\mathbb E[ww^\top]=\frac\pi2\lVert k\rVert^2I$). At $R=m/d$ sign bits per coordinate the relative reconstruction error is about $\frac{\pi}{2R}$: 1.56 at $R=1$, 0.52 at $R=3$ for $d=128$. It falls as $1/R$, where a $b$-bit scalar quantizer's error falls roughly as $4^{-b}$. So the guarantee is about inner products with a fixed query, not about reconstruction, and extra sign bits are an inefficient way to buy accuracy once $m>d$.

**Orthogonalized rows.** The experiments orthogonalize the rows of $S$ by QR (p.9); Lemma 3.2, Lemma 3.5 and Theorem 3.6 are proved for i.i.d. Gaussian rows only, and the paper gives no analysis of the orthogonalized sketch. For $m=d$ and $S=\sqrt d\,U$ with $U$ a uniformly random orthogonal matrix, $\hat k=\sqrt{\pi/(2d)}\,\lVert k\rVert\,U^\top\mathrm{sign}(Uk)$: rotate, keep signs, use one common level, rotate back. Then $\lVert\hat k\rVert^2=\frac\pi2\lVert k\rVert^2$ exactly, $\mathbb E[\hat k]=\beta k$ with $\beta=\sqrt{d/2}\,\Gamma(d/2)/\Gamma((d+1)/2)\approx1+\frac1{4d}$ (1.00196 at $d=128$), and the relative error is $\frac\pi2+1-2\beta\approx\frac\pi2-1=0.57$ instead of 1.56. For $m=Bd$ built from $B$ independent orthogonal blocks it is $(\beta-1)^2+(\frac\pi2-\beta^2)/B\approx(\frac\pi2-1)/B$. For a query orthogonal to the key, the inner-product variance drops from $\frac\pi2a^2/m$ to about $(\frac\pi2-1)a^2/m$, a factor 0.36. This is a plausible quantitative reason for the paper's unquantified remark that orthogonalization helped in nearly all cases (p.8). Two gaps: rows of an $m\times d$ matrix cannot be mutually orthogonal once $m>d$, and the paper does not say what is done then; and the estimator is no longer exactly unbiased ($\beta\ne1$; 1.064 at $d=4$, 1.032 at $d=8$, which matters for a low-dimensional outlier sketch if rows are rescaled to norm $\sqrt d$).

**Why splitting off outlier channels helps.** The paper asserts (p.8) that isolating outlier channels reduces the key norm and hence the distortion, with no derivation. Split coordinates into inliers $I$ and outliers $O$ and use independent sketches with $m_I$ and $m_O$ rows and separate norms. The summed estimator is unbiased with

$$\mathrm{Var}=\frac{\frac\pi2\lVert q_I\rVert^2\lVert k_I\rVert^2-\langle q_I,k_I\rangle^2}{m_I}+\frac{\frac\pi2\lVert q_O\rVert^2\lVert k_O\rVert^2-\langle q_O,k_O\rangle^2}{m_O}$$

A single sketch has $\frac\pi2(\lVert q_I\rVert^2+\lVert q_O\rVert^2)(\lVert k_I\rVert^2+\lVert k_O\rVert^2)$ in the numerator, which contains the cross terms $\lVert q_I\rVert^2\lVert k_O\rVert^2+\lVert q_O\rVert^2\lVert k_I\rVert^2$. The split removes them: the outlier mass of the key multiplies only the outlier coordinates of the query. For a fixed total $m_I+m_O$ the variance is minimized at $m_I:m_O=\sqrt{A_I}:\sqrt{A_O}$ ($A$ = the two numerators), and by AM-GM the optimally split sketch is never worse than the single one when the $\langle\cdot,\cdot\rangle^2$ terms are neglected. The paper does not print how the two estimates are combined; the sum is the only reading consistent with Eq. 4.

**Unbiased logits do not give unbiased scores.** For Gaussian logit noise $\eta_j$ with variance $\sigma_j^2$, $\mathbb E[e^{x_j+\eta_j}]=e^{x_j}e^{\sigma_j^2/2}$. Since $\sigma_j\propto\lVert k_j\rVert$, large-norm keys are favoured in expectation. This is one more reason outlier channels matter and why Theorem 3.6 is a high-probability multiplicative bound, not an unbiasedness statement about attention.

**Bit accounting.** One sketch costs $m+b_\nu$ bits per key, where $b_\nu$ is the precision of the stored norm (not stated; 16 if FP16). Bits per FPN are $(m+b_\nu)/d$. A key budget of $B$ bits per FPN therefore means $m=Bd-b_\nu$, which exceeds $d$ at 2 or 3 bits: the transform is then an expansion, not a dimension reduction. With an outlier split it is $(m_I+m_O+2b_\nu)/d$ plus a per-head list of outlier indices. The norm is a per-vector scale in all but name; at $d=128$ (the head dimension of the Llama-2 models according to this project's QuaRot note; the QJL PDF only shows a channel axis with ticks up to 120 in Figure 2) an FP16 norm is 0.125 bits per FPN.

**Numerical check [mine; numpy, seed 0; not from the paper].** Unit-norm $q$ and $k$, i.i.d. Gaussian $S$.

Variance, $m=384$, 40,000 draws of $S$, reported as $m\cdot\mathrm{Var}$ (prediction in brackets):

| $c$ | QJL | unquantized JL |
|---|---|---|
| 0 | 1.5749 (1.5708) | 0.9987 (1.0000) |
| 0.3 | 1.4863 (1.4808) | 1.0982 (1.0900) |
| 0.534 | 1.2760 (1.2856) | 1.2833 (1.2852) |
| 0.8 | 0.9420 (0.9308) | 1.6588 (1.6400) |
| 1 | 0.5679 (0.5708) | 1.9959 (2.0000) |

Failure probability at the sketch size Lemma 3.5 prescribes (natural logarithm, rounded up), 60,000 draws of $S$; the exact columns are $\mathrm{erfc}(\varepsilon\sqrt{m/\pi})$:

| $\varepsilon$ | $\delta$ | $m$ (Lemma 3.5) | exact, $c=0$ | Monte Carlo at $c$ = 0 / 0.5 / 0.9 / 0.99 | $m$ (corrected bound) | exact, $c=0$ |
|---|---|---|---|---|---|---|
| 0.1 | 0.01 | 778 | 0.0260 | 0.0254 / 0.0155 / 0.0012 / 0.0003 | 1736 | 0.00089 |
| 0.05 | 0.01 | 2968 | 0.0297 | 0.0301 / 0.0166 / 0.0019 / 0.0004 | 6800 | 0.00100 |
| 0.3 | 0.01 | 103 | 0.0151 | 0.0144 / 0.0082 / 0.0004 / 0.0001 | 209 | 0.00054 |
| 0.1 | 0.1 | 440 | 0.0942 | 0.0926 / 0.0678 / 0.0163 / 0.0070 | 982 | 0.01241 |

The printed lemma is violated in the first three rows at $c=0$ and in the first two at $c=0.5$. It holds in the $\delta=0.1$ row and for $c\ge0.9$.

Reconstruction, $d=128$, 3,000 draws (formula in brackets; variance estimates in the last column are good to about 3%); block-orthogonal means independent random orthogonal $d\times d$ blocks with rows rescaled to norm $\sqrt d$:

| $m$ (sign bits per coordinate) | rel. error, i.i.d. rows | rel. error, block-orthogonal | $m\cdot\mathrm{Var}\langle q,\hat k\rangle$ for $q\perp k$: i.i.d. / block-orthogonal |
|---|---|---|---|
| 128 (1) | 1.5634 (1.5630) | 0.5673 (0.5669) | 1.57 / 0.59 |
| 256 (2) | 0.7856 (0.7815) | 0.2834 (0.2834) | 1.63 / 0.58 |
| 384 (3) | 0.5233 (0.5210) | 0.1896 (0.1890) | 1.54 / 0.58 |

Synthetic comparison with a scalar code. For i.i.d. $\mathcal N(0,1)$ coordinates, asymmetric min-max rounding over groups of 32 (200,000 groups) has relative error $D$ = 0.1545 at 2 bits, 0.0281 at 3 bits, 0.0061 at 4 bits. If that rounding error is uncorrelated with the query, the normalized inner-product variance $\mathrm{Var}/a^2$ is $D/d$. At $d=128$: 2-bit min-max $1.21\times10^{-3}$ (3 bits per FPN once FP16 scale and zero-point per 32 numbers are counted); 3-bit min-max with free constants $2.2\times10^{-4}$; QJL with $m=384$ i.i.d. rows $4.09\times10^{-3}$; QJL with $m=384$ block-orthogonal rows $1.49\times10^{-3}$. So on structureless Gaussian data, three sign bits per coordinate are no better than a 2-bit min-max code plus its constants, and far worse than a 3-bit code whose constants are free. Any real advantage must come from structure that hurts min-max ranges (outlier channels, heavy tails) or from unbiasedness. The paper reports no logit-error or attention-error measurement that would show which. Real keys are not i.i.d. Gaussian, so this is a sanity bound, not a prediction.

## Algorithm

Algorithm 1 as printed (p.7):

```
Input: stream of key tokens k_1, k_2, ... in R^d, integer m
1: draw S in R^{m x d} with i.i.d. entries N(0,1)            (Definition 3.1)
2: repeat
3:     ktilde_i <- sign(S k_i);  nu_i <- ||k_i||_2
4:     store ktilde_i and nu_i in the cache
5: until token stream ends

Procedure EstimateScores(q_n)
6: qK~(j) <- sqrt(pi/2)/m * nu_i * <S q_n, ktilde_j>         for every j in [n]
7: Score~ <- softmax(qK~)
return Score~
```

Line 6 prints the norm with index $i$; it must be $\nu_j$.

What the experiments run differs from Algorithm 1 in three stated ways:

1. $S$ is drawn Gaussian and its rows are then orthogonalized by QR, in the implementation and in all experiments (p.9).
2. Outlier channels of the keys are identified during the prompt phase, and two independent copies of the quantizer are applied to outliers and inliers (p.3). The outlier copy uses a lower compression rate, that is more bits per coordinate (p.8). The detection rule, the number of outlier channels and both sketch sizes are not stated; the Figure 2 caption says about four channels stand out in deeper layers (p.9).
3. Values are quantized per token (Sec. 3.2, p.8).

Implementation (p.8, p.9): two CUDA kernels, one that quantizes embeddings given as bfloat16, FP16 or FP32, one that computes the inner product of a vector with all quantized vectors in the cache; a PyTorch wrapper does the rest. The kernels support grouped-query attention and BF16 (p.9).

Full pipeline as I reconstruct it from pp.3, 7-9 [mine; unknowns marked]:

```
# once, no data
S_in  <- Gaussian m_in  x d_in,  rows orthogonalized by QR              (p.9)
S_out <- independent instance, m_out x d_out, more bits per coordinate  (p.8)
          # m_in, m_out, d_out not stated

# prompt phase, per layer and head
O <- outlier channels of this head's keys, found on the prompt itself   (p.3; rule not stated)
for each prompt key k:
    store sign(S_in k[not O]), ||k[not O]||, sign(S_out k[O]), ||k[O]||
for each prompt value v:
    normalize per token, round to a few-bit integer                     (p.8; bits not stated)

# decode step n, per layer and head
logit_j <- sqrt(pi/2)/m_in  * nu_in_j  * <S_in  q[not O], ktilde_in_j>
         + sqrt(pi/2)/m_out * nu_out_j * <S_out q[O],     ktilde_out_j>   for all cached j
Score <- softmax(logit);  output <- sum_j Score_j * dequant(v_j)
append the new token's sketches, norms and quantized value
```

Not stated anywhere: whether the prompt pass itself attends to exact or to sketched keys, whether recent tokens are kept in full precision (KIVI does this), whether one $S$ is shared across layers and heads, and whether keys are sketched before or after positional rotation.

Complexity, memory and calibration cost:

- Given in the paper: exact scores cost $O(nd)$ (p.4); a key needs about $\varepsilon^{-2}\log n$ bits for constant norms (p.8). Nothing else.
- [mine] Sketching a key is one $m\times d$ product, $O(md)$. Each decode step projects the query once, $O(md)$, then takes $n$ inner products of an $m$-vector with sign vectors, $O(nm)$ additions and no multiplications. Since $m>d$ at 2 or 3 bits per FPN, QJL does more operations per key than exact attention ($m$ additions against $d$ multiply-adds); what it saves is bytes read, $m$ bits instead of $16d$.
- [mine] Storage: $m+b_\nu$ bits per key and head (see bit accounting above), plus $S$ itself ($m\times d$ numbers, independent of $n$), plus the value cache with whatever constants its normalization needs.
- Calibration cost: none. There is no calibration data and no offline step; the only data-dependent step is finding outlier channels on the prompt.

## Experimental setup

- **Hardware**: a single A100 GPU with 80 GB (p.8).
- **What is quantized**: keys by QJL, values by per-token rounding (pp.3, 8). Weights and all other activations are untouched; the baseline rows are FP16 for Llama-2 models and BF16 for Llama-3 (Tables 1-2, p.10).
- **Bit-widths**: 16 for the baseline; 3 bits per FPN for QJL and for KIVI, whose hyper-parameters were chosen to reach that figure; 4.3 for KVQuant at its default setting (p.9). How the 3 bits split between keys, values, norms and outlier sketches is not stated.
- **Granularity**: one sketch and one norm per key vector, with no grouping (p.3). Figure 2 analyses keys per layer and per head (p.9), so the vector is presumably a per-head key [mine; not stated outright]. Values: per token (p.8).
- **Calibration data**: none (p.3).
- **Models**: longchat-7b-v1.5-32k, described as a Llama-2 7B fine-tune (LongBench, p.9); Llama-2-7B and Llama-3-8B (LM-eval, p.10); one attention layer each of Llama-2 and Llama-3 for timing (p.9; model size not stated); Llama-2 for Figure 2 (size not stated; layers 0, 15 and 31 are shown, p.9).
- **Benchmarks**: six question-answering sets from LongBench, F1, maximum sequence length 31,500, prompting and scoring taken from the original repository, presumably LongBench's (p.9). Lambada-OpenAI, HellaSwag, PIQA, MathQA and MMLU through LM-eval, accuracy (p.10).
- **Baselines and where their numbers come from**: the paper says it applied KIVI and KVQuant to the same base model (p.9), so the numbers appear to be the authors' own runs; it does not say so in as many words. KIVI's exact configuration and KVQuant's calibration data for this model are not given. [mine] A cross-check supports the re-run reading: this project's KIVI note records KIVI's own Table 10 on the same base model as 43.15 (baseline) and 41.02 (KIVI-2) for MultiFieldQA, close to but not equal to the 42.83 and 40.93 printed here under "MultiQA-en".
- **KIVI on Llama-3**: not run. The paper says KIVI supports only half-precision floats and so could not be run on Llama-3 (p.10).

## Results

### Table 1 (p.10): LongBench F1, longchat-7b-v1.5-32k

Column names as printed (the fourth is printed "MultifQA-zh").

| Method | Bits | NarrativeQA | Qasper | MultiQA-en | MultifQA-zh | HotpotQA | 2WikiMultiQA |
|---|---|---|---|---|---|---|---|
| FP16 (baseline) | 16 | 20.79 | 29.42 | 42.83 | 34.33 | 33.05 | 24.14 |
| KIVI | 3 | 20.96 | 29.01 | 40.93 | **34.75** | 32.79 | 23.01 |
| KVQuant | 4.3 | 20.14 | 28.77 | **44.22** | 34.44 | 34.06 | 23.05 |
| QJL (ours) | 3 | **21.83** | **29.44** | 41.52 | 34.42 | **35.62** | **23.60** |

Bold is the paper's: best among the quantized methods.

[mine] Derived from the table, not printed:

| Method | Mean of 6 | Difference to FP16 per dataset, in column order |
|---|---|---|
| FP16 | 30.76 | |
| KIVI | 30.24 | +0.17, -0.41, -1.90, +0.42, -0.26, -1.13 |
| KVQuant | 30.78 | -0.65, -0.65, +1.39, +0.11, +1.01, -1.09 |
| QJL | 31.07 | +1.04, +0.02, -1.31, +0.09, +2.57, -0.54 |

Head to head, QJL is above KIVI on 5 of the 6 sets (margins 0.43 to 2.83; one loss of 0.33) and above KVQuant on 4 of 6. A lossy cache scores above the FP16 baseline in 9 of the 18 cells (KIVI 2, KVQuant 3, QJL 4), by up to 2.57 F1. With no variance reported, differences of this size cannot be separated from evaluation noise, and neither can the ranking of the three methods.

### Table 2 (p.10): LM-eval accuracy

| Model | Method | Bits | Lambada-OpenAI | HellaSwag | PIQA | MathQA | MMLU |
|---|---|---|---|---|---|---|---|
| Llama-2-7B | FP16 (baseline) | 16 | 73.90 | 57.18 | 78.07 | 28.11 | 41.85 |
| Llama-2-7B | KIVI | 3 | 73.88 | 57.13 | 78.07 | 28.11 | 41.81 |
| Llama-2-7B | QJL (ours) | 3 | 73.88 | 57.14 | 78.07 | 28.17 | 41.78 |
| Llama-3-8B | BF16 (baseline) | 16 | 75.59 | 60.17 | 79.65 | 40.64 | 62.09 |
| Llama-3-8B | QJL (ours) | 3 | 75.61 | 60.13 | 79.87 | 40.60 | 62.12 |

[mine] The largest gap to the baseline in the whole table is 0.22 (PIQA, Llama-3-8B). Means over the five tasks: Llama-2-7B 55.82 / 55.80 / 55.81 (FP16 / KIVI / QJL); Llama-3-8B 63.63 / 63.67. The text's statement that QJL is slightly better on average on Llama-3-8B (p.10) is a difference of 0.04, with QJL below the baseline on HellaSwag and MathQA.

### Figure 2 (p.9): key magnitudes

Three surface plots for Llama-2, head 0 of layers 0, 15 and 31, one example prompt; channels sorted by mean magnitude over tokens. Printed axis ticks: channels 0 to 120, tokens 0 to 1400; magnitude axis 0.0 to 2.5 for layer 0 and 0 to 14 for layers 15 and 31; colour bars 0.2 to 1.0, 1 to 7 and 1 to 8. Caption and prose (pp.8-9): no significant outliers in the initial layers; in deeper layers a few fixed channels, about four, are much larger for all tokens. No values are printed. The evidence is three layers of one head on one prompt.

### Figure 3 (p.11): wall-clock time, single attention layer

Panels: (a) encode the prompt and quantize the cache, Llama2; (b) generate 128 tokens, Llama2; (c) encode and generate 64 tokens, Llama3. Printed ticks: token length 2k, 8k, 32k, 64k in (a) and (b), 1k to 64k in (c); time axis 0.0 to 1.5 ms in (a) and (c), 0 to 6 ms in (b). No values are printed. Qualitative order as rendered: in (a) KVQuant lies above the other three at every length and rises steeply at the longest one, while FP16, KIVI and QJL are nearly on top of each other; in (b) KVQuant sits near the top of the axis at all lengths and the other three near the bottom; in (c) BF16 and QJL nearly coincide, with the QJL marker drawn above the BF16 marker at the longest length. Caption claims: KIVI and QJL decode faster than the baseline, KVQuant is much slower in both phases, QJL is as fast as the exact method on Llama3 and uses at least 5 times less memory. In panel (b) the three low curves cannot be told apart by eye, so the faster-decoding claim cannot be checked from the figure.

### Other stated results

- Memory: 3 bits against 16 is quoted as about an 81% reduction, and as at least a factor of 5 (p.10). [mine] These are the ratios $1-3/16=0.8125$ and $16/3=5.33$; no measured memory figure appears anywhere.
- Runtime in prose: QJL and KIVI have a marginal overhead over the exact baseline during prompting (pp.9-10); KVQuant is slower in both phases, attributed to its preprocessing (p.9).

### Appendix results

None. This version has no appendix.

## Ablations and sensitivity

The paper contains no ablation and no sensitivity study. Specifically absent: any sweep over the sketch size $m$ or over bits per FPN (only 3 is shown); QJL with and without the outlier split, or with different numbers of outlier channels; orthogonalized against i.i.d. rows (the paper only says orthogonalization helped in nearly all cases, p.8, with no numbers); the precision of the stored norm; the value bit-width; more than one draw of $S$; context length; model size. The practical choices in Sec. 4.1 are justified by Figure 2 and by assertion.

## Limitations

### Stated by the authors

There is no limitations section. The only limitation-like statements are:

- The wrapper is PyTorch; a complete CUDA implementation is left for future work (p.8).
- KVQuant scores higher on MultiQA-en (p.9).
- QJL and KIVI have a marginal runtime overhead during prompting (pp.9-10).

### Mine

1. **The proved constants are wrong.** Lemma 3.5's leading constant should be $\pi$, not $4/3$, and the lemma as printed fails for near-orthogonal pairs (exact calculation and simulation above). Theorem 3.6 states $m\propto r^2$ where its own proof needs $r^4$ for $r>1$, and its failure probability is at best about $n^{-1/2}$.
2. **Theory and experiments use different sketches.** The proofs assume i.i.d. Gaussian rows, one sketch, an exact norm, and inputs independent of $S$. The experiments orthogonalize rows, split outliers into a second sketch, and store the norm at an unstated precision. In autoregressive decoding later queries and keys depend on earlier approximate attention outputs, hence on $S$, so the independence assumption does not hold for generated tokens.
3. **The theorem says little at the operating point.** [mine, illustration only] The paper never states $m$. Three sign bits per coordinate at $d=128$ would be $m=384$; with $n=31{,}500$ (the LongBench maximum, p.9) the theorem as printed gives $\varepsilon=r\sqrt{2\ln n/m}=0.232\,r$, so the $3\varepsilon$ bound is $0.70\,r$ and is below 1 only for $r<1.44$. Figure 2's magnitude axis runs to 14 for single key coordinates in layers 15 and 31. No value of $r$ and no achieved logit error is reported.
4. **Zero overhead is not literally true.** The norm $\nu_i$ is a stored per-vector constant (Algorithm 1, line 4, p.7). With an outlier split there are two norms plus outlier indices. The value cache uses per-token normalization (p.8), which needs exactly the kind of constants the abstract criticizes. None of this is itemized, and how bits per FPN are counted is not defined.
5. **The overhead claim about all existing methods is too broad** (p.2). It fits dynamic grouping as in KIVI. KVQuant's per-channel key constants are calibrated offline and stored once, so they amortize over the sequence (see the KVQuant note, bit accounting).
6. **Unmatched baselines, unknown baseline calibration.** KVQuant is run at 4.3 bits against 3 (p.9); this project's KVQuant note records a 3-bit setting with 1% outliers at 3.32-3.35 bits that would have been the matched comparison. KIVI keeps recent tokens in full precision; whether QJL does is not stated. KVQuant needs offline calibration, and the data used for this model is not given, so leakage into the evaluation sets can be neither shown nor ruled out. QJL itself has no calibration and therefore no leakage risk.
7. **No variance over the random sketch.** $S$ is random, yet results come from an unstated number of draws with no spread. Sample counts per dataset are not given. Half the quantized cells in Table 1 beat FP16.
8. **Table 2 does not test the cache.** [FROM MEMORY] In lm-evaluation-harness these five tasks are scored by log-likelihood of candidate continuations in single forward passes, not by multi-step generation. KIVI's authors excluded such closed-end tasks for this reason (KIVI note, footnote 1 on p.6 of that paper). The paper does not say how a quantized cache enters a single forward pass. Rows that agree to within 0.22 are what one expects if the cache is barely exercised.
9. **Narrow task selection.** Six QA sets out of LongBench; no perplexity, no retrieval or passkey test, no summarization, no code. The KIVI and KVQuant notes record their largest low-bit losses on exactly the omitted kinds of task (MultiNews, passage retrieval, LCC, RepoBench-P, RULER).
10. **Speed claims are not backed by printed numbers.** The abstract says faster runtime and p.3 says generation speed increases significantly; the body says marginal overhead in prompting (pp.9-10) and the same speed as exact on Llama3 (p.9); Figure 3 is a single-layer microbenchmark with no values and no end-to-end tokens per second. The cost of projecting the query and of the $m$-bit inner products is not broken out.
11. **Not data-oblivious as run.** Outlier channels are found on the prompt, and $m$, the outlier count, the outlier sketch size and the value bit-width are all chosen by hand to hit 3 bits.
12. **1-bit sketches are rate-inefficient above 1 bit per coordinate.** Error falls as $1/m$; on structureless data the 3-bit operating point is no better than 2-bit min-max plus constants (synthetic check above). The paper compares only end-task scores, never logit or attention error.
13. **Positional encoding is never mentioned.** KVQuant found that quantizing keys before or after RoPE matters for scalar codes. A Gaussian sketch is rotation-invariant in distribution, but the outlier split is basis-dependent, and the paper does not say in which basis outlier channels are detected.
14. **The claim that QJL is the only method able to quantize Llama-3** (p.9; Fig. 3 caption, p.11) describes the implementations available to the authors. This project's KIVI note records KIVI results on Llama-3-8B-Instruct in that paper's later arXiv version.

### Internal inconsistencies and typos [mine]

- The text says QJL is best among quantized methods on NarrativeQA, Qasper and 2WikiMultiQA (p.9); Table 1 also bolds it on HotpotQA (p.10).
- Table 1's caption says bits per FPN are set to 3; the KVQuant row is 4.3.
- KVQuant is cited as ref. 36 in the text (p.9), which is WKVQuant, and as ref. 13 in Table 1.
- The base model is called a 32k model with a 16,384 context length, and the maximum sequence length is set to 31,500 (p.9).
- Input lengths are said to range from 1k to 128k in the text (p.9) and from 1k to 64k in the Figure 3 caption and axes (p.11).
- Figure 1 (p.2) scales the sign vector by $\lVert k\rVert_2/m$ with no $\sqrt{\pi/2}$; Eq. 4 has the factor.
- Missing minus signs in both Bernstein exponents (p.6); index $\nu_i$ for $\nu_j$ in Algorithm 1 line 6 (p.7).

## Relation to other work in this project

- **KIVI** (`KIVI.md`). QJL takes its value path from KIVI and KVQuant and uses KIVI as the 3-bit baseline. The KIVI note observes that KIVI never accounts for scale and zero-point storage; QJL's overhead argument is aimed at exactly that gap. The figure of 3 bits for KIVI matches how other notes count KIVI-2 at group size 32: 3.00 in CommVQ's Table 1, 3.05 and 3.17 in KVQuant's tables. KIVI's central point, that keys need per-channel ranges because of fixed outlier channels, is replaced here by a rotation-invariant sketch plus a small outlier sketch.
- **KVQuant** (`KVQuant.md`). Opposite design: offline calibration with gradients, per-channel pre-RoPE keys, non-uniform codebooks, sparse outliers. It contradicts QJL's blanket overhead claim (offline per-channel constants amortize) and it is the unmatched 4.3-bit baseline. The KVQuant note records KIVI at 3.05 bits falling from 56.40 to 39.78 on the RULER average and to 0.68-0.76 on passkey retrieval. QJL's six QA sets show no comparable loss for KIVI at the same budget (Table 1), so they are not sensitive enough to rank 3-bit methods, and QJL has no retrieval test of its own.
- **Coupled Quantization** (`CoupledQuantization.md`). Cited by QJL (ref. 38, p.2) but not compared. CQ reaches 1 bit per FPN by learning codebooks over coupled channels, on the premise that channels are strongly dependent. A data-oblivious sketch cannot use that structure. The two papers bracket the design space: all structure learned, or none used.
- **CommVQ** (`CommVQ.md`). Later work that, like QJL, computes attention from codes without decoding keys: one transform of the query, then cheap operations against stored codes. It does not include QJL among its baselines. A comparison at 1-2 bits is missing in both directions.
- **KVSink and IntactKV** (`KVSink.md`, `IntactKV.md`). KVSink reports that attention-sink tokens have small key norms and high query-key cosine. Under QJL's variance $(\pi/2-c^2)\lVert q\rVert^2\lVert k\rVert^2/m$ both properties make the logit error small for exactly those tokens [mine; untested]. IntactKV's Theorem 1 bounds the output error through the norm of the key perturbation; QJL's implied perturbation is large in norm (relative error 0.19 to 0.52 at three sign bits per coordinate, above), so a norm-based bound would be very loose for it. Its guarantee is of a different kind: per query, in probability.
- **QuaRot** (`QuaRot.md`). QuaRot rotates keys and queries head-wise with a Hadamard matrix after RoPE and then applies a scalar quantizer to the cache, leaving scores unchanged. QJL with orthogonalized $S$ and $m=d$ is the same rotation followed by a 1-bit quantizer with one level per vector [mine]. The paper itself calls the JL step a preconditioner (p.4). QJL is incoherence processing taken to the 1-bit limit, with several independent rotations averaged when $m$ is a multiple of $d$.
- **BiLLM** (`BiLLM.md`). 1-bit weights use $\alpha\,\mathrm{sign}(W)$ with the MSE-optimal $\alpha$ (mean absolute value). QJL's level is $\pi/2$ times that value for Gaussian coordinates, chosen for unbiasedness rather than MSE [mine]. That is the trade the paper makes without naming it: relative error 0.57 instead of 0.36 at one bit, in exchange for zero-mean inner-product error.
- **AWQ and LLM.int8** (`AWQ.md`, `LLM-int8.md`). Cited by QJL (refs. 20 and 9, p.8) for the observation that a few fixed channels carry outliers. QJL's remedy, more bits for a handful of channels, is the mixed-precision idea that AWQ's Table 1 tests and then avoids for hardware reasons.
- **SKVQ** (`SKVQ.md`). Not cited. SKVQ also targets low-bit keys but with calibrated clipping, channel reordering and a full-precision window; none of these appears in QJL.

What this paper adds to the set: the only KV quantizer here with a distribution-free guarantee, the asymmetric 1-bit estimator, and an explicit statement that per-block constants should be counted in the bit budget. What it contradicts: KIVI's and CQ's premise that data-dependent structure must be exploited at low bits, though the supporting evidence is within noise.

## Open questions and research hooks

1. **Measure the thing the theory is about.** Per layer and head, record the RMS logit error and the KL divergence between exact and estimated attention for QJL, KIVI-2 and a 3-bit per-channel code at equal total bits, on real keys. This tests whether the synthetic Gaussian prediction above or outlier structure decides the ranking.
2. **Repair and extend the theory.** State Lemma 3.5 with constant $\pi$ and Theorem 3.6 with $r^4$; prove a bound for orthogonalized or block-orthogonal $S$, where the variance factor appears to be $\pi/2-1$ instead of $\pi/2$.
3. **Hybrid codes.** Use an MSE-efficient scalar or vector code for the key and spend one sign bit per coordinate on the residual to restore unbiasedness. This should combine exponential error decay in bits with zero-mean logit error. [FROM MEMORY] TurboQuant (Zandieh, Daliri and co-authors, 2025) takes this route; not verified here.
4. **Bit allocation between inlier and outlier sketches.** Test the $\sqrt{A_I}:\sqrt{A_O}$ rule against the fixed split, per layer.
5. **Norm precision.** How many bits does $\nu$ need? An error in $\nu_j$ multiplies logit $j$, so it is a per-key gain error and not a common-mode shift.
6. **Sink tokens.** Check whether QJL leaves attention-sink keys nearly intact without any first-N preservation, as the variance formula suggests.
7. **Positional rotation.** Sketch keys before or after RoPE, and detect outlier channels in either basis; KVQuant's pre-RoPE finding predicts the outlier set is cleaner before rotation.
8. **Seed variance and sharing.** Variance of task scores over draws of $S$; one shared $S$ against independent sketches per layer and head; whether redrawing $S$ along the sequence decorrelates errors.
9. **The regime below one bit.** For $m<d$ a sketch is a true compression and scalar codes have no counterpart. Compare with CQ-8c8b and CommVQ-1 at 1 bit per FPN.
10. **Retrieval and long-range tasks.** RULER, passkey and key-value retrieval, where the KVQuant and CommVQ notes show low-bit failures that QA scores hide.
11. **Sketching values.** $\hat v$ built the same way is unbiased, so the attention output would be unbiased given the scores, with per-coordinate variance about $\frac\pi2\lVert v\rVert^2/m$. The paper never tries it.
12. **Transfer to weights.** The same construction applied to rows of a weight matrix gives rotated 1-bit weights with unbiased products. Does zero-mean error accumulate across layers more slowly than the deterministic rounding error of calibrated PTQ, which can add coherently? This links to the project's cross-layer error question, and to whether KV error and weight error add in quadrature, as the KVQuant note's joint table with SqueezeLLM suggests.

## Reproducibility

- **Code**: https://github.com/amirzandieh/QJL (p.1). Two CUDA kernels and a PyTorch wrapper (p.8).
- **Hardware**: one A100 80 GB (p.8).
- **Given in the paper**: models, datasets, metrics, the 3-bit and 4.3-bit budgets, the LongBench maximum length of 31,500, QR orthogonalization of $S$ (pp.8-10).
- **Not given in the paper**: the sketch size $m$; number of outlier channels, their detection rule and the outlier sketch size; value bit-width, normalization and grouping; precision of the stored norm; whether recent tokens stay in full precision; whether $S$ is shared across layers and heads; random seeds and number of runs; number of evaluated samples per dataset; decoding settings; KIVI's configuration; KVQuant's calibration data for this model; LM-eval version and few-shot settings; the model sizes behind Figures 2 and 3. Tables 1 and 2 are not reproducible from the PDF alone.
- **Runtime**: only the single-layer timings of Figure 3, without printed values. No end-to-end latency, throughput or measured memory. There is no offline quantization step to time.
- [FROM MEMORY, unverified; check the repository before relying on any of it] The repository's README runs LongBench with 256 sign bits per key, 512 in the first 15 layers, 8 outlier channels, 2-bit values with group size 32, a 128-token full-precision buffer, seed 42 and 150 samples per dataset. If that is the Table 1 setting, then at head dimension 128 the keys average $(15\cdot512+17\cdot256)/32=376$ sign bits, or 2.94 bits per FPN before norms and outlier sketches; the value half is a KIVI-style grouped code that carries the very scale and zero-point constants the abstract counts as overhead; the recent-token buffer is the same device as KIVI's residual window; 150 samples per dataset would explain noise of a few F1 points; and the extra bits go to the early layers, although the paper's outlier argument (p.8, Figure 2) is about the deep ones. [FROM MEMORY] The repository orthogonalizes $S$ chunk by chunk when $m>d$.
