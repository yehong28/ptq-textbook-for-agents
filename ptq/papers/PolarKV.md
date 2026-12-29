# PolarQuant: Quantizing KV Caches with Polar Transformation

- **Title check (p.1)**: the title printed on page 1 is "PolarQuant: Quantizing KV Caches with Polar Transformation". It matches the assigned paper (arXiv 2502.02617). The local files use the short name `PolarKV`.
- **PDF**: `ptq/inbox/pdf/PolarKV.pdf` (22 pages)
- **Authors and affiliations (p.1)**: Insu Han (KAIST); Praneeth Kacham (Google Research); Amin Karbasi (Yale University); Vahab Mirrokni (Google Research); Amir Zandieh (Google Research). A footnote on p.1 says the authors are listed alphabetically.
- **Venue or status (p.1)**: no venue is printed, so this version is a preprint. [FROM MEMORY] I believe the paper was later accepted at AISTATS 2026; nothing in this PDF says so.
- **arXiv stamp (p.1 margin)**: arXiv:2502.02617v1 [cs.LG], 4 Feb 2025
- **Code**: none given. No repository for the method appears anywhere in the 22 pages; the only GitHub links are inside references [14], [19] and [27] (pp.15-16).
- **Name collision** [FROM MEMORY]: a different paper with almost the same name appeared in the same month, "PolarQuant: Leveraging Polar Transformation for Efficient Key Cache Quantization and Decoding Acceleration" (arXiv 2502.00527, other authors). It is not this paper and has no note in `ptq/papers/`.

## Read coverage

- 22 pages total. Read in full: pp.1-14 (abstract, Sections 1-6, Figures 1-3, Tables 1-2, Algorithm 1) and pp.18-22 (Appendices A, B, C). The reference list (44 entries, pp.14-17) was skimmed.
- Read both ways: the page-marked text `ptq/inbox/text/PolarKV.txt` and all eight rendered chunks under `ptq/inbox/text/2502.02617/` (p001-003 through p022-022). Every equation, Algorithm 1, both tables and all three figures were seen as typeset. `ptq/inbox/pdf/PolarKV.pdf` itself was not opened separately.
- Not recoverable: bar heights in the Figure 2 histograms (p.11) and per-cell values of the Figure 3 needle heatmaps (p.12). Only axis ticks, colours and the six panel scores are printed. The Figure 2 tick labels are small in the rendered page; where I cite them I say so.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic, simulation or criticism. Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs.
- The paper's claims are paraphrased, not quoted. Numbers are as printed.

## Core problem

Scope first: this paper quantizes only the KV cache (the key and value vectors stored per attention layer between decode steps). Weights and queries stay in 16-bit floating point and nothing is trained. Its use for a weight-PTQ project is a rotate-then-fixed-codebook quantizer whose codebook follows from a closed-form density instead of calibration data, an explicit argument about what per-block scales and zero-points cost, and a suggestion (p.14) that the same construction could be applied to weights.

What fails without the method, as the paper frames it:

1. KV-cache memory grows with layers, heads and context length, and every serving session needs its own cache (p.2).
2. Token eviction (the SnapKV, PyramidKV, H2O family) loses information that needle-type long-context tasks need (p.2).
3. Existing KV quantizers normalise the data block by block, per channel or per token, and store a zero-point and a scale per block in full precision (abstract, p.1). The paper puts this at more than 1 extra bit per quantized number (p.2). [mine] The arithmetic is not printed: two FP16 constants per block of 32 numbers are exactly 1 bit per number. The SKVQ note records the same sum as 2 + 16·2/32 = 3 bits.
4. Lexico, a sparse-coding method over a learned dictionary, has to run matching pursuit for every vector and is slow (p.2).

The claimed fix (pp.1, 3): multiply every key and value vector by one shared random matrix, convert the result to polar coordinates with a recursive pairing scheme, and quantize only the angles. After the random preconditioning the angles follow a known, bounded and concentrated distribution (Lemma 2), so a fixed codebook per recursion level is enough and no per-block scale or zero-point is stored. Headline claims: the KV cache shrinks by more than ×4.2 with the best quality among the compared methods (abstract p.1; p.3), and relative error ε is reached with O(log 1/ε) bits per coordinate (Theorem 1, pp.9-10).

## Mathematics

### Setting (Sec. 2, p.3; Sec. 4, p.10)

$q_i,k_i,v_i\in\mathbb R^d$ are the query, key and value embeddings at generation step $i$; $K_{:i},V_{:i}\in\mathbb R^{i\times d}$ stack the first $i$ keys and values as rows. $d$ is assumed to be a power of 2 throughout (p.5). The quantity to preserve (Eq. 5, p.10):

$$\mathrm{softmax}\!\Big(\frac{K_{:i}\,q_i}{\sqrt d}\Big)^{\!\top} V_{:i}$$

and its estimate from the dequantized cache $\widehat K_{:i},\widehat V_{:i}$ (Eq. 6, p.10; printed without the transpose):

$$\mathrm{softmax}\!\Big(\frac{\widehat K_{:i}\,q_i}{\sqrt d}\Big)\cdot\widehat V_{:i}$$

No objective is posed on this output. Everything below controls the reconstruction error of a single vector.

### Facts 1-3 (p.4; Appendix A, p.18)

**Fact 1.** If $x\sim\mathcal N(0,I_d)$, then $r=\lVert x\rVert_2$ has density

$$f_R(r)=\frac{2}{2^{d/2}\,\Gamma(d/2)}\,r^{d-1}\exp(-r^2/2),\qquad r\ge0 .$$

The paper calls this a generalized gamma distribution; it is the chi distribution with $d$ degrees of freedom. Proof (Appendix A): $\lVert x\rVert_2^2\sim\chi^2_d$, so $F_R(r)=\Pr[\lVert x\rVert_2^2\le r^2]=\gamma(d/2,\,r^2/2)/\Gamma(d/2)$ with $\gamma$ the lower incomplete gamma function; differentiate. [mine] The skipped step: $\frac{d}{dr}\gamma(a,r^2/2)=(r^2/2)^{a-1}e^{-r^2/2}\,r$, which at $a=d/2$ is $r^{d-1}e^{-r^2/2}/2^{d/2-1}$.

**Fact 2.** For $x\sim\mathcal N(0,1)$ and integer $\ell$: $\mathbb E\lvert x\rvert^\ell=2^{\ell/2}\,\Gamma\big(\tfrac{\ell+1}{2}\big)/\sqrt\pi$.

**Fact 3.** For any fixed $x\in\mathbb R^d$ and $S\in\mathbb R^{m\times d}$ with i.i.d. $\mathcal N(0,1)$ entries, $Sx$ is an isotropic Gaussian vector. The covariance is printed as $\lVert x\rVert_2\cdot I_m$. [mine] It is $\lVert x\rVert_2^2\,I_m$: each entry is $\sum_jS_{ij}x_j$, with variance $\sum_jx_j^2$.

### Lemma 1 (p.5) = Lemma 3 (Appendix B, pp.18-19): angle between two chi variables

Let $X,Y\ge0$ be i.i.d. with the density of Fact 1 (so $X^2,Y^2\sim\chi^2_d$) and $\Theta=\tan^{-1}(Y/X)$. Then

$$f_\Theta(\theta)=\frac{\Gamma(d)}{2^{d-2}\,\Gamma(d/2)^2}\,\sin^{d-1}(2\theta),\qquad0\le\theta\le\pi/2,$$

with $\mathbb E[\Theta]=\pi/4$. The spread is stated two ways: $\mathrm{Var}(\Theta)=O(1/\sqrt d)$ in Lemma 1 (p.5) and $\sigma_\Theta=\sqrt{\mathrm{Var}(\Theta)}=O(1/\sqrt d)$ in Lemma 3 (p.18). The proof delivers the stronger second form, $\mathrm{Var}(\Theta)\le C''/(d-1)$ (p.19).

Proof as printed, with the skipped steps filled in.

1. Joint density of $(X,Y)$:

$$f_{X,Y}(x,y)=\Big(\frac{2}{2^{d/2}\Gamma(d/2)}\Big)^{2}(xy)^{d-1}\exp\!\big(-(x^2+y^2)/2\big)$$

2. Change variables to $r=\sqrt{x^2+y^2}$, $\theta=\tan^{-1}(y/x)$, Jacobian $r$:

$$f_{R,\Theta}(r,\theta)=r\,f_{X,Y}(r\cos\theta,r\sin\theta)=\frac{r^{2d-1}}{2^{2d-3}\,\Gamma(d/2)^2}\exp(-r^2/2)\,\sin^{d-1}(2\theta)$$

   [mine] This uses $\cos\theta\sin\theta=\tfrac12\sin2\theta$, so $(r^2\cos\theta\sin\theta)^{d-1}=r^{2d-2}\sin^{d-1}(2\theta)/2^{d-1}$ and $4/(2^{d}\,2^{d-1})=2^{-(2d-3)}$.

3. The density factorises, so $R$ and $\Theta$ are independent. Integrate out $r$ with Fact 2 at $\ell=2d-1$:

$$f_\Theta(\theta)=\frac{\sin^{d-1}(2\theta)}{2^{2d-3}\Gamma(d/2)^2}\int_0^\infty r^{2d-1}e^{-r^2/2}\,dr=\frac{\sqrt{2\pi}\,\sin^{d-1}(2\theta)}{2^{2d-2}\Gamma(d/2)^2}\;\mathbb E_{r\sim\mathcal N(0,1)}\lvert r\rvert^{2d-1}=\frac{\Gamma(d)}{2^{d-2}\Gamma(d/2)^2}\sin^{d-1}(2\theta)$$

   [mine] $\mathbb E\lvert r\rvert^{2d-1}=2^{d-1/2}\Gamma(d)/\sqrt\pi$ and $\sqrt{2\pi}\cdot2^{d-1/2}/\sqrt\pi=2^d$.

4. Mean: $f_\Theta$ is symmetric about $\pi/4$.

5. Variance: shift by $\pi/4$ and use $\sin(2\theta+\pi/2)=\cos2\theta=1-2\sin^2\theta$, then $\sin x\ge2x/\pi$ on $[0,\pi/2]$, then $1-x\le e^{-x}$, then extend the range of integration:

$$\mathrm{Var}(\Theta)=\frac{\Gamma(d)}{2^{d-3}\Gamma(d/2)^2}\int_0^{\pi/4}\theta^2\,(1-2\sin^2\theta)^{d-1}\,d\theta\;\le\;\frac{\Gamma(d)}{2^{d-3}\Gamma(d/2)^2}\int_0^{\infty}\theta^2\exp\!\Big(-\frac{8(d-1)\theta^2}{\pi^2}\Big)d\theta$$

   With $\beta=8(d-1)\theta^2/\pi^2$:

$$\mathrm{Var}(\Theta)\le\frac{\Gamma(d)}{2^{d-3}\Gamma(d/2)^2}\cdot\frac{\pi^3}{32\sqrt2\,(d-1)^{3/2}}\int_0^\infty\beta^{1/2}e^{-\beta}\,d\beta$$

   Stirling's formula for $\Gamma(d)=d!/d$ and $\Gamma(d/2)=(d/2)!/(d/2)$ ($d$ even) then gives $\mathrm{Var}(\Theta)\le C'\,\frac{2^d\sqrt d}{2^{d-3}(d-1)^{3/2}}\le\frac{C''}{d-1}$.

[mine] Constants, which the paper leaves as $C$: $\int_0^\infty\beta^{1/2}e^{-\beta}d\beta=\Gamma(3/2)=\sqrt\pi/2$ and $\Gamma(d)/\Gamma(d/2)^2\approx2^d\sqrt d/(2\sqrt{2\pi})$, so the bound is about $(\pi^3/32)\sqrt d/(d-1)^{3/2}\approx0.97/d$ for large $d$. The true variance is about $1/(4d)$ (from $\cos^{d-1}2\phi\approx e^{-2(d-1)\phi^2}$) and equals 0.1169, 0.0613, 0.0311 for $d=2,4,8$ by numerical integration; the first is $\pi^2/16-1/2$.

### Definition 1: recursive polar transform (p.5; Figure 1, p.4)

Pair up coordinates, convert each pair to (radius, angle), then repeat on the vector of radii. After $\log_2d$ rounds one radius and $d-1$ angles remain ($d/2+d/4+\dots+1$). Level 1:

$$\psi^{(1)}_j=\tan^{-1}\!\big(x_{2j}/x_{2j-1}\big),\qquad j\in[d/2],\qquad\psi^{(1)}\in[0,2\pi)^{d/2}$$

Levels $\ell\in\{2,\dots,\log_2d\}$:

$$\psi^{(\ell)}_j=\tan^{-1}\!\left(\frac{\big\lVert x_{(j-1/2)2^\ell+1\,:\,j2^\ell}\big\rVert_2}{\big\lVert x_{(j-1)2^\ell+1\,:\,(j-1/2)2^\ell}\big\rVert_2}\right),\qquad j\in[d/2^\ell],\qquad\psi^{(\ell)}\in[0,\pi/2]^{d/2^\ell}$$

Level 1 sees signed coordinates and needs the full circle; higher levels see non-negative norms and stay in the first quadrant. [mine] So the level-1 $\tan^{-1}$ has to be the two-argument arctangent; a one-argument arctangent would drop the signs.

Inverse map as printed (p.6):

$$x_i=\lVert x\rVert_2\cdot\prod_{\ell=1}^{\log_2d}\Big(\cos\psi^{(\ell)}_{\lfloor i/2^\ell\rfloor}\Big)^{\mathbf 1\{(i\bmod2^\ell)\le2^{\ell-1}\}}\cdot\prod_{\ell=1}^{\log_2d}\Big(\sin\psi^{(\ell)}_{\lfloor i/2^\ell\rfloor}\Big)^{\mathbf 1\{(i\bmod2^\ell)>2^{\ell-1}\}}$$

[mine] The indices are not consistent under either 0-based or 1-based counting. For $d=2$ the second coordinate of the pair comes out as a cosine in both conventions ($2\bmod2=0\le1$ when counting from 1; $1\bmod2=1\le1$ when counting from 0), where it must be a sine. A consistent 1-based version uses the block index $\lceil i/2^\ell\rceil$ and the within-block position $((i-1)\bmod2^\ell)+1$ in place of $\lfloor i/2^\ell\rfloor$ and $i\bmod2^\ell$. The DeQuant procedure of Algorithm 1 is unambiguous and is what should be implemented.

### Lemma 2: joint law of radius and angles of a Gaussian vector (pp.6-8)

For $x\sim\mathcal N(0,I_d)$, $r=\lVert x\rVert_2$ and $\psi_d(x)=(\psi^{(1)},\dots,\psi^{(\log_2d)})$ (Eq. 1, p.6):

$$f_{R,\Psi_d}\big(r,\psi_d(x)\big)=f_R(r)\cdot\prod_{\ell=1}^{\log_2d}f_{\Psi^{(\ell)}}\big(\psi^{(\ell)}\big)$$

with $f_R$ from Fact 1, $f_{\Psi^{(1)}}\equiv(2\pi)^{-d/2}$ on $[0,2\pi)^{d/2}$, and for $\ell\ge2$ on $[0,\pi/2]^{d/2^\ell}$ (p.7):

$$f_{\Psi^{(\ell)}}(\psi)=\prod_{i=1}^{d/2^\ell}\frac{\Gamma(2^{\ell-1})}{2^{\,2^{\ell-1}-2}\;\Gamma(2^{\ell-2})^2}\,\sin^{\,2^{\ell-1}-1}(2\psi_i)$$

This is Lemma 1 with $d$ replaced by $2^{\ell-1}$, the dimension of each of the two half-blocks whose norms are compared at level $\ell$. Consequences the paper draws (p.8): the radius and all $d-1$ angles are mutually independent, angles on one level are identically distributed, and the density tightens around $\pi/4$ as $\ell$ grows.

[mine] The four levels used by the implementation, written out: $\frac1{2\pi}$ on $[0,2\pi)$; $\sin2\psi$; $\tfrac32\sin^32\psi$; $\tfrac{35}{16}\sin^72\psi$. Each of the last three integrates to 1 on $[0,\pi/2]$ (checked). Their peak values at $\pi/4$ are 1, 1.5 and 2.1875.

Proof (induction on $d$, pp.7-8).

- Base $d=2$: for $y\sim\mathcal N(0,I_2)$ the polar change of variables gives $f_{R,\Theta}(r,\theta)=r\,f_Y(y)=\frac1{2\pi}\,r\,e^{-r^2/2}$, so $\theta$ is uniform and independent of $r$.
- Step. Let $\theta=\psi^{(\log_2d)}$ be the top angle, $r_1=\lVert x_{1:d/2}\rVert$, $r_2=\lVert x_{d/2+1:d}\rVert$, and let $\phi_1,\phi_2$ collect the first and second halves of every lower-level angle vector, so that $\phi_1=\psi_{d/2}(x_{1:d/2})$ and $\phi_2=\psi_{d/2}(x_{d/2+1:d})$. Then (Eq. 2, p.7)

$$f_{R,\Psi_d}(r,\psi_d(x))=r\cdot f_{R_1,R_2,\Phi_1,\Phi_2}(r\cos\theta,r\sin\theta,\phi_1,\phi_2)=r\cdot f_{R,\Psi_{d/2}}(r_1,\phi_1)\cdot f_{R,\Psi_{d/2}}(r_2,\phi_2)$$

  [mine] The first equality is the change of variables $(r_1,r_2)\to(r,\theta)$ with Jacobian $r$; the second is independence of the two halves of a Gaussian vector, which have the same law. The paper's prose attributes the change of variables to the third line of its four-line display. It produces the second line; the third line is the independence step, which the prose does not name.
- Insert the induction hypothesis $f_{R,\Psi_{d/2}}(r_1,\phi_1)=\frac{2}{2^{d/4}\Gamma(d/4)}\,r_1^{d/2-1}e^{-r_1^2/2}\,f_{\Psi_{d/2}}(\phi_1)$, the same for $r_2$, and $r_1r_2=\tfrac12r^2\sin2\theta$, $r_1^2+r_2^2=r^2$. Corrected chain for Eq. 3 (p.8):

$$f_{R,\Psi_d}=\frac{4\,r\,(r_1r_2)^{d/2-1}}{2^{d/2}\,\Gamma(d/4)^2}\,e^{-r^2/2}\,f_{\Psi_{d/2}}(\phi_1)f_{\Psi_{d/2}}(\phi_2)=\frac{2\,r^{d-1}\sin^{d/2-1}(2\theta)}{2^{d-2}\,\Gamma(d/4)^2}\,e^{-r^2/2}\,f_{\Psi_{d/2}}(\phi_1)f_{\Psi_{d/2}}(\phi_2)$$

$$=f_R(r)\cdot\frac{\Gamma(d/2)\,\sin^{d/2-1}(2\theta)}{2^{d/2-2}\,\Gamma(d/4)^2}\cdot f_{\Psi_{d/2}}(\phi_1)\,f_{\Psi_{d/2}}(\phi_2)$$

  The middle factor is Lemma 1's density in dimension $d/2$, which closes the induction.
- [mine] Typos in the printed Eq. 3: the first line has $(r_1r_2)^{d-1}$ and no factor $r$, and the second line has $2^{3d/2-2}$ in the denominator. The exponent must be $d/2-1$ (with the Jacobian $r$) and the power of two $2^{d-2}$, as above. The third and fourth printed lines and the lemma statement are correct.

### Quantization objective (Sec. 3.3, Eq. 4, p.8)

Because the angles are independent, each level is treated as a one-dimensional problem: split the range ($[0,2\pi)$ for $\ell=1$, $[0,\pi/2]$ otherwise) into $2^b$ intervals $I^{(\ell)}_j$ with centroids $\theta^{(\ell)}_j$ that minimise

$$\mathbb E_{\psi\sim f_\ell}\Big[\sum_{j\in[2^b]:\ \psi\in I^{(\ell)}_j}\big\lvert\psi-\theta^{(\ell)}_j\big\rvert^2\Big],\qquad f_\ell(\psi)=\frac{\Gamma(2^{\ell-1})}{2^{\,2^{\ell-1}-2}\,\Gamma(2^{\ell-2})^2}\sin^{\,2^{\ell-1}-1}(2\psi)$$

This is one-dimensional k-means on a known density (a Lloyd-Max problem). The paper says it can be solved numerically from the density, or by running k-means on observed angles treated as samples (pp.8-9).

Remarks [mine]:

- The printed $f_\ell$ is also used for $\ell=1$ (p.8), where it evaluates to $2/\pi$, which is not a density on $[0,2\pi)$. Lemma 2's uniform $1/(2\pi)$ is the level-1 law.
- The objective is angle error, not vector error. The identity derived below shows that it is the right proxy to second order and that every level counts with the same weight.
- The paper argues that coding several angles jointly cannot help because they are independent (p.8). Independence removes only the dependence gain of vector quantization. [FROM MEMORY] Textbook high-rate theory still gives vector codes a space-filling gain of up to 1.53 dB over scalar codes for independent components.
- How bits are split across levels is not derived from Eq. 4; see the bit accounting below.

### Theorem 1 (pp.9-10) and its proof (Appendix C, pp.20-22)

Statement: for $x\sim\mathcal N(0,I_d)$, Algorithm 1 uses $O(\log1/\varepsilon)$ bits per coordinate plus the storage for $\lVert x\rVert_2$ and returns $x'$ with

$$\mathbb E\big[\lVert x-x'\rVert_2^2\big]=\varepsilon\cdot\lVert x\rVert_2^2 .$$

[mine] The proof establishes an upper bound, $\mathbb E\lVert x-x'\rVert_2^2\le O(\varepsilon)\cdot d$ with $d=\mathbb E\lVert x\rVert_2^2$. The printed equality with a random right-hand side is shorthand for that.

Proof.

1. One pair. $X,Y$ as in Lemma 3, $R=\sqrt{X^2+Y^2}$, $\Theta=\tan^{-1}(Y/X)$, $\Theta'$ the nearest codeword, $R'$ whatever the upper levels reconstruct for $R$; $X'=R'\cos\Theta'$, $Y'=R'\sin\Theta'$. Add and subtract $R\cos\Theta'$ and $R\sin\Theta'$, apply $(a+b)^2\le(1+1/\alpha)a^2+(1+\alpha)b^2$ for $\alpha>0$, then the 1-Lipschitz property of sine and cosine (p.20):

$$(X-X')^2+(Y-Y')^2\le(2+2/\alpha)\,R^2(\Theta-\Theta')^2+(1+\alpha)(R-R')^2$$

2. Take expectations with $\alpha\in(0,1)$, using independence of $R$ and $\Theta$ (p.20):

$$\mathbb E\big[(X-X')^2+(Y-Y')^2\big]\le\frac{4\,\mathbb E[R^2]}{\alpha}\,\mathbb E[(\Theta-\Theta')^2]+(1+\alpha)\,\mathbb E[(R-R')^2]$$

3. Name the terms: $\mathrm{error}_i$ is the total expected squared error of the level-$i$ quantities ($\mathrm{error}_0$ is the vector error) and $\mathrm{quant}_i=\mathbb E[(\Theta-\Theta')^2]$ at level $i$. Summing over pairs with $\mathbb E[X_1^2+\dots+X_d^2]=d$ gives $\mathrm{error}_0\le\frac{4d}{\alpha}\mathrm{quant}_1+(1+\alpha)\,\mathrm{error}_1$. Unrolling over $t=\log_2d$ levels, with the top radius stored exactly (p.21):

$$\frac{\mathrm{error}_0}{d}\le\frac4\alpha\Big(\mathrm{quant}_1+(1+\alpha)\,\mathrm{quant}_2+\dots+(1+\alpha)^{t}\,\mathrm{quant}_t\Big)$$

4. Lemma 4 (p.21). For any random variable $X\in[0,\pi/2]$ with variance $\sigma^2$ let $\mathrm{Var}_k(X)=\min_{\lvert S\rvert=k}\mathbb E\big[\min_{s\in S}\lvert X-s\rvert^2\big]$. If $k=\Omega(\log(1/\sigma)/\sqrt\varepsilon)$ then $\mathrm{Var}_k(X)\le\varepsilon\,\sigma^2$. Proof: a grid of spacing $\varepsilon\sigma$ on $[\mu-\sigma,\mu+\sigma]$ plus geometrically spaced points $\mu\pm(1+\varepsilon)^i\sigma$ out to the ends of the range uses $O(1/\varepsilon)+O(\log(1/\sigma)/\varepsilon)$ points and has error at most $\max(\varepsilon\sigma,\varepsilon\lvert X-\mu\rvert)$, so the mean squared error is at most $2\varepsilon^2\sigma^2$; then replace $\varepsilon$ by $\sqrt{\varepsilon/2}$. The paper says the argument follows Lemma 2 of Bhattacharya et al. [7].

5. Level $i>1$ angles come from pairs with $\chi^2_{2^{i-1}}$ squared norms, so $\mathrm{Var}(\Theta)\le C/(2^{i-1}-1)$ by Lemma 3 and $\log(1/\sigma)=\Theta(i)$. A codebook of size $\Theta(i/\sqrt\varepsilon)$ then gives (Eq. 7, p.21)

$$\mathrm{quant}_i\le\frac{\varepsilon}{2^{i-1}}$$

   and a uniform codebook of size $O(1/\sqrt\varepsilon)$ gives $\mathrm{quant}_1\le\varepsilon$.

6. With $\alpha=1/2$ the series is geometric with ratio $(1+\alpha)/2=3/4$, so $\mathrm{error}_0/d\le O(\varepsilon)$ (pp.21-22).

7. Bits: level $i$ has $d/2^i$ angles, each needing $O(\log(i/\sqrt\varepsilon))$ bits. Summed over levels this is $O(d\log(1/\sqrt\varepsilon))$, hence $O(\log1/\varepsilon)$ per coordinate (p.22).

Assumptions: $x$ exactly isotropic Gaussian, all $\log_2d$ levels used, one radius stored exactly, codebook size growing with the level.

After the theorem the paper compares with rounding $x/\lVert x\rVert_2$ to an $\varepsilon$-net of the sphere of size $O(1/\varepsilon)^d$, which also needs $O(\log1/\varepsilon)$ bits per coordinate and holds in the worst case, not only on average. The advantages it lists for its own construction: the codebook size can be chosen per level, no net of that size has to be stored, and encoding and decoding are fast (p.10).

Checks and corrections [mine]:

- The unrolled sum on p.20 is printed with a term $(1+\alpha)^3\,\mathrm{quant}_2$ (it should be $(1+\alpha)^2\,\mathrm{quant}_3$) and a remainder $(1+\alpha)^{t+1}\mathrm{error}_{t+1}$. Re-deriving, the coefficient of $\mathrm{quant}_i$ is $(1+\alpha)^{i-1}$ and the remainder is $(1+\alpha)^t\,\mathrm{error}_t=0$. The printed coefficients are larger, so the printed bound still holds.
- The last display on p.21 prints its second term as $\frac{1+\alpha}{\varepsilon}(2\varepsilon)$; it must be $\frac{1+\alpha}{2}(2\varepsilon)$. With the paper's $2\varepsilon$ per term the constant is $\frac4\alpha\cdot2\varepsilon\cdot\frac{2}{1-\alpha}=64\,\varepsilon$ at $\alpha=1/2$.
- $\lvert S_1\rvert$ is printed as $3+2/\varepsilon$; the grid $\{\mu,\mu\pm\varepsilon\sigma,\dots,\mu\pm\sigma\}$ has $1+2/\varepsilon$ points. Harmless.
- Step 1 is loose by a factor 2: $(\cos\Theta-\cos\Theta')^2+(\sin\Theta-\sin\Theta')^2=4\sin^2\frac{\Theta-\Theta'}{2}\le(\Theta-\Theta')^2$.
- The proof of Lemma 3 refers the reader to Lemma 3 for the mean and variance, and closes by saying the theorem is proved (p.19). The proof of Theorem 1 says the multi-level scheme was described in the introduction (p.20); it is described in Sec. 3.1.
- The contributions list reads the theorem as asymptotic optimality for worst-case KV vectors (p.3). The theorem is an average-case statement for Gaussian input and the paper proves no lower bound. [FROM MEMORY] The Gaussian rate-distortion function, $\tfrac12\log_2(1/\varepsilon)$ bits per coordinate, supplies the matching order.

### Bit accounting (Sec. 4, p.10; Sec. 4.1, pp.10-11)

- Uncompressed: $d\cdot b_{\mathrm{FPN}}$ bits per vector, where $b_{\mathrm{FPN}}$ is the width of one floating-point number.
- Full recursion with $b$ bits per angle: $b_{\mathrm{FPN}}+(d-1)\,b$ (p.10). The paper's example is Llama-3.1-8B-Instruct with $b_{\mathrm{FPN}}=16$, $d=128$ and $b=3$, for which it states a memory saving of 4.008 times.
- Implemented variant: the recursion stops at $L=4$ levels, so a $d$-vector becomes $d/16$ radii kept in 16 bits and $15d/16$ angles. Level-1 angles get 4 bits and levels 2-4 get 2 bits each, because the level-1 range is 4 times wider. One block of 16 coordinates costs $b_{\mathrm{FPN}}+32+8+4+2=b_{\mathrm{FPN}}+46$ bits, which is $62/16=3.875$ bits per coordinate at $b_{\mathrm{FPN}}=16$ (p.11).

[mine] Checks:

- The formula gives $16+127\cdot3=397$ bits against $128\cdot16=2048$, a factor 5.16, not 4.008. A factor 4.008 corresponds to 511 bits, which the formula does not give for any integer $b$ ($b=4$ gives 524 bits, a factor 3.91).
- 3.875 bits per coordinate is a factor $256/62=4.13$, or 0.242 of the original size. The abstract and the contributions claim more than ×4.2 (pp.1, 3). $L=4$ with 3 bits on every level would be $256/61=4.197$. No configuration stated in the paper gives a factor above 4.2.
- The radius costs $16/16=1$ bit per coordinate, 26% of the 62 bits. That equals the per-block overhead the paper attributes to scale and zero-point storage (p.2). The block radius is a per-block scale.
- Not counted, and negligible: the centroid tables (16+4+4+4 values per codebook) and the one $d\times d$ matrix $S$.

### Consequences not printed in the paper [mine]

Everything in this subsection is my own derivation or computation. Nothing here is measured on real KV vectors.

**When the Gaussian model is exact.** The angles depend only on the direction $x/\lVert x\rVert$. For a fixed $x$ and an orthogonal matrix drawn from the Haar measure, the rotated direction is uniform on the sphere, the same law as the direction of a Gaussian vector. So, over the draw of the rotation, the angles of every rotated vector follow exactly the Lemma 2 law, independence between angles included. The implementation footnote (p.6) says rotations lose the independence the theory uses; that loss concerns the Cartesian coordinates, not the angles. The results below therefore hold for every input vector, in expectation over the rotation, whenever the codebook is fixed in advance. They do not cover a single shared draw of $S$ (the realised error fluctuates around the expectation and is correlated across similar vectors), codebooks fitted online, the variant without rotation, or any downstream metric. The paper does not say how $S$ is generated.

**The code preserves the norm.** DeQuant multiplies the stored radius by the cosine and the sine of one centroid at each node, so $\lVert x'\rVert_2$ equals the stored radius at any bit width. All error is directional: $\lVert x-x'\rVert^2=2\lVert x\rVert^2\big(1-\cos\angle(x,x')\big)$.

**Exact error identity.** Write a block of dimension $D=2^L$ as $x=R\,u$, its reconstruction as $x'=R\,u'$ (radius exact), and $\Delta_\ell=\psi^{(\ell)}-Q_\ell(\psi^{(\ell)})$. For a sub-block at level $\ell$ with top angle $\psi$ and half-block unit vectors $u_a,u_b$ we have $u=(\cos\psi\,u_a,\ \sin\psi\,u_b)$, so

$$\langle u,u'\rangle=\cos\psi\cos\psi'\,\langle u_a,u_a'\rangle+\sin\psi\sin\psi'\,\langle u_b,u_b'\rangle .$$

By Lemma 2 the top angle is independent of everything below it and the two halves are identically distributed. With $c_\ell=\mathbb E\langle u,u'\rangle$ at level $\ell$ this gives $c_\ell=c_{\ell-1}\,\mathbb E[\cos\psi\cos\psi'+\sin\psi\sin\psi']=c_{\ell-1}\,\mathbb E[\cos\Delta_\ell]$ and $c_0=1$. $R$ is independent of the angles, hence

$$\frac{\mathbb E\lVert x-x'\rVert_2^2}{\mathbb E\lVert x\rVert_2^2}=2\Big(1-\prod_{\ell=1}^{L}\mathbb E[\cos\Delta_\ell]\Big)\;\approx\;\sum_{\ell=1}^{L}\mathbb E[\Delta_\ell^2]=\sum_{\ell=1}^{L}\mathrm{quant}_\ell .$$

Each level contributes its per-angle error with weight one, however few angles it has, because one top-level angle moves every coordinate below it. The Appendix C bound instead carries a factor $\frac4\alpha(1+\alpha)^{\ell-1}\ge8\cdot1.5^{\ell-1}$ on $\mathrm{quant}_\ell$, which is why that proof needs codebooks that grow with the level. Under the identity a fixed codebook size on levels 2 and above already gives a convergent sum, since the angle variance roughly halves with each level.

**Numbers for the implemented configuration.** Lloyd-Max codebooks computed from the Lemma 2 densities (grid of 400,001 points), then Algorithm 1 (Polar, Quant, DeQuant) run on 400,000 blocks of 16 i.i.d. standard normals:

| Level | Angles per block of 16 | Bits | Density | Std of angle (rad) | quant = E[Δ²] | E[cos Δ] |
|---|---|---|---|---|---|---|
| 1 | 8 | 4 | $1/(2\pi)$ on $[0,2\pi)$ | 1.8138 | 0.012851 | 0.993587 |
| 2 | 4 | 2 | $\sin2\psi$ | 0.3418 | 0.009909 | 0.995055 |
| 3 | 2 | 2 | $\frac32\sin^32\psi$ | 0.2476 | 0.006162 | 0.996924 |
| 4 | 1 | 2 | $\frac{35}{16}\sin^72\psi$ | 0.1763 | 0.003393 | 0.998305 |

Predicted relative MSE $2(1-\prod_\ell\mathbb E\cos\Delta_\ell)=0.03208$; sum of the quant column 0.03232; simulation 0.03206 (a second seed gave 0.03210). Mean cosine between $x$ and $x'$: 0.9840. Level 1 is 16 equal cells, $\mathrm{quant}_1=(\pi/8)^2/12=\pi^2/768$. Lloyd-Max centroids for levels 2, 3 and 4, in units of $\pi$: (0.0986, 0.2018, 0.2982, 0.4014), (0.1357, 0.2147, 0.2853, 0.3643), (0.1669, 0.2247, 0.2753, 0.3331). These are the data-free codebooks that Lemma 2 implies.

**Reference points from the same solver.** Lloyd-Max scalar quantization of $\mathcal N(0,1)$ has relative MSE 0.1175, 0.0345 and 0.0095 at 2, 3 and 4 bits. The 62-bit block code (3.875 bits per coordinate) therefore lands at about the distortion of a 3-bit scalar code. [FROM MEMORY] The Gaussian rate-distortion function is $R(D)=\tfrac12\log_2(1/D)$; at $D=0.0321$ that is 2.48 bits, so the implemented code sits about 1.4 bits per coordinate above the bound, 1 bit of which is the radius.

**Where the bits could go instead.** Prediction from the identity, simulation in brackets:

| Configuration | Bits per coordinate | Compression | Relative MSE |
|---|---|---|---|
| Paper: $L=4$, bits 4/2/2/2, 16-bit radius | 3.875 | ×4.13 | 0.03208 (0.03206) |
| $L=4$, bits 3/3/3/3, 16-bit radius | 3.8125 | ×4.20 | 0.05620 (0.05621) |
| $L=4$, bits 4/2/2/2, 8-bit radius (5-bit exponent, 3-bit mantissa) | 3.375 | ×4.74 | (0.0327) |
| $L=4$, bits 4/3/3/3, 9-bit radius (4-bit mantissa) | 3.875 | ×4.13 | (0.01828) |
| $L=4$, bits 4/3/3/3, 16-bit radius | 4.3125 | ×3.71 | 0.01811 (0.01809) |
| $L=7$ (full depth for $d=128$), bits 4/2/2/2/2/2/2, one 16-bit radius | 3.109 | ×5.15 | 0.03515 (0.03511) |
| $L=7$, bits 4/3/3/3/3/3/3, one 16-bit radius | 3.602 | ×4.44 | 0.01902 (0.01900) |

Reading: the 16-bit radius is far more precise than the 2-bit angles around it, and stopping at $L=4$ costs about 0.77 bits per coordinate for an error only about 9% lower than full depth. The paper gives no reason for $L=4$, and none for the 4/2/2/2 split beyond the range argument (pp.10-11). The simulations used numpy and scipy with seeds 0 and 1 and 40,000 to 400,000 blocks per row; the two coarse-radius rows round the radius to the stated mantissa within its binade and have no closed-form prediction. The scripts ran in a scratch directory and are not stored in the project.

## Algorithm

Algorithm 1 (p.9), restated. Inputs: a cache block $X\in\mathbb R^{n\times d}$ whose rows are per-token key or value vectors, the preconditioner $S\in\mathbb R^{d\times d}$, a bit width $b$.

```
PolarQuant(X, S, b):
    for each row i:   R_i, Psi_i^(1..log2 d) <- Polar(X_i S)             # precondition, then transform
    for each level l: (I_k^(l), theta_k^(l)), k in [2^b]  <- intervals and centroids minimising Eq. 4 on Psi^(l)
    for each row i and level l:  J_i^(l) <- Quant(Psi_i^(l), codebook_l)
    return R (n x 1), J^(1) in [2^b]^(n x d/2), ..., J^(log2 d) in [2^b]^(n x 1), codebooks

Polar(y):                                    # y in R^d
    r^(0) <- y
    for l = 1 .. log2 d:
        for j = 1 .. d/2^l:
            psi_j^(l) <- atan( r_2j^(l-1) / r_(2j-1)^(l-1) )
            r_j^(l)   <- || ( r_(2j-1)^(l-1), r_2j^(l-1) ) ||_2
    return r^(log2 d), psi^(1), ..., psi^(log2 d)

Quant(psi, codebook):                        # nearest centroid, element-wise
    j_i <- argmin_k | theta_k - psi_i |
    return j

DeQuant(r, (j^(l))_l, (theta_k^(l))_k, S):
    for l = log2 d .. 1:
        for j = 1 .. d/2^l:
            i <- j_j^(l)
            r_(2j-1)^(l-1) <- r_j^(l) * cos(theta_i^(l))
            r_2j^(l-1)     <- r_j^(l) * sin(theta_i^(l))
    return r^(0) S^T
```

The implementation as described in Sec. 4.1 (pp.10-11):

1. $S$ is one random rotation matrix, shared by keys and values and by all layers and heads. The analysis sections describe $S$ as an i.i.d. Gaussian sketch (pp.4, 6); the footnote on p.6 says the implementation uses orthogonal matrices because they preserve norms and inner products exactly.
2. The recursion runs for $L=4$ levels only, leaving $d/16$ radii in 16 bits.
3. Bits per angle are 4 on level 1 and 2 on levels 2-4. Indices are packed into `torch.uint8`.
4. Codebooks come from one-dimensional k-means++, either online on the angles of the prompt being processed or offline on precomputed angles.
5. PyTorch, with custom CUDA kernels for the two products $\widehat K_{:i}q_i$ and attention scores times $\widehat V_{:i}$.

Cost as reported: no complexity is stated. Memory is given analytically only (3.875 bits per coordinate, p.11); no memory measurement appears. Calibration cost: none for the online variant beyond clustering at each prefill, which takes the prefill from 2.934 s to 11.633 s at 16,384 tokens (Table 2, p.14). The cost of building the offline codebook is not reported.

Notes [mine]:

- De-rotation by $S^\top$ inverts the preconditioning only if $S$ is orthogonal. With the Gaussian $S$ of the analysis, $SS^\top\ne I$, so the algorithm box presupposes the rotation of the footnote. An i.i.d. $\mathcal N(0,1)$ matrix also does not preserve norms without a $1/\sqrt m$ scaling, and with $m=d=128$ only loosely: the squared norm then has a relative standard deviation of $\sqrt{2/m}\approx12.5\%$.
- The box takes a single bit width $b$ and recurses to depth $\log_2d$. The implementation uses per-level widths and depth 4.
- Quant uses the plain distance on level 1, not the circular distance. With centroids inside the range and a near-uniform density this costs nothing.
- Polar and DeQuant are $O(d)$ per vector. A dense $d\times d$ rotation is $O(d^2)$ per vector at encode time. At decode time the rotations can be hoisted, because both products are linear: $\widehat K q=R_K^{(0)}(S^\top q)$ and $a^\top\widehat V=(a^\top R_V^{(0)})S^\top$, where $R^{(0)}$ stacks the de-polarised rows. That is one $d\times d$ product per head and step, not one per cached token. The paper does not say whether its kernels do this.
- Whether the prompt pass itself attends to exact or to dequantized keys and values is not stated.

## Experimental setup

- **Hardware**: one NVIDIA RTX A6000 with 48 GB (p.11).
- **Model**: Llama-3.1-8B-Instruct only (pp.10, 12, 13). The runtime section just says the Llama model (p.13).
- **What is quantized**: keys and values of the prompt tokens. Queries and weights are untouched. On LongBench the key, value and query vectors produced during generation stay in 16 bits for every method, justified by the short outputs (p.13). Whether the same holds for the needle test and the runtime test is not stated.
- **Bit widths**: 16 bits for the exact baseline. PolarQuant: 4-bit level-1 angles, 2-bit angles on levels 2-4, one 16-bit radius per 16 coordinates, 3.875 bits per coordinate (p.11). For the needle test every method is set to a compression ratio of 0.25 (p.12). No setting is restated for LongBench or for the runtime test.
- **Granularity**: per-head vectors with $d=128$ (p.10), split into blocks of 16 coordinates. One codebook per level, fitted per prompt and per layer in the online variant; a single codebook shared by all prompts, layers and heads in the offline variant (p.13). Whether keys and values get separate online codebooks is not stated.
- **Calibration data**: none for the online variant. For the offline variant the paper says only that precomputed angles are clustered (p.11); their source and number, and whether they are samples from the Lemma 2 density or angles of real prompts, are not given.
- **Variants** (pp.12-13): PolarQuant is the method without preconditioning. PolarQuant-R is the method with random preconditioning, with an online or an offline codebook. The codebook mode of plain PolarQuant is not stated. [mine] Its prefill time (11.623 s) matches the online variant (11.633 s), so it clusters online.
- **Baselines and where their numbers come from**: SnapKV, PyramidKV and KIVI, using the implementations in the MInference code base [18] (p.12); StreamingLLM and HeadKV are added for LongBench (p.13), source not stated. The text describes running these methods, so the numbers appear to be the authors' own runs. KIVI's bit width, group size and residual length are not given.
- **Benchmarks**: Needle-in-a-Haystack in the setting of Fu et al. [14], context 4K to 104K, scored by recall (p.12). LongBench-V1 in six task groups: single-document QA, multi-document QA, summarization, few-shot learning, synthetic tasks, code completion (p.13). The datasets inside each group, the truncation length and the metric per group are not listed. Runtime: a 16,384-token prompt and 1,024 generated tokens (pp.13-14).
- **Angle-distribution study**: one prompt from Qasper in LongBench, key cache, 4 levels (p.12). Layer and head are not stated.

## Results

### Figure 3 (p.12): Needle-in-a-Haystack, Llama-3.1-8B-Instruct

| Method | Score printed in the panel title |
|---|---|
| Exact (16 bits) | 0.995 |
| SnapKV | 0.858 |
| PyramidKV | 0.891 |
| KIVI | 0.984 |
| PolarQuant | 0.991 |
| PolarQuant-R | 0.990 |

Each panel is a grid of 10 depths (0 to 100 percent) by 15 context lengths (ticks 4K, 5K, 6K, 8K, 10K, 13K, 16K, 20K, 26K, 32K, 41K, 52K, 65K, 82K, 104K as I read them). Only the panel scores are printed. By colour, the exact model and both PolarQuant panels lose cells only in the depth-0 row at the longest contexts, KIVI shows a few more pale cells, and the two eviction methods show many. The paper's reading (p.12): quantization beats eviction, PolarQuant beats KIVI, and the variant without preconditioning is marginally ahead of the one with it. Which codebook mode PolarQuant-R uses here is not stated.

[mine] If the panel score is the mean over the 150 cells (not stated), one cell is worth 0.0067, so the gap between KIVI and PolarQuant (0.007) is about one cell and the gap between PolarQuant and the exact model (0.004) is less than one.

### Table 1 (p.13): LongBench-V1, Llama-3.1-8B-Instruct

| Method | SQA | MQA | Sum | Few | Syn | Code | Average |
|---|---|---|---|---|---|---|---|
| Exact (16 bits) | 45.71 | 45.32 | 26.69 | 68.62 | 59.25 | 46.17 | 48.63 |
| Snapkv | 38.23 | 42.61 | 19.07 | 64.65 | 59.60 | 43.28 | 44.57 |
| HeadKV | 39.45 | 42.69 | 19.77 | 68.07 | 59.48 | 42.60 | 45.34 |
| PyramidKV | 36.80 | 41.54 | 18.91 | 64.88 | 59.68 | 42.38 | 44.03 |
| StreamingLLM | 25.68 | 35.79 | 20.90 | 56.91 | 58.81 | 32.07 | 38.36 |
| KIVI | 43.38 | 37.81 | **27.44** | 68.60 | 58.67 | 44.29 | 46.70 |
| PolarQuant | 44.03 | 44.34 | 27.32 | **68.68** | **59.82** | 44.46 | 48.11 |
| PolarQuant-R (offline) | 44.71 | 44.72 | 26.43 | 68.58 | 60.08 | **45.20** | 48.29 |
| PolarQuant-R (online) | **45.45** | **45.13** | 26.42 | 68.54 | 59.57 | 45.13 | **48.37** |

Bold is the paper's: best among compression methods. The paper's reading (p.13): its methods are ahead of the others by a large margin on average, the preconditioned variants are generally better than the non-preconditioned one, and online is slightly better than offline.

[mine] Derived from the table, not printed:

| Method | Average minus Exact | Difference to Exact per group, in column order |
|---|---|---|
| KIVI | -1.93 | -2.33, -7.51, +0.75, -0.02, -0.58, -1.88 |
| PolarQuant | -0.52 | -1.68, -0.98, +0.63, +0.06, +0.57, -1.71 |
| PolarQuant-R (offline) | -0.34 | -1.00, -0.60, -0.26, -0.04, +0.83, -0.97 |
| PolarQuant-R (online) | -0.26 | -0.26, -0.19, -0.27, -0.08, +0.32, -1.04 |

- The Average column is the unweighted mean of the six group scores; all nine rows check.
- The eviction and streaming baselines are 3.29 to 10.27 below Exact on average.
- The bold mark in the Syn column is on the wrong cell: 60.08 (PolarQuant-R offline) is higher than the bolded 59.82.
- A compressed cache scores above Exact in 9 of 48 cells, by up to 0.83 (Sum: KIVI, PolarQuant; Few: PolarQuant; Syn: six of the eight methods). With no variance reported, the noise floor is at least several tenths of a point.
- 73% to 77% of the PolarQuant variants' average lead over KIVI comes from the MQA group alone, where KIVI drops 7.51 points. Outside MQA the three variants (in table order) lead KIVI by 0.39, 0.52 and 0.55 points on the five-group mean.

### Table 2 (p.14): wall-clock time, 16,384-token prompt, 1,024 generated tokens

| Method | Prefill time (s) | Generation time (s) |
|---|---|---|
| Exact (16 bits) | 2.934 | 38.374 |
| SnapKV | 3.438 | 34.053 |
| PyramidKV | 3.428 | 32.732 |
| HeadKV | 3.300 | 34.401 |
| KIVI | 3.590 | 49.564 |
| PolarQuant | 11.623 | 43.652 |
| PolarQuant-R (online) | 11.633 | 44.448 |
| PolarQuant-R (offline) | 3.364 | 44.097 |

The paper's reading (pp.13-14): eviction methods generate fastest; PolarQuant generates 14% faster than KIVI; the offline codebook is recommended for fast prefill at a modest cost in quality.

[mine] Derived:

- Generation time relative to Exact: SnapKV 0.89, PyramidKV 0.85, HeadKV 0.90, KIVI 1.29, PolarQuant 1.14, PolarQuant-R online 1.16, offline 1.15. Every PolarQuant variant is 14% to 16% slower than the exact cache.
- Against KIVI, the three variants (in table order) take 11.9%, 10.3% and 11.0% less generation time, or equivalently KIVI takes 13.5%, 11.5% and 12.4% longer. The 14% in the text matches only the variant without preconditioning, in the second form.
- Online clustering adds about 8.7 s to the prefill (×3.96 of exact). Offline adds 0.43 s (×1.15), less than KIVI's 0.66 s.
- Prefill plus generation: Exact 41.31 s, KIVI 53.15 s, PolarQuant 55.28 s, PolarQuant-R online 56.08 s, offline 47.46 s. With online codebooks the method is slower end to end than KIVI in this protocol.
- Per generated token: 37.5 ms exact, 48.4 ms KIVI, 42.6 to 43.4 ms PolarQuant.
- If the 1,024 generated tokens stay in 16 bits here as they do on LongBench, the cache at the end is 0.287 of full size (×3.49), not 0.242.

### Figure 2 (p.11): angle histograms with and without preconditioning

One Qasper prompt, key cache, levels 1-4 (p.12). Without preconditioning the level-1 histogram is irregular, with spikes and near-empty bins; with preconditioning it is close to flat. Levels 2-4 are bell-shaped around $\pi/4$ in both panels and narrow with the level. No values are printed. The top y-axis ticks of the preconditioned panel, as I read the small print, are 0.15, 1.0, 1.5 and 2 for levels 1-4, the same order as the Lemma 2 peak densities 0.159, 1, 1.5 and 2.19 [mine]. The level-1 axis runs from $-\pi$ to $\pi$, not over the $[0,2\pi)$ of Definition 1. The caption sentence swaps (a) and (b) relative to the sub-captions; the sub-captions (a = without, b = with) match the plots.

### Figure 1 (p.4)

A schematic of the recursive transform of Definition 1. No data.

There are no results in the appendices; Appendices A-C are proofs only.

## Ablations and sensitivity

1. **Preconditioning on or off.**
   - Angle distribution: Figure 2, one prompt. The visible effect is on level 1 only.
   - Needle test: 0.991 without, 0.990 with (Figure 3).
   - LongBench average: 48.11 without, 48.29 with (offline), 48.37 with (online) (Table 1). [mine] Online with preconditioning minus without, per group: +1.42, +0.79, -0.90, -0.14, -0.25, +0.67. The sign differs across groups and the largest loss (Sum, -0.90) is as large as most gains.
   - [mine] Missing cell: no preconditioning with an offline codebook. That is the configuration in which the data-free codebook argument would be tested.
2. **Online or offline codebook** (with preconditioning). LongBench 48.37 against 48.29 (Table 1); [mine] per group +0.74, +0.41, -0.01, -0.04, -0.51, -0.07. Prefill 11.633 s against 3.364 s (Table 2). The paper bases the offline variant on its finding that the preconditioned angle distribution does not depend on the input (p.13); the evidence shown is the single prompt of Figure 2.
3. **Not varied anywhere**: recursion depth $L$, bits per level, radius precision, block size, total bit budget, keys and values separately, model, rotation seed, codebook granularity, quantizing generated tokens.

## Limitations

### Stated by the authors

- $d$ must be a power of 2 (p.5).
- The implementation uses rotation matrices, which do not have the independence across projected coordinates that the theory uses (footnote, p.6).
- The online codebook needs a clustering pass at every prefill (p.11; Table 2, p.14). The offline codebook is faster but costs some quality, and better codebook construction is left to future work (p.14).
- Eviction methods generate faster than both the exact cache and the quantized caches (p.13).
- Generated tokens are left unquantized on LongBench (p.13).
- There is no limitations section.

### Mine

1. **One model, one operating point.** Llama-3.1-8B-Instruct at 3.875 bits per coordinate. No bit-width sweep, no 2-bit or 3-bit point, no second architecture. The KVTuner note records that plain 4-bit KV quantization collapses on some models (Qwen2.5-7B-Instruct on GSM8K), so single-model evidence does not transfer.
2. **No seeds, no variance.** The rotation and k-means++ are random. The three PolarQuant variants differ by 0.08 to 0.26 on LongBench and by 0.001 on the needle test, inside the noise floor implied by Table 1 itself.
3. **Unmatched baseline.** KIVI is the only quantizer compared, with an unstated configuration. A ratio of 0.25 could mean 4-bit codes with the scale, zero-point and full-precision window not counted, or fewer code bits with them counted. KIVI's own evaluation on Llama-3-8B-Instruct (KIVI note, that paper's Table 8) has a 15-task LongBench average of 45.31 for KIVI-4 and 44.37 for KIVI-2 against a 45.21 baseline, which sits oddly with the 7.51-point MQA loss here. The model version, task grouping and context length differ, so this is a flag, not a contradiction.
4. **Missing baselines.** QJL, KVQuant, CQ, GEAR and Lexico are cited (p.2) and not run. QJL is from an overlapping author group, and the introduction credits it with superior quality at lower overhead (p.2). The most direct ablation is absent: the same rotation followed by an ordinary scalar quantizer. That would isolate what the polar code adds.
5. **Compression claim not supported by the stated configurations.** More than ×4.2 in the abstract, 4.008 in Sec. 4, and 3.875 bits per coordinate (×4.13) in Sec. 4.1. Memory is never measured; generated tokens stay in 16 bits.
6. **Normalisation overhead is relocated, not removed.** One 16-bit radius per 16 coordinates is 1 bit per coordinate, the same overhead the paper criticises. The QuaRot note records KV quantization with one scale and zero-point per 128-dimensional head vector after a Hadamard rotation, which is 0.25 bits per number if both constants are FP16 [mine]. Lower overhead than PolarQuant's is therefore already available to a rotated uniform quantizer.
7. **Bit efficiency.** By the identity above, the implemented code has relative MSE 0.0321 at 3.875 bits per coordinate, about what a 3-bit Lloyd-Max scalar code achieves on Gaussian coordinates. Rotation, one norm per vector and a 3-bit scalar codebook would cost about 3.125 bits per coordinate at $d=128$ for an error of about 0.0345 (approximating rotated coordinates as Gaussian). The polar structure is not the cause; the 16-bit radius and the depth-4 cut are.
8. **Preconditioning is not shown to help.** The variant without it is ahead on the needle test and within 0.26 on LongBench. It adapts through online clustering, so the experiments support data-dependent polar codebooks at least as well as they support the random-rotation theory. No theory in the paper covers the variant without preconditioning.
9. **Theory and practice differ in several places.** Gaussian $S$ in the analysis and a rotation in the code; depth $\log_2d$ and growing codebooks in Theorem 1, depth 4 and 4/2/2/2 bits in the code; guarantees on vector MSE, evaluation on task scores. No measurement connects the two: no reconstruction error, logit error or attention-output error on real caches. The KIVI note records a case where lower reconstruction error came with 14 times higher attention-output error.
10. **Efficiency claim.** The conclusion of Sec. 5.4 credits the method with advantages in computational efficiency. Table 2 supports this against KIVI's generation time only. Against the exact cache the method is slower in both phases, and with online codebooks it is slower than KIVI end to end.
11. **Only the prompt cache is quantized on LongBench.** Error accumulation over long generations is not tested: the 1,024-token run is timed, not scored. No generation-heavy or reasoning task, no perplexity.
12. **Possible leakage in the offline codebook.** The source of the precomputed angles is not given, and the design study uses a LongBench prompt. If the offline codebook was fitted on benchmark prompts, the offline row is not data-free.
13. **Keys and values are treated identically,** with one rotation and one bit allocation. KIVI's central finding is that keys and values need different treatment (KIVI note). Nothing is said about RoPE, attention sinks or pivot tokens (KVQuant, KVSink and IntactKV notes).
14. **Costs not reported.** Dense rotation cost, k-means iterations, any subsampling, kernel details, batch size.

### Internal inconsistencies and typos

- Fact 3 covariance (p.4); variance order in Lemma 1 against Lemma 3 (pp.5, 18); inverse-map indices (p.6); Eq. 3 lines 1-2 (p.8); level-1 density in Sec. 3.3 (p.8); three typos in Appendix C (pp.20-21). All detailed in the Mathematics section.
- Compression factor: more than ×4.2 (pp.1, 3), 4.008 (p.10), 3.875 bits per coordinate (p.11).
- Figure 2: caption sentence against sub-captions; axis range against Definition 1 (p.11).
- Table 1: bold in the Syn column (p.13).
- 14% faster than KIVI (p.13) against Table 2 (p.14).
- Eq. 5 has a transpose that Eq. 6 lacks, and the text before Eq. 5 indexes the last value as $v_j$ (p.10).
- The Figure 3 caption says PolarQuant shows the best performance; the exact model scores higher (0.995), so the statement holds among compressed caches only.

## Relation to other work in this project

Statements about other papers are taken from the project notes.

- **QJL** (same author group; QJL note). Both papers multiply by a random matrix so that a fixed, data-independent code works, both store a full-precision norm, and both argue from the cost of per-block constants. QJL keeps 1 sign bit per projection and guarantees inner products; PolarQuant keeps a few bits per angle and bounds reconstruction error. Facts 2 and 3 here are the same two tools the QJL proofs use (its Facts 3.4 and 3.3). QJL reports 3 bits per number on other models; PolarQuant runs at 3.875 and does not compare with QJL.
- **KIVI** (KIVI note). KIVI is a group-wise min-max quantizer with per-channel keys, per-token values, groups of 32 and a full-precision recent window. It is PolarQuant's only quantization baseline. PolarQuant replaces KIVI's data-dependent ranges with a rotation and fixed codebooks, and keeps generated tokens exact instead of a sliding window.
- **KVQuant** (KVQuant note). KVQuant calibrates offline: per-channel pre-RoPE keys, non-uniform codebooks, separately stored outliers, 16 calibration samples. It found offline and online key statistics nearly equivalent (5.94 against 5.91 perplexity at 3 bits). PolarQuant's offline and online codebooks are similarly close (48.29 against 48.37), reached through a rotation instead of calibration.
- **Coupled Quantization and CommVQ** (their notes). CQ argues that channels inside a head are strongly dependent, so scalar codes waste bits and groups of channels should be coded jointly. CommVQ uses learned vector codebooks because scalar KV quantizers collapse at 1 bit. PolarQuant takes the opposite route: remove the dependence by rotation and code scalars. It operates near 4 bits, where CQ and CommVQ report 1 to 2 bits, and offers no comparison. CommVQ uses the same model, with a different LongBench aggregation (8 tasks).
- **SKVQ** (SKVQ note). SKVQ's storage accounting (2 + 16·2/32 = 3 bits) confirms the overhead argument and shows the cheap fix of 8-bit constants. The same fix applies to PolarQuant's radius.
- **QuaRot** (QuaRot note). QuaRot already rotates keys (post-RoPE, per head, by a Hadamard matrix, with the query rotated to match) and values before uniform KV quantization. PolarQuant cites it (p.2) and differs in the quantizer after the rotation and in using a dense rotation.
- **KVTuner, IntactKV, KVSink, ZipCache** (their notes). These decide which layers or tokens get more precision. PolarQuant is uniform across layers and tokens; the two axes are independent and untested together.
- [FROM MEMORY] A later paper with overlapping authors, TurboQuant (arXiv 2504.19874), quantizes each coordinate of a randomly rotated vector with a scalar codebook matched to the coordinate distribution, which is the Cartesian alternative discussed in limitation 7. Not checked against any PDF in this project.

What this paper adds to the set: the only KV quantizer in this project whose codebook follows from a closed-form density, a norm-preserving code [mine], and a needle and LongBench comparison of eviction against quantization at about 4 bits on Llama-3.1-8B-Instruct. What it contradicts: the premise of KIVI, KVQuant and CQ that channel structure should be exploited. Its own experiments do not support its premise that random preconditioning is needed, since the variant without it scores the same within noise.

## Open questions and research hooks

1. **Polar against Cartesian after the same rotation.** At equal total bits, compare PolarQuant-R with (a) rotation plus per-vector norm plus Lloyd-Max scalar codes and (b) rotation plus min-max uniform codes with one scale per head vector. Prediction: (a) reaches relative MSE of about 0.0345 at 3.125 bits per coordinate against PolarQuant's 0.0321 at 3.875.
2. **Check the 0.0321 prediction on real caches.** Measure relative reconstruction MSE of rotated keys and values per layer and head with the analytic codebooks listed above. Any gap measures how far one shared rotation is from the average over rotations.
3. **Radius precision.** Store the block radius in 8 or 9 bits. Prediction: 0.0327 at 3.375 bits per coordinate, or 0.0183 at the original 3.875 bits when the saved bits go to 3-bit angles on levels 2-4. Test on LongBench and the needle grid.
4. **Recursion depth.** $L=7$ with one radius per head vector and bits 4/3/3/3/3/3/3 is predicted at 0.0190 for 3.60 bits per coordinate. Does depth hurt on real data, through accumulated cosine and sine products in FP16 or through non-uniform block energies?
5. **Analytic, offline and online codebooks.** Compare the three on Table 1, and measure the divergence between empirical angle histograms and Lemma 2 per layer, per head, for keys and values separately, over many prompts. This tests the input-independence claim that rests on one prompt.
6. **Why does the variant without rotation work?** Run it with an offline codebook, and at lower rates, where a data-dependent level-1 distribution should matter more.
7. **Rotation-seed variance.** Repeat Table 1 over at least five draws of $S$ and report the standard deviation.
8. **Error where it matters.** Record RMS logit error and attention-output error per layer for PolarQuant and KIVI at equal bits. The code preserves norms and errs only in direction; does that help or hurt softmax scores compared with scale errors?
9. **Rate sweep.** Find the knee below 3.875 bits and compare with KIVI-2, CQ and CommVQ at 1 to 2 bits.
10. **Quantize generated tokens and run long generations,** including multi-step reasoning tasks, where the KIVI note records the first low-bit failures.
11. **Cheaper rotation.** Replace the dense matrix by a randomized Hadamard transform. On the value side, fuse the rotation into $W_v$ and the output projection as the QuaRot note describes, so that only keys need an online rotation.
12. **Weights.** The conclusion proposes weight quantization (p.14). Apply the block code to rows of rotated weight matrices and compare with RTN, GPTQ and AWQ at 3 to 4 bits under a layer-output objective. The identity above predicts the weight-space error; whether the norm-preserving property helps output error is open.
13. **Joint KV and weight quantization.** Do the two errors add in quadrature?
14. [FROM MEMORY] **Structured pairing for keys.** The other PolarQuant paper (see the name collision above) pairs key channels along RoPE planes instead of rotating randomly. Compare random pairing after rotation with RoPE-aligned pairing without rotation.

## Reproducibility

- **Given**: model; benchmarks; $L=4$; 4/2/2/2 bits; 16-bit radii; uint8 packing; PyTorch with CUDA kernels for the two products; one shared random rotation; one-dimensional k-means++; online codebooks per prompt and layer or one shared offline codebook; GPU type; runtime protocol (pp.10-14).
- **Missing**: code; seeds; how $S$ is generated; k-means iterations, convergence rule and any subsampling; source and size of the offline angle set; whether keys and values, or heads, have separate codebooks; whether keys are cached before or after RoPE; whether the prompt pass uses exact or dequantized tensors; baseline configurations, KIVI's above all; LongBench datasets, metrics, truncation and prompt format; needle-test details beyond the pointer to Fu et al. [14]; number of timing repetitions; batch size; whether the needle and runtime tests keep generated tokens exact.
- **Runtime**: Table 2 (p.14). Prefill 11.6 s online or 3.4 s offline against 2.9 s exact at 16,384 tokens; generation of 1,024 tokens 43.7 to 44.4 s against 38.4 s exact.
- **Reproducible from the PDF alone**: the mathematics (Lemma 2 densities, the Lloyd-Max codebooks, the bit accounting) and, with them, an offline data-free variant. The reported task numbers are not reproducible without the missing items.
