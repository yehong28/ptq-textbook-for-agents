# Chapter 12. Vector quantization and codebook methods

**Conventions.** Weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$ (rows are output units, columns are input channels), calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$, proxy Hessian $H=XX^\top$, quantized weights $\hat W$, error $E=W-\hat W$, layer objective $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. A codebook has $K=2^B$ codewords of dimension $g$ (the group or vector length); $M$ is the number of additive or residual codebooks; $b$ is the rate in bits per weight. Several source papers use the transposed layout or other letters; everything below is translated.

**How to read the citations.** A bracket such as [AQLM, Table 1, p.7] points to the reading note of that name in `ptq/papers/` and the table, figure or page the note gives. Statements marked *(inference)* or *(background)* are mine: the first is reasoning from the notes, the second is standard source-coding theory that no note states. Several methods that matter for this chapter (QuIP#, GPTVQ, QTIP, PV-Tuning, HIGGS, DB-LLM) were **not read**; they appear only as baselines or descriptions inside other papers' notes and are cited that way.

---

## 1. Motivation and the fundamental problem

At 4 bits a per-weight uniform grid with a good rounding rule is close to lossless, and every strong method lands within about 0.1 perplexity of the others [AQLM, Table 10, p.16; VPTQ, Table 5, p.14; GuidedQuant, Tables 3-4, pp.8-9]. At 2 bits a scalar quantizer has four levels per weight, and the standard pipeline fails: GPTQ at 2.125 bits gives WikiText-2 perplexity 50.75 on Llama-2-7B and NaN on 70B [VPTQ, Table 2, p.8]; OPTQ at 2 bits gives 123.9 on Llama-2-70B [2307.13304-quip, Table 1]; GPTQ at 2 bits gives 152.31 on LLaMA-7B [BiLLM, Table 3, p.8].

There are three ways out, and this chapter is about how they relate.

1. **Change the code, keep the scalar.** Leave each weight on its own axis but stop spending a fixed number of bits on it: an unbounded uniform grid followed by an entropy coder (HPTQ) [2507.18553-gptq-babai, §5].
2. **Quantize several weights jointly.** Map a group of $g$ weights to one index into a codebook of $2^{bg}$ points in $\mathbb{R}^g$. The codebook can be learned (AQLM, VPTQ, GPTVQ), a fixed lattice (QuIP#, as described in [AQLM, p.3]), or a trellis (QTIP, as described in [Q-Palette, p.5]).
3. **Make the source easier.** Rotations and rescaling (QuIP's incoherence processing) reshape weights so that a simple quantizer suffices [2307.13304-quip, Table 2]. This is covered in the rotations chapter; it enters here because lattice and trellis coders assume it and learned codebooks claim not to need it [AQLM, p.3].

The fundamental problem is that the codebook is not free. Its size grows as $2^{bg}$, it must be stored and counted, it must be searched under a non-Euclidean metric ($H$ couples coordinates across groups), and it must be decoded on every forward pass. Every method in this chapter is a particular compromise among four quantities: distortion at a given rate, codebook overhead, encoding cost, and decoding cost.

The same structure appears in KV-cache compression, where the object being coded is a stream of activations instead of a fixed matrix, so encoding is online and decoding sits inside the attention product [CoupledQuantization, Sec. 2-3; CommVQ, Sec. 4].

A warning that recurs throughout: the headline 2-bit results of the vector methods include block-wise or end-to-end fine-tuning of the continuous parameters, and the ablations in the same papers show that this fine-tuning accounts for much of the reported margin (Sections 5 and 9).

---

## 2. Mathematics from first principles

### 2.1 What a vector quantizer can gain *(background, then data)*

For a memoryless source with variance $\sigma^2$ the Gaussian rate-distortion function gives the lower bound on normalised distortion $D(b)\ge 2^{-2b}$; this is the bound Q-Palette uses [Q-Palette, Eq. 2, p.3]. Classical theory splits the gap between a scalar quantizer and this bound into three parts *(background, not stated in any note)*:

- **space-filling (granular) gain**: cells in $\mathbb{R}^g$ can be rounder than cubes; the limit as $g\to\infty$ is a factor $\pi e/6$ in distortion, i.e. $\tfrac12\log_2(\pi e/6)\approx 0.254$ bit;
- **shape gain**: the codebook density can follow the source density; a fixed-rate scalar quantizer gets part of this by non-uniform levels, an entropy-coded one gets it through the code lengths;
- **memory gain**: if coordinates are statistically dependent, joint coding removes the redundancy.

The notes contain one clean measurement of the first two for an i.i.d. Gaussian source at $b=2$ [Q-Palette, Table 5, p.15]:

| quantizer (2 bits/weight) | normalised distortion | excess rate over the bound $\tfrac12\log_2(D/2^{-4})$ (my arithmetic) |
|---|---|---|
| non-uniform scalar (NUQ-2) | 0.11747 | 0.455 bit |
| 2-D VQ, $2^{4}$ codewords (VQ-2) | 0.10857 | 0.398 bit |
| trellis-coded (TCQ-2, $L=16$) | 0.07101 | 0.092 bit |
| rate-distortion bound | 0.0625 | 0 |

Two consequences. First, a short unstructured codebook buys little on a Gaussian source: going from $g=1$ to $g=2$ recovers 0.06 bit. Large gains require large effective dimension, which unstructured codebooks cannot afford (Section 2.2) and structured ones (trellis, lattice, additive) can. Second, the scalar quantizer's 0.455-bit gap at $b=2$ is large compared with the rate itself, which is why the choice of quantizer matters at 2 bits and not at 4.

The third gain, memory, is the argument of Coupled Quantization for KV caches. For channels $X_1,\dots,X_c$ of a key or value vector,

$$H(X_1,\dots,X_c)=\sum_i H(X_i)-\mathrm{TC}(X_1,\dots,X_c)\le\sum_i H(X_i),$$

so a joint code needs at most as many bits as separate ones and the saving is the total correlation [CoupledQuantization, Eq. 3, pp.4-5; the total-correlation restatement is the note author's]. The paper supports this with a binned entropy estimate on LLaMA-7b in which joint entropy grows sub-linearly in group size up to $c=4$ [CoupledQuantization, Fig. 1, p.4; no numeric values were recoverable]. This is an entropy argument, not a rate-distortion bound [CoupledQuantization, Sec. 3.1].

For weights the situation is different. After incoherence processing weights are treated as approximately i.i.d. Gaussian [Q-Palette, Core problem], so memory gain is designed away and only space-filling gain remains. Without rotation, a learned codebook can in principle exploit whatever joint structure the weight groups have; AQLM argues this makes rotation unnecessary [AQLM, p.3]. No note reports a measurement of the dependence between weights inside a group, so how much memory gain weight VQ actually obtains is not established by the material read.

### 2.2 Rate accounting and the codebook wall

A single codebook with $K=2^B$ codewords of dimension $g$ spends $B/g$ index bits per weight. Storing the codebook in 16-bit floats for a $d_{out}\times d_{in}$ matrix adds

$$b_{\text{cb}}=\frac{16\,g\,2^{B}}{d_{out}d_{in}}.$$

With $M$ additive codebooks and a 16-bit scale per output unit, the AQLM accounting is

$$\bar b=\frac{16\,gM2^{B}+d_{out}(d_{in}/g)\,BM+16\,d_{out}}{d_{out}d_{in}}$$

[AQLM, Eq. 10, App. H, p.18]. VPTQ's version, with an outlier codebook $(v_0,k_0)$ on a fraction of columns and main plus residual codebooks $(v_1,k_1,k_2)$, has index rate $\log_2 k_1/v_1+\log_2 k_2/v_1$ and codebook bits $(v_0k_0+v_1(k_1+k_2))\cdot16$ [VPTQ, App. C.2, p.12].

At a fixed target rate $b=B/g$ the codebook has $2^{bg}$ entries, so overhead is exponential in $g$. Worked numbers:

- $4096\times4096$, $g=8$, $K=256$: 1.002 bits in total, i.e. the codebook is negligible at about 1 bit [VPTQ, Sec. 2.2, p.4].
- Llama-2-70B `gate_proj` ($d_{in}=8192$, $d_{out}=28672$), $g=8$, two 8-bit codebooks: 2.002 bits [AQLM, App. H, p.18].
- $g=8$, $B=16$ (one $2^{16}$-entry codebook, nominal 2 bits): the average over the quantized layers is 2.07 bits on Llama-2-70B, 2.19 on 13B and 2.29 on 7B [AQLM, Sec. 4.4, p.9]. The same codebook costs 0.19 bit on Llama-2-13B in VPTQ [VPTQ, Table 10 row 6 and p.12].

*(My arithmetic, using Llama-2-7B layer shapes $4096\times4096$ and $4096\times11008$ from memory.)* One $2^{16}\times 8$ FP16 codebook is $8.39\times10^{6}$ bits. A 7B block has four attention matrices of $1.68\times10^{7}$ weights and three MLP matrices of $4.51\times10^{7}$, so seven codebooks add $5.87\times10^{7}/2.02\times10^{8}\approx0.29$ bit per weight, which reproduces the reported 2.29. For a $4096\times4096$ layer alone the overhead is 0.5 bit. The exponent is therefore pinned near $bg\approx16$ for 7B-class models; at 2 bits that means $g\le 8$, and Table 5 of Q-Palette says $g=2$ recovers almost nothing on a Gaussian source. Unstructured VQ at LLM scale lives in a narrow window between "too short to help" and "too large to store".

There are three ways past the wall, each of which appears in the literature read:

1. **Additive or residual codebooks.** $M$ codebooks of $2^B$ entries provide $2^{MB}$ index tuples and at most that many distinct sums, since different tuples may collide. They require $M2^B$ stored vectors [AQLM, Eq. 2, p.4; VPTQ, Sec. 3.2.2, p.6]. Storage is linear in $M$; exact search is not (Section 2.4).
2. **Implicit codebooks.** A lattice or a trellis defines the reproduction points by a rule plus a small lookup table. QTIP's trellis uses a table indexed by an $L=16$-bit window of the bitstream that emits $V=2$ weights per step [Q-Palette, p.5 and App. C.3, p.18]. QuIP# uses a fixed lattice (E8P) [AQLM, p.3; QuIP# itself not read].
3. **Constrained parameterisations.** CommVQ's key codebook builds $N_{c'}^2$ centres in each 2-D subspace from $2N_{c'}$ free parameters [CommVQ, App. A.1, p.12].

For KV caches the accounting is different because the codebook is amortised over the context length. Coupled Quantization stores $l\times2\times h\times c\times2^{b}$ FP16 numbers ($c$ = channels per head, $b$ = code width), independent of the coupling width, and reports this as 0.232% to 0.996% of model weights at 8-bit codes [CoupledQuantization, Sec. 4.3 and Table 5, p.11]. Its bits-per-number figures exclude this storage [CoupledQuantization, p.9]. CommVQ's codebooks are 2.00 to 5.25 MB against 256 MB of keys or values at 128K context [CommVQ, Table 7, p.14 and p.13; the note reads the comparison as per layer].

### 2.3 The Hessian-weighted vector quantization problem

Write row $i$ of $W$ as $w_i\in\mathbb{R}^{1\times d_{in}}$. The layer objective separates over rows but not over coordinates:

$$\mathrm{tr}(EHE^\top)=\sum_{i=1}^{d_{out}}(w_i-\hat w_i)\,H\,(w_i-\hat w_i)^\top .$$

Classical $k$-means has two properties that make it easy: assignment is a nearest-neighbour search per vector, and the centroid update is a mean. Both follow from the metric being the identity. With a general $H$ both are lost, and how each method recovers tractability is determined by **which way the groups are cut**.

**Groups along a row (AQLM).** Cut $w_i$ into $d_{in}/g$ consecutive groups. Let $u_{j,m}(k)\in\mathbb{R}^{1\times d_{in}}$ be codeword $k$ of codebook $m$ placed in the coordinates of group $j$ and zero elsewhere, so that $\hat w=\sum_{j,m}u_{j,m}(k_{j,m})$. Expanding,

$$(w-\hat w)H(w-\hat w)^\top=wHw^\top-2\sum_{j,m}wH\,u_{j,m}^\top+\sum_{(j,m)}\sum_{(j',m')}u_{j,m}H\,u_{j',m'}^\top .$$

The first term is constant in the codes. The second is a sum of unary potentials, one per discrete variable $k_{j,m}$. The third is a sum of pairwise potentials between every pair of variables in the row, because the off-diagonal blocks of $H$ connect different groups. Minimising over codes is MAP inference in a fully connected discrete Markov random field with $M\,d_{in}/g$ variables per row [AQLM, Eqs. 4-7, pp.4-5]. In classical additive quantization the metric is the identity, different groups decouple, and only the $M$ codebooks of one group interact; the input-aware version couples the whole row [AQLM, p.5]. All dependence on the calibration set enters through $H=XX^\top$, obtained by moving $X$ across the inner product [AQLM, Eq. 6].

With codes fixed, $\hat W$ is linear in the codebook entries, so the codebook update is a linear least-squares problem. Setting the gradient with respect to codeword $k$ of a single codebook to zero gives *(my derivation)*

$$\sum_{(i,j):\,k_{i,j}=k}S_j\,H\,(w_i-\hat w_i)^\top=0\qquad\text{for every }k,$$

where $S_j$ selects the coordinates of group $j$. For $H=I$ this reduces to "codeword = mean of its assigned vectors". For general $H$ it is one coupled system of size $gK$ per codebook, since $\hat w_i$ contains every codeword used in row $i$. AQLM does not solve it; it takes 100 full-batch Adam steps on $\langle(W-\hat W)H,\,W-\hat W\rangle_F$ per alternation [AQLM, Eq. 8, p.5]. The scalar special case shows what the exact answer looks like: for a per-output-unit codebook $c\in\mathbb{R}^{2^b}$ and assignment matrix $P\in\{0,1\}^{d_{in}\times2^b}$, $c^\ast=(P^\top HP)^{-1}P^\top Hw^\top$ [GuidedQuant, Eq. 9, p.6], and the assignment step is a box-constrained closest-vector problem that is NP-hard to approximate within any constant factor [GuidedQuant, p.6].

**Groups down a column (VPTQ).** Take the vector to be $v$ consecutive output rows of a single input channel $q$. Quantize channel $q$ of every row and ask for the cheapest compensation in the remaining channels. For one row with $\delta=\hat w-w$ and required change $c$ in coordinate $q$:

$$\min_\delta\ \delta H\delta^\top\quad\text{s.t.}\quad\delta e_q=c .$$

Stationarity of $\delta H\delta^\top-2\lambda(\delta e_q-c)$ gives $\delta=\lambda e_q^\top H^{-1}$; the constraint gives $\lambda=c/[H^{-1}]_{qq}$. Hence

$$\delta^\ast=\frac{c}{[H^{-1}]_{qq}}\,[H^{-1}]_{q,:},\qquad \delta^\ast H\delta^{\ast\top}=\frac{c^2}{[H^{-1}]_{qq}} .$$

Summing over the rows of the column, the loss increase from quantizing channel $q$ is

$$\Delta\mathcal{L}_q=\frac{\|W_{:,q}-\hat W_{:,q}\|_2^2}{[H^{-1}]_{qq}} .$$

The denominator is the same scalar for every row. So within a column the Hessian-optimal assignment is plain Euclidean nearest-centroid, and the Hessian is needed only for the feedback step. This is VPTQ's "channel-independent second-order optimization" [VPTQ, Sec. 3.1, pp.4-5]. The paper's printed derivation carries factors of 2 inconsistently and writes $H_{q,:}$ in the text where its Algorithm 1 uses $H^{-1}$; the result matches OBS/GPTQ [VPTQ, Mathematics and Contradictions]. The derivation above uses the $\mathrm{tr}(EHE^\top)$ convention, with no factor $\tfrac12$.

**Groups across columns (GPTVQ-style).** If a vector spans a set $B$ of $v$ input channels, the same calculation with the constraint $\delta S_B=c\in\mathbb{R}^{1\times v}$ gives *(my derivation; standard block OBS)*

$$\delta^\ast=c\,\big([H^{-1}]_{BB}\big)^{-1}[H^{-1}]_{B,:},\qquad\text{cost}=c\,\big([H^{-1}]_{BB}\big)^{-1}c^\top .$$

The correct assignment metric is now a $v\times v$ matrix that differs from block to block, so Euclidean nearest-centroid is no longer optimal, and feedback can only be applied after all $v$ channels are fixed. VPTQ states the second point as its criticism of GPTVQ: error "can only be propagated after all $v$ columns are done" and accumulates with vector length [VPTQ, Core problem and Sec. 2.3, p.4]. The first point is my reading of the algebra, not a statement in the notes.

**Initialisation.** Expanding the proxy in column pairs,

$$\mathrm{tr}(EHE^\top)=\sum_i h_{ii}\|E_{:,i}\|^2+\sum_i\sum_{j\ne i}h_{ij}\,E_{:,i}^\top E_{:,j},$$

and dropping the second sum gives a weighted $k$-means in which column $i$ carries weight $h_{ii}$ [VPTQ, Sec. 3.2.1, pp.5-6]. The justification offered is that the Hessian is "predominantly diagonal"; no measurement is given [VPTQ, Cross-layer section]. AQLM instead initialises with unweighted residual $k$-means [AQLM, p.4 and App. E, p.14].

### 2.4 Additive and residual codebooks

With $M$ codebooks the reproduction of a group is $\sum_{m=1}^{M}C_m[k_m]$. Two regimes:

- **Residual (greedy) VQ**: $k_1$ minimises $\|v-C_1[k]\|$, then $k_2$ minimises $\|(v-C_1[k_1])-C_2[k]\|$, and so on [VPTQ, Sec. 3.2.2, p.6]. Encoding costs $M2^B$ distance evaluations. The same greedy construction with $\pm1$ codewords and a scale is BiLLM's residual binarization, where the second term reduces the error by exactly $\|r\|_1^2/m$ for residual $r$ of length $m$ [BiLLM, Eqs. 6-8 and the note's derivation].
- **Additive (joint) quantization**: all $k_m$ are chosen jointly. Exact search is over $2^{MB}$ combinations, so AQLM uses beam search: keep the $k$ best configurations, at each step replace one code by trying all $2^B$ alternatives for each beam entry, and update the loss incrementally [AQLM, Sec. 3.2, p.5]. Under $H$ this search already couples groups along the row (Section 2.3), so the same beam handles both couplings.

Additive coding with $M>1$ is the storage-efficient way to reach high effective dimension. The price is that reproduction points are sums, which constrains the codebook geometry, and that decoding needs $M$ lookups and $M-1$ additions per group.

### 2.5 Vector rounding inside linear feedback

Any quantizer can be placed inside the GPTQ/LDLQ loop. For linear feedback $\hat W=\mathcal{Q}(W+(W-\hat W)U)$ with $U$ strictly upper triangular and rounding error $\eta$,

$$\hat W-W=\eta\,(U+I)^{-1},\qquad \mathrm{tr}(EHE^\top)=\mathrm{tr}\big(\eta\,(U+I)^{-1}H(U+I)^{-\top}\eta^\top\big),$$

and choosing $U$ from the factorisation $H=(\grave U+I)D(\grave U+I)^\top$ leaves $\mathrm{tr}(\eta D\eta^\top)$ [2307.13304-quip, §3]. For unclipped integer rounding this is $\tfrac{d_{out}}{12}\mathrm{tr}(D)$ on average and $\tfrac{d_{out}}{4}\mathrm{tr}(D)$ in the worst case [2307.13304-quip, Thm 1]; the Babai reading gives the same $\tfrac14$ bound per row with per-coordinate scales, $\tfrac14\,s^\top D s$, and an expected error of one third of it under a uniform prior [2507.18553-gptq-babai, Thm 5 and App. D.2].

*(Inference.)* The factor $1/12$ is the normalised second moment of the cubic cell. If $\mathcal{Q}$ is a $g$-dimensional quantizer applied to $g$ columns at a time with block feedback, $\eta$ inherits that quantizer's distortion in place of $\Delta^2/12$, weighted by the block-diagonal part of the factorisation. This is the sense in which a better source code and Hessian feedback compose: the proxy loss is roughly (quantizer distortion at rate $b$) $\times$ (a trace determined by $H$ and the ordering). Q-Palette's data-aware path is exactly this construction, "block LDLQ" with block size 1 for scalar, 2 for 2-D VQ and 16 for trellis coding [Q-Palette, Algorithm section]. The theorems quoted hold only without clipping [2307.13304-quip, note on Thm 1; 2507.18553-gptq-babai, Observations]; a finite learned codebook is a clipped quantizer, so no bound in the notes covers AQLM, VPTQ or GPTVQ.

### 2.6 Entropy-coded scalar quantization

HPTQ uses one scalar scale $s$ per matrix, an unbounded integer grid, GPTQ/Babai rounding, and Huffman coding of the integers; $s$ is found by binary search to hit a target average code length [2507.18553-gptq-babai, §5]. HRTN is the same with plain rounding.

Why this is a competitor to VQ *(background plus inference)*. For a smooth density at high resolution, a uniform quantizer of step $s$ has distortion about $s^2/12$ and output entropy about $h(w)-\log_2 s$, where $h$ is the differential entropy. For a Gaussian this gives $D\approx\frac{\pi e}{6}\sigma^22^{-2b}$: the entropy-coded uniform scalar quantizer sits a constant 0.254 bit above the rate-distortion bound, the whole shape gain having been collected by the entropy coder. Compare the fixed-rate non-uniform scalar quantizer at 2 bits, 0.455 bit above the bound by the Q-Palette measurement in Section 2.1. The high-resolution formula is only approximate at 2 bits, so these two numbers should not be subtracted from each other; the qualitative point is that variable-length coding recovers most of what fixed-rate scalar quantization loses, without any codebook.

Combined with Section 2.5: with an unbounded grid there is no clipping, so the Babai bound applies, the expected proxy loss per row is $\tfrac{1}{12}\sum_j\|\tilde a_j\|^2$ [2507.18553-gptq-babai, App. D.2], and it scales as $s^2$. The rate falls as $\log_2 s$ rises. HPTQ is thus a one-parameter family that trades these two directly, and the note records the corollary that enlarging scales merely to avoid clipping on a fixed-width grid is counterproductive because the bound scales with $s^2$ [2507.18553-gptq-babai, §5].

The complementary fact for learned codebooks: AQLM's learned code usage is nearly uniform, with entropy 15.91 of 16 bits for one attention layer [AQLM, App. J, p.19]. A trained VQ has already equalised index probabilities, so entropy coding its indices gains nothing. Fixed-rate VQ and entropy-coded scalar quantization are alternative ways to spend the same shape gain, not stackable ones *(inference from that one measurement)*.

### 2.7 Fractional rates and allocation

A scalar fixed-rate quantizer offers integer rates. Codebook methods offer $B/g$, and trellis coding with $s$ bits per $V$ weights offers $s/V$ [Q-Palette, p.5]. This matters because the optimal per-layer rates are not integers. Under the linearised surrogate $\sum_l a_l\,\mathrm{err}_l$ and ideal Gaussian quantizers $\mathrm{err}_l=2^{-2b_l}$, minimising subject to $\sum_l b_ld^{in}_ld^{out}_l\le M$ and $b_l\ge\eta$ gives, from the KKT conditions,

$$b_l^\ast=\max\Big(\eta,\ \tfrac{1}{2\ln2}\ln\frac{a_l}{d^{in}_ld^{out}_l}+C\Big)$$

[Q-Palette, Thm 3.1, p.4 and App. A, pp.14-15]. The decomposition of the remaining loss into a "distortion gap" (the quantizer is not ideal) and a "bit-allocation gap" (the rates are not $b^\ast$) [Q-Palette, Eq. 5, p.16] is the cleanest statement in the notes of what a better vector quantizer does and does not fix. Allocation proper belongs to the mixed-precision chapter.

### 2.8 Vector quantization of the KV cache

**Coupled Quantization.** For the activation matrix $A$ (channels $\times$ tokens) of one head, group $c$ contiguous channels and learn $2^b$ centroids in $\mathbb{R}^c$ per group:

$$C_i^\ast=\arg\min_{|C|=2^b}\ \sum_j w_{ij}\,\big\|A_{ic:(ic+c-1),j}-\mathrm{cq}(A_{ic:(ic+c-1),j})\big\|^2 .$$

With $w_{ij}=1$ this is $k$-means. The Fisher-guided version comes from $\Delta L\approx\tfrac12\sum_kg_k^2\delta_k^2$ with $g=\partial L/\partial A$, further collapsed to one scalar weight per (group, token), $w_{ij}=\|g(A_{ic:(ic+c-1),j})\|^2$ [CoupledQuantization, Eqs. 5-6, p.7]. The centroid update is the weighted mean $\mu_m=\sum_{j\in S_m}w_{ij}a_j/\sum_{j\in S_m}w_{ij}$ (obtained by differentiating the objective; the note records that the paper does not write it out). Because the weight is a scalar per point, assignment at inference is still unweighted nearest-centroid; only centroid positions are biased towards important tokens [CoupledQuantization, Mathematics]. Rate is $b/c$ bits per number.

**CommVQ.** Values use an additive code: an encoder produces $s_i\in\{0,1\}^{N_c}$ and $\hat t_i=s_iC$, with rate $N_c/d$ [CommVQ, Eqs. 9-10, pp.3-4]. Decoding every cached token before attention costs $O(dN_cN)$, which is $N_c$ times the attention product itself [CommVQ, Eqs. 11-15, p.4]. For values the fix is associativity: $\mathrm{softmax}(A)\,(S_VC_V)=(\mathrm{softmax}(A)\,S_V)\,C_V$ [CommVQ, Eqs. 22-23, p.6].

For keys the obstacle is RoPE. The logit for cached key $i$ at query position $t$ is

$$\alpha_i=(qR_t)\,(s_iC_KR_i)^\top=(qR_t)\,R_i^\top C_K^\top s_i^\top,$$

and $R_i$ depends on $i$, which prevents a direct reuse of the projected query in this ordering. RoPE acts on each 2-D subspace as a rotation. Any matrix $\begin{pmatrix}x&y\\-y&x\end{pmatrix}$ is a scaled rotation, equivalently multiplication by the complex number $x+iy$, and therefore commutes with every 2-D rotation. Apply commutation separately to each subspace $j$ and each $2\times2$ entry $C_{j\ell}$. Let $m_{ij\ell}$ be the two-component row mask selecting which rows of that entry contribute to token $i$. Then

$$\alpha_i=\sum_{j,\ell}\underbrace{(q_j R_{t,j})\,C_{j\ell}^\top}_{\text{once per query and entry}}\ R_{i,j}^\top m_{ij\ell}^\top.$$

[CommVQ, Eqs. 7-8, 16-19, pp.3-5]. A code $(a,b)$ selects the first row of matrix $a$ and the second row of matrix $b$, giving $N_{c'}^2$ centres from $2N_{c'}$ parameters [CommVQ, Eqs. 24-25, p.12]. With one code shared across $g$ consecutive subvectors and $R$ residual rounds the rate is $R\log_2N_{c'}/g$ [CommVQ, Eq. 21, p.6]. The constrained codebook is fitted by EM whose M-step is a weighted least-squares solve, $\phi^\ast=(T^\top ST)^{-1}T^\top Sm$ [CommVQ, Eqs. 32-33, pp.12-13].

Coupled Quantization avoids the issue by quantizing keys before RoPE and applying RoPE after lookup [CoupledQuantization, p.6]; it pays the full dequantisation instead.

---

## 3. Historical development: what each paper added

The order below follows the arXiv dates recorded in the notes. Items marked † were not read; their description is second-hand.

1. **Multi-codebook quantization from nearest-neighbour search** (product, additive quantization; Babenko & Lempitsky 2014)†. The representation and the beam-search encoder predate LLMs; AQLM cites them as its source [AQLM, p.5]. Earlier attempts to use lookup-table layers are described by AQLM as introducing significant prediction error [AQLM, p.3].
2. **QuIP (2023)** is scalar, but it set up two things the vector methods rely on: the linear-feedback class with $\mathrm{tr}(D)$ as the proxy cost, and incoherence processing, which made 2 bits workable (Llama-2-70B 2-bit 6.326 against OPTQ's 123.9) [2307.13304-quip, Table 1].
3. **QuIP#†** replaced the scalar grid with a fixed lattice codebook (E8P) on rotated weights and added fine-tuning; AQLM describes it as minimising worst-case error through rotation plus a fixed lattice, and adopted its end-to-end protocol [AQLM, p.3 and Sec. 4.2].
4. **AQLM (January 2024)** brought learned additive codebooks to LLM weights, made them input-aware through $H$ (the MRF of Section 2.3), and added block-level fine-tuning of codebooks and scales with codes frozen [AQLM, Secs. 3.1-3.4]. It dropped rotation and sparse outliers: the format is homogeneous [AQLM, p.2].
5. **GPTVQ†** put VQ inside the GPTQ column loop with vectors spanning several columns [VPTQ, Core problem]. GuidedQuant's note records that its 1-D variant uses gradient descent for the codebook and GPTQ for assignments [GuidedQuant, p.3, 5].
6. **BiLLM (February 2024)** is nominally binarization, but the non-salient weights use a symmetric 4-level set $\{\pm\alpha_c,\pm\alpha_s\}$ and the salient columns a 2-term residual binary code [BiLLM, Eqs. 6-13; the 4-level reading is the note author's derivation]. It is a small structured codebook with a per-element group flag, and it removes GPTQ's within-block column compensation so that scales can be fitted on a whole block [BiLLM, p.6].
7. **Coupled Quantization (May 2024)** applied product quantization to the KV cache with the information-theoretic argument of Section 2.1 and Fisher-weighted centroids, reaching 1 bit per number [CoupledQuantization, Secs. 3.1-3.2]. KVQuant, its scalar baseline, uses one Fisher-weighted 1-D codebook per layer [KVQuant, Sec. 3.3].
8. **VPTQ (September 2024)** turned the vector direction by 90 degrees so that the Hessian drops out of the assignment, kept GPTQ's per-column feedback, added Hessian-diagonal-weighted initialisation, residual codebooks and an outlier codebook for about 1% of columns, and quantized layers independently in parallel [VPTQ, Secs. 3.1-3.2 and p.6].
9. **QTIP†** introduced trellis-coded quantization with a bit-shift trellis so that decoding is a table lookup on a sliding window; its kernels cover 2, 3 and 4 bits at batch size 1 [Q-Palette, Core problem and p.5].
10. **GuidedQuant (2025)** left the quantizer alone and replaced $H$ by a loss-gradient-weighted version, $X\,\mathrm{Diag}(s)\,X^\top$ in this chapter's layout. It is relevant here because it was applied to both a scalar codebook (LNQ) and a trellis quantizer (QTIP), which gives a controlled look at format versus objective [GuidedQuant, Sec. 3, Tables 3-4].
11. **CommVQ (June 2025)** made KV-cache VQ decodable inside attention by constraining key codebooks to commute with RoPE [CommVQ, Sec. 4.2].
12. **GPTQ as Babai's algorithm (July 2025)** supplied the geometric reading of GPTQ and derived HPTQ, the entropy-coded scalar alternative [2507.18553-gptq-babai, §4-5].
13. **Q-Palette (September 2025)** treated quantizers as a palette of fractional-rate options (non-uniform scalar, 2-D VQ, trellis, half-trellis) with kernels for each and an allocation solver on top [Q-Palette, Table 1, p.4].

A fixed scalar codebook built from Gaussian quantiles (NF4) is the data-free baseline against which several of these compare. The only note describing its construction is the one filed as `SqueezeLLM.md`, which records that the PDF was in fact the QLoRA paper; SqueezeLLM itself was not read from that file and is cited here only through GuidedQuant and KVQuant.

---

## 4. Algorithms in consistent pseudocode

All algorithms take $W$ ($d_{out}\times d_{in}$) and $H=XX^\top$.

### 4.1 Hessian-aware additive quantization with block tuning (AQLM)

```
# [AQLM, Alg. 1, p.6]; group length g along each row, M codebooks of 2^B entries
for each transformer block (in order):
    Y_block = FP_block(X_block)                # target computed on current (already perturbed) inputs
    for each linear layer in the block:
        H = X X^T
        C, codes, s = residual_kmeans_init(W)  # unweighted; s_i = ||W_i||_2
        repeat until loss improves by < tau:
            C, s  = adam(tr((W - What) H (W - What)^T), steps = 100)   # codes fixed
            codes = beam_search(H, W, C, s)                             # MRF of Sec. 2.3
        What = s * concat_j sum_m C_m[codes[:, j, m]]
    tune {C, s, norm scales, biases} on || block(X_block) - Y_block ||^2   # codes frozen
    X_block = quantized_block(X_block)
# optional: end-to-end KL distillation of {C, s, non-quantized params}; codes still frozen
```

Beam width is not reported anywhere in the paper [AQLM, Compute cost].

### 4.2 Column-wise vector quantization with OBS feedback (VPTQ)

```
# [VPTQ, Alg. 1-2, pp.4, 6]; vector = v consecutive rows of ONE column
Hinv = inverse(H + damping)
C = weighted_kmeans(vectors of W, weight of column q = H[q, q])
for s in 0, Bk, 2Bk, ...:                      # lazy blocks of Bk columns
    for q in s .. s+Bk-1:
        for r in 0, v, 2v, ...:                # all vectors of the column, in parallel
            What[r:r+v, q] = nearest_centroid(W[r:r+v, q], C)   # Euclidean; H not needed
        Err[:, q] = (W[:, q] - What[:, q]) / Hinv[q, q]
        W[:, q+1 : s+Bk] -= outer(Err[:, q], Hinv[q, q+1 : s+Bk])
    W[:, s+Bk:] -= Err[:, s:s+Bk] @ Hinv[s:s+Bk, s+Bk:]
# options: outlier codebook (shorter v) for ~1% columns with largest H diagonal;
#          residual pass VPTQ(W - What, C_res); centroid + norm tuning per layer; end-to-end tuning
# layers are processed independently and in parallel with fixed Hessians
```

### 4.3 Vector rounding inside block LDLQ (QuIP#-, QTIP-, Q-Palette-style)

```
# [Q-Palette, Algorithm section]; Q_g is any g-dimensional quantizer with a fixed codebook
W = R W-rotation (incoherence processing); scale so entries ~ N(0, 1)
factor H = (U + I) D (U + I)^T in blocks of g columns
for blocks of g columns, in the feedback order:
    target = W[:, blk] + (W - What)[:, done] @ U[done, blk]
    What[:, blk] = Q_g(target)                 # table lookup / lattice rounding / Viterbi (g = 16 for TCQ)
```

For trellis coding, `Q_g` is a Viterbi search and the stored form is a bitstream $r$; decode is `What[iV:(i+1)V] = LUT(r[i*s : i*s + L])` with rate $s/V$ [Q-Palette, p.5].

### 4.4 Entropy-coded scalar quantization (HPTQ)

```
# [2507.18553-gptq-babai, §5]; the search loop is my reconstruction of "binary search on s"
lo, hi = bracket for the scale s
repeat:
    s = (lo + hi) / 2
    Z = babai_round(W / s, H)                  # GPTQ on an UNBOUNDED integer grid, no clipping
    bits = huffman_code_length(Z) / (d_out * d_in)
    if bits > target: lo = s else: hi = s
store: s, Huffman table, variable-length bitstream
# HRTN: replace babai_round by round(W / s)
```

### 4.5 Coupled quantization of the KV cache

```
# [CoupledQuantization, Secs. 3.2, 4.3]
offline, per layer, per {key, value}, per head:
    A = cached activations (channels x tokens), keys taken before RoPE
    G = dL/dA                                   # one backward pass; Fisher-guided variant only
    for each group i of c contiguous channels:
        w_j = || G[group i, j] ||^2             # or 1
        C_i = weighted_kmeans(A[group i, :], w, k = 2^b, init = k-means++, iters = 100)
online, per new token: code_i = argmin_m || a[group i] - C_i[m] ||      # unweighted
at attention: a_hat[group i] = C_i[code_i]; apply RoPE to keys; standard attention
```

### 4.6 RoPE-commutative decoding (CommVQ)

```
# [CommVQ, Secs. 4.1-4.2, App. A.2]
offline: values: train encoder E_V and codebook C_V on || v - E_V(v) C_V ||^2
         keys:   for r in 1..R: fit commutative codebook C^(r) by soft-assignment EM with
                 annealed temperature (M-step: phi = (T^T S T)^-1 T^T S m); subtract; continue
prefill: encode K and V; keep codes only
decode step t:
    P     = (q R_t) C_K^T                       # once per query
    alpha = gather P by key codes, apply R_i^T per cached token
    out   = (softmax(alpha / sqrt(d)) S_V) C_V  # aggregate codes first, one codebook product
```

---

## 5. Why each approach works or fails

**Scalar grids at 2 bits fail for two separable reasons.** One is the source-coding gap of Section 2.1. The other is clipping: the feedback theory assumes an unbounded grid, and at 2 to 3 bits the standard pipeline is clipped [2507.18553-gptq-babai, Observations]. The HPTQ ablation separates them. On Qwen3-8B, removing clipping and entropy-coding, with no Hessian at all (HRTN), already beats clipped GPTQ at 3.125 bits (10.75 against 12.77 WikiText-2) and at 4.125 bits (9.90 against 10.10); at 2.125 bits HRTN collapses to 593 while HPTQ, which adds the feedback, reaches 13.97 against GPTQ's 57.51 [2507.18553-gptq-babai, Table 3]. So at 3 to 4 bits the grid matters more than the rounding rule, and at 2 bits both are needed. QuIP shows the mirror image: once incoherence processing and a Frobenius-norm range are applied, nearest rounding at 2 bits (12.04 on OPT-30b) is close to full QuIP (11.48), while OPTQ without them is 71.70 [2307.13304-quip, Table 2]. In both cases what rescues 2 bits is how the grid meets the weight distribution.

**Short vectors do not help.** VPTQ with $v=2$, $K=16$ at 2 bits diverges (perplexity 14800 on Llama-2-13B); $v=4$ gives 7.21, $v=6$ gives 6.29, $v=8$ gives 5.80 at 2.19 bits [VPTQ, Table 10 rows 2, 3, 4, 6]. GPTVQ improves from 51.87 (1-D, 2.03 bits) to 10.66 (2-D, 2.13) to 7.89 (4-D, 2.25) on Llama-2-7B in GuidedQuant's reproduction [GuidedQuant, Tables 3-4]. The bit-widths in these sequences are not equal, so part of each improvement is rate. The direction agrees with the Gaussian measurement that a 2-D codebook is barely better than scalar.

**Vector direction matters because of the metric.** VPTQ's own ablation of "channel-independent" optimisation gives 6.29 against 7.25 on Llama-2-13B at 2.02 bits [VPTQ, Table 10 rows 4-5]. The note records that the "No" setting is not specified precisely, so this number supports the claim only loosely. The algebra of Section 2.3 gives a reason: down a column the OBS metric is a scalar and nearest-centroid is exact; across columns it is a $v\times v$ matrix that Euclidean assignment ignores *(inference)*.

**Learned additive codebooks work, but the layer-wise step alone does not explain the headline.** AQLM without any fine-tuning gives 8.18 on Llama-2-7B at 2.02 bits; QuIP# without end-to-end fine-tuning gives 8.22; AQLM with block tuning gives 6.59 to 6.93 depending on the table [AQLM, Table 7, p.15; Table 1, p.7]. The 1.25-perplexity gain of block tuning comes almost entirely from codebooks and scales; tuning RMSNorm alone is slightly worse than nothing [AQLM, Table 7]. When both methods receive end-to-end fine-tuning they are within 0.08 perplexity at every model size [AQLM, Table 4, p.9]. So the evidence in the note does not isolate an intrinsic advantage of learned additive codebooks over a fixed lattice [AQLM, Limitations, the note author's reading].

**The same holds for VPTQ.** On Llama-2-13B at 2.02 bits: no tuning 6.29, layer-wise tuning 6.07, end-to-end tuning 5.32 [VPTQ, Table 10 rows 4, 11, 12]. The 0.75 gained by end-to-end tuning exceeds every other component, and its data, steps and learning rate are not disclosed [VPTQ, Calibration setup]. Residual VQ gives nothing without tuning (6.29 against 6.32) and helps only once its centroids are trainable (6.07 to 5.71) [VPTQ, Table 10 rows 4, 7, 11, 13].

**Why continuous tuning helps a codebook format more than a scalar one** *(inference)*. A codebook exposes a small set of continuous parameters, each shared by many weights. Tuning them moves all weights assigned to a codeword together, which is a low-dimensional, well-conditioned adjustment that cannot overfit as easily as per-weight changes. A uniform grid exposes only scales. The one data point: block tuning of GPTQ's scales still leaves 16.77 at 2.14 bits on Llama-2-7B against AQLM's 6.64 at 2.02 [AQLM, Table 16, p.20]. In all of these methods the discrete codes are frozen after the layer-wise step [AQLM, Sec. 3.4; VPTQ, App. B].

**Trellis coding works because it reaches high effective dimension with a small table.** TCQ-2 is 0.09 bit from the Gaussian bound where 2-D VQ is 0.40 bit away (Section 2.1). It depends on the Gaussian assumption, which is created by rotation; Q-Palette uses a one-sided rotation with per-output-unit scaling and does not isolate the accuracy cost of that choice [Q-Palette, Hidden assumptions].

**Coupling works on KV caches where it fails to be needed on weights.** At 2 bits per number on LLaMA-7b, uniform-centroid perplexity falls from 204.56 (1 channel) to 24.46 (2) to 6.86 (4); at 1 bit from 2642.72 to 32.12 at 8 channels [CoupledQuantization, Fig. 4, p.7; the series assignment is the note author's inference and should be verified against the figure]. At 4 bits coupling buys nothing: CQ-2c8b is within 0.01 of KVQuant-4b-1% on all five models [CoupledQuantization, Table 1]. The benefit is a low-rate phenomenon, as for weights.

**Sensitivity weighting is necessary for learned codebooks on activations.** Unweighted $k$-means is worse than a uniform grid for KV values in KVQuant (6.84 against 6.23 at 3 bits) [KVQuant, Table 11, p.19], and Fisher weighting takes Mistral-7b at 2 bits from 97.76 to 5.34 with no coupling at all [CoupledQuantization, Table 4]. Fisher-weighted centroids have higher raw reconstruction error and lower perplexity [CoupledQuantization, p.8]. CommVQ trains on plain MSE and loses exact-recall ability: UUID key-value retrieval falls from 55.20 to 12.20 at 2 bits and to 0.00 at 1 bit [CommVQ, Table 2, p.7].

**Where the approaches fail outright.** A plain 1-bit grid with GPTQ is as bad as or worse than rounding (LLaMA-7B 267001.72 against 168388.00) [BiLLM, Table 3]: feedback cannot rescue a quantizer with too few points. Constrained EM for CommVQ's key codebook "would frequently fail to optimize" without soft assignment and annealing [CommVQ, App. A.2, p.13]. AQLM's cache-friendly $2\times8$ format costs about 1.0 perplexity on 7B against the $1\times16$ format before global tuning (7.61 against 6.59) [AQLM, Tables 1, 12].

---

## 6. Empirical evidence compared across papers

**Read this first.** No two rows from different notes are like-for-like. Calibration ranges from 128 C4 segments [VPTQ] to 8M RedPajama tokens [AQLM] to $1024\times4096$ RedPajama tokens [GuidedQuant] to $6144\times4096$ tokens for QTIP's published Hessians [Q-Palette]. Some rows include block-wise or end-to-end fine-tuning. Baseline rows are frequently copied from other papers or re-run by the citing authors. Bit-widths labelled "2" run from 1.97 to 2.29. The tables are for orientation; only comparisons inside one source row are controlled.

### 6.1 Llama-2, about 2 bits, WikiText-2 perplexity (context 4096 unless noted)

FP16: 5.12 / 4.57 / 3.12 for 7B / 13B / 70B [AQLM, Results].

| Method | Format | Tuning | Bits (7B / 13B / 70B) | 7B | 13B | 70B | Source |
|---|---|---|---|---|---|---|---|
| GPTQ | uniform scalar | none | 2.125 | 50.75 | 43.84 | NaN | [VPTQ, Table 2, p.8] |
| QuIP | uniform scalar + rotation | none | 2.00 / 2.01 | - | 13.48 | 5.90 | [AQLM, Table 1, p.7] |
| SqueezeLLM | scalar codebook | none | 2.01 | 39.58 | 16.24 | 9.17 | [GuidedQuant, Table 3, p.8] |
| LNQ | scalar codebook | none | 2.01 | 23.31 | 8.78 | 5.23 | [GuidedQuant, Table 3, p.8] |
| LNQ + GuidedQuant | scalar codebook | none | 2.01 | 8.83 | 7.26 | 5.04 | [GuidedQuant, Table 3, p.8] |
| GPTVQ 1D | scalar codebook | none | 2.03 | 51.87 | 9.53 | 6.03 | [GuidedQuant, Table 3, p.8] |
| GPTVQ 2D | VQ, $g=2$ | none | 2.13 | 10.66 | 7.55 | 5.06 | [GuidedQuant, Table 4, p.9] |
| GPTVQ 4D | VQ, $g=4$ | none | 2.25 | 7.89 | 6.36 | 4.44 | [GuidedQuant, Table 4, p.9] |
| GPTVQ | VQ | not stated | 2.25 | 6.71 | 5.72 | 4.25 | [VPTQ, Table 2, p.8] |
| QuIP# | lattice + rotation | no end-to-end | 2.02 / 2.01 / 2.01 | 8.22 | 6.06 | 4.16 | [AQLM, Table 1, p.7] |
| QuIP# | lattice + rotation | end-to-end | 2.02 / 2.01 / 2.01 | 6.19 | 5.35 | 3.91 | [AQLM, Table 4, p.9] |
| AQLM | additive, $g=8$ | none | 2.02 | 8.18 | | | [AQLM, Table 7, p.15] |
| AQLM | additive, $g=8$ | block | 2.02 / 1.97 / 2.07 | 6.59 | 5.60 | 3.94 | [AQLM, Table 1, p.7] |
| AQLM | additive, $g=8$ | end-to-end | 2.02 / 1.97 / 2.07 | 6.14 | 5.33 | 3.83 | [AQLM, Table 4, p.9] |
| AQLM $2\times8$ | additive, fast format | block | 2.00 | 7.61 | 6.54 | | [AQLM, Table 12, p.17] |
| VPTQ | column VQ, $v=6$ | none | 2.02 | | 6.29 | | [VPTQ, Table 10 row 4] |
| VPTQ | column VQ | layer + end-to-end | 2.02 / 2.02 / 2.07 | 6.13 | 5.32 | 3.93 | [VPTQ, Table 2, p.8] |
| QTIP | trellis + rotation | none | 2.00 | 6.82 | 5.52 | 3.87 | [GuidedQuant, Table 4, p.9] |
| QTIP | trellis + rotation | none | 2.00 | 6.84 | 5.62 | | [Q-Palette, Table 4, p.9] |
| QTIP + GuidedQuant | trellis + rotation | none | 2.00 | 6.11 | 5.33 | 3.80 | [GuidedQuant, Table 4, p.9] |
| Q-Palette MSQ-Mem | mixed fractional-rate | none | 2.00 | 6.47 | 5.35 | | [Q-Palette, Table 4, p.9] |

Notes on the table. The AQLM 7B block-tuned figure appears as 6.59, 6.93 and 6.64 in three tables of the same paper, unexplained [AQLM, Internal inconsistencies]. The two GPTVQ rows at 2.25 bits come from two different reproductions and disagree by more than a perplexity point on 7B. QTIP's 13B value differs between two notes (5.52 and 5.62); the GuidedQuant row is the better of two QTIP variants [GuidedQuant, Table 4 note], which may account for it.

Separately, at context 2048 (FP16 5.47 for Llama-2-7B): HPTQ at 2.125 bits gives 7.45 against GPTQ's 28.07 on Llama-2-7B [2507.18553-gptq-babai, Table 13; the note does not name the evaluation set for this row, and the calibration set is $256\times2048$ FineWeb-Edu tokens]. A survey table collected from the literature lists, for Llama-2-7B at about 2 bits, QuIP# 6.66, GPTVQ (2.125) 7.18, EfficientQAT (2.15) 7.19 and GPTAQ 9.02 [QuantizationSurvey, Table 3, p.51; the note asks that column alignment be re-verified against the PDF]. These cannot be placed in the table above because the context length and FP baseline differ.

What the table supports: (i) with no tuning at all, the 7B ordering is trellis+rotation (6.82) < additive (8.18) $\approx$ lattice (8.22) < 4-D VQ (7.89 at 0.25 more bits) < scalar codebook with a loss-aware Hessian (8.83) < scalar codebook (23.31) < uniform grid (50.75); (ii) after end-to-end tuning, lattice, additive and column VQ converge to 6.13 to 6.19; (iii) a loss-aware Hessian is worth more to a scalar codebook (23.31 to 8.83) than to a trellis coder (6.82 to 6.11), and still leaves scalar well behind [GuidedQuant, 2 vs 3 vs 4 bits].

### 6.2 Llama-2, 3 and 4 bits, WikiText-2 perplexity (context 4096)

| Method | 3 bits: 7B / 13B / 70B | 4 bits: 7B / 13B / 70B | Source |
|---|---|---|---|
| GPTQ | 8.06 / 5.85 / 4.40 | 5.49 / 4.78 / 3.35 | [AQLM, Tables 2, 10] |
| SqueezeLLM | 5.74 / 4.99 / 3.53 | 5.23 / 4.67 / 3.20 | [GuidedQuant, Table 3] |
| LNQ + GuidedQuant | 5.57 / 4.91 / 3.47 | 5.21 / 4.65 / 3.20 | [GuidedQuant, Table 3] |
| GPTVQ 2D (3.13 / 4.13 bits) | 5.63 / 4.87 / 3.38 | 5.24 / 4.65 / 3.18 | [GuidedQuant, Table 4] |
| QuIP# (GuidedQuant's table) | 5.60 / 4.90 / 3.41 | 5.22 / 4.65 / 3.18 | [GuidedQuant, Table 4] |
| QuIP# (VPTQ's table) | 5.41 / 4.78 / 3.35 | 5.19 / 4.63 / 3.18 | [VPTQ, Table 5] |
| AQLM (block tuning) | 5.46 / 4.82 / 3.36 | 5.21 / 4.65 / 3.19 | [AQLM, Tables 2, 10] |
| VPTQ (no end-to-end tuning) | 5.43 / 4.79 / 3.34 | 5.26 / 4.64 / 3.19 | [VPTQ, Table 5] |
| QTIP | 5.38 / 4.74 / 3.27 | 5.17 / 4.62 / 3.16 | [GuidedQuant, Table 4] |
| QTIP + GuidedQuant | 5.28 / 4.71 / 3.25 | 5.16 / 4.61 / 3.15 | [GuidedQuant, Table 4] |

The two QuIP# rows differ at 3 bits (5.60 against 5.41 on 7B); the VPTQ values equal the end-to-end fine-tuned QuIP# numbers in [AQLM, Table 6, p.14], so the difference is very likely fine-tuning *(inference)*. At 4 bits everything except plain GPTQ lies between 5.16 and 5.26 on 7B. VPTQ states the conclusion itself: "As bit width increases, the advantage of vector quantization diminishes" [VPTQ, p.9]. AQLM's lead over the best baseline on 7B shrinks from 1.63 (2 bits) to 0.74 (3) to 0.07 (4) [AQLM, How 2/3/4 bits differ].

### 6.3 Entropy-coded scalar against fixed-width scalar

Qwen3-8B, WikiText-2 / C4 perplexity, BF16 9.73 / 13.55, group 128, $256\times2048$ FineWeb-Edu tokens [2507.18553-gptq-babai, Table 3]:

| Method | 4.125 b | 3.125 b | 2.125 b |
|---|---|---|---|
| RTN | 10.30 / 15.20 | 16.30 / 21.08 | 2e10 |
| GPTQ | 10.10 / 13.92 | 12.77 / 15.61 | 57.51 / 36.14 |
| HRTN | 9.90 / 13.80 | 10.75 / 14.63 | 593 / 503 |
| HPTQ | 9.81 / 13.64 | 10.34 / 14.23 | 13.97 / 16.89 |

There is no row in the notes that places HPTQ beside AQLM, QuIP# or QTIP on the same model. The source paper has such a comparison in its App. E.5, which the note records as **not read**. The closest available juxtaposition, Llama-2-7B at about 2 bits with HPTQ 7.45 (2.125 bits, context 2048) and QTIP 6.82 (2.00 bits, context 4096), differs in context, calibration set and bit-width and should not be read as a ranking.

### 6.4 Other model families

- **Llama-3 is more fragile at 2 bits for every method.** Llama-3-8B: GPTQ 2.10E+02, QuIP 85.1, DB-LLM 13.6, VPTQ 9.29 at 2.08 bits (FP16 6.14, context 2048; baselines copied from another paper) [VPTQ, Table 3, p.8]. Scalar codebooks: SqueezeLLM 16322, LNQ 133.00, LNQ+GuidedQuant 30.80 (context 8192) [GuidedQuant, Table 10, p.20].
- **Mistral-7B, 2 bits** (WikiText-2, context 8192, FP16 4.77): QuIP# 6.02, AQLM block-tuned 6.32, AQLM end-to-end 5.76, VPTQ 5.64 at 2.04 bits [AQLM, Table 13, p.17; VPTQ, Table 3, p.8]. QuIP# beats block-tuned AQLM here.
- **Data-free, Llama-3.1-8B** (FP16 5.61): at 3.00 bits data-free QTIP 6.81, Q-Palette TCQ-3 6.78, mixed allocation 6.28; at 4.00 bits 5.94, 5.92, 5.81 [Q-Palette, Table 3, p.8]. Uniform-rate data-free 2-bit coding collapses: TCQ-2 37.95, 2-D VQ-2 5905.08 [Q-Palette, Table 8, p.25].
- **Reasoning tasks.** At 2 bits with end-to-end tuning, Llama-2-7B GSM8k falls from 14.6 to 5.3 (AQLM) or 6.2 (QuIP#) while WikiText-2 moves from 5.12 to 6.14 [AQLM, Table 15, p.20]. Perplexity understates the damage.

### 6.5 KV cache

WikiText-2 perplexity on LLaMA-2-7b, calibration $16\times2048$ tokens of WikiText-2 train; baseline rows other than the 1-bit ones are copied from the KVQuant paper [CoupledQuantization, Table 1, p.8]:

| Method | bits/number | PPL |
|---|---|---|
| FP16 | 16 | 5.12 |
| KVQuant-4b / CQ-2c8b | 4.00-4.02 / 4.00 | 5.18 / 5.14 |
| KVQuant-2b | 2.00-2.02 | 9.75 |
| KVQuant-2b-1% | 2.32-2.35 | 5.50 |
| CQ-4c8b | 2.00 | 5.42 |
| KVQuant-1b-1% | 1.32-1.35 | 9.50 |
| CQ-8c8b | 1.00 | 7.75 |
| CQ-8c10b | 1.25 | 6.25 |

LongBench average on LLaMA-3.1-8B-Instruct, calibration on a FineWeb-Edu subset of unstated size; baselines re-run by the authors [CommVQ, Table 1, p.7]:

| Method | avg. bits | LongBench avg |
|---|---|---|
| FP16 | 16 | 48.05 |
| KIVI-2 | 3.00 | 47.62 |
| KVQuant-2 | 2.33 | 45.35 |
| CommVQ-2 | 2.00 | 47.98 |
| KIVI-1 | 2.00 | 16.70 |
| KVQuant-1 | 1.33 | 5.88 |
| CommVQ-1 | 1.03 | 44.94 |

The two tables use different models, metrics and calibration sets and cannot be combined. Coupled Quantization and CommVQ are not compared with each other in either note.

---

## 7. Computational and memory cost

### 7.1 Quantization cost

| Method | Model | Reported cost | Hardware | Source |
|---|---|---|---|---|
| GPTQ | Llama-2 7B / 13B / 70B | 0.2 / 0.3 / 2.83 h | one A100 | [VPTQ, Table 2; App. A.1] |
| BiLLM | 7B | within 0.5 h | one A100 80 GB | [BiLLM, p.5] |
| LNQ (scalar codebook) | 7B / 13B / 70B, 2 bits | 0.5 / 0.9 / 2.6 h | one RTX 6000 Ada | [GuidedQuant, Table 8, p.19] |
| QTIP | 7B / 13B / 70B, 2 bits | 1.3 / 3.0 / 12.0 h | one RTX 6000 Ada | [GuidedQuant, Table 8, p.19] |
| GPTVQ | 7B / 13B / 70B | 1.5 / 3.7 / 12 h | one A100 | [VPTQ, Table 2; App. A.1] |
| VPTQ | 7B / 13B / 70B | 2 / 3.2 / 19 h | 4 A100 80 GB | [VPTQ, Table 2, p.9] |
| QuIP# | 70B | 25 h (estimated from its paper, not measured) | | [VPTQ, App. A.1] |
| AQLM | 7B / 13B / 70B | 11.07 / 22.7 / 183 h | as reported by VPTQ | [VPTQ, Table 2] |
| AQLM | 7B; 70B | about 1 day; 10-14 days on one GPU, 3-4 days on 8 | A100 | [AQLM, App. D, p.14] |
| AQLM end-to-end tuning | 7B / 13B / 70B | 3-6 h / 10-16 h / 1-2 days | 4, 4, 8 A100 | [AQLM, p.14] |
| CQ centroids | LLaMA-7b, 2c8b / 4c8b / 8c8b | 53 / 28 / 14 min | one A100 40 GB | [CoupledQuantization, Table 5] |

These are not on common hardware, GPU counts differ, and it is not stated whether VPTQ's figure includes end-to-end tuning [VPTQ, Compute cost]. Within AQLM, beam search dominates: block tuning is "10-30% or less" of calibration time and the codebook update a small fraction [AQLM, pp.5-6]. GuidedQuant's caching (gradients and Hessians, up to 731 GiB for 70B) is extra for the rows that use it [GuidedQuant, Table 9]. Q-Palette, CommVQ and HPTQ report no quantization wall-clock in the notes [Q-Palette, Compute cost; CommVQ, Compute cost].

The orders of magnitude are clear even with these caveats: scalar codebook and trellis methods take hours, column VQ takes hours on several GPUs, and beam-searched additive quantization takes days.

### 7.2 Decode cost

Decoding a codebook format is a gather followed by the matrix product, and its speed depends on whether the table fits in cache, how many lookups each weight needs, and whether a rotation must be undone.

- **AQLM's own kernels** (generation, tokens/s, 7B / 13B / 70B): GPU FP16 54.2 / 29.5 / 5.8; $1\times16$ 65.3 / 34.1 / 6.7; $2\times8$ 114.1 / 68.1 / 14.3. CPU FP32 3.106 / 1.596 / 0.297; $2\times8$ 6.961 / 4.180 / 0.966 [AQLM, Table 14, p.19]. The $2^{16}$-entry table is cache-unfriendly and gains about 1.2x; the $2^8$ tables gain 2 to 3x at an accuracy cost (Section 5). How a 70B FP16 baseline ran on a 24 GB card is not explained [AQLM, Compute cost].
- **VPTQ's harness** (tokens/s, Llama-2-7B, FP16 38.32): GPTQ 19.59, QuIP# 4.4, AQLM 19.4, VPTQ 39.9 [VPTQ, Table 2]. The paper states that baseline numbers "do not represent their performance with all optimizations enabled" [VPTQ, Table 2 footnote]. Within VPTQ on 13B, throughput is not monotone in table size: $v=4,K=256$ 17.06; $v=6,K=4096$ 32.09; $v=8,K=65536$ 30.64; two 4096 codebooks at $v=12$ 21.34 [VPTQ, Table 11, p.16]. The explanation offered is cache-line fit for vectors and L1 fit for the table [VPTQ, pp.12-13].
- **Scalar against trellis on one harness** (RTX 4090, tokens/s, Llama-2-7B, FP16 67): 2-bit uniform 334, non-uniform scalar codebook 347, trellis 200, trellis with fused layers 248 (the fused trellis figure uses dummy values) [GuidedQuant, Table 2 / Table 7]. A scalar lookup costs nothing over a uniform grid; the trellis decoder costs about 40%.
- **Batch size.** QTIP's kernel at batch 8 is slower than FP16, 0.47 to 0.74x on an RTX 4090, though this is simulated by repeated kernel calls; Q-Palette's own scalar, 2-D VQ and trellis kernels give 2.5 to 3.3x at batch 8 [Q-Palette, Table 2, p.5]. End to end, Q-Palette reports 272 tokens/s at batch 1 and 1684 at batch 8 for 2-bit Llama-2-7B against QTIP's 209 and 386 [Q-Palette, Table 4].
- **Rotation overhead.** QuIP's incoherence processing costs about 1.5x at inference (81 ms against 53 ms per token on OPT-66B) [2307.13304-quip, Table 4]. Q-Palette cuts online rotations per block from 14 to 4 by rotating only on the input side and sharing rotations [Q-Palette, p.5].
- **Entropy-coded formats.** No HPTQ kernel is reported; the kernel in that paper is for the sparse-outlier variant SSQR, about 2x time-per-token speedup over PyTorch BF16 on an RTX A6000 [2507.18553-gptq-babai, Fig. 4c and Observations]. Variable-length codes do not allow random access to a weight without an index, which is a real obstacle to a fused kernel *(inference; the note only records that the comparison is not a like-for-like deployment one)*.
- **BiLLM** has no inference kernel and concedes that binarized GEMM is hard to implement with its fine-grained grouping [BiLLM, p.9].
- **KV cache.** CommVQ's optimised decode is about $(R+1)/2$ times vanilla attention by the paper's own estimate, roughly 6x at 1 bit and 11x at 2 bits; its latency table compares only naive against optimised CommVQ (36.6 ms against 3.8 ms per layer per token at 128K), never against FP16 or KIVI [CommVQ, p.6 and Table 5, p.9]. Coupled Quantization reports no latency, throughput or measured memory at all, and does not measure online encoding cost [CoupledQuantization, Compute cost].

### 7.3 Memory beyond the index bits

Codebook overhead for weights is covered in Section 2.2. For the methods that claim a headline bit-width without counting side information: BiLLM's 1.1 "weight bits" exclude about 1.008 flag bits per weight, and its own memory table implies about 1.55 bits per weight (9.70% of FP16) against 2.13 for 2-bit GPTQ [BiLLM, Eq. 14 and Table 6; the conversion is the note author's]. Q-Palette's bit columns appear to be code bits, with per-channel scale overhead not discussed [Q-Palette, Hidden assumptions]. AQLM's averages count quantized weights only [AQLM, p.7].

---

## 8. Hidden assumptions and implementation tricks

1. **$H=XX^\top$ is the only data statistic in the layer step** of AQLM and VPTQ, the same sufficient statistic as GPTQ [AQLM, Hidden assumptions]. GuidedQuant's result that reweighting it by loss gradients helps even a trellis coder says the statistic is not sufficient for the end loss [GuidedQuant, Table 4].
2. **Codes are frozen after the layer step.** Block and end-to-end tuning in AQLM and VPTQ move codebooks, scales and norm parameters only [AQLM, Sec. 3.4, App. A; VPTQ, App. B]. The discrete assignment is optimal, at best, for the local objective.
3. **Which inputs are used.** AQLM propagates through quantized blocks but computes each block's target with the full-precision block on those perturbed inputs, so upstream error is taken as given and not pulled back [AQLM, Alg. 1 and the note's reading]. VPTQ quantizes layers independently with fixed Hessians and tunes against full-precision inputs and outputs, leaving all cross-layer correction to end-to-end tuning [VPTQ, p.6, App. B]. Q-Palette reuses QTIP's precomputed Hessians [Q-Palette, p.24].
4. **Inexact alternation.** AQLM's codebook step is 100 Adam steps, so the alternation is not guaranteed monotone, and it stops at a tolerance between $10^{-2}$ and $10^{-3}$ that varies across experiments [AQLM, p.14]. LNQ's alternation is provably monotone but runs only $T=1$ or 2 rounds [GuidedQuant, Prop. 4.1; B.2, p.15].
5. **Initialisation.** AQLM: unweighted residual $k$-means, with beam search starting from the previous solution [AQLM, App. E]. VPTQ: Hessian-diagonal-weighted $k$-means, said to be much better than unweighted [VPTQ, Sec. 3.2.1]. LNQ starts from SqueezeLLM's assignments and therefore needs its gradient pass too [GuidedQuant, p.7].
6. **Per-model configuration tuning.** VPTQ's 2-bit settings differ per model (vector length, outlier fraction, number of groups) [VPTQ, Table 8, p.15]. AQLM's "2-bit" label covers 1.97 to 2.29 bits [AQLM, Hidden assumptions].
7. **Outlier columns** get their own shorter-vector codebook in VPTQ (1 to 2% of columns at 3 to 3.25 index bits) [VPTQ, Sec. 3.2.3, Table 8].
8. **Things left unquantized.** The Mixtral router layer is kept in full precision by both AQLM and QuIP# [AQLM, p.14].
9. **Gaussian tables.** Q-Palette's codebooks are fitted once on Gaussian samples ($10^8$ for scalar and low-rate 2-D VQ), and data-free error is taken from a cached Gaussian distortion table, never measured on the real weights [Q-Palette, Algorithm section; Hidden assumptions].
10. **Contiguous grouping.** Coupled Quantization groups contiguous channels with no permutation or learned grouping [CoupledQuantization, Hidden assumptions]; AQLM and VPTQ group consecutive weights. Whether contiguity matters is untested in any note.
11. **KV specifics.** CQ quantizes keys before RoPE; all tokens appear to be quantized with no full-precision recent window, though the paper does not say [CoupledQuantization, Hidden assumptions]. CommVQ requires RoPE, uses different quantizers for keys and values, and shares one code across $g=64$ subvectors in a way the note could not fully reconstruct from the text [CommVQ, Hidden assumptions].
12. **Baseline provenance.** QuIP# numbers in AQLM come from released checkpoints calibrated on a guessed 6k samples; QuIP there used half the calibration tokens [AQLM, p.13]. GuidedQuant copies GPTQ, QuIP, QuIP#, AQLM and QTIP rows from other papers [GuidedQuant, pp.8-9]. VPTQ re-ran GPTVQ itself and copied Llama-3 baselines [VPTQ, App. A.1, p.7]. CQ copies most KVQuant rows [CoupledQuantization, Table 1 caption].

---

## 9. Competing explanations and contradictory evidence

**(a) Is the 2-bit advantage due to the representation or to the tuning?** The papers credit the representation. The ablations credit tuning for a large share: AQLM without tuning equals QuIP# without end-to-end tuning (8.18 against 8.22), and with end-to-end tuning on both they are within 0.08 [AQLM, Tables 1, 4, 7]; VPTQ without end-to-end tuning (6.07 to 6.29 on 13B) is worse than the fine-tuned QuIP# and AQLM rows it is compared with (5.35; 5.41 to 5.65) [VPTQ, Table 10 and Limitations]. The survey's statement that vector quantization shows "clear advantages" at 2 bits mixes fine-tuned and pure layer-wise methods without saying so [QuantizationSurvey, note on p.50]. On the other side, tuning does not erase the format gap: after PV-Tuning, the scalar-codebook models reach 6.78 (SqueezeLLM) and 6.53 (LNQ+GuidedQuant) at 2.01 bits on Llama-2-7B [GuidedQuant, Table 15, p.23], still behind the 6.13 to 6.19 of the tuned vector methods in Section 6.1 (different tuning protocols, so indicative only). And with no tuning at all, QTIP at 6.82 is far ahead of every scalar format. The reading consistent with all of this: format matters at 2 bits, tuning matters about as much, and the published margins between vector methods are mostly tuning.

**(b) Do learned codebooks need rotation?** AQLM: no, because codebooks are learned from data [AQLM, p.3]. VPTQ: rotation is a throughput cost to be avoided [VPTQ, p.2]. Q-Palette and QTIP: rotation is what makes a fixed Gaussian codebook valid. Q-Palette's own appendix complicates its side: without incoherence processing, uniform per-group 3-bit scalar coding gives perplexity 8063.91, but mixed allocation at the same 3.25-bit budget gives 7.34, and Gaussian-assumed error works as well as true error [Q-Palette, Table 10, p.26]. And QuIP's rotation does not reduce $\mathrm{tr}(D)/\mathrm{tr}(H)$ at all [2307.13304-quip, Table 6], so its benefit is on the weight-range side, not the Hessian side. No note contains a controlled learned-versus-fixed codebook comparison at equal tuning.

**(c) Is codebook decoding fast or slow?** AQLM reports speedups over FP16 [AQLM, Table 14]; VPTQ measures AQLM at half of FP16 speed [VPTQ, Table 2]; one deployment study excludes QuIP, QuIP#, QTIP, AQLM and GPTVQ on the grounds that their formats are "inefficient for batch sizes larger than 1" [BF16Tradeoffs, p.2]; Q-Palette shows QTIP's kernel below FP16 at batch 8 and its own trellis kernel at 2.5 to 3.2x, and says this challenges the view (attributed to HIGGS) that trellis coding is impractical beyond batch 1 [Q-Palette, Table 2 and p.10]. SpinQuant's position is that needing VQ kernels constrains deployment at all [SpinQuant, Sec. 5, p.10]. These are measurements of kernels, not formats; the notes do not contain a common-harness comparison of all formats.

**(d) Reproductions disagree.** GPTVQ at 2.25 bits on Llama-2-7B is 6.71 in VPTQ's reproduction and 7.89 in GuidedQuant's (which recalibrated with $1024\times4096$ RedPajama tokens and retuned group sizes) [VPTQ, Table 2; GuidedQuant, Table 4 and B.4]. VPTQ's Table 5 has a 13B GPTVQ row that duplicates the 7B row digit for digit [VPTQ, Table 5 caveat]. AQLM's 7B number has three values in one paper.

**(e) Assignment solver.** GuidedQuant claims coordinate descent beats GPTQ for codebook assignment, agreeing with CDQuant and QuantEase; its own Table 14 shows GPTQ assignments winning on 70B at 2 bits (4.92 against 5.04) [GuidedQuant, Table 14, p.22].

**(f) What the right objective is.** Layer-wise MSE under $H$ (AQLM, VPTQ, QTIP), loss-gradient-weighted (GuidedQuant, CQ), or plain reconstruction MSE (CommVQ). CQ's Fisher-weighted centroids have worse MSE and better perplexity [CoupledQuantization, p.8]. QuIP's proxy loss says LDLQ and greedy are close at 2 bits while end-to-end greedy collapses [2307.13304-quip, Table 14 and carry-over notes]. LNQ, a better solver for the layer-wise objective, loses to SqueezeLLM's diagonal-Fisher objective at 3 to 4 bits on some models [GuidedQuant, buried findings]. The layer proxy is not trustworthy at 2 bits.

**(g) Coupling against outliers on the KV cache.** CQ argues that dense-and-sparse outlier handling is inefficient and that coupling matches it without outliers. At 2 bits, KVQuant-2b-1% (2.32 to 2.35 bits) beats CQ-4c8b (2.00 bits) on C4 for all five models and on all fifteen accuracy cells, while CQ wins on WikiText-2, its calibration corpus [CoupledQuantization, Tables 2-3 and the note's reading]. At 1 bit on C4, CQ-8c8b loses to KVQuant-1b-1% on LLaMA-7b and 13b. The note's interpretation, that learned multi-channel codebooks are more calibration-distribution specific than scalar-plus-outlier schemes, is plausible and untested.

**(h) Calibration appetite.** AQLM improves monotonically from 128 to 4096 calibration sequences (6.994 to 6.267 at 2.3 bits) and asserts, without a table, that GPTQ saturates near 256 [AQLM, Table 8, p.16 and Sec. 4.3]. VPTQ reports competitive results from 128 C4 segments plus undisclosed end-to-end tuning and has no calibration ablation [VPTQ, Calibration setup]. Whether learned codebooks intrinsically need more data, or only their fine-tuning does, is not resolved.

**(i) Robustness claims against task results.** CommVQ concludes robustness to domain shift from perplexity (+0.79 on UUID data) while the retrieval task on that data drops from 55.20 to 12.20 [CommVQ, Tables 2, 6].

---

## 10. Findings buried in appendices

- Block tuning, not additive coding, produces AQLM's block-wise margin over QuIP# on 7B at 2 bits [AQLM, Table 7 against Table 1].
- AQLM at 128 calibration sequences is 0.73 perplexity worse and has about 25 times the run-to-run standard deviation of the 4096-sequence setting [AQLM, Table 8].
- End-to-end tuning makes Mistral-7B 3-bit AQLM worse (5.02 to 5.12 WikiText-2), uncommented [AQLM, Table 13]; on Llama-2-70B it lowers average zero-shot accuracy (68.75 to 68.20) while improving perplexity [AQLM, Tables 1, 4].
- AQLM's fast formats are non-monotone in group size before global tuning ($2\times8$ g8 7.61, $4\times8$ g16 8.14, $8\times8$ g32 7.38, $15\times8$ g64 7.85) and reorder afterwards [AQLM, Table 9, p.16].
- AQLM code usage is near-uniform (15.91 of 16 bits) [AQLM, App. J].
- VPTQ: residual VQ contributes only through trainable centroids; group counts 1, 2, 4 give identical WikiText-2; $v=2$ diverges [VPTQ, Table 10].
- VPTQ's end-to-end tuning setup is not given anywhere, though it supplies the largest single gain [VPTQ, Calibration setup].
- GuidedQuant: one group ($g=1$) captures almost all of the gain, so the effect is mostly a per-token reweighting of $H$ [GuidedQuant, Table 13, p.22].
- Q-Palette: with integer-only quantizer pools the bit-allocation gap is the same for 2-D VQ and trellis coding (0.0130 against 0.0129 at 3.25 bits); fractional trellis rates cut it about fivefold, after which quantizer distortion dominates [Q-Palette, Table 6, p.16].
- Q-Palette: uniform data-free 2-bit coding is unusable on Llama-3.1-8B (TCQ-2 37.95; VQ-2 5905.08); only fusion-aware latency-constrained allocation recovers it (7.69; 8.71) [Q-Palette, Table 8, p.25].
- Babai paper: an extra GPTQ-style correction after a Babai step changes nothing [2507.18553-gptq-babai, App. C.4]; min-pivot ordering barely improves on act-order, and O and Down layers respond to no ordering [2507.18553-gptq-babai, App. D.3, Table 2]. Two SciQ cells in its Table 5 look like a copy error.
- CommVQ: at a fixed 1 bit, larger groups with larger sub-codebooks are far better (key MSE 0.0798 to 0.0095) [CommVQ, Table 10, p.14]; error analyses use layer 1 only.
- CQ: the appendix contains figures only; Table 5 omits the centroid count for the 10-bit configuration, which by the formula is four times larger [CoupledQuantization, Appendix findings and Compute cost].
- BiLLM: column-block size is the strongest knob reported (LLaMA-7B 74.14 at 512 to 17.56 at 32), with no bit-width column, so the gain is confounded with scale storage [BiLLM, Table 9, p.16].

---

## 11. Failed approaches and rejected submissions

### 11.1 Negative results inside the papers read

- **Short-vector VQ with feedback** at 2 bits: VPTQ $v=2$ diverges [VPTQ, Table 10 row 2]; GPTVQ 1-D is worse than a scalar-codebook baseline on 7B (51.87 against SqueezeLLM 39.58) [GuidedQuant, Table 3].
- **Residual codebooks without tuning**: no gain [VPTQ, Table 10 rows 4, 7].
- **Tuning norm parameters only**: slightly worse than no tuning [AQLM, Table 7].
- **Tuning scalar-grid scales block-wise**: GPTQ plus block tuning is still 16.77 at 2.14 bits [AQLM, Table 16].
- **Unweighted $k$-means codebooks for activations**: worse than a uniform grid [KVQuant, Table 11]; uniform-centroid coupling at 1 bit reaches only 32.12 [CoupledQuantization, Fig. 4, series assignment inferred].
- **Hard-assignment EM for constrained codebooks**: frequently fails [CommVQ, App. A.2].
- **Sparse outliers against entropy coding**: SSQR with 1% outliers at 2.445 bits gives 22.30 / 27.07 on Qwen3-8B, worse than HPTQ at 2.125 bits (13.97 / 16.89) [2507.18553-gptq-babai, Table 3 and following text].
- **Enlarging scales to avoid clipping**: counterproductive, since the bound grows as $s^2$ [2507.18553-gptq-babai, §5].
- **Lattice basis reduction (LLL) for GPTQ**: not used, because it is scale-sensitive (a separate reduction per output unit) and incompatible with clipping to a finite grid [2507.18553-gptq-babai, App. B].
- **Provably in-range feedback with stochastic rounding**: QuIP's Thm 7 construction was not used in practice, and stochastic rounding inside LDLQ is worse everywhere and catastrophic at 2 bits [2307.13304-quip, §5.2, Table 15].
- **Binarization with fine-grained masks** as a route below 2 bits: honest storage is about 1.5 to 2.1 bits per weight and there is no kernel [BiLLM, Limitations].

### 11.2 Rejected submissions

The following comes from review summaries only. The reviews' ratings, the start of each weaknesses section, the start of the meta-review and the decision were read; **the papers and rebuttals were not read**, so the methods themselves cannot be described here beyond their titles [rejected_papers/01-quick-review-summaries-batch2].

- **Pyramid Vector Quantization for LLMs** (ICLR 2025, scores 5, 1, 6, 8, reject). Reasons recorded: no comparison with other VQ methods; presentation; the implicit-codebook advantage is not unique to PVQ. The spread of scores (1 to 8) is unusually wide.
- **Lifted Uniform Quantization (LiftUQ)** (ICLR 2026, scores 2, 2, 4, 2, reject). Reasons recorded: no QTIP baseline; online floating-point decode overhead; an $O(d^{1.5})$ decode claim neither derived nor profiled; a detailed rebuttal did not move the scores.
- **Leech Lattice VQ** (ICLR 2027, withdrawn) appears only in the queue of threads found by search; its thread was not read.

The pattern the summary draws across the batch applies directly to this chapter: missing the current strongest baseline is a recurring ground for rejection (QTIP for LiftUQ, other VQ methods for PVQ), and decode overhead that is asserted but not profiled is treated as a serious gap. The same summary cautions that an ICLR rejection is a weak signal about a method's eventual use.

---

## 12. Open problems

1. **Isolate the representation.** No experiment in the notes compares learned additive, lattice, trellis and column-VQ formats under identical calibration data, identical tuning (including none) and exactly matched bits. Until one exists, claim (a) of Section 9 stays open.
2. **Update the codes.** All tuning in AQLM and VPTQ freezes the discrete assignment [AQLM, Limitations]. AQLM points to PV-Tuning as the follow-up; that paper was not read.
3. **A bound for finite codebooks.** The LDLQ and Babai bounds require an unclipped grid [2307.13304-quip; 2507.18553-gptq-babai, Open questions]. Nothing in the notes bounds the proxy loss of a learned finite codebook under feedback, nor explains when Euclidean assignment inside a multi-column block is safe.
4. **Entropy-coded scalar against vector codes, head to head.** The notes lack a same-model comparison (the relevant appendix of the Babai paper was not read), and no HPTQ kernel is reported. Whether a decodable variable-length format can match trellis coding at 2 bits is undetermined here.
5. **Entropy coding on top of structured codes.** AQLM's indices are incompressible; whether trellis or lattice indices are, and whether entropy-coded lattice quantization is worthwhile, is not addressed in any note.
6. **Memory gain for weights.** No note measures dependence among weights within a group. If it is negligible after rotation and small without it, the case for learned (as opposed to fixed) weight codebooks rests on tuning alone.
7. **Calibration appetite.** Separate the data needs of the codebook fit from those of fine-tuning; test calibration-domain shift for learned weight codebooks, which no weight-VQ note does [AQLM, Calibration sensitivity; VPTQ, Limitations].
8. **Cross-layer error.** VPTQ uses full-precision Hessians, AQLM takes upstream error as given, GuidedQuant evaluates gradients at the full-precision point. None measures error accumulation with depth at 2 bits.
9. **Fragile model families.** Llama-3-8B degrades far more than Llama-2-7B at 2 bits for every format [VPTQ, Table 3; GuidedQuant, Table 10]; the notes contain no explanation.
10. **KV-cache VQ.** Exact-recall failure under MSE-trained codebooks [CommVQ, Table 2]; no latency against FP16 for either method; no 3-bit points; no combination with weight quantization; encoding cost unmeasured [CommVQ, Limitations; CoupledQuantization, Limitations]. Fisher-weighted objectives and RoPE-commutative decoding have not been combined.
11. **Honest accounting.** A common convention for counting codebooks, scales, flags, Huffman tables and outlier indices is missing; the survey notes that "average bits" definitions vary by source [QuantizationSurvey, Table 3 caption note].
12. **Beyond perplexity.** At 2 bits GSM8k loses more than half its full-precision score while perplexity moves by one point [AQLM, Table 15]; VQ papers mostly report perplexity and multiple-choice accuracy.

---

## 13. Sources

Notes used, with read coverage as each note states it.

| Note | Used for | Read coverage stated in the note |
|---|---|---|
| `AQLM.md` | additive quantization, MRF, accounting, ablations, decode cost | All 20 pages incl. Appendices A-L; text via pypdf; figure data not readable; equations reconstructed |
| `VPTQ.md` | column VQ, OBS derivation, ablation table, throughput, cost | All 16 pages incl. Appendices A-D; figures not viewed; tables reassembled by column order; venue [FROM MEMORY]; calibration sequence length not stated in the paper |
| `CommVQ.md` | RoPE-commutative codebooks, KV results, decode cost | All 15 pages incl. Appendix A.1-A.5; figures not seen |
| `CoupledQuantization.md` | entropy argument, weighted $k$-means, KV tables | All 18 pages; Appendix A is figures only, not inspected visually; Fig. 4 series assignment inferred by the note author; later venue [FROM MEMORY] |
| `2507.18553-gptq-babai.md` | Babai bound, HPTQ/HRTN, SSQR | Full main text plus App. B, C, D, E.1-E.3 and start of E.4. **Not read:** rest of E.4, E.5 (comparison with AQLM/QuIP#/QTIP), E.6 |
| `2307.13304-quip.md` | linear feedback class, $\mathrm{tr}(D)$ bounds, incoherence, 2-bit ablations | Full main text; Supplement A, B, C.1-C.8 and start of C.9. Not read: rest of C.9, Algorithm 5 listing, proofs supplement |
| `Q-Palette.md` | Gaussian distortion table, trellis coding, allocation theorem, kernels | All 27 pages incl. Appendices A-H; figure curves not available; one ambiguous cell in Tables 2/7; noise-scale formula ambiguous in extraction; "reverse water-filling" label and Hessian dataset [FROM MEMORY] |
| `GuidedQuant.md` | scalar-codebook LNQ, QTIP/GPTVQ/QuIP# rows, throughput, quantization time | All 27 pages incl. Appendices A-D; figures via captions only; Tables 8-9 flagged for extra care |
| `BiLLM.md` | implicit 4-level codebook, residual binarization, storage accounting | All 20 pages incl. Appendices A-G; several figure values assigned by inference; calibration setup not stated in the paper ([FROM MEMORY] for the code's defaults) |
| `KVQuant.md` | per-layer scalar codebook, unweighted $k$-means result | All 27 pages incl. Appendices A-S; figures text-only (skimmed for this chapter; only the items cited were used) |
| `QuantizationSurvey.md` | collected Table 3 rows, the "richer encodings" claim | Main text pp.1-64 in full; references skimmed; no appendix; column alignment of quoted tables to be re-verified (skimmed for this chapter) |
| `BF16Tradeoffs.md` | one statement on batch size (p.2) | All 14 pages (skimmed for this chapter) |
| `SpinQuant.md` | one statement on VQ kernels (p.10) | Used for a single cited line only; coverage section not consulted |
| `SqueezeLLM.md` | pointer only | The note records that this PDF is **QLoRA, not SqueezeLLM**; all 26 pages of QLoRA read. Not cited as SqueezeLLM |
| `rejected_papers/01-quick-review-summaries-batch2.md` | PVQ, LiftUQ, Leech Lattice VQ | Reviews' ratings, opening of weaknesses and meta-review, decisions. Papers and rebuttals not read; Leech Lattice VQ thread not read |

Methods discussed only second-hand (no note of their own): QuIP#, GPTVQ, QTIP, PV-Tuning, HIGGS, DB-LLM, EfficientQAT, GPTAQ as a table row, KIVI as a KV baseline row.

Flags carried over from the notes: AQLM venue (ICML 2024) and VPTQ venue (EMNLP 2024) are [FROM MEMORY]; GPTQ's 2048-token segment length in VPTQ's setup is [FROM MEMORY]; the reason $d=1024$ for LLaMA-3.1-8B keys and values in CommVQ is [FROM MEMORY]; BiLLM's calibration defaults are [FROM MEMORY]. Llama-2-7B layer shapes used in my overhead arithmetic in Section 2.2 are from memory, not from a note.
